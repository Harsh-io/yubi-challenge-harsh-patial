"""Bounded end-to-end demo executed by `make run`."""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from voice_guard.checks import CheckContext, InMemoryAttemptRepository, run_registered_code_checks
from voice_guard.config import load_settings
from voice_guard.domain import AuditResult, CallRecord, RuleResult, Verdict, aggregate
from voice_guard.engine import compute_input_hash
from voice_guard.llm import (
    PROMPT_VERSION,
    BudgetConfig,
    BudgetLimiter,
    CircuitBreaker,
    GroqClient,
    evaluate_with_llm,
)
from voice_guard.policy import DEFAULT_POLICY_PATH, Policy, load_policy
from voice_guard.storage import (
    AuditLookupKey,
    SQLiteAuditStorage,
    build_report,
    format_report_markdown,
)


def _load_sample_calls(sample_dir: Path) -> list[CallRecord]:
    calls: list[CallRecord] = []
    for split_file in ("dev.calls.jsonl", "heldout.calls.jsonl"):
        path = sample_dir / split_file
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                calls.append(CallRecord.model_validate_json(line))
    return calls


def _unjudged_llm_results(
    policy: Policy,
    code_results: tuple[RuleResult, ...],
    reason: str,
) -> tuple[RuleResult, ...]:
    code_by_id = {rr.rule_id: rr for rr in code_results}
    out: list[RuleResult] = []
    for rule in policy.rules:
        if not rule.enabled:
            continue
        if rule.type == "llm":
            out.append(
                RuleResult(
                    rule_id=rule.id,
                    verdict=Verdict.NEEDS_REVIEW,
                    severity=rule.severity,
                    evidence=(),
                    source="llm",
                    reason=reason,
                )
            )
        elif rule.type == "hybrid":
            code_rr = code_by_id.get(rule.id)
            if code_rr is None or code_rr.verdict == Verdict.NEEDS_REVIEW:
                out.append(
                    RuleResult(
                        rule_id=rule.id,
                        verdict=Verdict.NEEDS_REVIEW,
                        severity=rule.severity,
                        evidence=(),
                        source="llm",
                        reason=reason,
                    )
                )
    return tuple(out)


def _merge_results(
    code_results: tuple[RuleResult, ...],
    llm_results: tuple[RuleResult, ...],
) -> tuple[RuleResult, ...]:
    llm_ids = {rr.rule_id for rr in llm_results}
    merged = [
        rr
        for rr in code_results
        if not (rr.rule_id in llm_ids and rr.verdict == Verdict.NEEDS_REVIEW)
    ]
    merged.extend(llm_results)
    return tuple(merged)


async def run_demo(
    *,
    sample_dir: Path = Path("data/sample"),
    policy_path: Path = DEFAULT_POLICY_PATH,
    reports_dir: Path = Path("reports"),
    groq_calls: int = 4,
    deadline_seconds: float = 90.0,
    run_invariants: bool = True,
) -> dict[str, object]:
    """Run code checks on 200 sample calls, bounded Groq audit, invariant tests, and reports."""
    t_start = time.monotonic()
    deadline = t_start + deadline_seconds

    settings = load_settings()
    policy = load_policy(policy_path)
    calls = _load_sample_calls(sample_dir)

    reports_dir.mkdir(parents=True, exist_ok=True)
    db_path = reports_dir / "demo_state.db"
    if db_path.exists():
        db_path.unlink()
    storage = SQLiteAuditStorage(db_path, synchronous="NORMAL", commit_interval=50)

    try:
        # (1) Preload R02 history and run deterministic code checks on all 200 sample calls.
        t_code_start = time.monotonic()
        attempt_repo = InMemoryAttemptRepository.from_calls(calls)
        check_ctx = CheckContext(attempt_repo=attempt_repo)
        code_by_call: dict[str, tuple[RuleResult, ...]] = {
            call.call_id: run_registered_code_checks(call, policy, check_ctx)
            for call in calls
        }
        code_elapsed_ms = round((time.monotonic() - t_code_start) * 1000.0, 2)

        # (2) Select up to `groq_calls` calls for full Groq audit within free token & time limits.
        api_key = settings.groq_api_key.get_secret_value().strip()
        target_groq_count = max(0, min(groq_calls, len(calls)))
        groq_selected = calls[:target_groq_count]
        groq_selected_ids = {c.call_id for c in groq_selected}

        llm_rules = tuple(
            r for r in policy.rules if r.enabled and r.type in {"llm", "hybrid"}
        )

        groq_results_by_call: dict[str, tuple[tuple[RuleResult, ...], int, bool]] = {}
        if target_groq_count > 0 and api_key:
            groq_client = GroqClient(
                api_key=api_key,
                model=settings.groq_model,
                base_url=settings.groq_base_url,
                timeout_seconds=min(settings.llm_timeout_seconds, 12.0),
                max_retries=1,
                budget_limiter=BudgetLimiter(
                    BudgetConfig(
                        rpm=settings.llm_rpm,
                        tpm=settings.llm_tpm,
                        rpd=settings.llm_rpd,
                        tpd=settings.llm_tpd,
                        max_wait_seconds=2.0,
                    )
                ),
                circuit_breaker=CircuitBreaker(failure_threshold=3, cooldown_seconds=30.0),
            )
            # Reserve at least 25s for invariant tests and report generation.
            groq_budget_seconds = max(5.0, (deadline - time.monotonic()) - 25.0)
            for call in groq_selected:
                remaining = (deadline - time.monotonic()) - 25.0
                if remaining <= 1.0:
                    break
                call_llm_rules = tuple(
                    r
                    for r in llm_rules
                    if r.id != "R04"
                    or any(
                        cr.rule_id == "R04" and cr.verdict == Verdict.NEEDS_REVIEW
                        for cr in code_by_call[call.call_id]
                    )
                )
                try:
                    outcome = await asyncio.wait_for(
                        evaluate_with_llm(
                            call,
                            call_llm_rules,
                            policy_version=policy.version,
                            input_hash=compute_input_hash(call),
                            client=groq_client,
                        ),
                        timeout=min(remaining, groq_budget_seconds),
                    )
                    groq_results_by_call[call.call_id] = (
                        outcome.rule_results,
                        outcome.tokens_used,
                        outcome.is_retryable,
                    )
                except TimeoutError:
                    break

        # Persist all 200 calls (unjudged calls -> NEEDS_REVIEW unless code violated).
        for call in calls:
            code_rr = code_by_call[call.call_id]
            input_hash = compute_input_hash(call)
            if call.call_id in groq_results_by_call:
                llm_rr, tokens_used, is_retryable = groq_results_by_call[call.call_id]
                model_used = settings.groq_model
            else:
                if call.call_id in groq_selected_ids and not api_key:
                    unjudged_reason = "GROQ_API_KEY missing; unjudged LLM rules fail closed."
                elif call.call_id in groq_selected_ids:
                    unjudged_reason = "Global demo deadline reached before Groq judgment."
                else:
                    unjudged_reason = (
                        f"Deferred from bounded {target_groq_count}-call Groq demo slice."
                    )
                llm_rr = _unjudged_llm_results(policy, code_rr, unjudged_reason)
                tokens_used = 0
                is_retryable = True
                model_used = settings.groq_model if api_key else "unconfigured"

            merged = _merge_results(code_rr, llm_rr)
            verdict = aggregate(merged, policy.enabled_rule_ids)
            audit_res = AuditResult(
                call_id=call.call_id,
                input_hash=input_hash,
                policy_version=policy.version,
                policy_hash=policy.content_hash,
                verdict=verdict,
                rule_results=merged,
                latency_ms=0.0,
                tokens_used=tokens_used,
            )
            storage.save_audit(
                AuditLookupKey(
                    call_id=call.call_id,
                    input_hash=input_hash,
                    policy_version=policy.version,
                    model=model_used,
                    prompt_version=PROMPT_VERSION,
                ),
                audit_res,
                is_retryable=is_retryable,
                recorded_at=call.started_at,
            )

        report = build_report(storage)
        verification = storage.verify_audit_log()

        # (3) Run invariant tests within remaining global deadline.
        invariants_exit = 0
        invariants_summary = "skipped"
        if run_invariants:
            rem_test_sec = max(10.0, deadline - time.monotonic())
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "tests/invariants", "-q"],
                capture_output=True,
                text=True,
                timeout=rem_test_sec,
                check=False,
            )
            invariants_exit = proc.returncode
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            invariants_summary = lines[-1] if lines else f"exit={proc.returncode}"

        summary_payload: dict[str, object] = {
            "sample_calls": len(calls),
            "code_checks_elapsed_ms": code_elapsed_ms,
            "groq_configured": bool(api_key),
            "groq_requested": target_groq_count,
            "groq_judged": len(groq_results_by_call),
            "counts": {
                "received": report.received,
                "passed": report.passed,
                "violation": report.violation,
                "needs_review": report.needs_review,
                "rejected": report.rejected,
            },
            "violations_by_rule": report.violations_by_rule,
            "total_tokens_used": report.total_tokens_used,
            "audit_log_valid": verification.valid,
            "invariants_exit_code": invariants_exit,
            "invariants_summary": invariants_summary,
            "total_elapsed_seconds": round(time.monotonic() - t_start, 3),
        }

        (reports_dir / "demo_summary.json").write_text(
            json.dumps(summary_payload, indent=2) + "\n",
            encoding="utf-8",
        )
        (reports_dir / "demo_report.json").write_text(
            report.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        (reports_dir / "demo_report.md").write_text(
            format_report_markdown(report),
            encoding="utf-8",
        )
        return summary_payload
    finally:
        storage.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run bounded voice-guard end-to-end demo.")
    parser.add_argument(
        "--groq-calls",
        type=int,
        default=int(os.environ.get("DEMO_GROQ_CALLS", "4")),
    )
    parser.add_argument(
        "--deadline-seconds",
        type=float,
        default=float(os.environ.get("DEMO_DEADLINE_SECONDS", "90")),
    )
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--skip-invariants", action="store_true", default=False)
    args = parser.parse_args()

    summary = asyncio.run(
        run_demo(
            groq_calls=args.groq_calls,
            deadline_seconds=args.deadline_seconds,
            reports_dir=args.reports_dir,
            run_invariants=not args.skip_invariants,
        )
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["invariants_exit_code"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
