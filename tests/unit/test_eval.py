"""Unit tests for Wilson intervals, eval metrics, resumable cache, capacity, and bench."""

import json
import re
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from voice_guard.datagen import CallLabel, ExpectedViolation
from voice_guard.domain import AccountFacts, CallRecord, Turn, Verdict
from voice_guard.eval import (
    CapacityInputs,
    SQLiteLLMCache,
    calculate_capacity,
    run_benchmark,
    run_evaluation,
    wilson_interval,
)
from voice_guard.llm import BudgetConfig, BudgetLimiter, FakeClock, FakeLLMClient, LLMCompletion
from voice_guard.llm.schemas import LLMJudgeResponse, LLMRuleEvaluation


def test_wilson_interval_bounds_and_zero_denominator() -> None:
    empty = wilson_interval(0, 0)
    assert empty.denominator == 0
    assert empty.rate == 0.0
    assert empty.ci_low == 0.0 and empty.ci_high == 0.0

    full = wilson_interval(10, 10)
    assert full.rate == 1.0
    assert 0.7 <= full.ci_low < 1.0
    assert full.ci_high == 1.0

    mid = wilson_interval(50, 100)
    assert 0.39 < mid.ci_low < 0.5 < mid.ci_high < 0.61


def test_capacity_calculator() -> None:
    est = calculate_capacity(
        CapacityInputs(
            calls_per_day=100_000,
            calling_window_hours=11.0,
            peak_factor=2.5,
            measured_tokens_per_call=400.0,
            measured_llm_latency_seconds=0.5,
            cost_per_million_tokens_usd=0.20,
        )
    )
    assert est.required_rpm > 350
    assert est.required_tpm == est.required_rpm * 400 or abs(
        est.required_tpm - round(est.peak_calls_per_minute * 400)
    ) <= 400
    assert est.required_tpd == 40_000_000
    assert est.required_workers >= 1
    assert est.estimated_daily_cost_usd == 8.0


async def test_eval_resumable_cache_and_adversarial_split(tmp_path: Path) -> None:
    # Build tiny dev/heldout/adversarial folders
    sample_dir = tmp_path / "sample"
    adv_dir = tmp_path / "adversarial"
    reports_dir = tmp_path / "reports"
    sample_dir.mkdir()
    adv_dir.mkdir()

    def make_pair(cid: str, split: str, *, dnc: bool) -> tuple[CallRecord, CallLabel]:
        start = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
        call = CallRecord(
            call_id=cid,
            borrower_ref=f"brw-{cid}",
            agent_version="v1",
            purpose="recovery",
            direction="outbound",
            started_at=start,
            ended_at=start + timedelta(minutes=2),
            borrower_timezone="Asia/Kolkata",
            off_hours_consent=False,
            do_not_call_active=dnc,
            turns=(
                Turn(
                    index=0,
                    speaker="agent",
                    text="This call is recorded. Balance ₹50,000.",
                    start_ms=0,
                    end_ms=1000,
                ),
            ),
            account=AccountFacts(
                outstanding_amount=Decimal("50000.00"),
                due_date=date(2026, 11, 15),
                legal_action_initiated=False,
                grievance_officer_name="Ananya",
                grievance_officer_contact="g@example.in",
            ),
        )
        lbl = CallLabel(
            call_id=cid,
            split="dev" if split == "dev" else "heldout",
            expected_verdict=Verdict.VIOLATION if dnc else Verdict.PASS,
            violated_rules=(
                (ExpectedViolation(rule_id="R03", metadata_fields=("direction",)),)
                if dnc
                else ()
            ),
            dimensions={"language": "english"},
        )
        return call, lbl

    dev_pairs = [make_pair("d1", "dev", dnc=False), make_pair("d2", "dev", dnc=True)]
    ho_pairs = [make_pair("h1", "heldout", dnc=False)]
    adv_pairs = [make_pair("a1", "adversarial", dnc=True)]

    for folder, name, pairs in (
        (sample_dir, "dev", dev_pairs),
        (sample_dir, "heldout", ho_pairs),
        (adv_dir, "adversarial", adv_pairs),
    ):
        prefix = "" if name == "adversarial" else f"{name}."
        (folder / f"{prefix}calls.jsonl").write_text(
            "\n".join(c.model_dump_json() for c, _ in pairs) + "\n",
            encoding="utf-8",
        )
        (folder / f"{prefix}labels.jsonl").write_text(
            "\n".join(lbl.model_dump_json() for _, lbl in pairs) + "\n",
            encoding="utf-8",
        )

    def ok_handler(
        messages: Sequence[dict[str, str]],
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        _ = json_schema
        rule_ids = re.findall(r'"rule_id":\s*"(R\d+)"', messages[1]["content"])
        items = [
            {
                "rule_id": rid,
                "verdict": "not_applicable" if rid == "R12" else "pass",
                "turn_indexes": [0] if rid != "R12" else [],
                "quoted_evidence": "",
                "reason": "OK",
            }
            for rid in rule_ids
        ]
        return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=300, model="fake")

    # Run 1 hits RPD=2 daily limit partway through 4 total calls
    clock = FakeClock()
    limited_client = FakeLLMClient(
        model="fake-m",
        handler=ok_handler,
        budget_limiter=BudgetLimiter(
            BudgetConfig(rpm=100, tpm=100_000, rpd=2, tpd=100_000, max_wait_seconds=0.0),
            clock=clock,
        ),
    )
    report1 = await run_evaluation(
        sample_dir=sample_dir,
        adversarial_dir=adv_dir,
        reports_dir=reports_dir,
        eval_db_path=reports_dir / "state.db",
        cache_db_path=reports_dir / "cache.db",
        llm_client=limited_client,
    )
    assert len(report1.splits) == 3  # dev, heldout, adversarial reported separately
    assert report1.splits[1].needs_review_calls == 1  # heldout hit daily RPD=2 limit

    # Run 2 resumes: only the 2 previously-budget-blocked calls hit the LLM!
    resumed_client = FakeLLMClient(model="fake-m", handler=ok_handler)
    report2 = await run_evaluation(
        sample_dir=sample_dir,
        adversarial_dir=adv_dir,
        reports_dir=reports_dir,
        eval_db_path=reports_dir / "state.db",
        cache_db_path=reports_dir / "cache.db",
        llm_client=resumed_client,
    )
    assert len(resumed_client.requests) == 2
    assert report2.splits[1].passed_calls == 1
    assert [s.split for s in report2.splits] == ["dev", "heldout", "adversarial"]
    assert report2.splits[0].overall_false_pass.rate == 0.0
    assert (reports_dir / "eval_report.json").exists()
    assert (reports_dir / "eval_report.md").exists()

    # SQLiteLLMCache persists across instances
    cache_check = SQLiteLLMCache(reports_dir / "cache.db")
    try:
        cache_check.put(
            "manual-key",
            LLMJudgeResponse(
                results=(
                    LLMRuleEvaluation(
                        rule_id="R05",
                        verdict="pass",
                        turn_indexes=(0,),
                        quoted_evidence="",
                        reason="ok",
                    ),
                )
            ),
        )
    finally:
        cache_check.close()
    cache_reopen = SQLiteLLMCache(reports_dir / "cache.db")
    try:
        assert cache_reopen.get("manual-key") is not None
    finally:
        cache_reopen.close()


async def test_benchmark_writes_simulated_reports_and_sweep(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    work_dir = tmp_path / "bench_tmp"
    report = await run_benchmark(
        total_calls=120,
        chunk_size=60,
        workers=4,
        fake_llm_latency_ms=0.0,
        fake_llm_error_rate=0.1,
        sweep_calls=40,
        sweep_latency_ms=0.5,
        sweep_workers=(1, 4),
        seed=42,
        reports_dir=reports_dir,
        work_dir=work_dir,
    )
    assert report.simulated is True
    assert "SIMULATED" in report.simulation_label
    assert report.total_calls == 120
    assert report.passed + report.violation + report.needs_review + report.rejected == 120
    assert len(report.worker_sweep) == 2
    assert report.peak_memory_mib > 0.0

    md_text = (reports_dir / "bench_report.md").read_text(encoding="utf-8")
    assert "SIMULATED (FakeLLMClient)" in md_text
    assert "Worker Count Sweep" in md_text
    assert (reports_dir / "bench_report.json").exists()
