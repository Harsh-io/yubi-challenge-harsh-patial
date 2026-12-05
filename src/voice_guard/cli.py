"""Command-line interface for voice-guard."""

import argparse
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

from voice_guard.config import Settings, load_settings
from voice_guard.datagen import generate_dataset
from voice_guard.engine import AuditEngine, BatchAuditSummary, EngineConfig
from voice_guard.llm import BudgetConfig, BudgetLimiter, CircuitBreaker, GroqClient
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy
from voice_guard.storage import SQLiteAuditStorage, build_report, format_report_markdown


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="voice-guard",
        description="Safety and invariant verification system for loan recovery voice agents.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen_parser = subparsers.add_parser(
        "generate",
        help="Generate synthetic loan recovery call transcripts.",
    )
    gen_parser.add_argument("--out", type=Path, default=Path("data/generated"))
    gen_parser.add_argument("--count", type=int, default=200)
    gen_parser.add_argument("--seed", type=int, default=42)

    audit_parser = subparsers.add_parser(
        "audit",
        help="Audit call transcripts against safety and compliance rules.",
    )
    audit_parser.add_argument("file", type=Path, help="Path to JSONL file of call records.")
    audit_parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY_PATH)
    audit_parser.add_argument("--db", type=Path, default=None)
    audit_parser.add_argument("--out", type=Path, default=None)
    audit_parser.add_argument("--workers", type=int, default=None)
    audit_parser.add_argument("--batch-id", type=str, default=None)
    audit_parser.add_argument(
        "--skip-llm-on-code-violation",
        action="store_true",
        default=False,
    )

    report_parser = subparsers.add_parser(
        "report",
        help="Generate an audit summary report from stored results.",
    )
    report_parser.add_argument("--db", type=Path, default=None)
    report_parser.add_argument(
        "--format",
        choices=["json", "markdown"],
        default="markdown",
    )
    report_parser.add_argument("--out", type=Path, default=None)

    verify_parser = subparsers.add_parser(
        "verify",
        help="Verify hash-chained audit log integrity.",
    )
    verify_parser.add_argument("--db", type=Path, default=None)

    serve_parser = subparsers.add_parser("serve", help="Start the FastAPI audit service.")
    serve_parser.add_argument("--host", type=str, default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY_PATH)
    serve_parser.add_argument("--db", type=Path, default=None)
    return parser


def _build_groq_client(
    settings: Settings,
    *,
    batch_wait_for_rate_limits: bool = False,
) -> GroqClient:
    budget = BudgetConfig(
        rpm=settings.llm_rpm,
        tpm=settings.llm_tpm,
        rpd=settings.llm_rpd,
        tpd=settings.llm_tpd,
        max_wait_seconds=600.0 if batch_wait_for_rate_limits else 65.0,
    )
    circuit = CircuitBreaker(
        failure_threshold=max(settings.llm_circuit_failure_threshold, 10)
        if batch_wait_for_rate_limits
        else settings.llm_circuit_failure_threshold,
        cooldown_seconds=settings.llm_circuit_cooldown_seconds,
    )
    return GroqClient(
        api_key=settings.groq_api_key.get_secret_value(),
        model=settings.groq_model,
        base_url=settings.groq_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=max(settings.llm_max_retries, 8)
        if batch_wait_for_rate_limits
        else settings.llm_max_retries,
        max_retry_after_seconds=90.0 if batch_wait_for_rate_limits else 65.0,
        budget_limiter=BudgetLimiter(budget),
        circuit_breaker=circuit,
    )


def _cmd_generate(args: argparse.Namespace) -> int:
    manifest = generate_dataset(args.out, total_calls=args.count, seed=args.seed)
    print(manifest.model_dump_json(indent=2))
    return 0


def _write_audit_results(
    output_path: Path,
    input_path: Path,
    summary: BatchAuditSummary,
) -> None:
    """Write one compact JSONL result for every non-empty input record."""
    rejected_by_index = {
        record.raw_index: record
        for record in summary.rejected_records
        if record.raw_index is not None
    }
    valid_results = iter(summary.results)
    output_lines: list[str] = []

    input_lines = (
        line
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    for raw_index, _line in enumerate(input_lines):
        rejected = rejected_by_index.get(raw_index)
        if rejected is not None:
            row: dict[str, object] = {
                "call_id": rejected.call_id,
                "verdict": "REJECTED",
                "rule_results": [],
            }
        else:
            result = next(valid_results)
            row = {
                "call_id": result.call_id,
                "verdict": result.verdict.value,
                "rule_results": [
                    {"rule_id": item.rule_id, "verdict": item.verdict.value}
                    for item in result.rule_results
                ],
            }
        output_lines.append(json.dumps(row, separators=(",", ":")))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(output_lines) + "\n", encoding="utf-8")


def _cmd_audit(args: argparse.Namespace, settings: Settings) -> int:
    policy = load_policy(args.policy)
    db_path = args.db if args.db is not None else settings.db_path
    workers = args.workers if args.workers is not None else settings.max_concurrency

    storage = SQLiteAuditStorage(db_path)
    try:
        client = _build_groq_client(settings, batch_wait_for_rate_limits=True)
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=client,
            config=EngineConfig(
                workers=workers,
                skip_llm_on_code_violation=bool(args.skip_llm_on_code_violation),
            ),
        )
        summary = asyncio.run(engine.audit_jsonl_file(args.file, batch_id=args.batch_id))
        if args.out is not None:
            _write_audit_results(args.out, args.file, summary)
        output = {
            "batch_id": summary.batch_id,
            "received": summary.received,
            "passed": summary.passed,
            "violation": summary.violation,
            "needs_review": summary.needs_review,
            "rejected": summary.rejected,
            "policy_version": policy.version,
            "policy_hash": policy.content_hash,
        }
        print(json.dumps(output, indent=2))
        return 0
    finally:
        storage.close()


def _cmd_report(args: argparse.Namespace, settings: Settings) -> int:
    db_path = args.db if args.db is not None else settings.db_path
    storage = SQLiteAuditStorage(db_path)
    try:
        report = build_report(storage)
        rendered = (
            report.model_dump_json(indent=2) + "\n"
            if args.format == "json"
            else format_report_markdown(report)
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered, encoding="utf-8")
        else:
            print(rendered, end="")
        return 0
    finally:
        storage.close()


def _cmd_verify(args: argparse.Namespace, settings: Settings) -> int:
    db_path = args.db if args.db is not None else settings.db_path
    storage = SQLiteAuditStorage(db_path)
    try:
        verification = storage.verify_audit_log()
        print(verification.model_dump_json(indent=2))
        return 0 if verification.valid else 1
    finally:
        storage.close()


def _cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from voice_guard.api import create_app

    policy = load_policy(args.policy)
    db_path = args.db if args.db is not None else settings.db_path
    storage = SQLiteAuditStorage(db_path)
    try:
        app = create_app(
            policy=policy,
            storage=storage,
            api_key=settings.api_key.get_secret_value(),
            llm_client=_build_groq_client(settings),
            max_request_bytes=settings.api_max_request_bytes,
            live_turn_timeout_seconds=settings.live_turn_timeout_seconds,
            log_level=settings.log_level,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return 0
    finally:
        storage.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the voice-guard CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings()

    if args.command == "generate":
        return _cmd_generate(args)
    if args.command == "audit":
        return _cmd_audit(args, settings)
    if args.command == "report":
        return _cmd_report(args, settings)
    if args.command == "verify":
        return _cmd_verify(args, settings)
    if args.command == "serve":
        return _cmd_serve(args, settings)

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
