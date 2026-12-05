"""Unit tests for AuditEngine queueing, risk ordering, reporting, and CLI."""

import json
import re
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from voice_guard.cli import main
from voice_guard.domain import AccountFacts, CallRecord, Turn, Verdict
from voice_guard.engine import AuditEngine, EngineConfig, compute_risk_score
from voice_guard.llm import BudgetConfig, BudgetLimiter, FakeLLMClient, LLMCompletion
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy
from voice_guard.storage import SQLiteAuditStorage, build_report, format_report_markdown

_IST = ZoneInfo("Asia/Kolkata")


def _call(
    call_id: str,
    *,
    text: str = "This call is recorded. Balance is ₹50,000.",
    dnc: bool = False,
) -> CallRecord:
    start = datetime(2026, 12, 1, 10, 0, tzinfo=_IST)
    return CallRecord(
        call_id=call_id,
        borrower_ref=f"brw-{call_id}",
        agent_version="v1",
        purpose="recovery",
        direction="outbound",
        started_at=start,
        ended_at=start + timedelta(minutes=2),
        borrower_timezone="Asia/Kolkata",
        off_hours_consent=False,
        do_not_call_active=dnc,
        turns=(Turn(index=0, speaker="agent", text=text, start_ms=0, end_ms=1000),),
        account=AccountFacts(
            outstanding_amount=Decimal("50000.00"),
            due_date=date(2026, 11, 15),
            legal_action_initiated=False,
            grievance_officer_name="Ananya",
            grievance_officer_contact="g@example.in",
        ),
    )


async def test_risk_score_orders_llm_queue_highest_risk_first(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "risk.db")

    low_call = _call("low-risk", text="This call is recorded. Balance ₹50,000.")
    high_call = _call(
        "high-risk",
        text="Balance is fifty thousand rupees. Please share your OTP.",
        dnc=True,
    )
    assert compute_risk_score(high_call, ()) > compute_risk_score(low_call, ())

    seen_order: list[str] = []

    def tracking_handler(
        messages: Sequence[dict[str, str]],
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        _ = json_schema
        content = messages[1]["content"]
        cid = "high-risk" if "high-risk" in content else "low-risk"
        seen_order.append(cid)
        rule_ids = re.findall(r'"rule_id":\s*"(R\d+)"', content)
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
        return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=100, model="fake")

    try:
        # 1 worker + maxsize=1 ensures strict priority dequeue order.
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=FakeLLMClient(handler=tracking_handler),
            config=EngineConfig(workers=1, queue_maxsize=1),
        )
        summary = await engine.audit_batch([low_call, high_call])
        assert summary.received == 2
        assert seen_order[0] == "high-risk"
    finally:
        storage.close()


async def test_skip_llm_on_code_violation_option(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "skip_llm.db")
    client = FakeLLMClient(responses=[])
    dnc_call = _call("dnc-skip", dnc=True)

    try:
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=client,
            config=EngineConfig(skip_llm_on_code_violation=True),
        )
        summary = await engine.audit_batch([dnc_call])
        assert summary.results[0].verdict == Verdict.VIOLATION
        assert len(client.requests) == 0
    finally:
        storage.close()


async def test_daily_llm_budget_defers_remaining_calls_and_resumes_completed_work(
    tmp_path: Path,
) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "daily-budget.db")
    calls = [_call(f"daily-{suffix}") for suffix in ("a", "b", "c")]

    def passing_handler(
        messages: Sequence[dict[str, str]],
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        _ = json_schema
        rule_ids = re.findall(r'"rule_id":\s*"(R\d+)"', messages[1]["content"])
        items = [
            {
                "rule_id": rule_id,
                "verdict": "not_applicable" if rule_id == "R12" else "pass",
                "turn_indexes": [] if rule_id == "R12" else [0],
                "quoted_evidence": "",
                "reason": "Evaluated.",
            }
            for rule_id in rule_ids
        ]
        return LLMCompletion(
            raw_text=json.dumps({"results": items}),
            tokens_used=100,
            model="fake",
        )

    try:
        limited_client = FakeLLMClient(
            handler=passing_handler,
            budget_limiter=BudgetLimiter(
                BudgetConfig(rpm=100, tpm=100_000, rpd=1, tpd=100_000, max_wait_seconds=0)
            ),
        )
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=limited_client,
            config=EngineConfig(workers=1),
        )
        first_run = await engine.audit_batch(calls, batch_id="daily-budget")
        first_by_id = {result.call_id: result for result in first_run.results}
        assert first_run.passed == 1
        assert first_run.needs_review == 2
        assert len(limited_client.requests) == 2
        assert any(
            "Daily Groq budget exhausted" in rule.reason
            for rule in first_by_id["daily-c"].rule_results
        )

        resumed_client = FakeLLMClient(handler=passing_handler)
        resumed_engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=resumed_client,
            config=EngineConfig(workers=1),
        )
        resumed = await resumed_engine.audit_batch(calls, batch_id="daily-budget")
        assert resumed.passed == 3
        assert len(resumed_client.requests) == 2
    finally:
        storage.close()


async def test_report_generation_json_and_markdown(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "report.db")

    def handler(
        messages: Sequence[dict[str, str]],
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        _ = json_schema
        content = messages[1]["content"]
        rule_ids = re.findall(r'"rule_id":\s*"(R\d+)"', content)
        is_review = "review-me" in content
        items = [
            {
                "rule_id": rid,
                "verdict": (
                    "unsure"
                    if (is_review and rid == "R09")
                    else ("not_applicable" if rid == "R12" else "pass")
                ),
                "turn_indexes": [0] if rid != "R12" else [],
                "quoted_evidence": "",
                "reason": "Evaluated.",
            }
            for rid in rule_ids
        ]
        return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=150, model="fake")

    try:
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=FakeLLMClient(handler=handler),
        )
        await engine.audit_batch(
            [
                _call("ok-1"),
                _call("viol-1", dnc=True),
                _call("review-me"),
                "{invalid json",
            ],
            batch_id="rep-batch",
        )
        report = build_report(storage)
        assert report.received == 4
        assert report.passed == 1
        assert report.violation == 1
        assert report.needs_review == 1
        assert report.rejected == 1
        assert report.violations_by_rule == {"R03": 1}
        assert len(report.review_queue) == 1
        assert report.review_queue[0].call_id == "review-me"
        assert report.total_tokens_used == 450

        md = format_report_markdown(report)
        assert "# Voice-Guard Audit Report" in md
        assert "| R03 | 1 |" in md
        assert "`review-me`" in md
    finally:
        storage.close()


def test_cli_audit_report_verify_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    # Copy policy path from workspace so relative default isn't needed
    policy_path = Path(__file__).resolve().parents[2] / "policies" / "recovery_in.yaml"
    calls_path = tmp_path / "calls.jsonl"
    db_path = tmp_path / "cli.db"
    audit_out_path = tmp_path / "audit-results.jsonl"

    c1 = _call("cli-1")
    c2 = _call("cli-2", dnc=True)
    calls_path.write_text(
        "\n".join([c1.model_dump_json(), c2.model_dump_json(), "{bad json"]) + "\n",
        encoding="utf-8",
    )

    rc_audit = main(
        [
            "audit",
            str(calls_path),
            "--policy",
            str(policy_path),
            "--db",
            str(db_path),
            "--out",
            str(audit_out_path),
        ]
    )
    assert rc_audit == 0
    audit_out = json.loads(capsys.readouterr().out)
    assert audit_out["received"] == 3
    assert audit_out["violation"] == 1
    assert audit_out["needs_review"] == 1
    assert audit_out["rejected"] == 1
    audit_rows = [
        json.loads(line)
        for line in audit_out_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(audit_rows) == 3
    assert [row["call_id"] for row in audit_rows] == ["cli-1", "cli-2", None]
    assert audit_rows[2] == {
        "call_id": None,
        "verdict": "REJECTED",
        "rule_results": [],
    }
    assert set(audit_rows[0]) == {"call_id", "verdict", "rule_results"}
    assert set(audit_rows[0]["rule_results"][0]) == {"rule_id", "verdict"}

    rc_rep_json = main(["report", "--db", str(db_path), "--format", "json"])
    assert rc_rep_json == 0
    rep_json = json.loads(capsys.readouterr().out)
    assert rep_json["received"] == 3

    md_path = tmp_path / "report.md"
    rc_rep_md = main(
        ["report", "--db", str(db_path), "--format", "markdown", "--out", str(md_path)]
    )
    assert rc_rep_md == 0
    assert "Voice-Guard Audit Report" in md_path.read_text(encoding="utf-8")

    rc_verify = main(["verify", "--db", str(db_path)])
    assert rc_verify == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["valid"] is True
