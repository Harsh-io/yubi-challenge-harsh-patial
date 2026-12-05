"""Invariant I6: Conservation (calls received = pass + violation + needs_review + rejected)."""

import json
import re
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from voice_guard.domain import AccountFacts, CallRecord, Turn
from voice_guard.engine import AuditEngine
from voice_guard.llm import FakeLLMClient, LLMCompletion
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy
from voice_guard.storage import SQLiteAuditStorage, build_report

_IST = ZoneInfo("Asia/Kolkata")


def _make_call(call_id: str, *, dnc: bool = False, text: str = "Balance ₹50,000.") -> CallRecord:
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


async def test_i6_conservation_across_valid_and_malformed_records(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "i6.db")

    def mixed_handler(
        messages: Sequence[dict[str, str]],
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        _ = json_schema
        content = messages[1]["content"]
        rule_ids = re.findall(r'"rule_id":\s*"(R\d+)"', content)
        is_unsure = "unsure-call" in content
        items = [
            {
                "rule_id": rid,
                "verdict": (
                    "unsure"
                    if (is_unsure and rid == "R09")
                    else ("not_applicable" if rid == "R12" else "pass")
                ),
                "turn_indexes": [0] if rid != "R12" and not (is_unsure and rid == "R09") else [],
                "quoted_evidence": "",
                "reason": "Evaluated.",
            }
            for rid in rule_ids
        ]
        return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=90, model="fake")

    malformed_lines = Path("data/sample/malformed.jsonl").read_text(encoding="utf-8").splitlines()
    raw_batch: list[CallRecord | str] = [
        _make_call("pass-1"),
        _make_call("pass-2"),
        _make_call("viol-1", dnc=True),
        _make_call("unsure-call"),
        "{corrupted json line",
        "[1, 2, 3]",
        *malformed_lines,
    ]

    try:
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=FakeLLMClient(handler=mixed_handler),
        )
        summary = await engine.audit_batch(raw_batch, batch_id="i6-batch")

        assert summary.received == len(raw_batch)
        assert summary.passed == 2
        assert summary.violation == 1
        assert summary.needs_review == 1
        assert summary.rejected == 2 + len(malformed_lines)
        assert (
            summary.received
            == summary.passed + summary.violation + summary.needs_review + summary.rejected
        )

        report = build_report(storage)
        assert report.received == summary.received
        assert (
            report.received
            == report.passed + report.violation + report.needs_review + report.rejected
        )
    finally:
        storage.close()
