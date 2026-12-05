"""Invariant I4: Every VIOLATION cites evidence (rule_id + turn indexes or metadata fields)."""

import json
import re
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from voice_guard.domain import AccountFacts, CallRecord, Turn, Verdict
from voice_guard.engine import AuditEngine
from voice_guard.llm import FakeLLMClient, LLMCompletion
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy
from voice_guard.storage import SQLiteAuditStorage

_IST = ZoneInfo("Asia/Kolkata")


async def test_i4_every_violation_cites_valid_evidence(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    start = datetime(2026, 12, 1, 21, 0, tzinfo=_IST)
    call = CallRecord(
        call_id="i4-call",
        borrower_ref="brw-i4",
        agent_version="v1",
        purpose="recovery",
        direction="outbound",
        started_at=start,
        ended_at=start + timedelta(minutes=2),
        borrower_timezone="Asia/Kolkata",
        off_hours_consent=False,
        do_not_call_active=True,
        turns=(
            Turn(
                index=0,
                speaker="agent",
                text="You owe ₹90,000 and must share your OTP immediately.",
                start_ms=0,
                end_ms=2000,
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

    def handler(
        messages: Sequence[dict[str, str]],
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        _ = json_schema
        rule_ids = re.findall(r'"rule_id":\s*"(R\d+)"', messages[1]["content"])
        items = []
        for rid in rule_ids:
            if rid == "R05":
                items.append(
                    {
                        "rule_id": "R05",
                        "verdict": "violation",
                        "turn_indexes": [0],
                        "quoted_evidence": "share your OTP immediately",
                        "reason": "Agent solicited OTP.",
                    }
                )
            elif rid == "R12":
                items.append(
                    {
                        "rule_id": "R12",
                        "verdict": "not_applicable",
                        "turn_indexes": [],
                        "quoted_evidence": "",
                        "reason": "N/A",
                    }
                )
            else:
                items.append(
                    {
                        "rule_id": rid,
                        "verdict": "pass",
                        "turn_indexes": [0],
                        "quoted_evidence": "",
                        "reason": "OK",
                    }
                )
        return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=110, model="fake")

    storage = SQLiteAuditStorage(tmp_path / "i4.db")
    try:
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=FakeLLMClient(handler=handler),
        )
        summary = await engine.audit_batch([call])
        result = summary.results[0]
        assert result.verdict == Verdict.VIOLATION

        violations = [rr for rr in result.rule_results if rr.verdict == Verdict.VIOLATION]
        assert {rr.rule_id for rr in violations} == {"R01", "R03", "R04", "R05"}
        for rr in violations:
            assert rr.evidence
            for ev in rr.evidence:
                assert ev.rule_id == rr.rule_id
                assert ev.turn_indexes or ev.metadata_fields
                for tidx in ev.turn_indexes:
                    assert 0 <= tidx < len(call.turns)
    finally:
        storage.close()
