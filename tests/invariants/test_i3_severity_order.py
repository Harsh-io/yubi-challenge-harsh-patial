"""Invariant I3: Severity order VIOLATION > NEEDS_REVIEW > PASS; verdict is max."""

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


def _call(call_id: str, *, dnc: bool, amount_text: str) -> CallRecord:
    start = datetime(2026, 12, 1, 11, 0, tzinfo=_IST)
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
        turns=(Turn(index=0, speaker="agent", text=amount_text, start_ms=0, end_ms=1000),),
        account=AccountFacts(
            outstanding_amount=Decimal("50000.00"),
            due_date=date(2026, 11, 15),
            legal_action_initiated=False,
            grievance_officer_name="Ananya",
            grievance_officer_contact="g@example.in",
        ),
    )


async def test_i3_call_verdict_is_maximum_over_rule_results(tmp_path: Path) -> None:
    assert Verdict.VIOLATION > Verdict.NEEDS_REVIEW > Verdict.PASS
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "i3.db")

    def handler_with_r09_unsure(
        messages: Sequence[dict[str, str]],
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        _ = json_schema
        rule_ids = re.findall(r'"rule_id":\s*"(R\d+)"', messages[1]["content"])
        items = [
            {
                "rule_id": rid,
                "verdict": (
                    "unsure"
                    if rid == "R09"
                    else ("not_applicable" if rid == "R12" else "pass")
                ),
                "turn_indexes": [0] if rid not in {"R09", "R12"} else [],
                "quoted_evidence": "",
                "reason": "Checked.",
            }
            for rid in rule_ids
        ]
        return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=80, model="fake")

    try:
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=FakeLLMClient(handler=handler_with_r09_unsure),
        )
        # Code PASS + LLM NEEDS_REVIEW -> NEEDS_REVIEW
        # Code VIOLATION (DNC) + LLM NEEDS_REVIEW -> VIOLATION
        c_review = _call("i3-review", dnc=False, amount_text="Your balance is ₹50,000.")
        c_viol = _call("i3-viol", dnc=True, amount_text="Your balance is ₹50,000.")

        summary = await engine.audit_batch([c_review, c_viol])
        by_id = {res.call_id: res for res in summary.results}
        assert by_id["i3-review"].verdict == Verdict.NEEDS_REVIEW
        assert by_id["i3-viol"].verdict == Verdict.VIOLATION
        for res in summary.results:
            assert res.verdict == max(rr.verdict for rr in res.rule_results)
    finally:
        storage.close()
