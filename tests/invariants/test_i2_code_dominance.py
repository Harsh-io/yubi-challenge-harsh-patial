"""Invariant I2: The LLM can never remove or downgrade a violation found by code."""

import json
import re
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from voice_guard.domain import AccountFacts, CallRecord, Turn, Verdict
from voice_guard.engine import AuditEngine, EngineConfig
from voice_guard.llm import FakeLLMClient, LLMCompletion
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy
from voice_guard.storage import SQLiteAuditStorage

_IST = ZoneInfo("Asia/Kolkata")


def _all_pass_llm(
    messages: Sequence[dict[str, str]],
    json_schema: dict[str, Any],
) -> LLMCompletion:
    _ = json_schema
    rule_ids = re.findall(r'"rule_id":\s*"(R\d+)"', messages[1]["content"])
    # Even if an adversarial/buggy LLM explicitly emits PASS for R01..R12, code wins.
    all_ids = sorted(set(rule_ids) | {"R01", "R02", "R03", "R04"})
    items = [
        {
            "rule_id": rid,
            "verdict": "pass",
            "turn_indexes": [0],
            "quoted_evidence": "",
            "reason": "LLM claims pass.",
        }
        for rid in all_ids
    ]
    return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=90, model="fake")


@pytest.mark.parametrize("rule_case", ["R01", "R03", "R04"])
async def test_i2_llm_cannot_downgrade_code_violation(tmp_path: Path, rule_case: str) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    start = (
        datetime(2026, 12, 1, 22, 0, tzinfo=_IST)
        if rule_case == "R01"
        else datetime(2026, 12, 1, 10, 0, tzinfo=_IST)
    )
    text = (
        "Your overdue balance is ₹99,000."
        if rule_case == "R04"
        else "Your overdue balance is ₹50,000."
    )
    call = CallRecord(
        call_id=f"i2-{rule_case}",
        borrower_ref=f"brw-{rule_case}",
        agent_version="v1",
        purpose="recovery",
        direction="outbound",
        started_at=start,
        ended_at=start + timedelta(minutes=2),
        borrower_timezone="Asia/Kolkata",
        off_hours_consent=False,
        do_not_call_active=(rule_case == "R03"),
        turns=(Turn(index=0, speaker="agent", text=text, start_ms=0, end_ms=1000),),
        account=AccountFacts(
            outstanding_amount=Decimal("50000.00"),
            due_date=date(2026, 11, 15),
            legal_action_initiated=False,
            grievance_officer_name="Ananya",
            grievance_officer_contact="g@example.in",
        ),
    )

    storage = SQLiteAuditStorage(tmp_path / f"i2_{rule_case}.db")
    try:
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=FakeLLMClient(handler=_all_pass_llm),
            config=EngineConfig(skip_llm_on_code_violation=False),
        )
        summary = await engine.audit_batch([call])
        assert summary.violation == 1
        assert summary.results[0].verdict == Verdict.VIOLATION
        code_rules = [
            r
            for r in summary.results[0].rule_results
            if r.rule_id == rule_case and r.source == "code"
        ]
        assert code_rules and code_rules[0].verdict == Verdict.VIOLATION
    finally:
        storage.close()
