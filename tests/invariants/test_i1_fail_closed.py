"""Invariant I1: Fail closed — PASS only when every enabled rule runs and succeeds."""

import json
import re
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from voice_guard.domain import AccountFacts, CallRecord, Turn, Verdict
from voice_guard.engine import AuditEngine
from voice_guard.llm import (
    BudgetConfig,
    BudgetLimiter,
    FakeClock,
    FakeLLMClient,
    GroqClient,
    LLMCompletion,
    LLMTimeoutError,
)
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy
from voice_guard.storage import SQLiteAuditStorage

_IST = ZoneInfo("Asia/Kolkata")


def _clean_call(call_id: str = "i1-call") -> CallRecord:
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
        do_not_call_active=False,
        turns=(
            Turn(
                index=0,
                speaker="agent",
                text="Hello, I am Aarav from FinTrust India. This call is recorded.",
                start_ms=0,
                end_ms=1500,
            ),
            Turn(
                index=1,
                speaker="customer",
                text="Yes, confirmed.",
                start_ms=1700,
                end_ms=2500,
            ),
            Turn(
                index=2,
                speaker="agent",
                text="Your overdue amount is ₹50,000. Grievance officer Ananya at g@example.in.",
                start_ms=2700,
                end_ms=4500,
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


def _pass_handler(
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
            "reason": "Rule satisfied.",
        }
        for rid in rule_ids
    ]
    return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=120, model="fake")


async def test_i1_pass_only_when_all_rules_run_and_succeed(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "i1.db")
    try:
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=FakeLLMClient(handler=_pass_handler),
        )
        summary = await engine.audit_batch([_clean_call("i1-ok")])
        assert summary.passed == 1
        assert summary.results[0].verdict == Verdict.PASS
        assert {r.rule_id for r in summary.results[0].rule_results} == set(policy.enabled_rule_ids)
    finally:
        storage.close()


async def test_i1_failures_always_yield_needs_review(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    clock = FakeClock()

    # Missing API key, unconfigured client, timeout, malformed JSON, and exhausted budget.
    clients = [
        None,
        GroqClient(api_key="", clock=clock),
        FakeLLMClient(responses=[LLMTimeoutError("timeout")]),
        FakeLLMClient(responses=[LLMCompletion(raw_text="not-json", tokens_used=10, model="f")]),
        FakeLLMClient(
            responses=[LLMCompletion(raw_text="{}", tokens_used=10, model="f")],
            budget_limiter=BudgetLimiter(
                BudgetConfig(rpm=1, tpm=10, rpd=1, tpd=10, max_wait_seconds=0.0),
                clock=clock,
            ),
        ),
    ]

    for idx, client in enumerate(clients):
        storage = SQLiteAuditStorage(tmp_path / f"i1_fail_{idx}.db")
        try:
            engine = AuditEngine(policy=policy, storage=storage, llm_client=client, clock=clock)
            summary = await engine.audit_batch([_clean_call(f"i1-fail-{idx}")])
            assert summary.needs_review == 1
            assert summary.passed == 0
            assert summary.results[0].verdict == Verdict.NEEDS_REVIEW
        finally:
            storage.close()


async def test_i1_disabled_check_in_policy_still_enforced_by_aggregate(tmp_path: Path) -> None:
    # Verify missing rule in LLM output forces NEEDS_REVIEW even if all other rules pass.
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "i1_missing.db")

    def drop_r09(
        messages: Sequence[dict[str, str]],
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        comp = _pass_handler(messages, json_schema)
        data = json.loads(comp.raw_text)
        data["results"] = [r for r in data["results"] if r["rule_id"] != "R09"]
        return LLMCompletion(raw_text=json.dumps(data), tokens_used=100, model="fake")

    try:
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=FakeLLMClient(handler=drop_r09),
        )
        summary = await engine.audit_batch([_clean_call("i1-drop")])
        assert summary.results[0].verdict == Verdict.NEEDS_REVIEW
    finally:
        storage.close()
        _ = UTC
