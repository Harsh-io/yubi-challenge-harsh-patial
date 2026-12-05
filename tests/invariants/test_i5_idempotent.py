"""Invariant I5: Idempotent persistence and retryable NEEDS_REVIEW superseding."""

import json
import re
import sqlite3
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from voice_guard.domain import AccountFacts, CallRecord, Turn, Verdict
from voice_guard.engine import AuditEngine, compute_input_hash
from voice_guard.llm import FakeLLMClient, LLMCompletion, LLMTimeoutError
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy
from voice_guard.storage import AuditLookupKey, SQLiteAuditStorage

_IST = ZoneInfo("Asia/Kolkata")


def _sample_call() -> CallRecord:
    start = datetime(2026, 12, 1, 10, 0, tzinfo=_IST)
    return CallRecord(
        call_id="i5-call",
        borrower_ref="brw-i5",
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
                text="Hello, this call is recorded. Your balance is ₹50,000.",
                start_ms=0,
                end_ms=1500,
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
            "reason": "OK",
        }
        for rid in rule_ids
    ]
    return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=100, model="fake")


async def test_i5_auditing_same_input_twice_stores_one_active_result(tmp_path: Path) -> None:
    db_path = tmp_path / "i5_idem.db"
    policy = load_policy(DEFAULT_POLICY_PATH)
    call = _sample_call()
    client = FakeLLMClient(handler=_pass_handler)
    storage = SQLiteAuditStorage(db_path)

    try:
        engine = AuditEngine(policy=policy, storage=storage, llm_client=client)
        s1 = await engine.audit_batch([call])
        s2 = await engine.audit_batch([call])

        assert s1.results[0].verdict == Verdict.PASS
        assert s2.results[0] == s1.results[0]
        assert len(client.requests) == 1  # Second run hits stored complete result.
        assert len(storage.list_active_audits()) == 1
    finally:
        storage.close()


async def test_i5_retryable_outage_needs_review_is_superseded_with_history(tmp_path: Path) -> None:
    db_path = tmp_path / "i5_retry.db"
    policy = load_policy(DEFAULT_POLICY_PATH)
    call = _sample_call()
    storage = SQLiteAuditStorage(db_path)

    try:
        # Run 1: Outage causes retryable NEEDS_REVIEW.
        outage_client = FakeLLMClient(model="fake-m", responses=[LLMTimeoutError("down")])
        engine1 = AuditEngine(policy=policy, storage=storage, llm_client=outage_client)
        s1 = await engine1.audit_batch([call])
        assert s1.results[0].verdict == Verdict.NEEDS_REVIEW

        key = AuditLookupKey(
            call_id=call.call_id,
            input_hash=compute_input_hash(call),
            policy_version=policy.version,
            model="fake-m",
            prompt_version="v1",
        )
        stored1 = storage.get_audit(key)
        assert stored1 is not None and stored1.is_retryable is True and stored1.revision == 1

        # Run 2: Healthy LLM supersedes NEEDS_REVIEW with PASS while preserving history.
        healthy_client = FakeLLMClient(model="fake-m", handler=_pass_handler)
        engine2 = AuditEngine(policy=policy, storage=storage, llm_client=healthy_client)
        s2 = await engine2.audit_batch([call])
        assert s2.results[0].verdict == Verdict.PASS

        stored2 = storage.get_audit(key)
        assert stored2 is not None and stored2.is_retryable is False and stored2.revision == 2
        assert len(storage.list_active_audits()) == 1

        history = storage.get_history(key)
        assert len(history) == 2
        assert history[0].result.verdict == Verdict.NEEDS_REVIEW
        assert history[1].result.verdict == Verdict.PASS

        # Run 3: Complete result is now idempotent (no additional LLM call or revision).
        s3 = await engine2.audit_batch([call])
        assert s3.results[0].verdict == Verdict.PASS
        assert len(healthy_client.requests) == 1
        assert len(storage.get_history(key)) == 2
        assert storage.verify_audit_log().valid is True
    finally:
        storage.close()
        with sqlite3.connect(db_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM audit_results").fetchone()[0]
            assert count == 1
