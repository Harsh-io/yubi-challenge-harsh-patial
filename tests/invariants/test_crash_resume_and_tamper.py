"""Crash-and-resume (no duplicates or lost calls) and audit log tamper detection tests."""

import json
import re
import sqlite3
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from voice_guard.domain import AccountFacts, CallRecord, Turn
from voice_guard.engine import AuditEngine, EngineConfig
from voice_guard.llm import FakeLLMClient, LLMCompletion
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy
from voice_guard.storage import SQLiteAuditStorage

_IST = ZoneInfo("Asia/Kolkata")


def _make_call(call_id: str) -> CallRecord:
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


def _ok_completion(messages: Sequence[dict[str, str]]) -> LLMCompletion:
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


async def test_kill_and_resume_has_no_duplicates_or_lost_calls(tmp_path: Path) -> None:
    db_path = tmp_path / "crash_resume.db"
    policy = load_policy(DEFAULT_POLICY_PATH)
    batch: list[CallRecord | str] = [
        *[_make_call(f"cr-{i:02d}") for i in range(8)],
        "{bad json 1",
        "{bad json 2",
    ]

    class SimulatedCrash(BaseException):
        pass

    calls_before_crash = 0

    def crashing_handler(
        messages: Sequence[dict[str, str]],
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        nonlocal calls_before_crash
        _ = json_schema
        calls_before_crash += 1
        if calls_before_crash > 4:
            raise SimulatedCrash("Simulated SIGKILL mid-batch")
        return _ok_completion(messages)

    # Phase 1: Run with 1 worker so exactly 4 valid calls complete and persist before crash.
    storage1 = SQLiteAuditStorage(db_path)
    try:
        crash_engine = AuditEngine(
            policy=policy,
            storage=storage1,
            llm_client=FakeLLMClient(model="fake-m", handler=crashing_handler),
            config=EngineConfig(workers=1, queue_maxsize=16),
        )
        with pytest.raises((SimulatedCrash, BaseExceptionGroup)):
            await crash_engine.audit_batch(batch, batch_id="crash-batch")

        assert len(storage1.list_active_audits()) == 4
        assert len(storage1.list_rejected("crash-batch")) == 2
        assert storage1.verify_audit_log().valid is True
    finally:
        storage1.close()

    # Phase 2: Resume the exact same batch on the persisted DB with healthy LLM client.
    storage2 = SQLiteAuditStorage(db_path)
    try:
        healthy_client = FakeLLMClient(
            model="fake-m",
            handler=lambda msgs, _schema: _ok_completion(msgs),
        )
        resume_engine = AuditEngine(
            policy=policy,
            storage=storage2,
            llm_client=healthy_client,
            config=EngineConfig(workers=4, queue_maxsize=16),
        )
        summary = await resume_engine.audit_batch(batch, batch_id="crash-batch")

        # Only the remaining 4 calls should have invoked the LLM.
        assert len(healthy_client.requests) == 4
        assert summary.received == 10
        assert summary.passed == 8
        assert summary.rejected == 2
        assert len(storage2.list_active_audits()) == 8
        assert len(storage2.list_rejected("crash-batch")) == 2
        assert storage2.verify_audit_log().valid is True
    finally:
        storage2.close()


async def test_audit_log_tamper_detection_edits_and_deletions(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)

    async def _seed_db(db_path: Path) -> None:
        storage = SQLiteAuditStorage(db_path)
        try:
            engine = AuditEngine(
                policy=policy,
                storage=storage,
                llm_client=FakeLLMClient(handler=lambda msgs, _s: _ok_completion(msgs)),
            )
            await engine.audit_batch([_make_call("t-1"), _make_call("t-2"), _make_call("t-3")])
            assert storage.verify_audit_log().valid is True
        finally:
            storage.close()

    # 1. Detect field edit in audit_log
    db_edit = tmp_path / "tamper_edit.db"
    await _seed_db(db_edit)
    with sqlite3.connect(db_edit) as conn:
        conn.execute("UPDATE audit_log SET payload_json = '{\"tampered\":true}' WHERE seq = 2")
        conn.commit()
    s_edit = SQLiteAuditStorage(db_edit)
    try:
        v_edit = s_edit.verify_audit_log()
        assert v_edit.valid is False
        assert v_edit.error is not None and "row_hash" in v_edit.error
    finally:
        s_edit.close()

    # 2. Detect middle row deletion
    db_mid = tmp_path / "tamper_mid.db"
    await _seed_db(db_mid)
    with sqlite3.connect(db_mid) as conn:
        conn.execute("DELETE FROM audit_log WHERE seq = 2")
        conn.commit()
    s_mid = SQLiteAuditStorage(db_mid)
    try:
        v_mid = s_mid.verify_audit_log()
        assert v_mid.valid is False
    finally:
        s_mid.close()

    # 3. Detect tail row deletion
    db_tail = tmp_path / "tamper_tail.db"
    await _seed_db(db_tail)
    with sqlite3.connect(db_tail) as conn:
        conn.execute("DELETE FROM audit_log WHERE seq = (SELECT MAX(seq) FROM audit_log)")
        conn.commit()
    s_tail = SQLiteAuditStorage(db_tail)
    try:
        v_tail = s_tail.verify_audit_log()
        assert v_tail.valid is False
    finally:
        s_tail.close()
