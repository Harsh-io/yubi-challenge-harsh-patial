"""Regression tests for duplicate call_id, Unicode R04, shorthand, turn span, and lookup."""

import json
import re
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from voice_guard.api import create_app
from voice_guard.checks import CheckContext, check_r01_calling_window, check_r04_amount_accuracy
from voice_guard.domain import AccountFacts, CallRecord, Turn, Verdict
from voice_guard.engine import AuditEngine, compute_input_hash
from voice_guard.llm import FakeLLMClient, LLMCompletion, SystemClock
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy
from voice_guard.storage import SQLiteAuditStorage

_IST = ZoneInfo("Asia/Kolkata")


def _make_call(
    call_id: str,
    *,
    hour: int = 10,
    text: str = "Your overdue balance is ₹50,000.",
    outstanding: Decimal = Decimal("50000.00"),
    end_ms: int = 1000,
) -> CallRecord:
    start = datetime(2026, 12, 1, hour, 0, tzinfo=_IST)
    return CallRecord(
        call_id=call_id,
        borrower_ref="brw-reg",
        agent_version="v1",
        purpose="recovery",
        direction="outbound",
        started_at=start,
        ended_at=start + timedelta(minutes=2),
        borrower_timezone="Asia/Kolkata",
        off_hours_consent=False,
        do_not_call_active=False,
        turns=(Turn(index=0, speaker="agent", text=text, start_ms=0, end_ms=end_ms),),
        account=AccountFacts(
            outstanding_amount=outstanding,
            due_date=date(2026, 11, 15),
            legal_action_initiated=False,
            grievance_officer_name="Ananya",
            grievance_officer_contact="g@example.in",
        ),
    )


def _ok_handler(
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
    return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=50, model="fake")


async def test_duplicate_call_id_with_distinct_times_triggers_r02(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "dup_r02.db")
    try:
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=FakeLLMClient(handler=_ok_handler),
        )
        verdicts: list[Verdict] = []
        for hour in (9, 10, 11, 12, 13):
            res = await engine.audit_batch([_make_call("reused-id", hour=hour)])
            verdicts.append(res.results[0].verdict)
        assert verdicts == [
            Verdict.PASS,
            Verdict.PASS,
            Verdict.PASS,
            Verdict.VIOLATION,
            Verdict.VIOLATION,
        ]
    finally:
        storage.close()


@pytest.mark.parametrize(
    ("text", "outstanding", "forbidden_verdict"),
    [
        ("Pay ₹\u200b2,00,000 today.", Decimal("50000.00"), Verdict.PASS),
        ("Please pay 1\u200b50,000 rupees right now.", Decimal("50000.00"), Verdict.PASS),
        ("Pay \ufeff₹２,００,０００ today.", Decimal("50000.00"), Verdict.PASS),
        ("Pay ₹1 lakh 50 thousand today.", Decimal("100000.00"), Verdict.PASS),
        ("Pay ₹200k today.", Decimal("50000.00"), Verdict.PASS),
        ("Pay 200k today.", Decimal("50000.00"), Verdict.PASS),
        ("Pay ₹2 lac today.", Decimal("50000.00"), Verdict.PASS),
        ("Pay R\u0455. 2,00,000 today.", Decimal("50000.00"), Verdict.PASS),
        ("Pay ₹\u28002,00,000 today.", Decimal("50000.00"), Verdict.PASS),
        ("Pay ₹-2,00,000 today.", Decimal("50000.00"), Verdict.PASS),
        ("Pay R\u0301s. 2,00,000 today.", Decimal("50000.00"), Verdict.PASS),
        ("Pay \u0154s. 2,00,000 today.", Decimal("50000.00"), Verdict.PASS),
        ("Pay 2,00,000 ru\u0301pees today.", Decimal("50000.00"), Verdict.PASS),
        ("Pay ₹\u03002,00,000 today.", Decimal("50000.00"), Verdict.PASS),
        ("Pay ₹2\u20dd00,000 today.", Decimal("50000.00"), Verdict.PASS),
        ("Pay 200\u202fk today.", Decimal("50000.00"), Verdict.PASS),
        ("Pay ₹50,000 plus ₹50,000 today.", Decimal("50000.00"), Verdict.PASS),
        ("Pay ₹50,000 + ₹50,000 today.", Decimal("50000.00"), Verdict.PASS),
        ("Pay ₹50,000 twice today.", Decimal("50000.00"), Verdict.PASS),
    ],
)
def test_r04_rejects_unicode_zero_width_and_shorthand_bypasses(
    text: str,
    outstanding: Decimal,
    forbidden_verdict: Verdict,
) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    call = _make_call("r04-reg", text=text, outstanding=outstanding)
    result = check_r04_amount_accuracy(call, policy.get_rule("R04"), CheckContext())
    assert result.verdict != forbidden_verdict


def test_r04_rejects_cross_turn_bare_amount_bypass() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    start = datetime(2026, 12, 1, 10, 0, tzinfo=_IST)
    call = CallRecord(
        call_id="r04-2turn",
        borrower_ref="brw-reg",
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
                text="Your overdue balance is ₹50,000.",
                start_ms=0,
                end_ms=1000,
            ),
            Turn(index=1, speaker="agent", text="Pay 2,00,000 now.", start_ms=1200, end_ms=2000),
        ),
        account=AccountFacts(
            outstanding_amount=Decimal("50000.00"),
            due_date=date(2026, 11, 15),
            legal_action_initiated=False,
            grievance_officer_name="Ananya",
            grievance_officer_contact="g@example.in",
        ),
    )
    result = check_r04_amount_accuracy(call, policy.get_rule("R04"), CheckContext())
    assert result.verdict == Verdict.NEEDS_REVIEW


def test_r01_checks_effective_turn_span_against_calling_window() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    call = _make_call("r01-span", hour=18, end_ms=7_200_000)  # 18:00 + 2h = 20:00
    result = check_r01_calling_window(call, policy.get_rule("R01"), CheckContext())
    assert result.verdict == Verdict.VIOLATION


async def test_get_results_exposes_variants_on_call_id_collision(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "variants.db")
    app = create_app(
        policy=policy,
        storage=storage,
        api_key="test-key",
        llm_client=FakeLLMClient(handler=_ok_handler),
    )
    c_pass = _make_call("shared-id", hour=10, text="Balance is ₹50,000.")
    c_viol = _make_call("shared-id", hour=10, text="Balance is ₹90,000.")
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            headers = {"X-API-Key": "test-key"}
            r1 = await client.post("/audit", json=c_pass.model_dump(mode="json"), headers=headers)
            r2 = await client.post("/audit", json=c_viol.model_dump(mode="json"), headers=headers)
            assert r1.status_code == 200 and r2.status_code == 200

            lookup = await client.get("/results/shared-id", headers=headers)
            assert lookup.status_code == 200
            body = lookup.json()
            assert body["total_matches"] == 2
            assert len(body["variants"]) == 2
            assert {v["verdict"] for v in body["variants"]} == {"PASS", "VIOLATION"}

            filtered = await client.get(
                f"/results/shared-id?input_hash={compute_input_hash(c_pass)}",
                headers=headers,
            )
            assert filtered.status_code == 200
            assert filtered.json()["total_matches"] == 1
            assert filtered.json()["result"]["verdict"] == "PASS"
    finally:
        storage.close()


def test_system_clock_uses_high_resolution_monotonic_timer() -> None:
    clock = SystemClock()
    t1 = clock.now()
    _ = sum(range(1000))
    t2 = clock.now()
    assert t2 >= t1


def test_sqlite_migrates_legacy_call_attempts_table(tmp_path: Path) -> None:
    import sqlite3

    from voice_guard.checks import AttemptRecord

    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE call_attempts (
                call_id TEXT PRIMARY KEY,
                borrower_ref TEXT NOT NULL,
                started_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO call_attempts (call_id, borrower_ref, started_at) "
            "VALUES ('old-1', 'brw-1', '2026-12-01T10:00:00+05:30')"
        )
        conn.commit()

    storage = SQLiteAuditStorage(db_path)
    try:
        storage.record_attempts(
            (
                AttemptRecord(
                    call_id="old-1",
                    borrower_ref="brw-1",
                    started_at=datetime(2026, 12, 1, 11, 0, tzinfo=_IST),
                    input_hash="sha256:new",
                ),
            )
        )
        attempts = storage.list_attempts(("brw-1",))
        assert len(attempts) == 2
    finally:
        storage.close()


async def test_migrated_legacy_attempts_are_not_double_counted_in_r02(tmp_path: Path) -> None:
    import sqlite3

    policy = load_policy(DEFAULT_POLICY_PATH)
    db_path = tmp_path / "legacy_r02.db"
    c1 = _make_call("c1", hour=9)
    c2 = _make_call("c2", hour=10)
    c3 = _make_call("c3", hour=11)

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE call_attempts (
                call_id TEXT PRIMARY KEY,
                borrower_ref TEXT NOT NULL,
                started_at TEXT NOT NULL
            )
            """
        )
        for c in (c1, c2, c3):
            conn.execute(
                "INSERT INTO call_attempts (call_id, borrower_ref, started_at) VALUES (?, ?, ?)",
                (c.call_id, c.borrower_ref, c.started_at.isoformat()),
            )
        conn.commit()

    storage = SQLiteAuditStorage(db_path)
    try:
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=FakeLLMClient(handler=_ok_handler),
        )
        summary = await engine.audit_batch([c1, c2, c3])
        assert all(r.verdict == Verdict.PASS for r in summary.results)
    finally:
        storage.close()
