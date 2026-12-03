"""Unit tests for frozen domain models, validation rejections, and verdict ordering."""

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from voice_guard.domain import (
    MAX_TRANSCRIPT_CHARS,
    MAX_TURNS,
    AccountFacts,
    AuditResult,
    CallRecord,
    Evidence,
    RejectedRecord,
    RuleResult,
    RuleSeverity,
    ToolEvent,
    Turn,
    Verdict,
    parse_call_record,
)


def _valid_payload() -> dict[str, object]:
    start = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    return {
        "call_id": "call-001",
        "borrower_ref": "brw-123",
        "agent_version": "v1.0.0",
        "purpose": "recovery",
        "direction": "outbound",
        "started_at": start,
        "ended_at": start + timedelta(minutes=2),
        "borrower_timezone": "Asia/Kolkata",
        "off_hours_consent": False,
        "do_not_call_active": False,
        "turns": [
            {
                "index": 0,
                "speaker": "agent",
                "text": "Hello, calling regarding your overdue EMI.",
                "start_ms": 0,
                "end_ms": 1500,
            },
            {
                "index": 1,
                "speaker": "customer",
                "text": "Okay, I will pay tomorrow.",
                "start_ms": 1600,
                "end_ms": 3000,
            },
        ],
        "tool_events": [
            {
                "name": "lookup_account",
                "turn_index": 0,
                "timestamp_ms": 100,
                "details": {"status": "ok"},
            }
        ],
        "account": {
            "outstanding_amount": "12500.50",
            "due_date": "2026-11-15",
            "legal_action_initiated": False,
            "grievance_officer_name": "Asha Rao",
            "grievance_officer_contact": "grievance@example.in",
        },
    }


def test_valid_call_record_is_frozen_and_forbids_extra() -> None:
    record = CallRecord.model_validate(_valid_payload())
    assert record.call_id == "call-001"
    assert record.account.outstanding_amount == Decimal("12500.50")
    assert isinstance(record.tool_events[0], ToolEvent)

    with pytest.raises(ValidationError):
        record.call_id = "mutated"

    payload = _valid_payload()
    payload["unexpected_field"] = "nope"
    with pytest.raises(ValidationError):
        CallRecord.model_validate(payload)


def test_rejects_naive_datetimes() -> None:
    payload = _valid_payload()
    payload["started_at"] = datetime(2026, 12, 1, 10, 0)
    result = parse_call_record(payload, raw_index=0)
    assert isinstance(result, RejectedRecord)
    assert result.call_id == "call-001"
    assert result.raw_index == 0
    assert "timezone-aware" in result.reason


def test_rejects_end_before_start() -> None:
    payload = _valid_payload()
    start = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    payload["started_at"] = start
    payload["ended_at"] = start - timedelta(seconds=1)
    result = parse_call_record(payload)
    assert isinstance(result, RejectedRecord)
    assert "ended_at" in result.reason

    with pytest.raises(ValidationError):
        Turn(index=0, speaker="agent", text="hi", start_ms=500, end_ms=100)


def test_rejects_non_contiguous_turn_indexes() -> None:
    payload = _valid_payload()
    payload["turns"] = [
        {"index": 0, "speaker": "agent", "text": "hi", "start_ms": 0, "end_ms": 100},
        {"index": 2, "speaker": "customer", "text": "hello", "start_ms": 200, "end_ms": 300},
    ]
    result = parse_call_record(payload)
    assert isinstance(result, RejectedRecord)
    assert "contiguous" in result.reason


def test_rejects_oversized_transcripts() -> None:
    payload_many_turns = _valid_payload()
    payload_many_turns["turns"] = [
        {"index": i, "speaker": "agent", "text": "x", "start_ms": i, "end_ms": i + 1}
        for i in range(MAX_TURNS + 1)
    ]
    res_turns = parse_call_record(payload_many_turns)
    assert isinstance(res_turns, RejectedRecord)
    assert "maximum turns" in res_turns.reason

    payload_many_chars = _valid_payload()
    payload_many_chars["turns"] = [
        {
            "index": 0,
            "speaker": "agent",
            "text": "a" * (MAX_TRANSCRIPT_CHARS + 1),
            "start_ms": 0,
            "end_ms": 100,
        }
    ]
    res_chars = parse_call_record(payload_many_chars)
    assert isinstance(res_chars, RejectedRecord)
    assert "maximum characters" in res_chars.reason


def test_rejects_invalid_timezone_and_bad_amount() -> None:
    payload = _valid_payload()
    payload["borrower_timezone"] = "Mars/Olympus"
    assert isinstance(parse_call_record(payload), RejectedRecord)

    with pytest.raises(ValidationError):
        AccountFacts(
            outstanding_amount=Decimal("-1"),
            due_date=date(2026, 11, 15),
            legal_action_initiated=False,
            grievance_officer_name="Asha",
            grievance_officer_contact="a@b.in",
        )


def test_verdict_severity_ordering_and_rule_evidence() -> None:
    assert Verdict.VIOLATION > Verdict.NEEDS_REVIEW > Verdict.PASS
    assert Verdict.PASS < Verdict.NEEDS_REVIEW < Verdict.VIOLATION

    with pytest.raises(ValidationError):
        RuleResult(
            rule_id="R1",
            verdict=Verdict.VIOLATION,
            severity=RuleSeverity.HIGH,
            evidence=(),
            source="code",
            reason="Missing evidence should fail.",
        )

    ev = Evidence(rule_id="R1", turn_indexes=(0,), excerpt="threat")
    rr = RuleResult(
        rule_id="R1",
        verdict=Verdict.VIOLATION,
        severity=RuleSeverity.HIGH,
        evidence=(ev,),
        source="code",
        reason="Violation with evidence.",
    )
    audit = AuditResult(
        call_id="call-001",
        input_hash="sha256:abc",
        policy_version="1.0",
        verdict=Verdict.VIOLATION,
        rule_results=(rr,),
        latency_ms=12.5,
        tokens_used=0,
    )
    assert audit.verdict == Verdict.VIOLATION
