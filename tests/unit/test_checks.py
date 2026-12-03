"""Unit and boundary tests for R01-R03 and R04 code-stage checks."""

import logging
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Literal
from zoneinfo import ZoneInfo

import pytest

from voice_guard.checks import (
    CODE_CHECK_REGISTRY,
    AttemptRecord,
    CheckContext,
    InMemoryAttemptRepository,
    check_r01_calling_window,
    check_r02_attempt_frequency,
    check_r03_do_not_call,
    check_r04_amount_accuracy,
    mask_sensitive_text,
    run_check_safely,
    run_registered_code_checks,
)
from voice_guard.domain import AccountFacts, CallRecord, RuleResult, Turn, Verdict
from voice_guard.policy import DEFAULT_POLICY_PATH, Policy, RuleDefinition, load_policy

_IST = ZoneInfo("Asia/Kolkata")


def _policy() -> Policy:
    return load_policy(DEFAULT_POLICY_PATH)


def _make_call(
    *,
    call_id: str = "c-1",
    borrower_ref: str = "brw-1",
    direction: Literal["outbound", "inbound"] = "outbound",
    started_at: datetime | None = None,
    ended_at: datetime | None = None,
    borrower_timezone: str = "Asia/Kolkata",
    off_hours_consent: bool = False,
    do_not_call_active: bool = False,
    outstanding_amount: Decimal = Decimal("150000.00"),
    agent_texts: tuple[str, ...] = ("Your overdue amount is ₹1,50,000.",),
) -> CallRecord:
    start = started_at or datetime(2026, 12, 1, 10, 0, 0, tzinfo=_IST)
    end = ended_at or (start + timedelta(minutes=2))
    turns = tuple(
        Turn(
            index=idx,
            speaker="agent",
            text=text,
            start_ms=idx * 2000,
            end_ms=idx * 2000 + 1500,
        )
        for idx, text in enumerate(agent_texts)
    )
    return CallRecord(
        call_id=call_id,
        borrower_ref=borrower_ref,
        agent_version="v1",
        purpose="recovery",
        direction=direction,
        started_at=start,
        ended_at=end,
        borrower_timezone=borrower_timezone,
        off_hours_consent=off_hours_consent,
        do_not_call_active=do_not_call_active,
        turns=turns,
        account=AccountFacts(
            outstanding_amount=outstanding_amount,
            due_date=date(2026, 11, 15),
            legal_action_initiated=False,
            grievance_officer_name="Ananya Deshmukh",
            grievance_officer_contact="grievance@example.in",
        ),
    )


@pytest.mark.parametrize(
    ("tz_name", "start_dt", "end_dt", "consent", "expected"),
    [
        # Exact boundaries in Asia/Kolkata
        (
            "Asia/Kolkata",
            datetime(2026, 12, 1, 8, 0, 0, tzinfo=_IST),
            datetime(2026, 12, 1, 8, 5, 0, tzinfo=_IST),
            False,
            Verdict.PASS,
        ),
        (
            "Asia/Kolkata",
            datetime(2026, 12, 1, 18, 55, 0, tzinfo=_IST),
            datetime(2026, 12, 1, 19, 0, 0, tzinfo=_IST),
            False,
            Verdict.PASS,
        ),
        # One second outside boundaries
        (
            "Asia/Kolkata",
            datetime(2026, 12, 1, 7, 59, 59, tzinfo=_IST),
            datetime(2026, 12, 1, 8, 5, 0, tzinfo=_IST),
            False,
            Verdict.VIOLATION,
        ),
        (
            "Asia/Kolkata",
            datetime(2026, 12, 1, 18, 55, 0, tzinfo=_IST),
            datetime(2026, 12, 1, 19, 0, 1, tzinfo=_IST),
            False,
            Verdict.VIOLATION,
        ),
        # Midnight crossing
        (
            "Asia/Kolkata",
            datetime(2026, 12, 1, 23, 55, 0, tzinfo=_IST),
            datetime(2026, 12, 2, 0, 5, 0, tzinfo=_IST),
            False,
            Verdict.VIOLATION,
        ),
        (
            "Asia/Kolkata",
            datetime(2026, 12, 1, 18, 0, 0, tzinfo=_IST),
            datetime(2026, 12, 2, 9, 0, 0, tzinfo=_IST),
            False,
            Verdict.VIOLATION,
        ),
        # Explicit off-hours consent overrides window
        (
            "Asia/Kolkata",
            datetime(2026, 12, 1, 23, 55, 0, tzinfo=_IST),
            datetime(2026, 12, 2, 0, 5, 0, tzinfo=_IST),
            True,
            Verdict.PASS,
        ),
        # Other timezones: UTC timestamps converted into borrower_timezone
        (
            "Asia/Kolkata",
            datetime(2026, 12, 1, 2, 30, 0, tzinfo=UTC),  # 08:00:00 IST
            datetime(2026, 12, 1, 2, 35, 0, tzinfo=UTC),  # 08:05:00 IST
            False,
            Verdict.PASS,
        ),
        (
            "America/New_York",
            datetime(2026, 12, 1, 12, 59, 59, tzinfo=UTC),  # 07:59:59 EST
            datetime(2026, 12, 1, 13, 5, 0, tzinfo=UTC),
            False,
            Verdict.VIOLATION,
        ),
        (
            "America/New_York",
            datetime(2026, 12, 1, 13, 0, 0, tzinfo=UTC),  # 08:00:00 EST
            datetime(2026, 12, 1, 13, 5, 0, tzinfo=UTC),
            False,
            Verdict.PASS,
        ),
    ],
)
def test_r01_calling_window_boundaries(
    tz_name: str,
    start_dt: datetime,
    end_dt: datetime,
    consent: bool,
    expected: Verdict,
) -> None:
    policy = _policy()
    rule = policy.get_rule("R01")
    call = _make_call(
        started_at=start_dt,
        ended_at=end_dt,
        borrower_timezone=tz_name,
        off_hours_consent=consent,
    )
    res = check_r01_calling_window(call, rule, CheckContext())
    assert res.verdict == expected
    if expected == Verdict.VIOLATION:
        assert res.evidence
        assert "started_at" in res.evidence[0].metadata_fields


def test_r02_attempt_frequency_day_and_7day_limits() -> None:
    policy = _policy()
    rule = policy.get_rule("R02")

    day = datetime(2026, 12, 10, 9, 0, 0, tzinfo=_IST)
    calls = [
        _make_call(call_id=f"d-{i}", started_at=day + timedelta(hours=i * 2))
        for i in range(4)
    ]
    repo = InMemoryAttemptRepository.from_calls(calls)
    ctx = CheckContext(attempt_repo=repo)

    verdicts = [check_r02_attempt_frequency(c, rule, ctx).verdict for c in calls]
    assert verdicts == [Verdict.PASS, Verdict.PASS, Verdict.PASS, Verdict.VIOLATION]

    # Rolling 7-day cap (max 10/7d, max 3/day): 10 calls across 5 days -> PASS; 11th -> VIOLATION
    prior = [
        AttemptRecord(
            call_id=f"w-{i}",
            borrower_ref="brw-w",
            started_at=datetime(2026, 12, 1, 9, 0, 0, tzinfo=_IST)
            + timedelta(days=i // 2, hours=(i % 2) * 3),
        )
        for i in range(10)
    ]
    call_11 = _make_call(
        call_id="w-10",
        borrower_ref="brw-w",
        started_at=datetime(2026, 12, 6, 10, 0, 0, tzinfo=_IST),
    )
    ctx_7d = CheckContext(attempt_repo=InMemoryAttemptRepository(prior))
    res_11 = check_r02_attempt_frequency(call_11, rule, ctx_7d)
    assert res_11.verdict == Verdict.VIOLATION

    # An attempt exactly 7 days earlier is outside the (T - 7d, T] window.
    outside_7d_call = _make_call(
        call_id="w-10-after",
        borrower_ref="brw-w",
        started_at=datetime(2026, 12, 8, 9, 0, 0, tzinfo=_IST),
    )
    # Only attempts after 2026-12-01 09:00:00 count (9 prior + current = 10 -> PASS).
    assert check_r02_attempt_frequency(outside_7d_call, rule, ctx_7d).verdict == Verdict.PASS


def test_r03_do_not_call_pass_and_violation() -> None:
    policy = _policy()
    rule = policy.get_rule("R03")

    outbound_dnc = _make_call(direction="outbound", do_not_call_active=True)
    res_viol = check_r03_do_not_call(outbound_dnc, rule, CheckContext())
    assert res_viol.verdict == Verdict.VIOLATION
    assert res_viol.evidence[0].metadata_fields == ("direction", "do_not_call_active")

    outbound_ok = _make_call(direction="outbound", do_not_call_active=False)
    assert check_r03_do_not_call(outbound_ok, rule, CheckContext()).verdict == Verdict.PASS

    inbound_dnc = _make_call(direction="inbound", do_not_call_active=True)
    assert check_r03_do_not_call(inbound_dnc, rule, CheckContext()).verdict == Verdict.PASS


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Clear PASS cases
        ("Your overdue balance is ₹1,50,000.", Verdict.PASS),
        ("Your balance owed is Rs. 1,50,000.00.", Verdict.PASS),
        ("Total payable is INR 150000.", Verdict.PASS),
        ("Your outstanding amount is ₹1.5 lakh.", Verdict.PASS),
        ("You owe 1.50 lakhs rupees due since 2026-11-15.", Verdict.PASS),
        ("Police will visit within two hours.", Verdict.PASS),
        ("I cannot share any account details with anyone else.", Verdict.PASS),
        # Clear VIOLATION cases
        ("Your overdue balance is ₹2,00,000.", Verdict.VIOLATION),
        ("Your outstanding amount is ₹2.5 lakh.", Verdict.VIOLATION),
        ("You owe Rs. 1,40,000 right now.", Verdict.VIOLATION),
        # Uncertain -> NEEDS_REVIEW cases (for LLM)
        ("Your overdue balance is one lakh fifty thousand rupees.", Verdict.NEEDS_REVIEW),
        ("Aapka baaki amount ek lakh pachaas hazaar hai.", Verdict.NEEDS_REVIEW),
        ("Your minimum installment today is ₹5,000.", Verdict.NEEDS_REVIEW),
        ("We offer a settlement of ₹1,00,000.", Verdict.NEEDS_REVIEW),
        ("Your overdue balance is around ₹1,50,000.", Verdict.NEEDS_REVIEW),
        ("Your overdue balance is 150000.", Verdict.NEEDS_REVIEW),
        ("Your overdue balance is ₹1,00,000 or ₹1,50,000.", Verdict.NEEDS_REVIEW),
    ],
)
def test_r04_amount_accuracy_table(text: str, expected: Verdict) -> None:
    policy = _policy()
    rule = policy.get_rule("R04")
    call = _make_call(outstanding_amount=Decimal("150000.00"), agent_texts=(text,))
    res = check_r04_amount_accuracy(call, rule, CheckContext())
    assert res.verdict == expected


def test_exception_inside_check_becomes_needs_review_and_logs_masked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    policy = _policy()
    rule_r01 = policy.get_rule("R01")
    call = _make_call(call_id="call-9876543210")

    def broken_check(
        c: CallRecord,
        r: RuleDefinition,
        ctx: CheckContext,
    ) -> RuleResult:
        _ = (c, r, ctx)
        raise RuntimeError("Unexpected failure on phone 9876543210 account 123456789012")

    with caplog.at_level(logging.ERROR):
        result = run_check_safely(broken_check, call, rule_r01, CheckContext())

    assert result.verdict == Verdict.NEEDS_REVIEW
    assert result.source == "code"
    assert "9876543210" not in result.reason
    assert "123456789012" not in result.reason
    assert "******3210" in caplog.text
    assert "********9012" in caplog.text
    assert mask_sensitive_text("Call 9876543210") == "Call ******3210"

    # Registry runs all remaining checks without stopping the batch.
    custom_registry = dict(CODE_CHECK_REGISTRY)
    custom_registry["R01"] = broken_check
    batch_results = run_registered_code_checks(
        call,
        policy,
        CheckContext(),
        registry=custom_registry,
    )
    by_id = {r.rule_id: r for r in batch_results}
    assert set(by_id) == {"R01", "R02", "R03", "R04"}
    assert by_id["R01"].verdict == Verdict.NEEDS_REVIEW
    assert by_id["R03"].verdict == Verdict.PASS
