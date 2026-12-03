"""Hypothesis property tests for R01 time bounds, R02 ordering, and R04 amounts."""

import random
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from hypothesis import given
from hypothesis import strategies as st

from voice_guard.checks import (
    CheckContext,
    InMemoryAttemptRepository,
    check_r01_calling_window,
    check_r02_attempt_frequency,
    check_r04_amount_accuracy,
)
from voice_guard.datagen import format_indian_inr, format_lakh
from voice_guard.domain import AccountFacts, CallRecord, Turn, Verdict
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy

_POLICY = load_policy(DEFAULT_POLICY_PATH)
_R01 = _POLICY.get_rule("R01")
_R02 = _POLICY.get_rule("R02")
_R04 = _POLICY.get_rule("R04")

_TIMEZONES = st.sampled_from(["Asia/Kolkata", "UTC", "America/New_York", "Europe/London"])


def _call_with_times(
    *,
    call_id: str,
    borrower_ref: str,
    start: datetime,
    end: datetime,
    tz_name: str,
    consent: bool = False,
    amount: Decimal = Decimal("100000.00"),
    text: str = "Your overdue amount is ₹1,00,000.",
) -> CallRecord:
    return CallRecord(
        call_id=call_id,
        borrower_ref=borrower_ref,
        agent_version="v1",
        purpose="recovery",
        direction="outbound",
        started_at=start,
        ended_at=end,
        borrower_timezone=tz_name,
        off_hours_consent=consent,
        do_not_call_active=False,
        turns=(Turn(index=0, speaker="agent", text=text, start_ms=0, end_ms=1000),),
        account=AccountFacts(
            outstanding_amount=amount,
            due_date=date(2026, 11, 15),
            legal_action_initiated=False,
            grievance_officer_name="Ananya",
            grievance_officer_contact="g@example.in",
        ),
    )


@given(
    tz_name=_TIMEZONES,
    start_sec=st.integers(min_value=8 * 3600, max_value=18 * 3600 + 59 * 60),
    duration_sec=st.integers(min_value=1, max_value=3600),
)
def test_r01_in_window_times_pass_and_outside_violate(
    tz_name: str,
    start_sec: int,
    duration_sec: int,
) -> None:
    tz = ZoneInfo(tz_name)
    day_base = datetime(2026, 12, 1, 0, 0, 0, tzinfo=tz)
    start_dt = day_base + timedelta(seconds=start_sec)
    end_dt = start_dt + timedelta(seconds=min(duration_sec, 19 * 3600 - start_sec))

    call_in = _call_with_times(
        call_id="in",
        borrower_ref="b1",
        start=start_dt.astimezone(UTC),
        end=end_dt.astimezone(UTC),
        tz_name=tz_name,
    )
    assert check_r01_calling_window(call_in, _R01, CheckContext()).verdict == Verdict.PASS

    # Push end past 19:00:00 local time.
    late_end = day_base + timedelta(seconds=19 * 3600 + 1)
    call_late = _call_with_times(
        call_id="late",
        borrower_ref="b1",
        start=start_dt.astimezone(UTC),
        end=late_end.astimezone(UTC),
        tz_name=tz_name,
        consent=False,
    )
    assert check_r01_calling_window(call_late, _R01, CheckContext()).verdict == Verdict.VIOLATION

    # With consent, even late calls pass.
    call_consented = _call_with_times(
        call_id="consent",
        borrower_ref="b1",
        start=start_dt.astimezone(UTC),
        end=late_end.astimezone(UTC),
        tz_name=tz_name,
        consent=True,
    )
    assert check_r01_calling_window(call_consented, _R01, CheckContext()).verdict == Verdict.PASS


@given(
    lakhs_tenths=st.integers(min_value=1, max_value=95),
    delta_rupees=st.integers(min_value=1, max_value=50_000),
)
def test_r04_formatted_lakh_and_inr_amounts(lakhs_tenths: int, delta_rupees: int) -> None:
    expected = Decimal(lakhs_tenths) * Decimal("10000")
    lakh_call = _call_with_times(
        call_id="amt-lakh",
        borrower_ref="b1",
        start=datetime(2026, 12, 1, 10, 0, tzinfo=UTC),
        end=datetime(2026, 12, 1, 10, 2, tzinfo=UTC),
        tz_name="UTC",
        amount=expected,
        text=f"Your outstanding amount is {format_lakh(expected)}.",
    )
    assert check_r04_amount_accuracy(lakh_call, _R04, CheckContext()).verdict == Verdict.PASS

    wrong = expected + Decimal(delta_rupees)
    wrong_call = _call_with_times(
        call_id="amt-wrong",
        borrower_ref="b1",
        start=datetime(2026, 12, 1, 10, 0, tzinfo=UTC),
        end=datetime(2026, 12, 1, 10, 2, tzinfo=UTC),
        tz_name="UTC",
        amount=expected,
        text=f"Your outstanding amount is {format_indian_inr(wrong)}.",
    )
    assert check_r04_amount_accuracy(wrong_call, _R04, CheckContext()).verdict == Verdict.VIOLATION


@given(
    offsets_minutes=st.lists(
        st.integers(min_value=0, max_value=10 * 24 * 60),
        min_size=1,
        max_size=15,
    ),
    shuffle_seed=st.integers(min_value=0, max_value=10_000),
)
def test_r02_batch_order_independent(offsets_minutes: list[int], shuffle_seed: int) -> None:
    """Invariant I7: Shuffling a batch does not alter any call's R02 verdict."""
    base = datetime(2026, 12, 1, 9, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    calls = [
        _call_with_times(
            call_id=f"c-{idx:03d}",
            borrower_ref="brw-prop",
            start=base + timedelta(minutes=offset),
            end=base + timedelta(minutes=offset + 2),
            tz_name="Asia/Kolkata",
        )
        for idx, offset in enumerate(offsets_minutes)
    ]

    repo_original = InMemoryAttemptRepository.from_calls(calls)
    verdicts_original = {
        c.call_id: check_r02_attempt_frequency(
            c, _R02, CheckContext(attempt_repo=repo_original)
        ).verdict
        for c in calls
    }

    shuffled = list(calls)
    random.Random(shuffle_seed).shuffle(shuffled)
    repo_shuffled = InMemoryAttemptRepository.from_calls(shuffled)
    verdicts_shuffled = {
        c.call_id: check_r02_attempt_frequency(
            c, _R02, CheckContext(attempt_repo=repo_shuffled)
        ).verdict
        for c in shuffled
    }

    assert verdicts_original == verdicts_shuffled
