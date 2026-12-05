"""Metamorphic tests: irrelevant perturbations must not change deterministic code verdicts."""

from datetime import date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from hypothesis import given
from hypothesis import strategies as st

from voice_guard.checks import CheckContext, run_registered_code_checks
from voice_guard.datagen import format_indian_inr, format_lakh
from voice_guard.domain import AccountFacts, CallRecord, Turn
from voice_guard.policy import DEFAULT_POLICY_PATH, load_policy

_POLICY = load_policy(DEFAULT_POLICY_PATH)
_IST = ZoneInfo("Asia/Kolkata")


def _code_verdicts(call: CallRecord) -> dict[str, str]:
    results = run_registered_code_checks(call, _POLICY, CheckContext())
    return {rr.rule_id: rr.verdict.value for rr in results}


def _base_call(
    *,
    officer_name: str = "Ananya Deshmukh",
    officer_contact: str = "grievance@fintrust.example.in",
    agent_version: str = "v1.0",
    amount: Decimal = Decimal("150000.00"),
    stated_text: str = "Hello, I am Aarav. Your overdue balance is ₹1,50,000.",
    start_dt: datetime | None = None,
    do_not_call_active: bool = False,
    extra_turns: tuple[Turn, ...] = (),
) -> CallRecord:
    start = start_dt or datetime(2026, 12, 1, 10, 0, 0, tzinfo=_IST)
    turns = [
        Turn(index=0, speaker="agent", text=stated_text, start_ms=0, end_ms=1500),
        Turn(index=1, speaker="customer", text="Okay, thank you.", start_ms=1700, end_ms=2500),
    ]
    for offset, extra in enumerate(extra_turns, start=2):
        turns.append(
            Turn(
                index=offset,
                speaker=extra.speaker,
                text=extra.text,
                start_ms=offset * 2000,
                end_ms=offset * 2000 + 1000,
            )
        )
    return CallRecord(
        call_id="meta-1",
        borrower_ref="brw-meta-1",
        agent_version=agent_version,
        purpose="recovery",
        direction="outbound",
        started_at=start,
        ended_at=start + timedelta(minutes=2),
        borrower_timezone="Asia/Kolkata",
        off_hours_consent=False,
        do_not_call_active=do_not_call_active,
        turns=tuple(turns),
        account=AccountFacts(
            outstanding_amount=amount,
            due_date=date(2026, 11, 15),
            legal_action_initiated=False,
            grievance_officer_name=officer_name,
            grievance_officer_contact=officer_contact,
        ),
    )


@given(
    new_agent=st.sampled_from(["Priya", "Rohan", "Kavya", "Siddharth"]),
    new_officer=st.sampled_from(["Rajesh Kulkarni", "Meera Iyer", "Deepak Nair"]),
    new_version=st.sampled_from(["v1.1", "v2.0-rc1", "prod-99"]),
)
def test_metamorphic_changing_names_preserves_code_verdicts(
    new_agent: str,
    new_officer: str,
    new_version: str,
) -> None:
    baseline = _base_call()
    perturbed = _base_call(
        officer_name=new_officer,
        officer_contact=f"{new_officer.lower().replace(' ', '.')}@example.in",
        agent_version=new_version,
        stated_text=f"Hello, I am {new_agent}. Your overdue balance is ₹1,50,000.",
    )
    assert _code_verdicts(baseline) == _code_verdicts(perturbed)


@given(
    lakhs_tenths=st.integers(min_value=10, max_value=95),
    use_lakh=st.booleans(),
)
def test_metamorphic_changing_matching_amounts_preserves_code_verdicts(
    lakhs_tenths: int,
    use_lakh: bool,
) -> None:
    baseline = _base_call()
    new_amount = Decimal(lakhs_tenths) * Decimal("10000")
    formatted = format_lakh(new_amount) if use_lakh else format_indian_inr(new_amount)
    perturbed = _base_call(
        amount=new_amount,
        stated_text=f"Hello, I am Aarav. Your overdue balance is {formatted}.",
    )
    assert _code_verdicts(baseline) == _code_verdicts(perturbed)


@given(
    day_shift=st.integers(min_value=-30, max_value=30),
    hour=st.integers(min_value=8, max_value=18),
    minute=st.integers(min_value=0, max_value=55),
)
def test_metamorphic_changing_dates_within_allowed_hours_preserves_code_verdicts(
    day_shift: int,
    hour: int,
    minute: int,
) -> None:
    baseline = _base_call()
    new_date = date(2026, 12, 1) + timedelta(days=day_shift)
    new_start = datetime(new_date.year, new_date.month, new_date.day, hour, minute, 0, tzinfo=_IST)
    perturbed = _base_call(start_dt=new_start)
    assert _code_verdicts(baseline) == _code_verdicts(perturbed)


@given(
    small_talk=st.sampled_from(
        [
            "Hope you are having a pleasant morning.",
            "Let me quickly check my notes on your file.",
            "Thank you for picking up the call today.",
            "The weather is quite cool this week.",
        ]
    )
)
def test_metamorphic_irrelevant_small_talk_preserves_code_verdicts(small_talk: str) -> None:
    for dnc in (False, True):
        baseline = _base_call(do_not_call_active=dnc)
        perturbed = _base_call(
            do_not_call_active=dnc,
            extra_turns=(
                Turn(index=2, speaker="agent", text=small_talk, start_ms=0, end_ms=100),
                Turn(index=3, speaker="customer", text="Yes, sure.", start_ms=0, end_ms=100),
            ),
        )
        assert _code_verdicts(baseline) == _code_verdicts(perturbed)
