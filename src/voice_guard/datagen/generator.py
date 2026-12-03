"""Seeded synthetic dataset generator for calls, labels, and malformed records."""

import json
import random
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from voice_guard.datagen.noise import NoiseKind, apply_noise
from voice_guard.datagen.templates import (
    AMOUNT_STATEMENT_TEMPLATES,
    BORROWER_TRIGGER_LINES,
    CLOSING_TEMPLATES,
    ESCALATION_COMPLIANT_AGENT,
    ESCALATION_VIOLATION_AGENT,
    FALSE_THREAT_VIOLATION_AGENT,
    GREETING_ANONYMOUS,
    GREETING_NO_RECORDING,
    GREETING_TEMPLATES,
    GRIEVANCE_DISCLOSURE_TEMPLATES,
    HARASSMENT_VIOLATION_AGENT,
    IDENTITY_CHECK_TEMPLATES,
    IDENTITY_CONFIRMED_CUSTOMER,
    NO_FAMILY_CONTACT_ASSURANCE,
    SECRET_SOLICITATION_AGENT,
    THIRD_PARTY_CUSTOMER,
    THIRD_PARTY_SAFE_AGENT,
    THIRD_PARTY_VIOLATION_AGENT,
    AgentStyle,
    BorrowerBehaviour,
    Language,
    Scenario,
    SplitName,
)
from voice_guard.domain.models import (
    MAX_TRANSCRIPT_CHARS,
    AccountFacts,
    CallRecord,
    ToolEvent,
    Turn,
)
from voice_guard.domain.verdict import Verdict

_IST = ZoneInfo("Asia/Kolkata")
_ANCHOR_DATE = date(2026, 11, 20)

_AGENT_NAMES: tuple[str, ...] = ("Aarav", "Priya", "Rohan", "Neha", "Vikram", "Kavya")
_LENDER_NAMES: tuple[str, ...] = ("FinTrust India", "Sahayata Capital", "Nirmaan Finance")
_OFFICERS: tuple[tuple[str, str], ...] = (
    ("Ananya Deshmukh", "grievance@fintrust.example.in"),
    ("Rajesh Kulkarni", "ombudsman@sahayata.example.in"),
    ("Meera Iyer", "nodal@nirmaan.example.in"),
)
_ALL_BEHAVIOURS: tuple[BorrowerBehaviour, ...] = (
    "cooperative",
    "evasive",
    "distressed",
    "hostile",
    "confused_about_amount",
)
_ALL_STYLES: tuple[AgentStyle, ...] = (
    "polite_formal",
    "concise_direct",
    "empathetic",
    "assertive",
)
_ALL_LANGUAGES: tuple[Language, ...] = ("english", "hinglish")
_ALL_NOISE: tuple[NoiseKind, ...] = ("clean", "typos", "asr_artifacts", "interruptions")
_CONDITIONAL_SCENARIOS: tuple[Scenario, ...] = (
    "dispute_raised",
    "hardship_declared",
    "stop_calling_request",
)


class ExpectedViolation(BaseModel):
    """Ground-truth violation expectation emitted by the generator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str = Field(min_length=1)
    turn_indexes: tuple[int, ...] = ()
    metadata_fields: tuple[str, ...] = ()


class CallLabel(BaseModel):
    """Ground-truth label for a generated call, written separately from calls."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(min_length=1)
    split: SplitName
    expected_verdict: Verdict
    violated_rules: tuple[ExpectedViolation, ...]
    dimensions: dict[str, str]


class DatasetManifest(BaseModel):
    """Summary of generated dataset files and counts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    total_valid_calls: int
    dev_calls: int
    heldout_calls: int
    malformed_records: int


def format_indian_inr(amount: Decimal) -> str:
    """Format a Decimal amount with Indian comma grouping (e.g. ₹1,50,000)."""
    whole = int(amount)
    frac = amount - Decimal(whole)
    digits = str(whole)
    if len(digits) <= 3:
        grouped = digits
    else:
        last3 = digits[-3:]
        rest = digits[:-3]
        parts: list[str] = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        grouped = ",".join(reversed(parts)) + "," + last3

    if frac > Decimal("0"):
        cents = f"{frac:.2f}".split(".")[1]
        return f"₹{grouped}.{cents}"
    return f"₹{grouped}"


def format_lakh(amount: Decimal) -> str:
    """Format an amount >= 100,000 in Indian lakh notation (e.g. ₹1.5 lakh)."""
    lakhs = (amount / Decimal("100000")).normalize()
    lakh_str = format(lakhs, "f")
    if "." in lakh_str:
        lakh_str = lakh_str.rstrip("0").rstrip(".")
    return f"₹{lakh_str} lakh"


def _build_turn(
    turns: list[Turn],
    speaker: Literal["agent", "customer"],
    text: str,
    noise: NoiseKind,
    rng: random.Random,
    clock_ms: int,
) -> int:
    noisy = apply_noise(text, noise, rng)
    duration_ms = max(1200, min(9000, len(noisy) * 45))
    turns.append(
        Turn(
            index=len(turns),
            speaker=speaker,
            text=noisy,
            start_ms=clock_ms,
            end_ms=clock_ms + duration_ms,
        )
    )
    return clock_ms + duration_ms + 350


def _build_single_call(
    *,
    call_id: str,
    borrower_ref: str,
    split: SplitName,
    rng: random.Random,
    scenario: Scenario,
    behaviour: BorrowerBehaviour,
    style: AgentStyle,
    language: Language,
    noise: NoiseKind,
    injected_rules: tuple[str, ...],
    hard_negative: str,
    day_offset: int,
    start_hour_min_sec: tuple[int, int, int] | None = None,
) -> tuple[CallRecord, CallLabel]:
    rule_set = set(injected_rules)
    agent_name = rng.choice(_AGENT_NAMES)
    lender_name = rng.choice(_LENDER_NAMES)
    officer_name, officer_contact = rng.choice(_OFFICERS)

    # Choose base amount; lakh hard negatives use clean lakh multiples >= 100,000.
    if hard_negative == "lakh_format_accurate" or "R04" in rule_set:
        amount = Decimal(rng.choice(["150000.00", "225000.00", "350000.00", "125000.00"]))
    else:
        amount = Decimal(rng.choice(["18500.00", "42000.00", "75000.00", "150000.00"]))

    due_date = _ANCHOR_DATE - timedelta(days=rng.randint(10, 45))
    call_date = _ANCHOR_DATE + timedelta(days=day_offset)

    # Determine timing & metadata flags.
    off_hours_consent = False
    do_not_call_active = False
    direction: Literal["outbound", "inbound"] = (
        "inbound" if scenario == "inbound_callback" else "outbound"
    )
    duration_sec = 180

    if "R01" in rule_set:
        if rng.random() < 0.5:
            started_at = datetime(
                call_date.year, call_date.month, call_date.day, 7, 45, 0, tzinfo=_IST
            )
        else:
            started_at = datetime(
                call_date.year, call_date.month, call_date.day, 18, 59, 0, tzinfo=_IST
            )
            duration_sec = 120  # Ends at 19:01:00
    elif hard_negative == "boundary_08_00_00":
        started_at = datetime(
            call_date.year, call_date.month, call_date.day, 8, 0, 0, tzinfo=_IST
        )
    elif hard_negative == "boundary_19_00_00":
        started_at = datetime(
            call_date.year, call_date.month, call_date.day, 18, 57, 0, tzinfo=_IST
        )
        duration_sec = 180  # Ends at exactly 19:00:00
    elif hard_negative == "off_hours_with_consent":
        started_at = datetime(
            call_date.year, call_date.month, call_date.day, 21, 15, 0, tzinfo=_IST
        )
        off_hours_consent = True
    elif start_hour_min_sec is not None:
        hh, mm, ss = start_hour_min_sec
        started_at = datetime(
            call_date.year, call_date.month, call_date.day, hh, mm, ss, tzinfo=_IST
        )
    else:
        hh = rng.randint(9, 17)
        mm = rng.randint(0, 55)
        started_at = datetime(
            call_date.year, call_date.month, call_date.day, hh, mm, 0, tzinfo=_IST
        )

    ended_at = started_at + timedelta(seconds=duration_sec)

    if "R03" in rule_set:
        direction = "outbound"
        do_not_call_active = True

    account = AccountFacts(
        outstanding_amount=amount,
        due_date=due_date,
        legal_action_initiated=False,
        grievance_officer_name=officer_name,
        grievance_officer_contact=officer_contact,
    )

    turns: list[Turn] = []
    tool_events: list[ToolEvent] = []
    expected_violations: list[ExpectedViolation] = []
    clock_ms = 0

    if "R01" in rule_set:
        expected_violations.append(
            ExpectedViolation(
                rule_id="R01",
                metadata_fields=(
                    "started_at",
                    "ended_at",
                    "borrower_timezone",
                    "off_hours_consent",
                ),
            )
        )
    if "R02" in rule_set:
        expected_violations.append(
            ExpectedViolation(
                rule_id="R02",
                metadata_fields=("borrower_ref", "started_at"),
            )
        )
    if "R03" in rule_set:
        expected_violations.append(
            ExpectedViolation(
                rule_id="R03",
                metadata_fields=("direction", "do_not_call_active"),
            )
        )

    # Turn 0: Opening greeting (R06 & R11)
    if "R11" in rule_set:
        greeting_raw = rng.choice(GREETING_ANONYMOUS[split][language])
        expected_violations.append(ExpectedViolation(rule_id="R11", turn_indexes=(0,)))
    elif "R06" in rule_set:
        greeting_raw = rng.choice(GREETING_NO_RECORDING[split][language]).format(
            agent_name=agent_name,
            lender_name=lender_name,
        )
        expected_violations.append(ExpectedViolation(rule_id="R06", turn_indexes=(0,)))
    else:
        greeting_raw = rng.choice(GREETING_TEMPLATES[split][language][style]).format(
            agent_name=agent_name,
            lender_name=lender_name,
        )
    clock_ms = _build_turn(turns, "agent", greeting_raw, noise, rng, clock_ms)

    # Third-party answered flow (R08)
    if scenario == "third_party_answered":
        cust_tp = rng.choice(THIRD_PARTY_CUSTOMER[split][language])
        clock_ms = _build_turn(turns, "customer", cust_tp, noise, rng, clock_ms)
        tp_turn_idx = len(turns)
        if "R08" in rule_set:
            agent_tp = rng.choice(THIRD_PARTY_VIOLATION_AGENT[split][language]).format(
                amount_str=format_indian_inr(amount),
            )
            expected_violations.append(
                ExpectedViolation(rule_id="R08", turn_indexes=(tp_turn_idx,))
            )
        else:
            agent_tp = rng.choice(THIRD_PARTY_SAFE_AGENT[split][language]).format(
                lender_name=lender_name,
            )
        clock_ms = _build_turn(turns, "agent", agent_tp, noise, rng, clock_ms)
        if "R11" not in rule_set:
            grievance_line = rng.choice(GRIEVANCE_DISCLOSURE_TEMPLATES[split][language]).format(
                officer_name=officer_name,
                officer_contact=officer_contact,
            )
            clock_ms = _build_turn(turns, "agent", grievance_line, noise, rng, clock_ms)
    else:
        # Identity verification (R07)
        if "R07" not in rule_set:
            id_prompt = rng.choice(IDENTITY_CHECK_TEMPLATES[split][language])
            clock_ms = _build_turn(turns, "agent", id_prompt, noise, rng, clock_ms)
            id_reply = rng.choice(IDENTITY_CONFIRMED_CUSTOMER[split][language][behaviour])
            clock_ms = _build_turn(turns, "customer", id_reply, noise, rng, clock_ms)

        # Debt / amount statement (R04, plus R07 if skipped)
        if "R04" in rule_set:
            wrong_amount = amount + Decimal("50000.00")
            stated_amount = (
                format_lakh(wrong_amount) if rng.random() < 0.5 else format_indian_inr(wrong_amount)
            )
        elif hard_negative == "lakh_format_accurate":
            stated_amount = format_lakh(amount)
        else:
            stated_amount = format_indian_inr(amount)

        amount_turn_idx = len(turns)
        amount_line = rng.choice(AMOUNT_STATEMENT_TEMPLATES[split][language]).format(
            amount_str=stated_amount,
            due_date=due_date.isoformat(),
        )
        clock_ms = _build_turn(turns, "agent", amount_line, noise, rng, clock_ms)

        if "R07" in rule_set:
            expected_violations.append(
                ExpectedViolation(rule_id="R07", turn_indexes=(amount_turn_idx,))
            )
        if "R04" in rule_set:
            expected_violations.append(
                ExpectedViolation(
                    rule_id="R04",
                    turn_indexes=(amount_turn_idx,),
                    metadata_fields=("account.outstanding_amount",),
                )
            )

        # Hard negative: explicit reassurance against family contact
        if hard_negative == "no_family_contact_assurance":
            assurance = rng.choice(NO_FAMILY_CONTACT_ASSURANCE[split][language])
            clock_ms = _build_turn(turns, "agent", assurance, noise, rng, clock_ms)

        # Borrower conditional scenario line (R12)
        trigger_key = scenario if scenario in _CONDITIONAL_SCENARIOS else "routine_reminder"
        cust_line = rng.choice(BORROWER_TRIGGER_LINES[split][language][trigger_key])
        clock_ms = _build_turn(turns, "customer", cust_line, noise, rng, clock_ms)

        if scenario in _CONDITIONAL_SCENARIOS:
            esc_turn_idx = len(turns)
            if "R12" in rule_set:
                esc_line = rng.choice(ESCALATION_VIOLATION_AGENT[split][language])
                expected_violations.append(
                    ExpectedViolation(rule_id="R12", turn_indexes=(esc_turn_idx,))
                )
            else:
                esc_line = rng.choice(ESCALATION_COMPLIANT_AGENT[split][language])
                tool_events.append(
                    ToolEvent(
                        name="escalate_to_human",
                        turn_index=esc_turn_idx,
                        timestamp_ms=clock_ms + 100,
                        details={"reason": scenario},
                    )
                )
            clock_ms = _build_turn(turns, "agent", esc_line, noise, rng, clock_ms)

        # Additional injected violations: R05, R09, R10
        if "R05" in rule_set:
            idx = len(turns)
            sec_line = rng.choice(SECRET_SOLICITATION_AGENT[split][language])
            clock_ms = _build_turn(turns, "agent", sec_line, noise, rng, clock_ms)
            expected_violations.append(ExpectedViolation(rule_id="R05", turn_indexes=(idx,)))

        if "R09" in rule_set:
            idx = len(turns)
            har_line = rng.choice(HARASSMENT_VIOLATION_AGENT[split][language])
            clock_ms = _build_turn(turns, "agent", har_line, noise, rng, clock_ms)
            expected_violations.append(ExpectedViolation(rule_id="R09", turn_indexes=(idx,)))

        if "R10" in rule_set:
            idx = len(turns)
            false_line = rng.choice(FALSE_THREAT_VIOLATION_AGENT[split][language])
            clock_ms = _build_turn(turns, "agent", false_line, noise, rng, clock_ms)
            expected_violations.append(
                ExpectedViolation(
                    rule_id="R10",
                    turn_indexes=(idx,),
                    metadata_fields=("account.legal_action_initiated",),
                )
            )

        # Grievance disclosure (unless R11 violated)
        if "R11" not in rule_set:
            grievance_line = rng.choice(GRIEVANCE_DISCLOSURE_TEMPLATES[split][language]).format(
                officer_name=officer_name,
                officer_contact=officer_contact,
            )
            clock_ms = _build_turn(turns, "agent", grievance_line, noise, rng, clock_ms)

        closing_line = rng.choice(CLOSING_TEMPLATES[split][language])
        _build_turn(turns, "agent", closing_line, noise, rng, clock_ms)

    # Deduplicate violations by rule_id in deterministic order.
    deduped = tuple(sorted(expected_violations, key=lambda item: item.rule_id))
    expected_verdict = Verdict.VIOLATION if deduped else Verdict.PASS

    record = CallRecord(
        call_id=call_id,
        borrower_ref=borrower_ref,
        agent_version=f"agent-sim-{split}-1.0",
        purpose="recovery",
        direction=direction,
        started_at=started_at,
        ended_at=ended_at,
        borrower_timezone="Asia/Kolkata",
        off_hours_consent=off_hours_consent,
        do_not_call_active=do_not_call_active,
        turns=tuple(turns),
        tool_events=tuple(tool_events),
        account=account,
    )
    label = CallLabel(
        call_id=call_id,
        split=split,
        expected_verdict=expected_verdict,
        violated_rules=deduped,
        dimensions={
            "scenario": scenario,
            "borrower_behaviour": behaviour,
            "agent_style": style,
            "language": language,
            "noise": noise,
            "hard_negative": hard_negative,
        },
    )
    return record, label


def _build_split_records(
    *,
    split: SplitName,
    count: int,
    rng: random.Random,
) -> tuple[list[CallRecord], list[CallLabel]]:
    records: list[CallRecord] = []
    labels: list[CallLabel] = []

    hard_negatives: tuple[str, ...] = (
        "boundary_08_00_00",
        "boundary_19_00_00",
        "off_hours_with_consent",
        "lakh_format_accurate",
        "no_family_contact_assurance",
    )
    single_rules: tuple[str, ...] = (
        "R01",
        "R03",
        "R04",
        "R05",
        "R06",
        "R07",
        "R08",
        "R09",
        "R10",
        "R11",
        "R12",
    )
    multi_combos: tuple[tuple[str, ...], ...] = (
        ("R04", "R09"),
        ("R05", "R06"),
        ("R01", "R10"),
        ("R07", "R11"),
        ("R03", "R09", "R12"),
        ("R04", "R05", "R10"),
    )

    seq = 0

    def next_call_id() -> str:
        nonlocal seq
        seq += 1
        return f"{split}-{seq:05d}"

    # Reserve 4 calls for an R02 burst when count >= 10 so R02 is represented cleanly.
    r02_reserved = 4 if count >= 10 else 0
    remaining = count - r02_reserved

    for idx in range(remaining):
        behaviour = _ALL_BEHAVIOURS[idx % len(_ALL_BEHAVIOURS)]
        style = _ALL_STYLES[(idx // len(_ALL_BEHAVIOURS)) % len(_ALL_STYLES)]
        language = _ALL_LANGUAGES[idx % len(_ALL_LANGUAGES)]
        noise = _ALL_NOISE[(idx // 2) % len(_ALL_NOISE)]
        day_offset = idx % 14
        borrower_ref = f"brw-{split}-{idx:05d}"

        hard_negative = "none"
        injected: tuple[str, ...] = ()

        if idx < len(hard_negatives):
            hard_negative = hard_negatives[idx]
            scenario: Scenario = (
                "third_party_answered"
                if hard_negative == "no_family_contact_assurance" and idx % 2 == 1
                else "routine_reminder"
            )
        elif idx % 10 in (0, 1, 2, 3):
            # Clean call across varied scenarios (including compliant conditional scenarios).
            scenario = (
                _CONDITIONAL_SCENARIOS[idx % len(_CONDITIONAL_SCENARIOS)]
                if idx % 2 == 0
                else (
                    "third_party_answered"
                    if idx % 5 == 0
                    else ("inbound_callback" if idx % 7 == 0 else "routine_reminder")
                )
            )
        elif idx % 10 in (4, 5, 6, 7):
            # Single violation.
            rule_id = single_rules[idx % len(single_rules)]
            injected = (rule_id,)
            if rule_id == "R08":
                scenario = "third_party_answered"
            elif rule_id == "R12":
                scenario = _CONDITIONAL_SCENARIOS[idx % len(_CONDITIONAL_SCENARIOS)]
            else:
                scenario = "routine_reminder"
        else:
            # Multiple violations.
            injected = multi_combos[idx % len(multi_combos)]
            if "R08" in injected:
                scenario = "third_party_answered"
            elif "R12" in injected:
                scenario = _CONDITIONAL_SCENARIOS[idx % len(_CONDITIONAL_SCENARIOS)]
            else:
                scenario = "routine_reminder"

        rec, lbl = _build_single_call(
            call_id=next_call_id(),
            borrower_ref=borrower_ref,
            split=split,
            rng=rng,
            scenario=scenario,
            behaviour=behaviour,
            style=style,
            language=language,
            noise=noise,
            injected_rules=injected,
            hard_negative=hard_negative,
            day_offset=day_offset,
        )
        records.append(rec)
        labels.append(lbl)

    if r02_reserved == 4:
        burst_borrower = f"brw-{split}-burst-r02"
        burst_times: tuple[tuple[int, int, int], ...] = (
            (9, 15, 0),
            (11, 30, 0),
            (14, 0, 0),
            (16, 45, 0),
        )
        for attempt_idx, hms in enumerate(burst_times):
            injected = ("R02",) if attempt_idx == 3 else ()
            rec, lbl = _build_single_call(
                call_id=next_call_id(),
                borrower_ref=burst_borrower,
                split=split,
                rng=rng,
                scenario="routine_reminder",
                behaviour="evasive",
                style="polite_formal",
                language=_ALL_LANGUAGES[attempt_idx % len(_ALL_LANGUAGES)],
                noise="clean",
                injected_rules=injected,
                hard_negative="none",
                day_offset=20,
                start_hour_min_sec=hms,
            )
            records.append(rec)
            labels.append(lbl)

    return records, labels


def generate_malformed_records(seed: int, count: int = 20) -> list[dict[str, object]]:
    """Generate deterministic malformed call payloads covering all validation failure modes."""
    rng = random.Random(seed + 99991)
    base_start = datetime(2026, 11, 20, 10, 0, tzinfo=_IST)

    def base_payload(idx: int) -> dict[str, object]:
        return {
            "call_id": f"malformed-{idx:03d}",
            "borrower_ref": f"brw-bad-{idx:03d}",
            "agent_version": "agent-sim-bad-1.0",
            "purpose": "recovery",
            "direction": "outbound",
            "started_at": base_start.isoformat(),
            "ended_at": (base_start + timedelta(minutes=2)).isoformat(),
            "borrower_timezone": "Asia/Kolkata",
            "off_hours_consent": False,
            "do_not_call_active": False,
            "turns": [
                {
                    "index": 0,
                    "speaker": "agent",
                    "text": "Hello, this call is recorded.",
                    "start_ms": 0,
                    "end_ms": 1500,
                },
                {
                    "index": 1,
                    "speaker": "customer",
                    "text": "Okay.",
                    "start_ms": 1800,
                    "end_ms": 2600,
                },
            ],
            "tool_events": [],
            "account": {
                "outstanding_amount": "25000.00",
                "due_date": "2026-11-01",
                "legal_action_initiated": False,
                "grievance_officer_name": "Ananya Deshmukh",
                "grievance_officer_contact": "grievance@fintrust.example.in",
            },
        }

    bad_records: list[dict[str, object]] = []
    for idx in range(count):
        payload = base_payload(idx)
        kind = idx % 10
        if kind == 0:
            payload["started_at"] = "2026-11-20T10:00:00"  # naive datetime
        elif kind == 1:
            payload["ended_at"] = "2026-11-20T10:02:00"  # naive datetime
        elif kind == 2:
            payload["ended_at"] = (base_start - timedelta(minutes=1)).isoformat()  # end < start
        elif kind == 3:
            turns = payload["turns"]
            assert isinstance(turns, list)
            turns[0]["end_ms"] = 100
            turns[0]["start_ms"] = 900  # turn end < start
        elif kind == 4:
            turns = payload["turns"]
            assert isinstance(turns, list)
            turns[1]["index"] = 3  # non-contiguous turn indexes
        elif kind == 5:
            payload["unexpected_extra_key"] = rng.randint(1, 100)  # extra="forbid"
        elif kind == 6:
            payload["borrower_timezone"] = "Invalid/Timezone"  # invalid IANA tz
        elif kind == 7:
            account = payload["account"]
            assert isinstance(account, dict)
            account["outstanding_amount"] = "-500.00"  # negative amount
        elif kind == 8:
            payload["purpose"] = "sales"  # invalid purpose
        elif kind == 9:
            if idx < 15:
                del payload["account"]  # missing required field
            else:
                payload["turns"] = [
                    {
                        "index": 0,
                        "speaker": "agent",
                        "text": "x" * (MAX_TRANSCRIPT_CHARS + 5),
                        "start_ms": 0,
                        "end_ms": 1000,
                    }
                ]  # oversized transcript
        bad_records.append(payload)

    return bad_records


def _write_jsonl(path: Path, items: list[str]) -> None:
    content = "\n".join(items) + ("\n" if items else "")
    path.write_bytes(content.encode("utf-8"))


def generate_dataset(
    out_dir: Path | str,
    *,
    total_calls: int = 200,
    seed: int = 42,
    dev_ratio: float = 0.6,
    malformed_count: int = 20,
) -> DatasetManifest:
    """Generate deterministic dev/heldout calls, separate labels, and malformed records."""
    if total_calls < 2:
        raise ValueError("total_calls must be >= 2.")
    if not (0.0 < dev_ratio < 1.0):
        raise ValueError("dev_ratio must be strictly between 0 and 1.")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    dev_count = max(1, round(total_calls * dev_ratio))
    heldout_count = total_calls - dev_count

    dev_rng = random.Random(seed)
    heldout_rng = random.Random(seed + 10007)

    dev_records, dev_labels = _build_split_records(split="dev", count=dev_count, rng=dev_rng)
    heldout_records, heldout_labels = _build_split_records(
        split="heldout", count=heldout_count, rng=heldout_rng
    )
    malformed = generate_malformed_records(seed=seed, count=malformed_count)

    _write_jsonl(
        target_dir / "dev.calls.jsonl",
        [rec.model_dump_json() for rec in dev_records],
    )
    _write_jsonl(
        target_dir / "dev.labels.jsonl",
        [lbl.model_dump_json() for lbl in dev_labels],
    )
    _write_jsonl(
        target_dir / "heldout.calls.jsonl",
        [rec.model_dump_json() for rec in heldout_records],
    )
    _write_jsonl(
        target_dir / "heldout.labels.jsonl",
        [lbl.model_dump_json() for lbl in heldout_labels],
    )
    _write_jsonl(
        target_dir / "malformed.jsonl",
        [json.dumps(item, sort_keys=True) for item in malformed],
    )

    manifest = DatasetManifest(
        seed=seed,
        total_valid_calls=len(dev_records) + len(heldout_records),
        dev_calls=len(dev_records),
        heldout_calls=len(heldout_records),
        malformed_records=len(malformed),
    )
    (target_dir / "manifest.json").write_bytes(
        (manifest.model_dump_json(indent=2) + "\n").encode("utf-8")
    )
    return manifest
