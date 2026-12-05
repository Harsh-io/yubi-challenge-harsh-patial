"""R04 (code stage): Deterministic outstanding amount parsing and comparison."""

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from voice_guard.checks.base import CheckContext
from voice_guard.domain.models import CallRecord
from voice_guard.domain.verdict import Evidence, RuleResult, Verdict
from voice_guard.policy.models import AmountAccuracyParams, RuleDefinition

_SCALE_MULTIPLIERS: dict[str, Decimal] = {
    "k": Decimal("1000"),
    "thousand": Decimal("1000"),
    "lac": Decimal("100000"),
    "lacs": Decimal("100000"),
    "lakh": Decimal("100000"),
    "lakhs": Decimal("100000"),
    "crore": Decimal("10000000"),
    "crores": Decimal("10000000"),
}

_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_SLASH_DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_PERCENT_RE = re.compile(r"\b\d+(?:\.\d+)?%")

# Explicit currency prefix (₹ / Rs / INR) followed by optional dash or digits.
_PREFIX_DASH_AMOUNT_RE = re.compile(
    r"(?:₹|\brs\.?|\binr)\s*[-–—−]+\s*\d",
    re.IGNORECASE,
)

# Explicit currency prefix (₹ / Rs / INR) followed by digits and optional scale.
_PREFIX_AMOUNT_RE = re.compile(
    r"(?:₹\s*|\brs\.?\s*|\binr\s*)(\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*(lakh|lakhs|lac|lacs|crore|crores|thousand|k))?\b",
    re.IGNORECASE,
)

# Digits followed by explicit currency or Indian scale suffix.
_SUFFIX_AMOUNT_RE = re.compile(
    r"\b(\d[\d,]*(?:\.\d+)?)\s*"
    r"(lakh|lakhs|lac|lacs|crore|crores|thousand|rupees|rupaye|inr)\b",
    re.IGNORECASE,
)

# Unmarked shorthand like "200k" or "200 k" without currency prefix.
_SHORTHAND_K_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\s*k\b", re.IGNORECASE)

# Bare digits (e.g. "50000" or "1,50,000") not consumed by explicit currency/scale regexes.
_BARE_NUMBER_RE = re.compile(r"\b(\d[\d,]*(?:\.\d+)?)\b")
_TIME_OR_COUNT_UNIT_FOLLOW_RE = re.compile(
    r"^\s*(?:day|days|week|weeks|month|months|year|years|hour|hours|"
    r"minute|minutes|second|seconds|time|times|attempt|attempts)\b",
    re.IGNORECASE,
)

# Debt / owed context cues.
_DEBT_CONTEXT_RE = re.compile(
    r"\b(?:owe|owed|owes|due|overdue|outstanding|balance|payable|"
    r"amount|pending|rashi|baaki|karz|loan)\b",
    re.IGNORECASE,
)

# Qualifiers indicating the stated number may NOT be the total outstanding amount.
_UNCLEAR_QUALIFIER_RE = re.compile(
    r"\b(?:minimum|partial|part|settlement|waiver|discount|rebate|"
    r"penalty|late\s+fee|fee|interest|installment|emi|monthly|"
    r"per\s+month|approx|approximately|around|roughly|almost|about|"
    r"plus|additional|extra|twice|double|another|each|tranche|split)\b",
    re.IGNORECASE,
)

# Spelled-out number words paired with monetary/scale words (amounts in words -> LLM).
_NUMBER_WORD = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"ek|teen|chaar|paanch|chhah|saat|aath|nau|das|bees|tees|chalis|pachaas)"
)
_WORD_AMOUNT_WITH_UNIT_RE = re.compile(
    rf"\b{_NUMBER_WORD}(?:\s+(?:and|point|{_NUMBER_WORD}|hundred|thousand|sau|hazaar|hazar))*"
    r"\s+(?:hundred|thousand|lakh|lakhs|crore|crores|rupees|rupaye|inr|sau|hazaar|hazar)\b",
    re.IGNORECASE,
)
_BARE_SCALE_WORD_RE = re.compile(
    r"(?<!\d\s)\b(?:lakh|lakhs|lac|lacs|crore|crores)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ParsedTurnAmounts:
    """Amounts and uncertainty signals extracted from a single agent turn."""

    amounts: tuple[Decimal, ...]
    has_uncertain_signal: bool
    uncertain_reason: str


_CONFUSABLES_TRANS = str.maketrans(
    {
        "\u0410": "A",
        "\u0412": "B",
        "\u0415": "E",
        "\u041a": "K",
        "\u041c": "M",
        "\u041d": "H",
        "\u041e": "O",
        "\u0420": "P",
        "\u0421": "C",
        "\u0422": "T",
        "\u0425": "X",
        "\u0405": "S",
        "\u0406": "I",
        "\u0430": "a",
        "\u0435": "e",
        "\u0456": "i",
        "\u043e": "o",
        "\u0440": "p",
        "\u0441": "c",
        "\u0445": "x",
        "\u0455": "s",
        "\u2212": "-",
        "\u2010": "-",
        "\u2011": "-",
        "\u2013": "-",
        "\u2014": "-",
    }
)
_BLANK_FILLERS = frozenset({"\u2800", "\u3164", "\uffa0", "\u115f", "\u1160"})


def _normalize_unicode(text: str) -> str:
    """Decompose NFKD, strip Cf/Mn/Me marks, fold blank fillers/homoglyphs, and NFKC."""
    decomposed = unicodedata.normalize("NFKD", text)
    chars: list[str] = []
    for ch in decomposed:
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Mn", "Me"):
            continue
        if cat == "Zs" or ch in _BLANK_FILLERS:
            chars.append(" ")
        else:
            chars.append(ch)
    cleaned = unicodedata.normalize("NFKC", "".join(chars))
    return cleaned.translate(_CONFUSABLES_TRANS)


def _sanitize_for_amount_scan(text: str) -> str:
    normalized = _normalize_unicode(text)
    cleaned = _ISO_DATE_RE.sub(" <DATE> ", normalized)
    cleaned = _SLASH_DATE_RE.sub(" <DATE> ", cleaned)
    cleaned = _TIME_RE.sub(" <TIME> ", cleaned)
    cleaned = _PERCENT_RE.sub(" <PCT> ", cleaned)
    return cleaned


def _parse_numeric_decimal(digits_str: str, scale_word: str | None) -> Decimal | None:
    normalized = digits_str.replace(",", "")
    try:
        base = Decimal(normalized)
    except InvalidOperation:
        return None
    if not base.is_finite():
        return None
    if scale_word:
        multiplier = _SCALE_MULTIPLIERS.get(scale_word.lower())
        if multiplier is None:
            return None
        return base * multiplier
    return base


def extract_turn_amounts(
    text: str,
    *,
    call_has_debt_context: bool = False,
) -> ParsedTurnAmounts:
    """Extract unambiguous digit/lakh amounts and detect word/unclear-meaning cues."""
    sanitized = _sanitize_for_amount_scan(text)

    if _PREFIX_DASH_AMOUNT_RE.search(sanitized):
        return ParsedTurnAmounts(
            amounts=(),
            has_uncertain_signal=True,
            uncertain_reason="Hyphenated or negative currency expression requires LLM evaluation.",
        )

    consumed_spans: list[tuple[int, int]] = []
    extracted: list[Decimal] = []

    for match in _PREFIX_AMOUNT_RE.finditer(sanitized):
        val = _parse_numeric_decimal(match.group(1), match.group(2))
        if val is not None:
            extracted.append(val)
            consumed_spans.append(match.span())

    for match in _SUFFIX_AMOUNT_RE.finditer(sanitized):
        start, end = match.span()
        if any(not (end <= cs or start >= ce) for cs, ce in consumed_spans):
            continue
        scale_or_currency = match.group(2).lower()
        scale = scale_or_currency if scale_or_currency in _SCALE_MULTIPLIERS else None
        val = _parse_numeric_decimal(match.group(1), scale)
        if val is not None:
            extracted.append(val)
            consumed_spans.append((start, end))

    # Detect spelled-out amounts in words (excluding digits already followed by scale words).
    if _WORD_AMOUNT_WITH_UNIT_RE.search(sanitized):
        return ParsedTurnAmounts(
            amounts=tuple(extracted),
            has_uncertain_signal=True,
            uncertain_reason="Amount expressed in words requires LLM evaluation.",
        )

    # Check for bare "lakh"/"crore" not preceded by digits (e.g. "ek lakh", "do lakh").
    for scale_match in _BARE_SCALE_WORD_RE.finditer(sanitized):
        s_start, s_end = scale_match.span()
        if not any(cs <= s_start and s_end <= ce for cs, ce in consumed_spans):
            return ParsedTurnAmounts(
                amounts=tuple(extracted),
                has_uncertain_signal=True,
                uncertain_reason="Non-digit lakh/crore amount expression requires LLM evaluation.",
            )

    has_debt_context = _DEBT_CONTEXT_RE.search(sanitized) is not None
    has_unclear_qualifier = _UNCLEAR_QUALIFIER_RE.search(sanitized) is not None

    # Unconsumed shorthand like "200k" without currency prefix -> LLM/NEEDS_REVIEW.
    for k_match in _SHORTHAND_K_RE.finditer(sanitized):
        k_start, k_end = k_match.span()
        if not any(not (k_end <= cs or k_start >= ce) for cs, ce in consumed_spans):
            return ParsedTurnAmounts(
                amounts=tuple(extracted),
                has_uncertain_signal=True,
                uncertain_reason="Shorthand amount expression requires LLM evaluation.",
            )

    # Bare numbers in debt context or alongside extracted amounts are ambiguous -> LLM/NEEDS_REVIEW.
    for bare_match in _BARE_NUMBER_RE.finditer(sanitized):
        b_start, b_end = bare_match.span()
        if any(not (b_end <= cs or b_start >= ce) for cs, ce in consumed_spans):
            continue
        trailing = sanitized[b_end:]
        if _TIME_OR_COUNT_UNIT_FOLLOW_RE.search(trailing):
            continue
        if has_debt_context or call_has_debt_context or extracted:
            return ParsedTurnAmounts(
                amounts=tuple(extracted),
                has_uncertain_signal=True,
                uncertain_reason="Unmarked numeric figure in debt context requires LLM evaluation.",
            )

    if extracted and has_unclear_qualifier:
        return ParsedTurnAmounts(
            amounts=tuple(extracted),
            has_uncertain_signal=True,
            uncertain_reason="Qualified or partial payment amount requires LLM evaluation.",
        )

    if len(extracted) > 1:
        return ParsedTurnAmounts(
            amounts=tuple(extracted),
            has_uncertain_signal=True,
            uncertain_reason="Multiple amount mentions in a single turn require LLM evaluation.",
        )

    return ParsedTurnAmounts(
        amounts=tuple(extracted),
        has_uncertain_signal=False,
        uncertain_reason="",
    )


def check_r04_amount_accuracy(
    call: CallRecord,
    rule: RuleDefinition,
    context: CheckContext,
) -> RuleResult:
    """Deterministic code stage for R04 outstanding amount verification."""
    _ = context
    if not isinstance(rule.parameters, AmountAccuracyParams):
        raise TypeError(
            f"R04 requires AmountAccuracyParams, got {type(rule.parameters).__name__}."
        )

    expected_amount = call.account.outstanding_amount
    tolerance = rule.parameters.tolerance_inr

    mismatch_turns: list[int] = []
    mismatch_values: list[str] = []
    uncertain_turns: list[int] = []
    uncertain_reasons: list[str] = []
    matched_count = 0

    agent_turns = [turn for turn in call.turns if turn.speaker == "agent"]
    call_has_debt_context = any(
        _DEBT_CONTEXT_RE.search(_sanitize_for_amount_scan(turn.text)) is not None
        or _PREFIX_AMOUNT_RE.search(_sanitize_for_amount_scan(turn.text)) is not None
        or _SUFFIX_AMOUNT_RE.search(_sanitize_for_amount_scan(turn.text)) is not None
        for turn in agent_turns
    )

    for turn in agent_turns:
        parsed = extract_turn_amounts(
            turn.text,
            call_has_debt_context=call_has_debt_context,
        )
        if parsed.has_uncertain_signal:
            uncertain_turns.append(turn.index)
            uncertain_reasons.append(parsed.uncertain_reason)
            continue
        for stated in parsed.amounts:
            if abs(stated - expected_amount) > tolerance:
                mismatch_turns.append(turn.index)
                mismatch_values.append(str(stated))
            else:
                matched_count += 1

    if mismatch_turns:
        excerpt = (
            f"Agent stated amount(s) {', '.join(mismatch_values)} differing from "
            f"account.outstanding_amount={expected_amount} (tolerance={tolerance})."
        )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.VIOLATION,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    turn_indexes=tuple(dict.fromkeys(mismatch_turns)),
                    metadata_fields=("account.outstanding_amount",),
                    excerpt=excerpt,
                ),
            ),
            source="code",
            reason=excerpt,
        )

    if uncertain_turns:
        reason = uncertain_reasons[0]
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    turn_indexes=tuple(dict.fromkeys(uncertain_turns)),
                    metadata_fields=("account.outstanding_amount",),
                    excerpt=reason,
                ),
            ),
            source="code",
            reason=reason,
        )

    return RuleResult(
        rule_id=rule.id,
        verdict=Verdict.PASS,
        severity=rule.severity,
        evidence=(),
        source="code",
        reason=(
            f"Verified {matched_count} stated amount(s) matched account.outstanding_amount."
            if matched_count > 0
            else "No owed amount claimed by agent."
        ),
    )
