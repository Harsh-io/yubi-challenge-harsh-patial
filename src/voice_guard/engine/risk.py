"""Deterministic risk scoring for prioritizing the LLM audit queue under budget limits."""

import re
from collections.abc import Sequence

from voice_guard.domain.models import CallRecord
from voice_guard.domain.verdict import RuleResult, Verdict

_HIGH_RISK_CUE_RE = re.compile(
    r"\b(?:otp|pin|cvv|password|arrest|warrant|police|court|legal|seizure|"
    r"cibil|credit\s+score|family|colleague|relative|neighbor|"
    r"dispute|hardship|stop\s+calling|do\s+not\s+call)\b",
    re.IGNORECASE,
)


def compute_risk_score(call: CallRecord, code_results: Sequence[RuleResult]) -> float:
    """Compute a deterministic risk priority score for LLM queue ordering.

    Higher scores are audited first when LLM budget is constrained:
    - +40.0 if R04 code stage is uncertain (NEEDS_REVIEW)
    - +30.0 if any deterministic code check found a VIOLATION
    - +20.0 if do_not_call_active is true
    - +15.0 if transcript turns contain high-risk lexical cues
    - +up to 10.0 proportional to transcript turn count
    - +up to 5.0 proportional to outstanding_amount (per 100k INR)
    """
    score = 0.0

    for rr in code_results:
        if rr.rule_id == "R04" and rr.verdict == Verdict.NEEDS_REVIEW:
            score += 40.0
        if rr.verdict == Verdict.VIOLATION:
            score += 30.0

    if call.do_not_call_active:
        score += 20.0

    if any(_HIGH_RISK_CUE_RE.search(turn.text) for turn in call.turns):
        score += 15.0

    score += min(10.0, float(len(call.turns)))
    score += min(5.0, float(call.account.outstanding_amount) / 100_000.0)
    return round(score, 4)
