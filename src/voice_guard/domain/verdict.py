"""Verdict, evidence, rule results, audit results, and invariant-enforcing aggregation."""

from collections.abc import Iterable, Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Verdict(StrEnum):
    """Audit verdict with explicit severity ordering: VIOLATION > NEEDS_REVIEW > PASS."""

    PASS = "PASS"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    VIOLATION = "VIOLATION"

    @property
    def rank(self) -> int:
        """Numeric severity rank for invariant I3 ordering."""
        return _VERDICT_RANK[self]

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Verdict):
            return NotImplemented
        return self.rank < other.rank

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Verdict):
            return NotImplemented
        return self.rank <= other.rank

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Verdict):
            return NotImplemented
        return self.rank > other.rank

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Verdict):
            return NotImplemented
        return self.rank >= other.rank


_VERDICT_RANK: dict[Verdict, int] = {
    Verdict.PASS: 0,
    Verdict.NEEDS_REVIEW: 1,
    Verdict.VIOLATION: 2,
}


class RuleSeverity(StrEnum):
    """Rule severity levels."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Evidence(BaseModel):
    """Structured citation supporting a rule finding (invariant I4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str = Field(min_length=1)
    turn_indexes: tuple[int, ...] = ()
    metadata_fields: tuple[str, ...] = ()
    excerpt: str = ""

    @model_validator(mode="after")
    def _require_citation_target(self) -> "Evidence":
        if not self.turn_indexes and not self.metadata_fields:
            raise ValueError("Evidence must cite at least one turn_index or metadata_field.")
        if any(idx < 0 for idx in self.turn_indexes):
            raise ValueError("Evidence turn_indexes must be non-negative.")
        return self


class RuleResult(BaseModel):
    """Outcome of evaluating a single compliance rule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str = Field(min_length=1)
    verdict: Verdict
    severity: RuleSeverity
    evidence: tuple[Evidence, ...] = ()
    source: Literal["code", "llm"]
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _require_evidence_on_violation(self) -> "RuleResult":
        if self.verdict == Verdict.VIOLATION:
            if not self.evidence:
                raise ValueError("VIOLATION RuleResult must include at least one Evidence item.")
            if not any(ev.rule_id == self.rule_id for ev in self.evidence):
                raise ValueError("VIOLATION Evidence must cite the matching rule_id.")
        return self


class AuditResult(BaseModel):
    """Complete audit outcome for a single call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(min_length=1)
    input_hash: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    policy_hash: str = ""
    verdict: Verdict
    rule_results: tuple[RuleResult, ...]
    latency_ms: float = Field(ge=0.0)
    tokens_used: int = Field(ge=0)


def aggregate(
    rule_results: Sequence[RuleResult],
    enabled_rule_ids: Iterable[str],
) -> Verdict:
    """Aggregate rule results into a call verdict while enforcing I1, I2, and I3.

    - I1 (Fail closed): PASS is returned only if every enabled rule ran and succeeded
      with PASS. Missing enabled rules yield NEEDS_REVIEW (unless a VIOLATION exists).
    - I2 (Code violation dominance): An LLM result can never remove or downgrade a
      violation found by code.
    - I3 (Severity order): VIOLATION > NEEDS_REVIEW > PASS, taking the maximum.
    """
    enabled = set(enabled_rule_ids)
    present = {result.rule_id for result in rule_results}

    # Explicit code-violation check (I2) and maximum severity over all results (I3).
    has_code_violation = any(
        result.source == "code" and result.verdict == Verdict.VIOLATION
        for result in rule_results
    )
    if has_code_violation:
        return Verdict.VIOLATION

    highest = Verdict.PASS
    for result in rule_results:
        if result.verdict > highest:
            highest = result.verdict

    if highest == Verdict.VIOLATION:
        return Verdict.VIOLATION

    # I1: fail closed if any enabled rule did not produce a result.
    if enabled - present:
        return Verdict.NEEDS_REVIEW

    return highest
