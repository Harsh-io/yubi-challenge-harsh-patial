"""Check protocol, execution context, attempt history interface, and fail-closed runner."""

import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from voice_guard.domain.models import CallRecord, compute_call_hash
from voice_guard.domain.verdict import RuleResult, Verdict
from voice_guard.policy.models import RuleDefinition

logger = logging.getLogger("voice_guard.checks")

_DIGIT_SEQUENCE_RE = re.compile(r"\b\d{6,18}\b")


def mask_sensitive_text(text: str) -> str:
    """Mask long digit sequences (phone/account numbers) before logging."""

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        return f"{'*' * (len(raw) - 4)}{raw[-4:]}"

    return _DIGIT_SEQUENCE_RE.sub(_replace, text)


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """Minimal immutable attempt metadata used by frequency checks."""

    call_id: str
    borrower_ref: str
    started_at: datetime
    input_hash: str = ""


class AttemptHistoryRepository(Protocol):
    """Read-only repository providing call attempt history for a borrower."""

    def list_attempts(self, borrower_ref: str) -> Sequence[AttemptRecord]:
        """Return known call attempts for the given borrower_ref."""
        ...


class InMemoryAttemptRepository:
    """Deterministic in-memory AttemptHistoryRepository for batches and tests."""

    def __init__(self, attempts: Iterable[AttemptRecord] = ()) -> None:
        by_borrower: dict[str, dict[tuple[str, str, str], AttemptRecord]] = {}
        for attempt in attempts:
            bucket = by_borrower.setdefault(attempt.borrower_ref, {})
            key = (attempt.call_id, attempt.started_at.isoformat(), attempt.input_hash)
            bucket[key] = attempt
        self._by_borrower: dict[str, tuple[AttemptRecord, ...]] = {
            borrower_ref: tuple(bucket.values())
            for borrower_ref, bucket in by_borrower.items()
        }

    @classmethod
    def from_calls(
        cls,
        calls: Iterable[CallRecord],
        prior_attempts: Iterable[AttemptRecord] = (),
    ) -> "InMemoryAttemptRepository":
        """Preload history from prior attempts plus a whole input batch."""
        combined: list[AttemptRecord] = list(prior_attempts)
        for call in calls:
            combined.append(
                AttemptRecord(
                    call_id=call.call_id,
                    borrower_ref=call.borrower_ref,
                    started_at=call.started_at,
                    input_hash=compute_call_hash(call),
                )
            )
        return cls(combined)

    def list_attempts(self, borrower_ref: str) -> Sequence[AttemptRecord]:
        """Return preloaded attempts for borrower_ref."""
        return self._by_borrower.get(borrower_ref, ())


@dataclass(frozen=True, slots=True)
class CheckContext:
    """Injected read-only dependencies for deterministic check execution."""

    attempt_repo: AttemptHistoryRepository = field(default_factory=InMemoryAttemptRepository)


class Check(Protocol):
    """Protocol implemented by all deterministic check functions."""

    def __call__(
        self,
        call: CallRecord,
        rule: RuleDefinition,
        context: CheckContext,
        /,
    ) -> RuleResult:
        """Evaluate a rule against a single call and return a RuleResult."""
        ...


def run_check_safely(
    check: Check,
    call: CallRecord,
    rule: RuleDefinition,
    context: CheckContext,
) -> RuleResult:
    """Execute a check and convert any unexpected exception into NEEDS_REVIEW (I1)."""
    try:
        return check(call, rule, context)
    except Exception as exc:
        masked_err = mask_sensitive_text(str(exc))
        logger.exception(
            "Check %s failed on call_id=%s: %s: %s",
            rule.id,
            mask_sensitive_text(call.call_id),
            type(exc).__name__,
            masked_err,
        )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(),
            source="code",
            reason=f"Check execution error ({type(exc).__name__}): {masked_err or 'unknown error'}",
        )
