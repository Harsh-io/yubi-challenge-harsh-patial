"""R02: Borrower contact attempt frequency check."""

from datetime import timedelta
from zoneinfo import ZoneInfo

from voice_guard.checks.base import AttemptRecord, CheckContext
from voice_guard.domain.models import CallRecord, compute_call_hash
from voice_guard.domain.verdict import Evidence, RuleResult, Verdict
from voice_guard.policy.models import AttemptFrequencyParams, RuleDefinition


def check_r02_attempt_frequency(
    call: CallRecord,
    rule: RuleDefinition,
    context: CheckContext,
) -> RuleResult:
    """Count attempts at or before call.started_at per local day and rolling 7 days."""
    if not isinstance(rule.parameters, AttemptFrequencyParams):
        raise TypeError(
            f"R02 requires AttemptFrequencyParams, got {type(rule.parameters).__name__}."
        )

    raw_attempts = context.attempt_repo.list_attempts(call.borrower_ref)
    current_hash = compute_call_hash(call)

    # Deduplicate by (call_id, started_at, input_hash) so true retries are idempotent
    # while reused call_ids with distinct timestamps or payloads remain distinct attempts.
    has_hashed_keys = {
        (attempt.call_id, attempt.started_at.isoformat())
        for attempt in raw_attempts
        if attempt.borrower_ref == call.borrower_ref and attempt.input_hash != ""
    }
    has_hashed_keys.add((call.call_id, call.started_at.isoformat()))

    by_key: dict[tuple[str, str, str], AttemptRecord] = {}
    for attempt in raw_attempts:
        if attempt.borrower_ref != call.borrower_ref:
            continue
        if attempt.started_at.tzinfo is None or attempt.started_at.utcoffset() is None:
            raise ValueError(f"Attempt {attempt.call_id!r} has naive started_at datetime.")
        if (
            attempt.input_hash == ""
            and (attempt.call_id, attempt.started_at.isoformat()) in has_hashed_keys
        ):
            continue
        key = (attempt.call_id, attempt.started_at.isoformat(), attempt.input_hash)
        by_key[key] = attempt

    by_key[(call.call_id, call.started_at.isoformat(), current_hash)] = AttemptRecord(
        call_id=call.call_id,
        borrower_ref=call.borrower_ref,
        started_at=call.started_at,
        input_hash=current_hash,
    )

    # Count only attempts at or before this call's started_at (deterministic tie-break).
    qualifying = [
        attempt
        for attempt in by_key.values()
        if (attempt.started_at < call.started_at)
        or (
            attempt.started_at == call.started_at
            and (attempt.call_id, attempt.input_hash) <= (call.call_id, current_hash)
        )
    ]

    tz = ZoneInfo(call.borrower_timezone)
    call_local_date = call.started_at.astimezone(tz).date()
    rolling_7d_cutoff = call.started_at - timedelta(days=7)

    day_count = sum(
        1 for attempt in qualifying if attempt.started_at.astimezone(tz).date() == call_local_date
    )
    seven_day_count = sum(
        1 for attempt in qualifying if attempt.started_at > rolling_7d_cutoff
    )

    max_day = rule.parameters.max_attempts_per_day
    max_7d = rule.parameters.max_attempts_per_7_days

    if day_count > max_day or seven_day_count > max_7d:
        excerpt = (
            f"Borrower attempts exceeded limits: local_day={day_count}/{max_day}, "
            f"rolling_7d={seven_day_count}/{max_7d}."
        )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.VIOLATION,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    metadata_fields=("borrower_ref", "started_at"),
                    excerpt=excerpt,
                ),
            ),
            source="code",
            reason=excerpt,
        )

    return RuleResult(
        rule_id=rule.id,
        verdict=Verdict.PASS,
        severity=rule.severity,
        evidence=(),
        source="code",
        reason=(
            f"Attempts within limits (local_day={day_count}/{max_day}, "
            f"rolling_7d={seven_day_count}/{max_7d})."
        ),
    )
