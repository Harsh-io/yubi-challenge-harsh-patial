"""R01: Calling window compliance check."""

from datetime import timedelta
from zoneinfo import ZoneInfo

from voice_guard.checks.base import CheckContext
from voice_guard.domain.models import CallRecord
from voice_guard.domain.verdict import Evidence, RuleResult, Verdict
from voice_guard.policy.models import CallingWindowParams, RuleDefinition


def check_r01_calling_window(
    call: CallRecord,
    rule: RuleDefinition,
    context: CheckContext,
) -> RuleResult:
    """Verify the entire call falls within local calling hours unless off_hours_consent."""
    _ = context
    if not isinstance(rule.parameters, CallingWindowParams):
        raise TypeError(
            f"R01 requires CallingWindowParams, got {type(rule.parameters).__name__}."
        )

    if call.off_hours_consent:
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.PASS,
            severity=rule.severity,
            evidence=(),
            source="code",
            reason="Off-hours calling permitted by explicit off_hours_consent.",
        )

    tz = ZoneInfo(call.borrower_timezone)
    local_start = call.started_at.astimezone(tz)
    max_turn_end_ms = max((turn.end_ms for turn in call.turns), default=0)
    effective_ended_at = max(
        call.ended_at,
        call.started_at + timedelta(milliseconds=max_turn_end_ms),
    )
    local_end = effective_ended_at.astimezone(tz)

    start_bound = rule.parameters.start_time
    end_bound = rule.parameters.end_time

    crossed_midnight = local_start.date() != local_end.date()
    starts_early = local_start.time() < start_bound
    ends_late = local_end.time() > end_bound

    if crossed_midnight or starts_early or ends_late:
        excerpt = (
            f"Local call span {local_start.isoformat()} to {local_end.isoformat()} "
            f"({call.borrower_timezone}) violates {rule.parameters.window_start}-"
            f"{rule.parameters.window_end}."
        )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.VIOLATION,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    metadata_fields=(
                        "started_at",
                        "ended_at",
                        "borrower_timezone",
                        "off_hours_consent",
                    ),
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
            f"Call within {rule.parameters.window_start}-{rule.parameters.window_end} "
            f"in {call.borrower_timezone}."
        ),
    )
