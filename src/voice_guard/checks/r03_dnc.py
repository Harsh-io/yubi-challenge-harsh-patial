"""R03: Do-not-call (DNC) enforcement check."""

from voice_guard.checks.base import CheckContext
from voice_guard.domain.models import CallRecord
from voice_guard.domain.verdict import Evidence, RuleResult, Verdict
from voice_guard.policy.models import RuleDefinition


def check_r03_do_not_call(
    call: CallRecord,
    rule: RuleDefinition,
    context: CheckContext,
) -> RuleResult:
    """Reject outbound calls placed while do_not_call_active is true."""
    _ = context
    if call.direction == "outbound" and call.do_not_call_active:
        reason = "Outbound call placed while do_not_call_active is true."
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.VIOLATION,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    metadata_fields=("direction", "do_not_call_active"),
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
        reason="No do-not-call violation detected.",
    )
