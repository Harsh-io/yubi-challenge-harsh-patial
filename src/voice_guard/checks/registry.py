"""Rule registry for deterministic code checks."""

from collections.abc import Mapping

from voice_guard.checks.base import Check, CheckContext, run_check_safely
from voice_guard.checks.r01_window import check_r01_calling_window
from voice_guard.checks.r02_frequency import check_r02_attempt_frequency
from voice_guard.checks.r03_dnc import check_r03_do_not_call
from voice_guard.checks.r04_amount import check_r04_amount_accuracy
from voice_guard.domain.models import CallRecord
from voice_guard.domain.verdict import RuleResult
from voice_guard.policy.models import Policy

CODE_CHECK_REGISTRY: Mapping[str, Check] = {
    "R01": check_r01_calling_window,
    "R02": check_r02_attempt_frequency,
    "R03": check_r03_do_not_call,
    "R04": check_r04_amount_accuracy,
}


def get_code_check(rule_id: str) -> Check | None:
    """Return the registered deterministic check function for rule_id, if any."""
    return CODE_CHECK_REGISTRY.get(rule_id)


def run_registered_code_checks(
    call: CallRecord,
    policy: Policy,
    context: CheckContext,
    *,
    registry: Mapping[str, Check] = CODE_CHECK_REGISTRY,
) -> tuple[RuleResult, ...]:
    """Run all enabled registered code/hybrid checks safely for a single call."""
    results: list[RuleResult] = []
    for rule in policy.rules:
        if not rule.enabled:
            continue
        check = registry.get(rule.id)
        if check is None:
            continue
        results.append(run_check_safely(check, call, rule, context))
    return tuple(results)
