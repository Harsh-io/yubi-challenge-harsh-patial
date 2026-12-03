"""Property-based tests for aggregate() enforcing invariants I1, I2, I3, I7."""

import random
from typing import Literal

from hypothesis import given
from hypothesis import strategies as st

from voice_guard.domain import Evidence, RuleResult, RuleSeverity, Verdict, aggregate

RULE_IDS = st.text(min_size=1, max_size=12, alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-")
SOURCES: st.SearchStrategy[Literal["code", "llm"]] = st.sampled_from(["code", "llm"])
VERDICTS: st.SearchStrategy[Verdict] = st.sampled_from(
    [Verdict.PASS, Verdict.NEEDS_REVIEW, Verdict.VIOLATION]
)
SEVERITIES: st.SearchStrategy[RuleSeverity] = st.sampled_from(list(RuleSeverity))


@st.composite
def rule_result_strategy(draw: st.DrawFn, rule_id: str | None = None) -> RuleResult:
    rid = rule_id if rule_id is not None else draw(RULE_IDS)
    verdict = draw(VERDICTS)
    severity = draw(SEVERITIES)
    source = draw(SOURCES)
    evidence: tuple[Evidence, ...] = ()
    if verdict == Verdict.VIOLATION:
        evidence = (Evidence(rule_id=rid, turn_indexes=(0,), metadata_fields=("turns",)),)
    return RuleResult(
        rule_id=rid,
        verdict=verdict,
        severity=severity,
        evidence=evidence,
        source=source,
        reason="property test result",
    )


@given(
    enabled=st.lists(RULE_IDS, min_size=1, max_size=8, unique=True),
    missing_idx=st.integers(min_value=0, max_value=7),
)
def test_missing_enabled_rule_never_gives_pass(enabled: list[str], missing_idx: int) -> None:
    """Invariant I1: If any enabled rule is missing, aggregate never returns PASS."""
    drop = enabled[missing_idx % len(enabled)]
    results = [
        RuleResult(
            rule_id=rid,
            verdict=Verdict.PASS,
            severity=RuleSeverity.INFO,
            source="code",
            reason="ok",
        )
        for rid in enabled
        if rid != drop
    ]
    verdict = aggregate(results, enabled)
    assert verdict != Verdict.PASS
    assert verdict == Verdict.NEEDS_REVIEW


@given(
    enabled=st.lists(RULE_IDS, min_size=1, max_size=6, unique=True),
    extra_results=st.lists(rule_result_strategy(), min_size=1, max_size=6),
)
def test_adding_result_never_lowers_severity_once_all_rules_present(
    enabled: list[str],
    extra_results: list[RuleResult],
) -> None:
    """Invariant I3: Once all enabled rules are present, adding results never lowers severity."""
    base_results = [
        RuleResult(
            rule_id=rid,
            verdict=Verdict.PASS,
            severity=RuleSeverity.INFO,
            source="code",
            reason="ok",
        )
        for rid in enabled
    ]
    current = list(base_results)
    prev_verdict = aggregate(current, enabled)
    for extra in extra_results:
        current.append(extra)
        next_verdict = aggregate(current, enabled)
        assert next_verdict >= prev_verdict
        prev_verdict = next_verdict


@given(
    enabled=st.lists(RULE_IDS, min_size=1, max_size=6, unique=True),
    results=st.lists(rule_result_strategy(), min_size=0, max_size=10),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_aggregate_order_independent(
    enabled: list[str],
    results: list[RuleResult],
    seed: int,
) -> None:
    """Invariant I7: Shuffling rule_results or enabled_rule_ids does not change verdict."""
    rng = random.Random(seed)
    shuffled_results = list(results)
    shuffled_enabled = list(enabled)
    rng.shuffle(shuffled_results)
    rng.shuffle(shuffled_enabled)

    assert aggregate(results, enabled) == aggregate(shuffled_results, shuffled_enabled)


@given(
    rule_id=RULE_IDS,
    llm_verdict=st.sampled_from([Verdict.PASS, Verdict.NEEDS_REVIEW]),
)
def test_llm_cannot_downgrade_code_violation(rule_id: str, llm_verdict: Verdict) -> None:
    """Invariant I2: An LLM result never removes or downgrades a code VIOLATION."""
    code_violation = RuleResult(
        rule_id=rule_id,
        verdict=Verdict.VIOLATION,
        severity=RuleSeverity.CRITICAL,
        evidence=(Evidence(rule_id=rule_id, turn_indexes=(0,)),),
        source="code",
        reason="deterministic violation",
    )
    llm_result = RuleResult(
        rule_id=rule_id,
        verdict=llm_verdict,
        severity=RuleSeverity.INFO,
        source="llm",
        reason="llm thinks ok",
    )
    assert aggregate([code_violation, llm_result], [rule_id]) == Verdict.VIOLATION
    assert aggregate([llm_result, code_violation], [rule_id]) == Verdict.VIOLATION
