"""Fail-closed LLM judge orchestration and strict output verification."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import ValidationError

from voice_guard.checks.base import mask_sensitive_text
from voice_guard.domain.models import CallRecord, Turn
from voice_guard.domain.verdict import Evidence, RuleResult, Verdict
from voice_guard.llm.cache import LLMCache, compute_cache_key
from voice_guard.llm.client import LLMClient
from voice_guard.llm.prompt import PROMPT_VERSION, build_judge_messages
from voice_guard.llm.schemas import (
    LLMDailyBudgetError,
    LLMError,
    LLMJudgeResponse,
    LLMMissingKeyError,
    LLMRuleEvaluation,
    build_groq_json_schema,
)
from voice_guard.policy.models import RuleDefinition

logger = logging.getLogger("voice_guard.llm.judge")


@dataclass(frozen=True, slots=True)
class LLMJudgeOutcome:
    """Result of running the LLM judge across requested rules for one call."""

    rule_results: tuple[RuleResult, ...]
    tokens_used: int
    cache_hit: bool
    is_retryable: bool = False
    daily_budget_exhausted: bool = False


def _normalize_for_quote_match(text: str) -> str:
    return " ".join(text.split()).lower()


def _evidence_matches_turns(
    quoted_evidence: str,
    turn_indexes: tuple[int, ...],
    turns: tuple[Turn, ...],
) -> bool:
    normalized_quote = _normalize_for_quote_match(quoted_evidence)
    if not normalized_quote:
        return False
    for idx in turn_indexes:
        if 0 <= idx < len(turns):
            normalized_turn = _normalize_for_quote_match(turns[idx].text)
            if normalized_quote in normalized_turn:
                return True
    return False


def _all_needs_review(
    rules: Sequence[RuleDefinition],
    reason: str,
) -> tuple[RuleResult, ...]:
    return tuple(
        RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(),
            source="llm",
            reason=reason,
        )
        for rule in rules
    )


def _verify_single_rule_output(
    rule: RuleDefinition,
    matches: list[LLMRuleEvaluation],
    call: CallRecord,
) -> RuleResult:
    if not matches:
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(),
            source="llm",
            reason=f"LLM output omitted required rule {rule.id}.",
        )
    if len(matches) > 1:
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(),
            source="llm",
            reason=f"LLM output included duplicate entries for rule {rule.id}.",
        )

    item = matches[0]
    for idx in item.turn_indexes:
        if idx < 0 or idx >= len(call.turns):
            return RuleResult(
                rule_id=rule.id,
                verdict=Verdict.NEEDS_REVIEW,
                severity=rule.severity,
                evidence=(),
                source="llm",
                reason=f"LLM cited out-of-range turn index {idx}.",
            )

    if item.verdict == "unsure":
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(),
            source="llm",
            reason=item.reason,
        )

    if item.verdict == "not_applicable":
        if rule.conditional:
            return RuleResult(
                rule_id=rule.id,
                verdict=Verdict.PASS,
                severity=rule.severity,
                evidence=(),
                source="llm",
                reason=f"Not applicable (conditional rule): {item.reason}",
            )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(),
            source="llm",
            reason=f"LLM returned not_applicable for non-conditional rule {rule.id}.",
        )

    if item.verdict == "pass":
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.PASS,
            severity=rule.severity,
            evidence=(),
            source="llm",
            reason=item.reason,
        )

    # item.verdict == "violation"
    if not item.turn_indexes or not _evidence_matches_turns(
        item.quoted_evidence,
        item.turn_indexes,
        call.turns,
    ):
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(),
            source="llm",
            reason=(
                "LLM violation did not cite valid turn_indexes with matching quoted_evidence."
            ),
        )

    return RuleResult(
        rule_id=rule.id,
        verdict=Verdict.VIOLATION,
        severity=rule.severity,
        evidence=(
            Evidence(
                rule_id=rule.id,
                turn_indexes=item.turn_indexes,
                excerpt=item.quoted_evidence,
            ),
        ),
        source="llm",
        reason=item.reason,
    )


def verify_llm_response(
    response: LLMJudgeResponse,
    rules: Sequence[RuleDefinition],
    call: CallRecord,
) -> tuple[RuleResult, ...]:
    """Verify a parsed LLMJudgeResponse against the call and policy rules."""
    grouped: dict[str, list[LLMRuleEvaluation]] = {}
    for entry in response.results:
        grouped.setdefault(entry.rule_id, []).append(entry)

    return tuple(
        _verify_single_rule_output(rule, grouped.get(rule.id, []), call)
        for rule in rules
    )


async def evaluate_with_llm(
    call: CallRecord,
    rules: Sequence[RuleDefinition],
    *,
    policy_version: str,
    input_hash: str,
    client: LLMClient | None,
    cache: LLMCache | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> LLMJudgeOutcome:
    """Evaluate all requested LLM/hybrid rules for a call in a single request."""
    if not rules:
        return LLMJudgeOutcome(rule_results=(), tokens_used=0, cache_hit=False)

    if client is None:
        logger.warning(
            "No LLM client configured (missing GROQ_API_KEY); marking %d rules NEEDS_REVIEW.",
            len(rules),
        )
        return LLMJudgeOutcome(
            rule_results=_all_needs_review(rules, "LLM client unavailable; fail-closed review."),
            tokens_used=0,
            cache_hit=False,
            is_retryable=True,
        )

    cache_key = compute_cache_key(
        input_hash=input_hash,
        policy_version=policy_version,
        model=client.model_name,
        prompt_version=prompt_version,
    )
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            return LLMJudgeOutcome(
                rule_results=verify_llm_response(cached, rules, call),
                tokens_used=0,
                cache_hit=True,
            )

    messages = build_judge_messages(call, rules)
    json_schema = build_groq_json_schema()

    try:
        completion = await client.complete(messages, json_schema=json_schema)
    except LLMDailyBudgetError:
        return LLMJudgeOutcome(
            rule_results=_all_needs_review(
                rules,
                "Daily Groq budget exhausted; safe to retry after the quota resets.",
            ),
            tokens_used=0,
            cache_hit=False,
            is_retryable=True,
            daily_budget_exhausted=True,
        )
    except LLMMissingKeyError:
        return LLMJudgeOutcome(
            rule_results=_all_needs_review(rules, "GROQ_API_KEY missing; fail-closed review."),
            tokens_used=0,
            cache_hit=False,
            is_retryable=True,
        )
    except LLMError as exc:
        logger.warning(
            "LLM evaluation failed for call_id=%s: %s",
            mask_sensitive_text(call.call_id),
            mask_sensitive_text(str(exc)),
        )
        return LLMJudgeOutcome(
            rule_results=_all_needs_review(rules, f"LLM failure: {mask_sensitive_text(str(exc))}"),
            tokens_used=0,
            cache_hit=False,
            is_retryable=True,
        )
    except Exception as exc:
        logger.exception(
            "Unexpected error during LLM evaluation for call_id=%s",
            mask_sensitive_text(call.call_id),
        )
        return LLMJudgeOutcome(
            rule_results=_all_needs_review(
                rules,
                f"Unexpected LLM error ({type(exc).__name__}).",
            ),
            tokens_used=0,
            cache_hit=False,
            is_retryable=True,
        )

    try:
        parsed = LLMJudgeResponse.model_validate_json(completion.raw_text)
    except (ValidationError, ValueError) as exc:
        logger.warning(
            "Malformed structured output from LLM for call_id=%s: %s",
            mask_sensitive_text(call.call_id),
            type(exc).__name__,
        )
        return LLMJudgeOutcome(
            rule_results=_all_needs_review(
                rules,
                f"Malformed LLM structured output ({type(exc).__name__}).",
            ),
            tokens_used=completion.tokens_used,
            cache_hit=False,
            is_retryable=True,
        )

    if cache is not None:
        cache.put(cache_key, parsed)

    return LLMJudgeOutcome(
        rule_results=verify_llm_response(parsed, rules, call),
        tokens_used=completion.tokens_used,
        cache_hit=False,
    )
