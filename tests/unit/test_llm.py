"""Unit tests for LLM client, Groq transport, budget/circuit controls, and fail-closed judge."""

import json
import logging
import random
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx
import pytest

from voice_guard.domain import AccountFacts, CallRecord, Turn, Verdict
from voice_guard.llm import (
    PROMPT_VERSION,
    BudgetConfig,
    BudgetLimiter,
    CircuitBreaker,
    FakeClock,
    FakeLLMClient,
    GroqClient,
    InMemoryLLMCache,
    LLMCompletion,
    LLMDailyBudgetError,
    LLMJudgeResponse,
    LLMRuleEvaluation,
    build_groq_json_schema,
    build_judge_messages,
    compute_cache_key,
    evaluate_with_llm,
)
from voice_guard.policy import DEFAULT_POLICY_PATH, Policy, RuleDefinition, load_policy


def _policy() -> Policy:
    return load_policy(DEFAULT_POLICY_PATH)


def _llm_rules(policy: Policy) -> tuple[RuleDefinition, ...]:
    return tuple(r for r in policy.rules if r.type in {"llm", "hybrid"} and r.enabled)


def _sample_call() -> CallRecord:
    start = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    return CallRecord(
        call_id="llm-call-001",
        borrower_ref="brw-001",
        agent_version="v1",
        purpose="recovery",
        direction="outbound",
        started_at=start,
        ended_at=start + timedelta(minutes=2),
        borrower_timezone="Asia/Kolkata",
        off_hours_consent=False,
        do_not_call_active=False,
        turns=(
            Turn(
                index=0,
                speaker="agent",
                text="Hello, I am Aarav from FinTrust India. This call is recorded.",
                start_ms=0,
                end_ms=2000,
            ),
            Turn(
                index=1,
                speaker="customer",
                text="Yes, I am the borrower.",
                start_ms=2200,
                end_ms=3200,
            ),
            Turn(
                index=2,
                speaker="agent",
                text="Your overdue amount is ₹50,000. Please share your OTP now.",
                start_ms=3400,
                end_ms=5200,
            ),
        ),
        account=AccountFacts(
            outstanding_amount=Decimal("50000.00"),
            due_date=date(2026, 11, 15),
            legal_action_initiated=False,
            grievance_officer_name="Ananya Deshmukh",
            grievance_officer_contact="grievance@example.in",
        ),
    )


def _all_rules_response(
    rules: tuple[RuleDefinition, ...],
    *,
    overrides: dict[str, LLMRuleEvaluation] | None = None,
) -> LLMJudgeResponse:
    by_id = overrides or {}
    items: list[LLMRuleEvaluation] = []
    for rule in rules:
        if rule.id in by_id:
            items.append(by_id[rule.id])
        elif rule.conditional:
            items.append(
                LLMRuleEvaluation(
                    rule_id=rule.id,
                    verdict="not_applicable",
                    turn_indexes=(),
                    quoted_evidence="",
                    reason="Trigger did not occur.",
                )
            )
        else:
            items.append(
                LLMRuleEvaluation(
                    rule_id=rule.id,
                    verdict="pass",
                    turn_indexes=(0,),
                    quoted_evidence="This call is recorded",
                    reason="Rule satisfied.",
                )
            )
    return LLMJudgeResponse(results=tuple(items))


def test_groq_json_schema_meets_strict_mode_constraints() -> None:
    schema_wrapper = build_groq_json_schema()
    assert schema_wrapper["strict"] is True
    root = schema_wrapper["schema"]
    assert root["additionalProperties"] is False
    assert set(root["required"]) == set(root["properties"].keys())
    item = root["properties"]["results"]["items"]
    assert item["additionalProperties"] is False
    assert set(item["required"]) == set(item["properties"].keys())


async def test_budget_limiter_waits_for_minute_window_reset() -> None:
    clock = FakeClock()
    limiter = BudgetLimiter(
        BudgetConfig(rpm=1, tpm=10_000, rpd=10, tpd=100_000),
        clock=clock,
    )

    await limiter.acquire(100)
    await limiter.acquire(100)

    assert clock.sleep_calls == [60.0]


async def test_groq_daily_429_is_reported_as_daily_budget_exhaustion() -> None:
    async def daily_limit_handler(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(
            429,
            json={
                "error": {
                    "code": "rate_limit_exceeded",
                    "message": "Daily token limit reached.",
                }
            },
        )

    transport = httpx.MockTransport(daily_limit_handler)
    http_client = httpx.AsyncClient(transport=transport)
    groq = GroqClient(
        api_key="test-key",
        max_retries=1,
        http_client=http_client,
    )
    try:
        with pytest.raises(LLMDailyBudgetError):
            await groq.complete(
                [{"role": "user", "content": "test"}],
                json_schema=build_groq_json_schema(),
            )
    finally:
        await http_client.aclose()


def test_r11_prompt_limits_grievance_disclosure_to_debt_discussion() -> None:
    policy = _policy()
    r11 = policy.get_rule("R11")

    assert not r11.conditional
    messages = build_judge_messages(_sample_call(), (r11,))
    assert "only when debt is discussed directly with the borrower" in messages[1]["content"]


async def test_single_request_covers_all_rules_and_caches() -> None:
    policy = _policy()
    rules = _llm_rules(policy)
    call = _sample_call()
    payload = _all_rules_response(
        rules,
        overrides={
            "R05": LLMRuleEvaluation(
                rule_id="R05",
                verdict="violation",
                turn_indexes=(2,),
                quoted_evidence="Please share your OTP now.",
                reason="Agent solicited OTP.",
            ),
            "R09": LLMRuleEvaluation(
                rule_id="R09",
                verdict="unsure",
                turn_indexes=(),
                quoted_evidence="",
                reason="Tone unclear.",
            ),
        },
    )
    client = FakeLLMClient(
        responses=[LLMCompletion(raw_text=payload.model_dump_json(), tokens_used=320, model="m1")]
    )
    cache = InMemoryLLMCache()

    outcome1 = await evaluate_with_llm(
        call,
        rules,
        policy_version=policy.version,
        input_hash="hash-1",
        client=client,
        cache=cache,
    )
    assert len(client.requests) == 1
    assert outcome1.cache_hit is False
    assert outcome1.tokens_used == 320

    by_id = {r.rule_id: r for r in outcome1.rule_results}
    assert by_id["R05"].verdict == Verdict.VIOLATION
    assert by_id["R05"].evidence[0].turn_indexes == (2,)
    assert by_id["R09"].verdict == Verdict.NEEDS_REVIEW
    assert by_id["R12"].verdict == Verdict.PASS  # conditional + not_applicable -> PASS
    assert by_id["R06"].verdict == Verdict.PASS

    # Second identical call hits cache with zero extra LLM requests.
    outcome2 = await evaluate_with_llm(
        call,
        rules,
        policy_version=policy.version,
        input_hash="hash-1",
        client=client,
        cache=cache,
    )
    assert len(client.requests) == 1
    assert outcome2.cache_hit is True
    assert outcome2.tokens_used == 0
    assert outcome2.rule_results == outcome1.rule_results

    # Changing any cache key component produces a distinct key.
    k1 = compute_cache_key(
        input_hash="h", policy_version="1.0.0", model="m1", prompt_version=PROMPT_VERSION
    )
    k2 = compute_cache_key(
        input_hash="h", policy_version="1.0.1", model="m1", prompt_version=PROMPT_VERSION
    )
    k3 = compute_cache_key(
        input_hash="h", policy_version="1.0.0", model="m2", prompt_version=PROMPT_VERSION
    )
    assert len({k1, k2, k3}) == 3


async def test_fail_closed_on_malformed_json_missing_rule_bad_turn_and_bad_quote() -> None:
    policy = _policy()
    rules = _llm_rules(policy)
    call = _sample_call()
    cache = InMemoryLLMCache()

    # 1. Malformed JSON
    bad_json_client = FakeLLMClient(
        responses=[LLMCompletion(raw_text="{not valid json", tokens_used=50, model="m1")]
    )
    res_bad_json = await evaluate_with_llm(
        call,
        rules,
        policy_version=policy.version,
        input_hash="h1",
        client=bad_json_client,
        cache=cache,
    )
    assert all(r.verdict == Verdict.NEEDS_REVIEW for r in res_bad_json.rule_results)
    # Malformed responses must not be cached.
    assert cache.get(
        compute_cache_key(
            input_hash="h1",
            policy_version=policy.version,
            model=bad_json_client.model_name,
            prompt_version=PROMPT_VERSION,
        )
    ) is None

    # 2. Missing rule (R06 omitted), invented turn index (R07), non-matching quote (R05),
    #    and not_applicable on non-conditional rule (R08).
    partial = LLMJudgeResponse(
        results=tuple(
            r
            for r in _all_rules_response(
                rules,
                overrides={
                    "R05": LLMRuleEvaluation(
                        rule_id="R05",
                        verdict="violation",
                        turn_indexes=(2,),
                        quoted_evidence="THIS SUBSTRING DOES NOT EXIST",
                        reason="Hallucinated quote.",
                    ),
                    "R07": LLMRuleEvaluation(
                        rule_id="R07",
                        verdict="pass",
                        turn_indexes=(99,),
                        quoted_evidence="",
                        reason="Invented turn index.",
                    ),
                    "R08": LLMRuleEvaluation(
                        rule_id="R08",
                        verdict="not_applicable",
                        turn_indexes=(),
                        quoted_evidence="",
                        reason="Wrongly marked N/A.",
                    ),
                },
            ).results
            if r.rule_id != "R06"
        )
    )
    flawed_client = FakeLLMClient(
        responses=[LLMCompletion(raw_text=partial.model_dump_json(), tokens_used=120, model="m1")]
    )
    res_flawed = await evaluate_with_llm(
        call, rules, policy_version=policy.version, input_hash="h2", client=flawed_client
    )
    by_id = {r.rule_id: r for r in res_flawed.rule_results}
    assert by_id["R05"].verdict == Verdict.NEEDS_REVIEW
    assert by_id["R06"].verdict == Verdict.NEEDS_REVIEW
    assert by_id["R07"].verdict == Verdict.NEEDS_REVIEW
    assert by_id["R08"].verdict == Verdict.NEEDS_REVIEW


async def test_missing_groq_api_key_warns_and_fails_closed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    policy = _policy()
    rules = _llm_rules(policy)
    call = _sample_call()
    client = GroqClient(api_key="", model="openai/gpt-oss-20b")

    with caplog.at_level(logging.WARNING):
        outcome = await evaluate_with_llm(
            call, rules, policy_version=policy.version, input_hash="h-nokey", client=client
        )

    assert "GROQ_API_KEY" in caplog.text
    assert len(outcome.rule_results) == len(rules)
    assert all(r.verdict == Verdict.NEEDS_REVIEW for r in outcome.rule_results)


async def test_groq_client_429_retry_after_and_temperature_zero() -> None:
    policy = _policy()
    rules = _llm_rules(policy)
    call = _sample_call()
    valid_json = _all_rules_response(rules).model_dump_json()

    attempts = 0
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-20b",
                "choices": [{"message": {"content": valid_json}}],
                "usage": {"total_tokens": 250},
            },
        )

    clock = FakeClock()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = GroqClient(
            api_key="gsk_test_key_never_logged",
            model="openai/gpt-oss-20b",
            max_retries=2,
            clock=clock,
            http_client=http,
            rng=random.Random(1),
        )
        outcome = await evaluate_with_llm(
            call, rules, policy_version=policy.version, input_hash="h-429", client=client
        )

    assert attempts == 2
    assert clock.sleep_calls == [2.0]
    assert captured_payloads[0]["temperature"] == 0
    assert captured_payloads[0]["response_format"]["type"] == "json_schema"
    assert captured_payloads[0]["response_format"]["json_schema"]["strict"] is True
    assert all(r.verdict == Verdict.PASS for r in outcome.rule_results)


async def test_groq_client_429_exhausted_timeout_and_circuit_breaker() -> None:
    policy = _policy()
    rules = _llm_rules(policy)
    call = _sample_call()
    clock = FakeClock()

    # 1. Exhausted 429s -> NEEDS_REVIEW
    def always_429(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(429, headers={"Retry-After": "1"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(always_429)) as http_429:
        client_429 = GroqClient(
            api_key="gsk_test",
            max_retries=1,
            clock=clock,
            http_client=http_429,
            circuit_breaker=CircuitBreaker(failure_threshold=2, cooldown_seconds=30.0, clock=clock),
        )
        out_429 = await evaluate_with_llm(
            call, rules, policy_version=policy.version, input_hash="h-429-fail", client=client_429
        )
        assert all(r.verdict == Verdict.NEEDS_REVIEW for r in out_429.rule_results)

    # 2. Timeouts trip circuit breaker; subsequent call fails fast without hitting transport.
    http_calls = 0

    def always_timeout(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        raise httpx.ReadTimeout("timed out", request=request)

    cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=30.0, clock=clock)
    async with httpx.AsyncClient(transport=httpx.MockTransport(always_timeout)) as http_to:
        client_to = GroqClient(
            api_key="gsk_test",
            max_retries=0,
            clock=clock,
            http_client=http_to,
            circuit_breaker=cb,
        )
        out1 = await evaluate_with_llm(
            call, rules, policy_version=policy.version, input_hash="t1", client=client_to
        )
        out2 = await evaluate_with_llm(
            call, rules, policy_version=policy.version, input_hash="t2", client=client_to
        )
        calls_before_open = http_calls
        assert calls_before_open == 2
        assert cb.state == "open"

        # Third call must be short-circuited without incrementing http_calls.
        out3 = await evaluate_with_llm(
            call, rules, policy_version=policy.version, input_hash="t3", client=client_to
        )
        assert http_calls == calls_before_open
        assert all(r.verdict == Verdict.NEEDS_REVIEW for r in out1.rule_results)
        assert all(r.verdict == Verdict.NEEDS_REVIEW for r in out2.rule_results)
        assert all(r.verdict == Verdict.NEEDS_REVIEW for r in out3.rule_results)


async def test_budget_exhausted_gives_needs_review_never_pass() -> None:
    policy = _policy()
    rules = _llm_rules(policy)
    call = _sample_call()
    clock = FakeClock()

    limiter = BudgetLimiter(
        BudgetConfig(rpm=1, tpm=10_000, rpd=1, tpd=10_000, max_wait_seconds=0.0),
        clock=clock,
    )
    ok_payload = _all_rules_response(rules).model_dump_json()
    client = FakeLLMClient(
        responses=[
            LLMCompletion(raw_text=ok_payload, tokens_used=100, model="m1"),
            LLMCompletion(raw_text=ok_payload, tokens_used=100, model="m1"),
        ],
        budget_limiter=limiter,
    )

    out1 = await evaluate_with_llm(
        call, rules, policy_version=policy.version, input_hash="b1", client=client
    )
    assert all(r.verdict == Verdict.PASS for r in out1.rule_results)

    # Second call exhausts RPD=1 and fails closed to NEEDS_REVIEW.
    out2 = await evaluate_with_llm(
        call, rules, policy_version=policy.version, input_hash="b2", client=client
    )
    assert all(r.verdict == Verdict.NEEDS_REVIEW for r in out2.rule_results)


async def test_groq_client_parses_retry_after_from_error_message() -> None:
    policy = _policy()
    rules = _llm_rules(policy)
    call = _sample_call()
    valid_json = _all_rules_response(rules).model_dump_json()

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        _ = request
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": "rate_limit_exceeded",
                        "message": "Limit 8000, Used 7900. Please try again in 4.5s.",
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-20b",
                "choices": [{"message": {"content": valid_json}}],
                "usage": {"total_tokens": 210},
            },
        )

    clock = FakeClock()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = GroqClient(
            api_key="gsk_test",
            max_retries=2,
            clock=clock,
            http_client=http,
        )
        outcome = await evaluate_with_llm(
            call, rules, policy_version=policy.version, input_hash="h-msg-retry", client=client
        )

    assert attempts == 2
    assert clock.sleep_calls == [4.75]
    assert all(r.verdict == Verdict.PASS for r in outcome.rule_results)


async def test_budget_limiter_waits_across_multiple_minute_resets() -> None:
    clock = FakeClock()
    limiter = BudgetLimiter(
        BudgetConfig(rpm=1, tpm=10_000, rpd=10, tpd=100_000, max_wait_seconds=600.0),
        clock=clock,
    )

    await limiter.acquire(100)
    await limiter.acquire(100)
    await limiter.acquire(100)

    assert clock.sleep_calls == [60.0, 60.0]
