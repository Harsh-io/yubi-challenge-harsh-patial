"""LLM client abstraction, Groq integration, rate limiting, caching, and judge."""

from voice_guard.llm.cache import InMemoryLLMCache, LLMCache, compute_cache_key
from voice_guard.llm.client import FakeLLMClient, GroqClient, LLMClient, RecordedLLMRequest
from voice_guard.llm.clock import Clock, FakeClock, SystemClock
from voice_guard.llm.judge import LLMJudgeOutcome, evaluate_with_llm, verify_llm_response
from voice_guard.llm.limiter import BudgetConfig, BudgetLimiter, CircuitBreaker
from voice_guard.llm.prompt import (
    DATA_END_DELIMITER,
    DATA_START_DELIMITER,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_judge_messages,
    escape_untrusted_json,
)
from voice_guard.llm.schemas import (
    LLMBudgetError,
    LLMCircuitOpenError,
    LLMCompletion,
    LLMDailyBudgetError,
    LLMError,
    LLMJudgeResponse,
    LLMMissingKeyError,
    LLMRateLimitError,
    LLMResponseError,
    LLMRuleEvaluation,
    LLMRuleVerdict,
    LLMTimeoutError,
    build_groq_json_schema,
)

__all__ = [
    "BudgetConfig",
    "BudgetLimiter",
    "CircuitBreaker",
    "Clock",
    "DATA_END_DELIMITER",
    "DATA_START_DELIMITER",
    "FakeClock",
    "FakeLLMClient",
    "GroqClient",
    "InMemoryLLMCache",
    "LLMBudgetError",
    "LLMCache",
    "LLMCircuitOpenError",
    "LLMClient",
    "LLMCompletion",
    "LLMDailyBudgetError",
    "LLMError",
    "LLMJudgeOutcome",
    "LLMJudgeResponse",
    "LLMMissingKeyError",
    "LLMRateLimitError",
    "LLMResponseError",
    "LLMRuleEvaluation",
    "LLMRuleVerdict",
    "LLMTimeoutError",
    "PROMPT_VERSION",
    "RecordedLLMRequest",
    "SYSTEM_PROMPT",
    "SystemClock",
    "build_groq_json_schema",
    "build_judge_messages",
    "compute_cache_key",
    "escape_untrusted_json",
    "evaluate_with_llm",
    "verify_llm_response",
]
