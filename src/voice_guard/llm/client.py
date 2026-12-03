"""LLMClient protocol, async GroqClient (httpx), and deterministic FakeLLMClient."""

import logging
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from voice_guard.checks.base import mask_sensitive_text
from voice_guard.llm.clock import Clock, SystemClock
from voice_guard.llm.limiter import BudgetConfig, BudgetLimiter, CircuitBreaker
from voice_guard.llm.schemas import (
    LLMCompletion,
    LLMMissingKeyError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
)

logger = logging.getLogger("voice_guard.llm")


class LLMClient(Protocol):
    """Async protocol for structured chat completions."""

    @property
    def model_name(self) -> str:
        """Configured model identifier."""
        ...

    async def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        """Execute a single temperature=0 completion with structured JSON schema."""
        ...


class GroqClient:
    """Async Groq OpenAI-compatible chat completions client with safety controls."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "openai/gpt-oss-20b",
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        max_retry_after_seconds: float = 10.0,
        clock: Clock | None = None,
        budget_limiter: BudgetLimiter | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        http_client: httpx.AsyncClient | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._max_retry_after_seconds = max_retry_after_seconds
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._budget = (
            budget_limiter
            if budget_limiter is not None
            else BudgetLimiter(BudgetConfig(), clock=self._clock)
        )
        self._circuit = (
            circuit_breaker
            if circuit_breaker is not None
            else CircuitBreaker(clock=self._clock)
        )
        self._external_http_client = http_client
        self._rng = rng if rng is not None else random.Random(0)
        self._warned_missing_key = False

    @property
    def model_name(self) -> str:
        return self._model

    def _estimate_tokens(self, messages: Sequence[dict[str, str]]) -> int:
        total_chars = sum(len(m.get("content", "")) for m in messages)
        return max(64, total_chars // 4 + 256)

    def _backoff_seconds(self, attempt: int) -> float:
        base = min(8.0, 0.5 * float(2**attempt))
        jitter = self._rng.uniform(0.0, 0.25)
        return base + jitter

    def _parse_retry_after(self, response: httpx.Response, attempt: int) -> float | None:
        raw = response.headers.get("retry-after")
        if raw is None:
            return self._backoff_seconds(attempt)
        try:
            delay = float(raw.strip())
        except ValueError:
            return self._backoff_seconds(attempt)
        if delay < 0:
            return 0.0
        if delay > self._max_retry_after_seconds:
            return None
        return delay

    async def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        if not self._api_key:
            if not self._warned_missing_key:
                logger.warning(
                    "GROQ_API_KEY is missing; LLM-dependent rules will return NEEDS_REVIEW."
                )
                self._warned_missing_key = True
            raise LLMMissingKeyError("GROQ_API_KEY is not set.")

        self._circuit.before_request()
        reservation = await self._budget.acquire(self._estimate_tokens(messages))

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": list(messages),
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": json_schema,
            },
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self._base_url}/chat/completions"

        owns_client = self._external_http_client is None
        client = (
            self._external_http_client
            if self._external_http_client is not None
            else httpx.AsyncClient(timeout=self._timeout_seconds)
        )

        try:
            for attempt in range(self._max_retries + 1):
                try:
                    response = await client.post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=self._timeout_seconds,
                    )
                except httpx.TimeoutException as exc:
                    if attempt < self._max_retries:
                        await self._clock.sleep(self._backoff_seconds(attempt))
                        continue
                    self._circuit.record_failure()
                    raise LLMTimeoutError(
                        f"Groq request timed out after {self._timeout_seconds}s."
                    ) from exc
                except httpx.HTTPError as exc:
                    if attempt < self._max_retries:
                        await self._clock.sleep(self._backoff_seconds(attempt))
                        continue
                    self._circuit.record_failure()
                    raise LLMResponseError(
                        f"Groq transport error: {mask_sensitive_text(type(exc).__name__)}"
                    ) from exc

                if response.status_code == 429:
                    retry_delay = self._parse_retry_after(response, attempt)
                    if retry_delay is not None and attempt < self._max_retries:
                        await self._clock.sleep(retry_delay)
                        continue
                    self._circuit.record_failure()
                    raise LLMRateLimitError("Groq API rate limit (429) exceeded.")

                if response.status_code >= 500:
                    if attempt < self._max_retries:
                        await self._clock.sleep(self._backoff_seconds(attempt))
                        continue
                    self._circuit.record_failure()
                    raise LLMResponseError(f"Groq server error: HTTP {response.status_code}.")

                if response.status_code != 200:
                    self._circuit.record_failure()
                    raise LLMResponseError(f"Groq API error: HTTP {response.status_code}.")

                try:
                    body = response.json()
                    choices = body["choices"]
                    content = choices[0]["message"]["content"]
                    if not isinstance(content, str):
                        raise TypeError("message.content must be a string")
                    usage = body.get("usage") or {}
                    total_tokens = int(usage.get("total_tokens", 0))
                    resp_model = str(body.get("model") or self._model)
                except (ValueError, KeyError, IndexError, TypeError) as exc:
                    self._circuit.record_failure()
                    raise LLMResponseError("Malformed JSON envelope from Groq API.") from exc

                await self._budget.record_actual_tokens(reservation, total_tokens)
                self._circuit.record_success()
                return LLMCompletion(
                    raw_text=content,
                    tokens_used=max(0, total_tokens),
                    model=resp_model,
                )

            self._circuit.record_failure()
            raise LLMResponseError("Groq request failed after retries.")
        finally:
            if owns_client:
                await client.aclose()


@dataclass(frozen=True, slots=True)
class RecordedLLMRequest:
    """Captured request metadata recorded by FakeLLMClient."""

    messages: tuple[dict[str, str], ...]
    json_schema: dict[str, Any]


FakeHandler = Callable[
    [Sequence[dict[str, str]], dict[str, Any]],
    LLMCompletion | BaseException,
]


class FakeLLMClient:
    """Deterministic offline LLMClient for unit and adversarial tests."""

    def __init__(
        self,
        *,
        model: str = "fake-gpt-oss-20b",
        handler: FakeHandler | None = None,
        responses: Sequence[LLMCompletion | BaseException] = (),
        budget_limiter: BudgetLimiter | None = None,
    ) -> None:
        self._model = model
        self._handler = handler
        self._queue: list[LLMCompletion | BaseException] = list(responses)
        self._budget = budget_limiter
        self.requests: list[RecordedLLMRequest] = []

    @property
    def model_name(self) -> str:
        return self._model

    async def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        self.requests.append(
            RecordedLLMRequest(
                messages=tuple(dict(m) for m in messages),
                json_schema=dict(json_schema),
            )
        )

        entry = None
        if self._budget is not None:
            total_chars = sum(len(m.get("content", "")) for m in messages)
            entry = await self._budget.acquire(max(64, total_chars // 4 + 128))

        outcome: LLMCompletion | BaseException
        if self._handler is not None:
            outcome = self._handler(messages, json_schema)
        elif self._queue:
            outcome = self._queue.pop(0)
        else:
            raise LLMResponseError("FakeLLMClient has no scripted responses left.")

        if isinstance(outcome, BaseException):
            raise outcome

        if self._budget is not None and entry is not None:
            await self._budget.record_actual_tokens(entry, outcome.tokens_used)

        return outcome
