"""Token/request budget limiter (RPM, TPM, RPD, TPD) and circuit breaker."""

import asyncio
from collections import deque
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from voice_guard.llm.clock import Clock, SystemClock
from voice_guard.llm.schemas import (
    LLMBudgetError,
    LLMCircuitOpenError,
    LLMDailyBudgetError,
)


class BudgetConfig(BaseModel):
    """Rate and token budget limits for LLM usage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rpm: int = Field(default=30, ge=1)
    tpm: int = Field(default=8_000, ge=1)
    rpd: int = Field(default=1_000, ge=1)
    tpd: int = Field(default=200_000, ge=1)
    max_wait_seconds: float = Field(default=65.0, ge=0.0)


@dataclass(slots=True)
class _UsageEntry:
    timestamp: float
    tokens: int


class BudgetLimiter:
    """Sliding-window RPM/TPM/RPD/TPD limiter using an injected Clock."""

    def __init__(self, config: BudgetConfig, clock: Clock | None = None) -> None:
        self._config = config
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._lock = asyncio.Lock()
        self._minute_window: deque[_UsageEntry] = deque()
        self._day_window: deque[_UsageEntry] = deque()

    def _prune(self, now: float) -> None:
        while self._minute_window and self._minute_window[0].timestamp <= now - 60.0:
            self._minute_window.popleft()
        while self._day_window and self._day_window[0].timestamp <= now - 86_400.0:
            self._day_window.popleft()

    async def acquire(self, estimated_tokens: int) -> _UsageEntry:
        """Reserve capacity for one request or raise LLMBudgetError."""
        tokens = max(1, estimated_tokens)
        if tokens > self._config.tpm or tokens > self._config.tpd:
            raise LLMBudgetError(
                f"Estimated tokens ({tokens}) exceed configured TPM/TPD ceiling."
            )

        deadline = self._clock.now() + self._config.max_wait_seconds

        while True:
            wait_needed = 0.0
            async with self._lock:
                now = self._clock.now()
                self._prune(now)

                day_reqs = len(self._day_window)
                day_toks = sum(entry.tokens for entry in self._day_window)
                if day_reqs + 1 > self._config.rpd or day_toks + tokens > self._config.tpd:
                    raise LLMDailyBudgetError(
                        "Daily LLM request or token budget (RPD/TPD) exhausted."
                    )

                min_reqs = len(self._minute_window)
                min_toks = sum(entry.tokens for entry in self._minute_window)
                if min_reqs + 1 <= self._config.rpm and min_toks + tokens <= self._config.tpm:
                    entry = _UsageEntry(timestamp=now, tokens=tokens)
                    self._minute_window.append(entry)
                    self._day_window.append(entry)
                    return entry

                if self._minute_window:
                    wait_needed = max(0.01, (self._minute_window[0].timestamp + 60.0) - now)
                else:
                    wait_needed = 0.1

                if now + wait_needed > deadline:
                    raise LLMBudgetError(
                        "Per-minute LLM request or token budget (RPM/TPM) exhausted."
                    )

            await self._clock.sleep(wait_needed)

    async def record_actual_tokens(self, entry: _UsageEntry, actual_tokens: int) -> None:
        """Update reserved entry with actual token usage reported by upstream."""
        async with self._lock:
            entry.tokens = max(0, actual_tokens)


class CircuitBreaker:
    """Fail-fast circuit breaker protecting against repeated LLM upstream failures."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        cooldown_seconds: float = 30.0,
        clock: Clock | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1.")
        if cooldown_seconds < 0.0:
            raise ValueError("cooldown_seconds must be >= 0.0.")
        self._failure_threshold = failure_threshold
        self._cooldown_seconds = cooldown_seconds
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._consecutive_failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> str:
        """Return current state: 'closed', 'open', or 'half_open'."""
        if self._opened_at is None:
            return "closed"
        elapsed = self._clock.now() - self._opened_at
        if elapsed >= self._cooldown_seconds:
            return "half_open"
        return "open"

    def before_request(self) -> None:
        """Raise LLMCircuitOpenError if the circuit is currently open."""
        if self.state == "open":
            raise LLMCircuitOpenError("LLM circuit breaker is open; failing closed.")

    def record_success(self) -> None:
        """Reset failure tracking after a successful upstream response."""
        self._consecutive_failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        """Record an upstream failure and trip the circuit if threshold is reached."""
        self._consecutive_failures += 1
        if self._consecutive_failures >= self._failure_threshold:
            self._opened_at = self._clock.now()
