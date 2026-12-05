"""Injected clock abstractions for deterministic testing and rate limiting."""

import asyncio
import time
from datetime import UTC, datetime
from typing import Protocol


class Clock(Protocol):
    """Abstract clock providing monotonic time, UTC wall time, and async sleep."""

    def now(self) -> float:
        """Return monotonic seconds."""
        ...

    def utc_now(self) -> datetime:
        """Return timezone-aware current UTC datetime."""
        ...

    async def sleep(self, seconds: float) -> None:
        """Sleep asynchronously for the specified number of seconds."""
        ...


class SystemClock:
    """Production clock backed by high-resolution monotonic perf_counter and asyncio.sleep."""

    def now(self) -> float:
        return time.perf_counter()

    def utc_now(self) -> datetime:
        return datetime.now(UTC)

    async def sleep(self, seconds: float) -> None:
        if seconds > 0:
            await asyncio.sleep(seconds)


class FakeClock:
    """Deterministic virtual clock for offline tests (advances without waiting)."""

    def __init__(self, start_monotonic: float = 1000.0) -> None:
        self._monotonic = start_monotonic
        self._utc = datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)
        self.sleep_calls: list[float] = []

    def now(self) -> float:
        return self._monotonic

    def utc_now(self) -> datetime:
        return self._utc

    def advance(self, seconds: float) -> None:
        """Advance virtual monotonic and UTC clocks by seconds."""
        if seconds > 0:
            self._monotonic += seconds

    async def sleep(self, seconds: float) -> None:
        self.sleep_calls.append(seconds)
        self.advance(seconds)
