"""Deterministic response caching keyed by (input, policy, model, prompt)."""

import hashlib
from typing import Protocol

from voice_guard.llm.schemas import LLMJudgeResponse


def compute_cache_key(
    *,
    input_hash: str,
    policy_version: str,
    model: str,
    prompt_version: str,
) -> str:
    """Compute SHA-256 cache key over input, policy version, model, and prompt version."""
    raw = f"{input_hash}|{policy_version}|{model}|{prompt_version}".encode()
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


class LLMCache(Protocol):
    """Protocol for storing and retrieving validated LLMJudgeResponse objects."""

    def get(self, key: str) -> LLMJudgeResponse | None:
        """Fetch a cached LLMJudgeResponse by key, or None if missing."""
        ...

    def put(self, key: str, response: LLMJudgeResponse) -> None:
        """Store a validated LLMJudgeResponse under key."""
        ...


class InMemoryLLMCache:
    """Simple in-memory LLMCache for single-run deduplication and tests."""

    def __init__(self) -> None:
        self._store: dict[str, LLMJudgeResponse] = {}

    def get(self, key: str) -> LLMJudgeResponse | None:
        return self._store.get(key)

    def put(self, key: str, response: LLMJudgeResponse) -> None:
        self._store[key] = response
