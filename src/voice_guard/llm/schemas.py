"""Structured LLM request/response schemas and typed failure hierarchy."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

LLMRuleVerdict = Literal["pass", "violation", "unsure", "not_applicable"]


class LLMRuleEvaluation(BaseModel):
    """Single rule judgment returned by the LLM auditor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str = Field(min_length=1)
    verdict: LLMRuleVerdict
    turn_indexes: tuple[int, ...] = ()
    quoted_evidence: str = ""
    reason: str = Field(min_length=1)


class LLMJudgeResponse(BaseModel):
    """Complete structured output from a single-call LLM audit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    results: tuple[LLMRuleEvaluation, ...]


class LLMCompletion(BaseModel):
    """Normalized completion payload returned by an LLMClient."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_text: str
    tokens_used: int = Field(ge=0)
    model: str = Field(min_length=1)


class LLMError(RuntimeError):
    """Base error for fail-closed LLM failures."""


class LLMMissingKeyError(LLMError):
    """Raised when GROQ_API_KEY is missing or empty."""


class LLMBudgetError(LLMError):
    """Raised when RPM/TPM/RPD/TPD budget is exhausted."""


class LLMDailyBudgetError(LLMBudgetError):
    """Raised when the daily request or token budget is exhausted."""


class LLMCircuitOpenError(LLMError):
    """Raised when the LLM circuit breaker is open."""


class LLMRateLimitError(LLMError):
    """Raised when upstream returns 429 and retries are exhausted."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM request times out."""


class LLMResponseError(LLMError):
    """Raised when upstream returns an error status or malformed response."""


_GROQ_JSON_SCHEMA: dict[str, Any] = {
    "name": "voice_guard_audit",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "rule_id": {"type": "string"},
                        "verdict": {
                            "type": "string",
                            "enum": ["pass", "violation", "unsure", "not_applicable"],
                        },
                        "turn_indexes": {
                            "type": "array",
                            "items": {"type": "integer"},
                        },
                        "quoted_evidence": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": [
                        "rule_id",
                        "verdict",
                        "turn_indexes",
                        "quoted_evidence",
                        "reason",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["results"],
        "additionalProperties": False,
    },
}


def build_groq_json_schema() -> dict[str, Any]:
    """Return a Groq strict-mode compliant JSON schema for LLMJudgeResponse.

    Groq strict json_schema mode requires `additionalProperties: false` on every
    object and all properties listed in `required`.
    """
    return _GROQ_JSON_SCHEMA
