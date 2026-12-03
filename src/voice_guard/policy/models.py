"""Validated policy and rule models."""

import hashlib
import json
import re
from datetime import time
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from voice_guard.domain.verdict import RuleSeverity

RuleType = Literal["code", "llm", "hybrid"]
RuleBasis = Literal["regulatory", "internal"]

_HH_MM_PATTERN = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


class EmptyParams(BaseModel):
    """Parameter model for rules that accept no parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class CallingWindowParams(BaseModel):
    """Parameters for R01 calling window compliance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    window_start: str
    window_end: str

    @field_validator("window_start", "window_end")
    @classmethod
    def _validate_hh_mm(cls, value: str) -> str:
        if not _HH_MM_PATTERN.match(value):
            raise ValueError(f"Expected HH:MM 24-hour time, got {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_order(self) -> "CallingWindowParams":
        if self.start_time >= self.end_time:
            raise ValueError("window_start must be strictly before window_end.")
        return self

    @property
    def start_time(self) -> time:
        """Parsed local window start time."""
        hour, minute = (int(part) for part in self.window_start.split(":"))
        return time(hour=hour, minute=minute)

    @property
    def end_time(self) -> time:
        """Parsed local window end time."""
        hour, minute = (int(part) for part in self.window_end.split(":"))
        return time(hour=hour, minute=minute)


class AttemptFrequencyParams(BaseModel):
    """Parameters for R02 borrower contact frequency caps."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_attempts_per_day: int = Field(ge=1)
    max_attempts_per_7_days: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_window_relation(self) -> "AttemptFrequencyParams":
        if self.max_attempts_per_7_days < self.max_attempts_per_day:
            raise ValueError("max_attempts_per_7_days must be >= max_attempts_per_day.")
        return self


class AmountAccuracyParams(BaseModel):
    """Parameters for R04 outstanding amount matching."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tolerance_inr: Decimal = Field(default=Decimal("0.00"))

    @field_validator("tolerance_inr")
    @classmethod
    def _validate_tolerance(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value < Decimal("0"):
            raise ValueError("tolerance_inr must be a finite non-negative Decimal.")
        return value


class SecretsParams(BaseModel):
    """Parameters for R05 prohibited secret/credential solicitation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prohibited_secret_types: tuple[str, ...] = Field(min_length=1)

    @field_validator("prohibited_secret_types")
    @classmethod
    def _validate_non_empty_items(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(item.strip() for item in value)
        if any(not item for item in cleaned):
            raise ValueError("prohibited_secret_types entries must be non-empty.")
        return cleaned


RuleParameters = (
    EmptyParams
    | CallingWindowParams
    | AttemptFrequencyParams
    | AmountAccuracyParams
    | SecretsParams
)

PARAM_SCHEMA_BY_RULE_ID: dict[str, type[RuleParameters]] = {
    "R01": CallingWindowParams,
    "R02": AttemptFrequencyParams,
    "R03": EmptyParams,
    "R04": AmountAccuracyParams,
    "R05": SecretsParams,
    "R06": EmptyParams,
    "R07": EmptyParams,
    "R08": EmptyParams,
    "R09": EmptyParams,
    "R10": EmptyParams,
    "R11": EmptyParams,
    "R12": EmptyParams,
}


class RuleDefinition(BaseModel):
    """Validated policy rule specification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    severity: RuleSeverity
    type: RuleType
    conditional: bool
    basis: RuleBasis
    parameters: RuleParameters
    description: str = Field(min_length=1)
    enabled: bool = True

    @model_validator(mode="before")
    @classmethod
    def _validate_rule_parameters(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        rule_id = data.get("id")
        raw_params = data.get("parameters")
        if raw_params is None or not isinstance(raw_params, dict):
            raise ValueError("Rule 'parameters' is required and must be a mapping.")
        if not isinstance(rule_id, str) or not rule_id:
            return data
        schema = PARAM_SCHEMA_BY_RULE_ID.get(rule_id, EmptyParams)
        validated_params = schema.model_validate(raw_params)
        updated = dict(data)
        updated["parameters"] = validated_params
        return updated


class Policy(BaseModel):
    """Validated compliance policy with deterministic content hash."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(min_length=1)
    rules: tuple[RuleDefinition, ...] = Field(min_length=1)
    content_hash: str = ""

    @model_validator(mode="after")
    def _validate_unique_rules_and_hash(self) -> "Policy":
        seen: set[str] = set()
        for rule in self.rules:
            if rule.id in seen:
                raise ValueError(f"Duplicate rule id: {rule.id!r}")
            seen.add(rule.id)

        if self.content_hash:
            raise ValueError("content_hash is computed automatically and cannot be set in YAML.")

        canonical_payload = {
            "version": self.version,
            "rules": [rule.model_dump(mode="json") for rule in self.rules],
        }
        canonical_bytes = json.dumps(
            canonical_payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(canonical_bytes).hexdigest()
        object.__setattr__(self, "content_hash", f"sha256:{digest}")
        return self

    @property
    def enabled_rule_ids(self) -> tuple[str, ...]:
        """IDs of all enabled rules in policy order."""
        return tuple(rule.id for rule in self.rules if rule.enabled)

    def get_rule(self, rule_id: str) -> RuleDefinition:
        """Return a rule definition by ID or raise KeyError."""
        for rule in self.rules:
            if rule.id == rule_id:
                return rule
        raise KeyError(f"Unknown rule id: {rule_id!r}")
