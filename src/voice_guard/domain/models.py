"""Frozen domain models for call transcripts, metadata, and validation."""

import hashlib
import json
from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

MAX_TURNS = 2_000
MAX_TRANSCRIPT_CHARS = 200_000


class Turn(BaseModel):
    """A single speaker turn in a call transcript."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(ge=0)
    speaker: Literal["agent", "customer"]
    text: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_timing(self) -> "Turn":
        if self.end_ms < self.start_ms:
            raise ValueError("Turn end_ms must be >= start_ms.")
        return self


class ToolEvent(BaseModel):
    """Structured tool invocation event emitted by the voice agent during a call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    turn_index: int | None = Field(default=None, ge=0)
    timestamp_ms: int | None = Field(default=None, ge=0)
    details: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class AccountFacts(BaseModel):
    """Authoritative account metadata used to verify agent claims."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outstanding_amount: Decimal
    due_date: date
    legal_action_initiated: bool
    grievance_officer_name: str = Field(min_length=1)
    grievance_officer_contact: str = Field(min_length=1)

    @field_validator("outstanding_amount")
    @classmethod
    def _validate_amount(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError("outstanding_amount must be finite.")
        if value < Decimal("0"):
            raise ValueError("outstanding_amount must be non-negative.")
        return value


class CallRecord(BaseModel):
    """Complete input record for a loan recovery call audit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(min_length=1)
    borrower_ref: str = Field(min_length=1)
    agent_version: str = Field(min_length=1)
    purpose: Literal["recovery"] = "recovery"
    direction: Literal["outbound", "inbound"]
    started_at: datetime
    ended_at: datetime
    borrower_timezone: str = Field(min_length=1)
    off_hours_consent: bool
    do_not_call_active: bool
    turns: tuple[Turn, ...]
    tool_events: tuple[ToolEvent, ...] = ()
    account: AccountFacts

    @field_validator("started_at", "ended_at")
    @classmethod
    def _require_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Datetime must be timezone-aware.")
        return value

    @field_validator("borrower_timezone")
    @classmethod
    def _validate_iana_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"Invalid IANA timezone: {value!r}") from exc
        return value

    @model_validator(mode="after")
    def _validate_call_structure(self) -> "CallRecord":
        if self.ended_at < self.started_at:
            raise ValueError("Call ended_at must be >= started_at.")

        if len(self.turns) > MAX_TURNS:
            raise ValueError(f"Transcript exceeds maximum turns ({MAX_TURNS}).")

        total_chars = sum(len(turn.text) for turn in self.turns)
        if total_chars > MAX_TRANSCRIPT_CHARS:
            raise ValueError(f"Transcript exceeds maximum characters ({MAX_TRANSCRIPT_CHARS}).")

        for expected_idx, turn in enumerate(self.turns):
            if turn.index != expected_idx:
                raise ValueError(
                    f"Turn indexes must be contiguous starting at 0; "
                    f"expected {expected_idx}, got {turn.index}."
                )

        return self


class RejectedRecord(BaseModel):
    """Represents a rejected input record with the reason it failed validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str | None = None
    raw_index: int | None = None
    reason: str = Field(min_length=1)


def parse_call_record(
    payload: Mapping[str, object],
    *,
    raw_index: int | None = None,
) -> CallRecord | RejectedRecord:
    """Validate a raw mapping into CallRecord, returning RejectedRecord on failure."""
    try:
        return CallRecord.model_validate(payload)
    except ValidationError as exc:
        raw_call_id = payload.get("call_id")
        call_id = raw_call_id if isinstance(raw_call_id, str) and raw_call_id else None
        return RejectedRecord(
            call_id=call_id,
            raw_index=raw_index,
            reason=str(exc),
        )


def compute_call_hash(call: CallRecord) -> str:
    """Compute a canonical SHA-256 hash of a CallRecord."""
    if not call.tool_events:
        return f"sha256:{hashlib.sha256(call.model_dump_json().encode('utf-8')).hexdigest()}"
    canonical = json.dumps(
        call.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(canonical).hexdigest()}"
