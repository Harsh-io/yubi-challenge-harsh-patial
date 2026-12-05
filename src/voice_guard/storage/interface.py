"""Storage interface and persistence models for audit results and hash-chained logs."""

from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from voice_guard.checks.base import AttemptRecord
from voice_guard.domain.models import RejectedRecord
from voice_guard.domain.verdict import AuditResult


class AuditLookupKey(BaseModel):
    """Composite uniqueness key for idempotent audit persistence (Invariant I5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(min_length=1)
    input_hash: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    model: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)


class StoredAuditRecord(BaseModel):
    """Active persisted audit result along with retry/revision metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: AuditLookupKey
    is_retryable: bool
    revision: int = Field(ge=1)
    result: AuditResult


class AuditLogVerification(BaseModel):
    """Outcome of verifying the append-only hash-chained audit log."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    valid: bool
    total_entries: int = Field(ge=0)
    head_hash: str
    error: str | None = None


class AuditStorage(Protocol):
    """Repository interface for idempotent audit persistence, attempts, and audit log."""

    def get_audit(self, key: AuditLookupKey) -> StoredAuditRecord | None:
        """Fetch the active StoredAuditRecord for key, or None if not stored."""
        ...

    def get_history(self, key: AuditLookupKey) -> tuple[StoredAuditRecord, ...]:
        """Return all recorded revisions for key in chronological revision order."""
        ...

    def save_audit(
        self,
        key: AuditLookupKey,
        result: AuditResult,
        *,
        is_retryable: bool,
        recorded_at: datetime,
    ) -> StoredAuditRecord:
        """Persist or supersede an audit result and append to the hash-chained audit log."""
        ...

    def record_attempts(self, attempts: Iterable[AttemptRecord]) -> None:
        """Idempotently store borrower call attempts for R02 history."""
        ...

    def list_attempts(self, borrower_refs: Iterable[str]) -> tuple[AttemptRecord, ...]:
        """Return stored call attempts for the given borrower_refs."""
        ...

    def record_rejected(
        self,
        batch_id: str,
        rejected: RejectedRecord,
        *,
        recorded_at: datetime,
    ) -> None:
        """Idempotently store a rejected input record and append to the audit log."""
        ...

    def list_active_audits(self) -> tuple[StoredAuditRecord, ...]:
        """Return all active (latest) StoredAuditRecord entries."""
        ...

    def list_rejected(self, batch_id: str | None = None) -> tuple[RejectedRecord, ...]:
        """Return stored rejected records, optionally filtered by batch_id."""
        ...

    def verify_audit_log(self) -> AuditLogVerification:
        """Verify contiguity and hash-chain integrity of the append-only audit log."""
        ...

    def close(self) -> None:
        """Release underlying storage resources."""
        ...


def compute_call_attempts(
    attempts: Sequence[AttemptRecord],
) -> dict[str, list[AttemptRecord]]:
    """Group AttemptRecords by borrower_ref."""
    grouped: dict[str, list[AttemptRecord]] = {}
    for item in attempts:
        grouped.setdefault(item.borrower_ref, []).append(item)
    return grouped
