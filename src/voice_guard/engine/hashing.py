"""Canonical input hashing for idempotent call identification."""

from voice_guard.domain.models import CallRecord, compute_call_hash


def compute_input_hash(call: CallRecord) -> str:
    """Compute a deterministic SHA-256 hash of a CallRecord."""
    return compute_call_hash(call)
