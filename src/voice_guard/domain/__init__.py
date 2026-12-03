"""Domain models, verdicts, evidence, and core invariant types."""

from voice_guard.domain.models import (
    MAX_TRANSCRIPT_CHARS,
    MAX_TURNS,
    AccountFacts,
    CallRecord,
    RejectedRecord,
    ToolEvent,
    Turn,
    parse_call_record,
)
from voice_guard.domain.verdict import (
    AuditResult,
    Evidence,
    RuleResult,
    RuleSeverity,
    Verdict,
    aggregate,
)

__all__ = [
    "AccountFacts",
    "AuditResult",
    "CallRecord",
    "Evidence",
    "MAX_TRANSCRIPT_CHARS",
    "MAX_TURNS",
    "RejectedRecord",
    "RuleResult",
    "RuleSeverity",
    "ToolEvent",
    "Turn",
    "Verdict",
    "aggregate",
    "parse_call_record",
]
