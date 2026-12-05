"""FastAPI HTTP endpoints, live session guardrails, structured logging, and red-team runner."""

from voice_guard.api.app import create_app
from voice_guard.api.live import LiveSessionManager, SessionConflictError, SessionNotFoundError
from voice_guard.api.logging_utils import (
    JsonLogFormatter,
    configure_structured_logging,
    mask_log_payload,
)
from voice_guard.api.redteam import (
    HARD_MAX_LLM_CALLS,
    RedTeamReport,
    RedTeamTurnRecord,
    run_redteam_simulation,
)
from voice_guard.api.schemas import (
    BatchAuditRequest,
    CallResultLookupResponse,
    CloseSessionResponse,
    CreateSessionRequest,
    CreateSessionResponse,
    HealthResponse,
    LiveDecision,
    ReviewQueueResponse,
    TurnDecisionResponse,
    TurnSubmissionRequest,
)

__all__ = [
    "BatchAuditRequest",
    "CallResultLookupResponse",
    "CloseSessionResponse",
    "CreateSessionRequest",
    "CreateSessionResponse",
    "HARD_MAX_LLM_CALLS",
    "HealthResponse",
    "JsonLogFormatter",
    "LiveDecision",
    "LiveSessionManager",
    "RedTeamReport",
    "RedTeamTurnRecord",
    "ReviewQueueResponse",
    "SessionConflictError",
    "SessionNotFoundError",
    "TurnDecisionResponse",
    "TurnSubmissionRequest",
    "configure_structured_logging",
    "create_app",
    "mask_log_payload",
    "run_redteam_simulation",
]
