"""Structured JSON logging with phone, account, and secret masking."""

import json
import logging
import re
from datetime import UTC, datetime

from voice_guard.checks.base import mask_sensitive_text

_SECRET_RE = re.compile(
    r"(?:gsk_[A-Za-z0-9_\-]+|Bearer\s+[A-Za-z0-9._\-]+)",
    re.IGNORECASE,
)


def mask_log_payload(text: str) -> str:
    """Mask phone/account digit sequences and API keys/bearer tokens in log strings."""
    masked_digits = mask_sensitive_text(text)
    return _SECRET_RE.sub("***REDACTED***", masked_digits)


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line masked JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": mask_log_payload(record.getMessage()),
        }
        if record.exc_info and record.exc_info[0] is not None:
            payload["exception"] = mask_log_payload(self.formatException(record.exc_info))
        for attr in ("method", "path", "status_code", "latency_ms", "call_id", "session_id"):
            val = getattr(record, attr, None)
            if val is not None:
                payload[attr] = mask_log_payload(str(val)) if isinstance(val, str) else val
        return json.dumps(payload, separators=(",", ":"))


def configure_structured_logging(level: str = "INFO") -> logging.Logger:
    """Configure root voice_guard logger with masked JSON output."""
    target_logger = logging.getLogger("voice_guard")
    target_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    has_json_handler = any(
        isinstance(getattr(h, "formatter", None), JsonLogFormatter)
        for h in target_logger.handlers
    )
    if not has_json_handler:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        target_logger.addHandler(handler)
    return target_logger
