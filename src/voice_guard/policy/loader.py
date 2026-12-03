"""Validated YAML policy loader."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from voice_guard.policy.models import Policy

DEFAULT_POLICY_PATH = Path("policies/recovery_in.yaml")


class PolicyLoadError(ValueError):
    """Raised when a policy file is missing, malformed, or fails validation."""


def load_policy_from_text(raw_yaml: str) -> Policy:
    """Parse and validate a policy from YAML text."""
    try:
        parsed = yaml.safe_load(raw_yaml)
    except yaml.YAMLError as exc:
        raise PolicyLoadError(f"Invalid YAML in policy: {exc}") from exc

    if not isinstance(parsed, dict):
        raise PolicyLoadError("Policy root must be a YAML mapping.")

    try:
        return Policy.model_validate(parsed)
    except ValidationError as exc:
        raise PolicyLoadError(f"Policy validation failed: {exc}") from exc


def load_policy(path: Path | str = DEFAULT_POLICY_PATH) -> Policy:
    """Load and validate a policy YAML file from disk."""
    policy_path = Path(path)
    try:
        raw_yaml = policy_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PolicyLoadError(f"Unable to read policy file {policy_path}: {exc}") from exc

    return load_policy_from_text(raw_yaml)
