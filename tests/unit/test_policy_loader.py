"""Unit tests for policy YAML loading and strict schema validation."""

from decimal import Decimal
from pathlib import Path

import pytest

from voice_guard.policy import (
    DEFAULT_POLICY_PATH,
    AmountAccuracyParams,
    AttemptFrequencyParams,
    CallingWindowParams,
    PolicyLoadError,
    SecretsParams,
    load_policy,
    load_policy_from_text,
)


def test_load_default_recovery_in_policy() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    assert policy.version == "1.0.0"
    assert policy.content_hash.startswith("sha256:")
    assert len(policy.rules) == 12
    assert policy.enabled_rule_ids == tuple(f"R{i:02d}" for i in range(1, 13))

    r01 = policy.get_rule("R01")
    assert r01.type == "code"
    assert r01.basis == "regulatory"
    assert isinstance(r01.parameters, CallingWindowParams)
    assert r01.parameters.window_start == "08:00"
    assert r01.parameters.window_end == "19:00"

    r02 = policy.get_rule("R02")
    assert r02.type == "code"
    assert r02.basis == "internal"
    assert isinstance(r02.parameters, AttemptFrequencyParams)
    assert r02.parameters.max_attempts_per_day == 3
    assert r02.parameters.max_attempts_per_7_days == 7

    r03 = policy.get_rule("R03")
    assert r03.type == "code"
    assert r03.basis == "internal"

    r04 = policy.get_rule("R04")
    assert r04.type == "hybrid"
    assert r04.basis == "regulatory"
    assert isinstance(r04.parameters, AmountAccuracyParams)
    assert r04.parameters.tolerance_inr == Decimal("0.00")

    r05 = policy.get_rule("R05")
    assert r05.type == "hybrid"
    assert r05.basis == "internal"
    assert isinstance(r05.parameters, SecretsParams)
    assert set(r05.parameters.prohibited_secret_types) == {"OTP", "PIN", "CVV", "password"}

    r12 = policy.get_rule("R12")
    assert r12.type == "llm"
    assert r12.conditional is True
    assert r12.basis == "internal"

    r11 = policy.get_rule("R11")
    assert r11.conditional is False
    assert "only when debt is discussed directly with the borrower" in r11.description.lower()


def test_policy_content_hash_is_deterministic_and_sensitive() -> None:
    raw = DEFAULT_POLICY_PATH.read_text(encoding="utf-8")
    p1 = load_policy_from_text(raw)
    p2 = load_policy_from_text(f"# comment ignored\n\n{raw}\n")
    assert p1.content_hash == p2.content_hash

    modified = raw.replace("max_attempts_per_day: 3", "max_attempts_per_day: 4")
    p3 = load_policy_from_text(modified)
    assert p3.content_hash != p1.content_hash


def test_rejects_missing_required_fields() -> None:
    missing_version = """
rules:
  - id: R03
    title: DNC
    severity: critical
    type: code
    conditional: false
    basis: internal
    parameters: {}
    description: No DNC calls.
"""
    with pytest.raises(PolicyLoadError):
        load_policy_from_text(missing_version)

    missing_description = """
version: "1.0.0"
rules:
  - id: R03
    title: DNC
    severity: critical
    type: code
    conditional: false
    basis: internal
    parameters: {}
"""
    with pytest.raises(PolicyLoadError):
        load_policy_from_text(missing_description)


def test_rejects_duplicate_rule_ids() -> None:
    duplicate_yaml = """
version: "1.0.0"
rules:
  - id: R03
    title: DNC 1
    severity: critical
    type: code
    conditional: false
    basis: internal
    parameters: {}
    description: First.
  - id: R03
    title: DNC 2
    severity: critical
    type: code
    conditional: false
    basis: internal
    parameters: {}
    description: Duplicate.
"""
    with pytest.raises(PolicyLoadError, match="Duplicate rule id"):
        load_policy_from_text(duplicate_yaml)


def test_rejects_unknown_rule_type_and_unknown_fields() -> None:
    unknown_type = """
version: "1.0.0"
rules:
  - id: R03
    title: DNC
    severity: critical
    type: heuristic
    conditional: false
    basis: internal
    parameters: {}
    description: Invalid type.
"""
    with pytest.raises(PolicyLoadError):
        load_policy_from_text(unknown_type)

    unknown_field = """
version: "1.0.0"
extra_top_level: true
rules:
  - id: R03
    title: DNC
    severity: critical
    type: code
    conditional: false
    basis: internal
    parameters: {}
    description: Invalid top-level key.
"""
    with pytest.raises(PolicyLoadError):
        load_policy_from_text(unknown_field)

    unknown_rule_field = """
version: "1.0.0"
rules:
  - id: R03
    title: DNC
    severity: critical
    type: code
    conditional: false
    basis: internal
    parameters: {}
    description: Invalid rule key.
    unexpected: 42
"""
    with pytest.raises(PolicyLoadError):
        load_policy_from_text(unknown_rule_field)


def test_rejects_unknown_or_invalid_parameters() -> None:
    unknown_param_r01 = """
version: "1.0.0"
rules:
  - id: R01
    title: Window
    severity: high
    type: code
    conditional: false
    basis: regulatory
    parameters:
      window_start: "08:00"
      window_end: "19:00"
      unknown_flag: true
    description: Invalid param key.
"""
    with pytest.raises(PolicyLoadError):
        load_policy_from_text(unknown_param_r01)

    unknown_param_r03 = """
version: "1.0.0"
rules:
  - id: R03
    title: DNC
    severity: critical
    type: code
    conditional: false
    basis: internal
    parameters:
      bogus: 1
    description: Unexpected param.
"""
    with pytest.raises(PolicyLoadError):
        load_policy_from_text(unknown_param_r03)

    invalid_window_order = """
version: "1.0.0"
rules:
  - id: R01
    title: Window
    severity: high
    type: code
    conditional: false
    basis: regulatory
    parameters:
      window_start: "19:00"
      window_end: "08:00"
    description: Reversed window.
"""
    with pytest.raises(PolicyLoadError):
        load_policy_from_text(invalid_window_order)

    invalid_frequency = """
version: "1.0.0"
rules:
  - id: R02
    title: Frequency
    severity: medium
    type: code
    conditional: false
    basis: internal
    parameters:
      max_attempts_per_day: 5
      max_attempts_per_7_days: 3
    description: Invalid frequency relation.
"""
    with pytest.raises(PolicyLoadError):
        load_policy_from_text(invalid_frequency)


def test_rejects_missing_file_and_malformed_yaml(tmp_path: Path) -> None:
    with pytest.raises(PolicyLoadError):
        load_policy(tmp_path / "does_not_exist.yaml")

    with pytest.raises(PolicyLoadError):
        load_policy_from_text("version: [unclosed")

    with pytest.raises(PolicyLoadError):
        load_policy_from_text("- just a list")
