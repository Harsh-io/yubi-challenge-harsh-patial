"""Smoke tests for configuration loading and CLI subcommand stubs."""

from pathlib import Path

import pytest

from voice_guard.cli import build_parser, main
from voice_guard.config import Settings


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    settings = Settings()
    assert settings.groq_api_key.get_secret_value() == ""
    assert settings.groq_model == "openai/gpt-oss-20b"
    assert settings.db_path == Path("voice_guard.db")
    assert settings.llm_timeout_seconds == 15.0
    assert settings.max_concurrency == 16


def test_settings_masks_secret_in_repr(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_secret_value")
    settings = Settings()
    assert "gsk_test_secret_value" not in repr(settings)
    assert settings.groq_api_key.get_secret_value() == "gsk_test_secret_value"


@pytest.mark.parametrize("subcommand", ["generate", "audit", "report", "verify", "serve"])
def test_cli_subcommands_stub(subcommand: str, capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    parsed = parser.parse_args([subcommand])
    assert parsed.command == subcommand

    exit_code = main([subcommand])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert subcommand in captured.out
