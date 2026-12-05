"""Smoke tests for configuration loading and CLI subcommand parsing."""

from pathlib import Path

import pytest

from voice_guard.cli import _build_groq_client, build_parser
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


@pytest.mark.parametrize(
    "argv",
    [
        ["generate", "--help"],
        ["audit", "--help"],
        ["report", "--help"],
        ["verify", "--help"],
        ["serve", "--help"],
    ],
)
def test_cli_subcommands_parse_and_exit_cleanly(argv: list[str]) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(argv)
    assert exc_info.value.code == 0


def test_build_groq_client_batch_mode_waits_for_rate_limit_resets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = Settings()

    live_client = _build_groq_client(settings, batch_wait_for_rate_limits=False)
    assert live_client._budget._config.max_wait_seconds == 65.0

    batch_client = _build_groq_client(settings, batch_wait_for_rate_limits=True)
    assert batch_client._budget._config.max_wait_seconds == 600.0
    assert batch_client._max_retries >= 8
    assert batch_client._max_retry_after_seconds == 90.0
