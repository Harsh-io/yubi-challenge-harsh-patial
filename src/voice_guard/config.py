"""Runtime configuration loaded from environment variables and .env files."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings for voice-guard."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: SecretStr = Field(default=SecretStr(""), validation_alias="GROQ_API_KEY")
    groq_model: str = Field(default="openai/gpt-oss-20b", validation_alias="GROQ_MODEL")
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        validation_alias="GROQ_BASE_URL",
    )
    db_path: Path = Field(default=Path("voice_guard.db"), validation_alias="VOICE_GUARD_DB_PATH")
    llm_timeout_seconds: float = Field(
        default=15.0,
        validation_alias="VOICE_GUARD_LLM_TIMEOUT_SECONDS",
    )
    llm_max_retries: int = Field(
        default=2,
        validation_alias="VOICE_GUARD_LLM_MAX_RETRIES",
    )
    llm_rpm: int = Field(default=30, validation_alias="VOICE_GUARD_LLM_RPM")
    llm_tpm: int = Field(default=8_000, validation_alias="VOICE_GUARD_LLM_TPM")
    llm_rpd: int = Field(default=1_000, validation_alias="VOICE_GUARD_LLM_RPD")
    llm_tpd: int = Field(default=200_000, validation_alias="VOICE_GUARD_LLM_TPD")
    llm_circuit_failure_threshold: int = Field(
        default=5,
        validation_alias="VOICE_GUARD_LLM_CIRCUIT_FAILURE_THRESHOLD",
    )
    llm_circuit_cooldown_seconds: float = Field(
        default=30.0,
        validation_alias="VOICE_GUARD_LLM_CIRCUIT_COOLDOWN_SECONDS",
    )
    max_concurrency: int = Field(
        default=16,
        validation_alias="VOICE_GUARD_MAX_CONCURRENCY",
    )
    log_level: str = Field(default="INFO", validation_alias="VOICE_GUARD_LOG_LEVEL")
    api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias="VOICE_GUARD_API_KEY",
    )
    api_max_request_bytes: int = Field(
        default=2_000_000,
        validation_alias="VOICE_GUARD_API_MAX_REQUEST_BYTES",
    )
    live_turn_timeout_seconds: float = Field(
        default=2.0,
        validation_alias="VOICE_GUARD_LIVE_TURN_TIMEOUT_SECONDS",
    )


def load_settings() -> Settings:
    """Return a fresh Settings instance from the current environment."""
    return Settings()
