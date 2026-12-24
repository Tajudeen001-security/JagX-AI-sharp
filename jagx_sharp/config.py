"""Environment-backed application configuration."""

from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "JagX AI Sharp"
    environment: str = "development"
    api_key: str = ""
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    max_upload_mb: int = 8
    request_timeout_seconds: int = 90
    default_provider: str = "openai"
    allow_provider_fallback: bool = False

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-6.3-astra"

    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_model: str = "claude-opus-5-6"

    xai_api_key: str = ""
    xai_base_url: str = "https://api.x.ai/v1"
    xai_model: str = "grok-4.7"

    tavily_api_key: str = ""

    @field_validator("default_provider")
    @classmethod
    def validate_provider(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in {"openai", "anthropic", "xai"}:
            raise ValueError("default_provider must be openai, anthropic, or xai")
        return value

    @field_validator("max_upload_mb")
    @classmethod
    def validate_upload_limit(cls, value: int) -> int:
        if not 1 <= value <= 25:
            raise ValueError("max_upload_mb must be between 1 and 25")
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
