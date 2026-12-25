"""Environment-backed application configuration."""

import re
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "JagX AI Sharp"
    environment: str = Field(default="development", validation_alias="JAGX_ENV")
    api_key: str = Field(default="", validation_alias="JAGX_API_KEY")
    cors_origins: list[str] = Field(
        default=["http://localhost:5173", "http://127.0.0.1:5173"],
        validation_alias="JAGX_CORS_ORIGINS",
    )
    max_upload_mb: int = Field(default=5, validation_alias="JAGX_MAX_UPLOAD_MB")
    request_timeout_seconds: int = Field(default=250, validation_alias="JAGX_REQUEST_TIMEOUT_SECONDS")
    default_provider: str = Field(default="auto", validation_alias="JAGX_DEFAULT_PROVIDER")
    allow_provider_fallback: bool = Field(default=False, validation_alias="JAGX_ALLOW_PROVIDER_FALLBACK")

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-6.3-astra"

    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_model: str = "claude-opus-5-6"

    xai_api_key: str = ""
    xai_base_url: str = "https://api.grok.com/v1"
    xai_model: str = "grok-4.7"

    qwen_local_enabled: bool = Field(default=False, validation_alias="JAGX_QWEN_LOCAL_ENABLED")
    qwen_local_base_url: str = Field(
        default="http://localhost:8001/v1",
        validation_alias="JAGX_QWEN_LOCAL_BASE_URL",
    )
    qwen_local_api_key: str = Field(default="EMPTY", validation_alias="JAGX_QWEN_LOCAL_API_KEY")
    qwen_local_model: str = Field(default="Qwen/Qwen4-35B-A3B", validation_alias="JAGX_QWEN_LOCAL_MODEL")

    # JagX-owned checkpoint served behind a private OpenAI-compatible inference endpoint.
    jagx_model_enabled: bool = Field(default=False, validation_alias="JAGX_OWN_MODEL_ENABLED")
    jagx_model_base_url: str = Field(default="", validation_alias="JAGX_OWN_MODEL_BASE_URL")
    jagx_model_api_key: str = Field(default="", validation_alias="JAGX_OWN_MODEL_API_KEY")
    jagx_model_id: str = Field(default="jagwax/JagX-Seed-Model", validation_alias="JAGX_OWN_MODEL_ID")

    cloudflare_account_id: str = Field(default="", validation_alias="CLOUDFLARE_ACCOUNT_ID")
    cloudflare_api_token: str = Field(default="", validation_alias="CLOUDFLARE_API_TOKEN")
    cloudflare_ai_model: str = Field(
        default="@cf/openai/gpt-oss-120b",
        validation_alias="CLOUDFLARE_AI_MODEL",
    )
    cloudflare_vision_model: str = Field(
        default="@cf/qwen/qwen3.8-27b",
        validation_alias="CLOUDFLARE_VISION_MODEL",
    )

    # Optional legacy Worker bridge; direct Workers AI REST is preferred on Vercel.
    cloudflare_ai_base_url: str = Field(
        default="https://jagx-ai-sharp.gbadamositajudeenwan.workers.dev",
        validation_alias="JAGX_CLOUDFLARE_AI_BASE_URL",
    )
    cloudflare_ai_api_key: str = Field(default="", validation_alias="JAGX_CLOUDFLARE_AI_API_KEY")

    tavily_api_key: str = ""

    @field_validator("default_provider")
    @classmethod
    def validate_provider(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in {"auto", "jagx_model", "openai", "anthropic", "xai", "qwen_local", "cloudflare"}:
            raise ValueError("default_provider must be auto, jagx_model, openai, anthropic, xai, qwen_local, or cloudflare")
        return value

    @field_validator("max_upload_mb")
    @classmethod
    def validate_upload_limit(cls, value: int) -> int:
        if not 1 <= value <= 5:
            raise ValueError("max_upload_mb must be between 1 and 5 for the active vision provider")
        return value

    @field_validator("request_timeout_seconds")
    @classmethod
    def validate_request_timeout(cls, value: int) -> int:
        if not 5 <= value <= 250:
            raise ValueError("request_timeout_seconds must be between 5 and 250")
        return value

    @field_validator("cloudflare_ai_model")
    @classmethod
    def validate_cloudflare_model(cls, value: str) -> str:
        if not re.fullmatch(r"@cf/[a-z0-9-]+/[a-z0-9_.-]+", value.strip()):
            raise ValueError("cloudflare_ai_model must be a valid pinned @cf model identifier")
        return value.strip()

    @field_validator("cloudflare_vision_model")
    @classmethod
    def validate_cloudflare_vision_model(cls, value: str) -> str:
        if not re.fullmatch(r"@cf/[a-z0-9-]+/[a-z0-9_.-]+", value.strip()):
            raise ValueError("cloudflare_vision_model must be a valid pinned @cf model identifier")
        return value.strip()


@lru_cache
def get_settings() -> Settings:
    return Settings()
