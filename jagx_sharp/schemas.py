"""Public request and response models."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"] = "user"
    content: str | list[dict[str, Any]]

    @field_validator("content")
    @classmethod
    def content_not_empty(cls, value: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
        if isinstance(value, str) and not value.strip():
            raise ValueError("message content cannot be empty")
        if isinstance(value, list) and not value:
            raise ValueError("message content cannot be empty")
        return value


class ChatRequest(BaseModel):
    mode: Literal["chat", "research", "engineering", "coding", "education", "data_science", "product_design"] = "chat"
    messages: list[ChatMessage] = Field(min_length=1, max_length=60)
    provider: Literal["openai", "anthropic", "xai", "qwen_local", "cloudflare"] | None = None
    model: str | None = Field(default=None, max_length=120)
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] = "medium"
    max_output_tokens: int = Field(default=8192, ge=64, le=64000)

    @field_validator("messages")
    @classmethod
    def system_messages_are_server_owned(cls, value: list[ChatMessage]) -> list[ChatMessage]:
        if any(message.role == "system" for message in value):
            raise ValueError("system messages are controlled by the JagX server")
        return value


class RoboticsPlanRequest(BaseModel):
    platform: Literal["mobile_robot", "industrial_robot", "vehicle_simulator", "other"]
    objective: str = Field(min_length=5, max_length=1000)
    environment_description: str = Field(default="", max_length=3000)
    simulation_only: bool = True
    provider: Literal["openai", "anthropic", "xai", "qwen_local", "cloudflare"] | None = None
    model: str | None = Field(default=None, max_length=120)
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] = "medium"
    max_output_tokens: int = Field(default=3000, ge=64, le=64000)
