"""Validated request and response contracts for JagX AI Sharp."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ProviderName = Literal["auto", "jagx_model", "openai", "anthropic", "xai", "qwen_local", "cloudflare"]
MessagePart = dict[str, Any]


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"] = "user"
    content: str | list[MessagePart]

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str | list[MessagePart]) -> str | list[MessagePart]:
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("message content cannot be empty")
            if len(value) > 40_000:
                raise ValueError("a message cannot exceed 40,000 characters")
            return value

        if not value:
            raise ValueError("message content cannot be empty")
        if len(value) > 12:
            raise ValueError("a message can contain at most 12 content blocks")

        image_count = 0
        text_length = 0
        for part in value:
            kind = part.get("type")
            if kind == "text":
                text = part.get("text")
                if not isinstance(text, str):
                    raise ValueError("text content blocks must contain a string")
                text_length += len(text)
            elif kind == "image_url":
                image_count += 1
                image = part.get("image_url")
                url = image.get("url") if isinstance(image, dict) else None
                if not isinstance(url, str) or not url:
                    raise ValueError("image_url blocks must contain a non-empty URL")
                if len(url) > 7_100_000:
                    raise ValueError("each encoded image must be no larger than 5 MB")
            else:
                raise ValueError("only text and image_url content blocks are supported")

        if image_count > 4:
            raise ValueError("a message can contain at most four images")
        if text_length > 40_000:
            raise ValueError("combined text blocks cannot exceed 40,000 characters")
        return value


class ChatRequest(BaseModel):
    mode: Literal[
        "chat", "research", "engineering", "coding", "education",
        "data_science", "product_design", "agent"
    ] = "chat"
    messages: list[ChatMessage] = Field(min_length=1, max_length=40)
    provider: ProviderName | None = None
    model: str | None = Field(default=None, min_length=1, max_length=120)
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] = "high"
    max_output_tokens: int = Field(default=8192, ge=64, le=64000)
    quality_check: bool = Field(
        default=False,
        description=(
            "Run a second same-model verification and correction pass. This adds latency and "
            "model usage; it is not an independent audit."
        ),
    )

    @field_validator("model")
    @classmethod
    def validate_model_identifier(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or any(ord(char) < 32 for char in value)):
            raise ValueError("model identifier must be a non-empty printable string")
        return value.strip() if value is not None else None

    @field_validator("messages")
    @classmethod
    def system_messages_are_server_owned(cls, value: list[ChatMessage]) -> list[ChatMessage]:
        if any(message.role == "system" for message in value):
            raise ValueError("system messages are controlled by the JagX server")
        if not any(message.role == "user" for message in value):
            raise ValueError("at least one user message is required")
        return value

    @model_validator(mode="after")
    def validate_total_text_budget(self) -> "ChatRequest":
        total = 0
        for message in self.messages:
            if isinstance(message.content, str):
                total += len(message.content)
            else:
                total += sum(
                    len(part.get("text", ""))
                    for part in message.content
                    if part.get("type") == "text" and isinstance(part.get("text"), str)
                )
        if total > 80_000:
            raise ValueError("combined conversation text cannot exceed 80,000 characters")
        return self


class ChatResponse(BaseModel):
    id: str
    provider: str
    model: str
    mode: str
    output: str
    sources: list[dict[str, str]] = Field(default_factory=list)
    safety: dict[str, Any] = Field(default_factory=dict)
    quality_check: dict[str, Any] | None = None
    provider_metadata: dict[str, Any] = Field(default_factory=dict)


class RoboticsPlanRequest(BaseModel):
    platform: Literal["mobile_robot", "industrial_robot", "vehicle_simulator", "other"]
    objective: str = Field(min_length=5, max_length=1000)
    environment_description: str = Field(default="", max_length=3000)
    simulation_only: bool = True
    provider: ProviderName | None = None
    model: str | None = Field(default=None, max_length=120)
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] = "high"
    max_output_tokens: int = Field(default=3000, ge=64, le=8192)
