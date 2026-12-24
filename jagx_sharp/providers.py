"""Model provider adapters. Provider credentials stay on the server."""

from __future__ import annotations

from typing import Any

import httpx

from jagx_sharp.config import Settings
from jagx_sharp.schemas import ChatMessage


class ProviderUnavailable(RuntimeError):
    pass


def _as_openai_content(content: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    converted: list[dict[str, Any]] = []
    for part in content:
        kind = part.get("type")
        if kind == "text":
            converted.append({"type": "text", "text": str(part.get("text", ""))})
        elif kind == "image_url":
            image_url = part.get("image_url", {})
            if isinstance(image_url, dict) and image_url.get("url"):
                converted.append({"type": "image_url", "image_url": {"url": image_url["url"]}})
    return converted


def _as_anthropic_content(content: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    converted: list[dict[str, Any]] = []
    for part in content:
        if part.get("type") == "text":
            converted.append({"type": "text", "text": str(part.get("text", ""))})
        elif part.get("type") == "image_url":
            image_url = part.get("image_url", {})
            url = image_url.get("url", "") if isinstance(image_url, dict) else ""
            if url.startswith("data:image/") and ";base64," in url:
                header, encoded = url.split(",", 1)
                mime = header.split(";")[0].replace("data:", "", 1)
                converted.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": mime, "data": encoded},
                })
            elif url.startswith("https://"):
                converted.append({"type": "image", "source": {"type": "url", "url": url}})
    return converted


class ModelGateway:
    def __init__(self, settings: Settings):
        self.settings = settings

    def available(self) -> list[str]:
        available: list[str] = []
        if self.settings.openai_api_key:
            available.append("openai")
        if self.settings.anthropic_api_key:
            available.append("anthropic")
        if self.settings.xai_api_key:
            available.append("xai")
        return available

    async def _openai_compatible(
        self,
        provider: str,
        messages: list[ChatMessage],
        model: str | None,
        temperature: float,
        max_output_tokens: int,
    ) -> tuple[str, str]:
        if provider == "openai":
            api_key, base_url, default_model = (
                self.settings.openai_api_key,
                self.settings.openai_base_url,
                self.settings.openai_model,
            )
        else:
            api_key, base_url, default_model = (
                self.settings.xai_api_key,
                self.settings.xai_base_url,
                self.settings.xai_model,
            )
        if not api_key:
            raise ProviderUnavailable(f"{provider} API key is not configured")

        payload = {
            "model": model or default_model,
            "messages": [
                {"role": item.role, "content": _as_openai_content(item.content)}
                for item in messages
            ],
            "temperature": temperature,
            "max_tokens": max_output_tokens,
        }
        async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
            response = await client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            )
        if response.is_error:
            raise ProviderUnavailable(
                f"{provider} returned HTTP {response.status_code}: {response.text[:500]}"
            )
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise ProviderUnavailable(f"{provider} returned no choices")
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            content = "\n".join(
                str(block.get("text", "")) for block in content if isinstance(block, dict)
            )
        if not isinstance(content, str) or not content.strip():
            raise ProviderUnavailable(f"{provider} returned empty output")
        return content, str(data.get("model") or model or default_model)

    async def _anthropic(
        self,
        messages: list[ChatMessage],
        model: str | None,
        max_output_tokens: int,
    ) -> tuple[str, str]:
        if not self.settings.anthropic_api_key:
            raise ProviderUnavailable("anthropic API key is not configured")
        system_parts = [m.content for m in messages if m.role == "system"]
        conversation = [
            {"role": m.role, "content": _as_anthropic_content(m.content)}
            for m in messages
            if m.role in {"user", "assistant"}
        ]
        payload = {
            "model": model or self.settings.anthropic_model,
            "max_tokens": max_output_tokens,
            "system": "\n\n".join(x for x in system_parts if isinstance(x, str)),
            "messages": conversation,
        }
        async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
            response = await client.post(
                f"{self.settings.anthropic_base_url.rstrip('/')}/v1/messages",
                headers={
                    "x-api-key": self.settings.anthropic_api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json=payload,
            )
        if response.is_error:
            raise ProviderUnavailable(
                f"anthropic returned HTTP {response.status_code}: {response.text[:500]}"
            )
        data = response.json()
        output = "\n".join(
            block.get("text", "") for block in data.get("content", [])
            if block.get("type") == "text"
        ).strip()
        if not output:
            raise ProviderUnavailable("anthropic returned empty output")
        return output, str(data.get("model") or model or self.settings.anthropic_model)

    async def complete(
        self,
        messages: list[ChatMessage],
        provider: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
    ) -> tuple[str, str, str]:
        preferred = provider or self.settings.default_provider
        candidates = [preferred]
        if self.settings.allow_provider_fallback and provider is None:
            candidates += [name for name in self.available() if name != preferred]
        errors: list[str] = []
        for candidate in candidates:
            try:
                if candidate in {"openai", "xai"}:
                    output, resolved_model = await self._openai_compatible(
                        candidate, messages, model, temperature, max_output_tokens
                    )
                elif candidate == "anthropic":
                    output, resolved_model = await self._anthropic(
                        messages, model, max_output_tokens
                    )
                else:
                    raise ProviderUnavailable(f"unsupported provider: {candidate}")
                return output, candidate, resolved_model
            except (ProviderUnavailable, httpx.HTTPError) as exc:
                errors.append(f"{candidate}: {exc}")
        raise ProviderUnavailable("; ".join(errors) or "No configured model provider")
