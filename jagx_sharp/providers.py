"""Provider adapters for Responses API and Anthropic Messages API.

Provider credentials stay on the server. Cross-provider fallback is opt-in because
it can transfer user prompts and attachments to another data processor.
"""

from __future__ import annotations

from typing import Any

import httpx

from jagx_sharp.config import Settings
from jagx_sharp.schemas import ChatMessage


class ProviderUnavailable(RuntimeError):
    """Raised when a configured model provider cannot produce a usable answer."""


def _as_responses_content(content: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    """Convert the platform's neutral content format to Responses API input blocks."""
    if isinstance(content, str):
        return content

    converted: list[dict[str, Any]] = []
    for part in content:
        kind = part.get("type")
        if kind == "text":
            converted.append({"type": "input_text", "text": str(part.get("text", ""))})
        elif kind == "image_url":
            image = part.get("image_url", {})
            url = image.get("url") if isinstance(image, dict) else None
            if isinstance(url, str) and url.startswith("data:image/"):
                converted.append({"type": "input_image", "image_url": url})
    return converted


def _as_chat_completions_content(content: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    """Convert neutral content into OpenAI-compatible Chat Completions blocks."""
    if isinstance(content, str):
        return content
    converted: list[dict[str, Any]] = []
    for part in content:
        if part.get("type") == "text":
            converted.append({"type": "text", "text": str(part.get("text", ""))})
        elif part.get("type") == "image_url":
            image = part.get("image_url", {})
            url = image.get("url") if isinstance(image, dict) else None
            if isinstance(url, str) and url.startswith("data:image/"):
                converted.append({"type": "image_url", "image_url": {"url": url}})
    return converted


def _as_anthropic_content(content: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    """Convert the platform's neutral content format to Anthropic content blocks."""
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
    return converted


def _extract_responses_text(data: dict[str, Any]) -> str:
    """Extract visible assistant text without exposing reasoning or hidden payloads."""
    direct = data.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()

    chunks: list[str] = []
    for item in data.get("output", []):
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        if item.get("role") != "assistant":
            continue
        for block in item.get("content", []):
            if isinstance(block, dict) and block.get("type") in {"output_text", "text"}:
                value = block.get("text")
                if isinstance(value, str) and value.strip():
                    chunks.append(value)
    return "\n".join(chunks).strip()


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
        if self.settings.qwen_local_enabled and self.settings.qwen_local_base_url:
            available.append("qwen_local")
        if self.settings.cloudflare_ai_base_url and self.settings.cloudflare_ai_api_key:
            available.append("cloudflare")
        return available

    async def _responses(
        self,
        provider: str,
        messages: list[ChatMessage],
        model: str | None,
        reasoning_effort: str,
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
            "input": [
                {"role": item.role, "content": _as_responses_content(item.content)}
                for item in messages
            ],
            "reasoning": {"effort": reasoning_effort},
            "max_output_tokens": max_output_tokens,
            # Stateless by default: no provider-side conversation history is required.
            "store": False,
        }
        async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
            response = await client.post(
                f"{base_url.rstrip('/')}/responses",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
        if response.is_error:
            raise ProviderUnavailable(
                f"{provider} returned HTTP {response.status_code}: {response.text[:500]}"
            )

        data = response.json()
        output = _extract_responses_text(data)
        if not output:
            status = data.get("status", "unknown")
            details = data.get("incomplete_details") or {}
            reason = details.get("reason", "no visible assistant text")
            raise ProviderUnavailable(f"{provider} response status={status}: {reason}")
        return output, str(data.get("model") or model or default_model)

    async def _anthropic(
        self,
        messages: list[ChatMessage],
        model: str | None,
        reasoning_effort: str,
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
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": reasoning_effort},
            "system": "\n\n".join(x for x in system_parts if isinstance(x, str)),
            "messages": conversation,
        }
        async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
            response = await client.post(
                f"{self.settings.anthropic_base_url.rstrip('/')}/v1/messages",
                headers={
                    "x-api-key": self.settings.anthropic_api_key,
                    "anthropic-version": "2026-10-21",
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
            block.get("text", "")
            for block in data.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
        if not output:
            raise ProviderUnavailable("anthropic returned empty output")
        return output, str(data.get("model") or model or self.settings.anthropic_model)


    async def _qwen_local(
        self,
        messages: list[ChatMessage],
        model: str | None,
        reasoning_effort: str,
        max_output_tokens: int,
    ) -> tuple[str, str]:
        """Call a self-hosted Qwen4 vLLM/SGLang OpenAI-compatible endpoint."""
        payload = {
            "model": model or self.settings.qwen_local_model,
            "messages": [
                {"role": item.role, "content": _as_chat_completions_content(item.content)}
                for item in messages
            ],
            "max_tokens": max_output_tokens,
            "temperature": 1.0 if reasoning_effort in {"high", "xhigh"} else 0.7,
            "top_p": 0.95 if reasoning_effort in {"high", "xhigh"} else 0.8,
            "extra_body": {
                "chat_template_kwargs": {
                    "preserve_thinking": False,
                    "reasoning_effort": "xhigh" if reasoning_effort == "xhigh" else reasoning_effort,
                }
            },
        }
        async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
            response = await client.post(
                f"{self.settings.qwen_local_base_url.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.settings.qwen_local_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
        if response.is_error:
            raise ProviderUnavailable(
                f"qwen_local returned HTTP {response.status_code}: {response.text[:500]}"
            )
        data = response.json()
        choices = data.get("choices", [])
        output = ""
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message", {})
            if isinstance(message, dict):
                output = str(message.get("content") or "").strip()
        if not output:
            raise ProviderUnavailable("qwen_local returned empty visible output")
        return output, str(data.get("model") or model or self.settings.qwen_local_model)


    async def _cloudflare(
        self,
        messages: list[ChatMessage],
        model: str | None,
        reasoning_effort: str,
        max_output_tokens: int,
        agent_mode: bool = False,
    ) -> tuple[str, str, dict[str, Any]]:
        """Call the JagX AI Sharp Cloudflare Worker using a server-side bearer secret."""
        if not self.settings.cloudflare_ai_api_key:
            raise ProviderUnavailable("Cloudflare JagX API key is not configured")
        cloudflare_model = "@cf/qwen/qwen3.8-27b"
        if model and model != cloudflare_model:
            raise ProviderUnavailable(
                f"Cloudflare Worker is pinned to {cloudflare_model}; custom model overrides are unsupported"
            )
        max_image_data_url_chars = int(5 * 1024 * 1024 * 1.4 + 128)
        for message in messages:
            if not isinstance(message.content, list):
                continue
            for part in message.content:
                if part.get("type") != "image_url":
                    continue
                image = part.get("image_url", {})
                image_url = image.get("url") if isinstance(image, dict) else None
                if isinstance(image_url, str) and image_url.startswith("data:image/"):
                    if len(image_url) > max_image_data_url_chars:
                        raise ProviderUnavailable(
                            "Cloudflare image input is limited to 5 MB; use a smaller image"
                        )
        system_prompt = "\n\n".join(
            item.content for item in messages
            if item.role == "system" and isinstance(item.content, str)
        )
        conversation = [
            {"role": item.role, "content": _as_chat_completions_content(item.content)}
            for item in messages
            if item.role in {"user", "assistant"}
        ]
        if len(conversation) > 40:
            raise ProviderUnavailable("Cloudflare Worker accepts at most 40 conversation messages")
        payload = {
            "mode": "agent" if agent_mode else "chat",
            "messages": conversation,
            "system_prompt": system_prompt[:8000],
            "reasoning_effort": "xhigh" if reasoning_effort in {"high", "xhigh"} else reasoning_effort if reasoning_effort in {"low", "medium"} else "medium",
            "max_output_tokens": min(max_output_tokens, 8192),
        }
        async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
            endpoint = "/v1/agent/run" if agent_mode else "/v1/chat"
            response = await client.post(
                f"{self.settings.cloudflare_ai_base_url.rstrip('/')}{endpoint}",
                headers={
                    "Authorization": f"Bearer {self.settings.cloudflare_ai_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
        if response.is_error:
            raise ProviderUnavailable(
                f"cloudflare JagX Worker returned HTTP {response.status_code}: {response.text[:500]}"
            )
        data = response.json()
        output = data.get("output")
        if not isinstance(output, str) or not output.strip():
            raise ProviderUnavailable("cloudflare JagX Worker returned no visible output")
        metadata = {
            "tool_calls": int(data.get("tool_calls") or 0),
            "tool_limit_reached": bool(data.get("tool_limit_reached", False)),
            "usage": data.get("usage"),
        }
        return output.strip(), str(data.get("model") or model or "@cf/qwen/qwen3.8-27b"), metadata

    async def complete(
        self,
        messages: list[ChatMessage],
        provider: str | None = None,
        model: str | None = None,
        reasoning_effort: str = "medium",
        max_output_tokens: int = 2048,
        task_mode: str = "chat",
    ) -> tuple[str, str, str, dict[str, Any]]:
        preferred = provider or self.settings.default_provider
        available = self.available()
        priorities = {
            "coding": ["anthropic", "openai", "xai", "cloudflare", "qwen_local"],
            "engineering": ["anthropic", "openai", "xai", "cloudflare", "qwen_local"],
            "research": ["openai", "anthropic", "xai", "cloudflare", "qwen_local"],
            "data_science": ["openai", "anthropic", "xai", "cloudflare", "qwen_local"],
            "product_design": ["anthropic", "openai", "cloudflare", "xai", "qwen_local"],
            "education": ["cloudflare", "openai", "anthropic", "xai", "qwen_local"],
            "chat": ["openai", "anthropic", "xai", "cloudflare", "qwen_local"],
        }
        if task_mode == "agent":
            if preferred not in {"auto", "cloudflare"}:
                raise ProviderUnavailable(
                    "Agent tool execution is currently available through the Cloudflare JagX Worker only"
                )
            if "cloudflare" not in available:
                raise ProviderUnavailable(
                    "Agent mode requires a configured Cloudflare JagX Worker API key"
                )
            candidates = ["cloudflare"]
        elif preferred == "auto":
            ranked = [name for name in priorities.get(task_mode, priorities["chat"]) if name in available]
            candidates = ranked if self.settings.allow_provider_fallback else ranked[:1]
        else:
            candidates = [preferred]
            if self.settings.allow_provider_fallback and provider is None:
                candidates += [name for name in available if name != preferred]

        errors: list[str] = []
        for candidate in candidates:
            try:
                metadata: dict[str, Any] = {}
                if candidate in {"openai", "xai"}:
                    output, resolved_model = await self._responses(
                        candidate, messages, model, reasoning_effort, max_output_tokens
                    )
                elif candidate == "anthropic":
                    output, resolved_model = await self._anthropic(
                        messages, model, reasoning_effort, max_output_tokens
                    )
                elif candidate == "qwen_local":
                    if not self.settings.qwen_local_enabled:
                        raise ProviderUnavailable(
                            "Qwen local provider is disabled; set JAGX_QWEN_LOCAL_ENABLED=true "
                            "after deploying the server"
                        )
                    output, resolved_model = await self._qwen_local(
                        messages, model, reasoning_effort, max_output_tokens
                    )
                elif candidate == "cloudflare":
                    output, resolved_model, metadata = await self._cloudflare(
                        messages,
                        model,
                        reasoning_effort,
                        max_output_tokens,
                        agent_mode=task_mode == "agent",
                    )
                else:
                    raise ProviderUnavailable(f"unsupported provider: {candidate}")
                return output, candidate, resolved_model, metadata
            except (ProviderUnavailable, httpx.HTTPError) as exc:
                errors.append(f"{candidate}: {exc}")

        raise ProviderUnavailable("; ".join(errors) or "No configured model provider")
