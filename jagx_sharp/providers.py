"""Provider adapters for Responses API and Anthropic Messages API.

Provider credentials stay on the server. Cross-provider fallback is opt-in because
it can transfer user prompts and attachments to another data processor.
"""

from __future__ import annotations

from typing import Any

import httpx

from jagx_sharp.config import Settings
from jagx_sharp.schemas import ChatMessage
from jagx_sharp.tools import (
    MAX_AGENT_ROUNDS,
    MAX_AGENT_TOOL_CALLS,
    agent_tool_schemas,
    execute_agent_tool,
)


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
        if (
            self.settings.jagx_model_enabled
            and self.settings.jagx_model_base_url
            and self.settings.jagx_model_api_key
        ):
            available.append("jagx_model")
        direct_cloudflare = bool(
            self.settings.cloudflare_account_id and self.settings.cloudflare_api_token
        )
        worker_cloudflare = bool(
            self.settings.cloudflare_ai_base_url and self.settings.cloudflare_ai_api_key
        )
        if direct_cloudflare or worker_cloudflare:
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


    async def _jagx_model(
        self,
        messages: list[ChatMessage],
        model: str | None,
        max_output_tokens: int,
    ) -> tuple[str, str]:
        """Call the privately served JagX-trained checkpoint through an OpenAI-compatible API."""
        if not (
            self.settings.jagx_model_enabled
            and self.settings.jagx_model_base_url
            and self.settings.jagx_model_api_key
        ):
            raise ProviderUnavailable("JagX-owned model endpoint is not fully configured")
        configured_model = self.settings.jagx_model_id
        if model and model != configured_model:
            raise ProviderUnavailable(
                "JagX model routing is pinned to the configured JagX-owned checkpoint"
            )
        payload = {
            "model": configured_model,
            "messages": [
                {"role": item.role, "content": _as_chat_completions_content(item.content)}
                for item in messages
            ],
            "max_tokens": min(max_output_tokens, 8192),
            "temperature": 0.3,
            "top_p": 0.9,
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
            response = await client.post(
                f"{self.settings.jagx_model_base_url.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.settings.jagx_model_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
        if response.is_error:
            raise ProviderUnavailable(
                f"jagx_model returned HTTP {response.status_code}: {response.text[:500]}"
            )
        data = response.json()
        choices = data.get("choices", [])
        output = ""
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message", {})
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    output = content.strip()
                elif isinstance(content, list):
                    output = "\\n".join(
                        str(block.get("text", "")) for block in content
                        if isinstance(block, dict) and isinstance(block.get("text"), str)
                    ).strip()
        if not output:
            raise ProviderUnavailable("JagX-owned model returned empty visible output")
        return output, str(data.get("model") or configured_model)


    async def _cloudflare_rest(
        self,
        messages: list[ChatMessage],
        model: str | None,
        reasoning_effort: str,
        max_output_tokens: int,
        agent_mode: bool = False,
    ) -> tuple[str, str, dict[str, Any]]:
        """Route text to GPT-OSS 120B and image requests to Qwen vision."""
        account_id = self.settings.cloudflare_account_id.strip()
        api_token = self.settings.cloudflare_api_token
        if not account_id or not api_token:
            raise ProviderUnavailable("Cloudflare account ID and API token are required")

        max_image_data_url_chars = int(5 * 1024 * 1024 * 4 / 3 + 256)
        has_images = False
        for message in messages:
            if not isinstance(message.content, list):
                continue
            for part in message.content:
                if part.get("type") != "image_url":
                    continue
                image = part.get("image_url", {})
                image_url = image.get("url") if isinstance(image, dict) else None
                if isinstance(image_url, str) and image_url.startswith("data:image/"):
                    has_images = True
                    if len(image_url) > max_image_data_url_chars:
                        raise ProviderUnavailable(
                            "Cloudflare image input is limited to 5 MB; use a smaller image"
                        )

        text_model = self.settings.cloudflare_ai_model
        vision_model = self.settings.cloudflare_vision_model
        selected_model = vision_model if has_images else text_model
        if model and model != selected_model:
            raise ProviderUnavailable(
                f"Cloudflare model is pinned to {selected_model} for this request type; "
                "custom model overrides are unsupported"
            )

        max_tokens = min(max_output_tokens, 8192)
        if selected_model == "@cf/openai/gpt-oss-120b":
            # High reasoning exhausted the output budget in live coding checks.
            # Medium is the strongest setting currently verified to return complete text.
            initial_effort = "low" if reasoning_effort == "low" else "medium"
            api_family = "responses"
        else:
            # Qwen is retained for image understanding. xhigh can consume the whole
            # budget in its private reasoning channel, so high/xhigh map to medium.
            initial_effort = "low" if reasoning_effort == "low" else "medium"
            api_family = "chat_completions"

        tools_enabled = bool(agent_mode and api_family == "responses" and not has_images)
        attempt_efforts = [initial_effort]
        if initial_effort != "low":
            attempt_efforts.append("low")

        url = (
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{account_id}/ai/run/{selected_model}"
        )
        usage_records: list[dict[str, Any]] = []
        data: dict[str, Any] = {}
        output = ""
        finish_reason: str | None = None
        applied_effort = initial_effort
        last_detail = "no visible answer"
        tool_calls_total = 0
        tools_used: list[str] = []
        tool_limit_reached = False

        try:
            async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
                for attempt_effort in attempt_efforts:
                    if api_family == "responses":
                        base_input = [
                            {"role": item.role, "content": _as_responses_content(item.content)}
                            for item in messages
                        ]
                    else:
                        base_input = None

                    attempt_tool_calls = 0
                    output = ""
                    for _agent_round in range(MAX_AGENT_ROUNDS if tools_enabled else 1):
                        if api_family == "responses":
                            tools_available = tools_enabled and attempt_tool_calls < MAX_AGENT_TOOL_CALLS
                            payload = {
                                "input": base_input,
                                "reasoning": {"effort": attempt_effort},
                                "max_output_tokens": max_tokens,
                                "store": False,
                                "stream": False,
                            }
                            if tools_available:
                                payload["tools"] = agent_tool_schemas()
                                payload["tool_choice"] = "auto"
                                payload["parallel_tool_calls"] = False
                            elif tools_enabled:
                                payload["tools"] = []
                                payload["tool_choice"] = "none"
                        else:
                            payload = {
                                "messages": [
                                    {"role": item.role, "content": _as_chat_completions_content(item.content)}
                                    for item in messages
                                ],
                                "max_tokens": max_tokens,
                                "temperature": 0.7,
                                "reasoning_effort": attempt_effort,
                                "chat_template_kwargs": {
                                    "enable_thinking": True,
                                    "clear_thinking": True,
                                },
                                "store": False,
                                "stream": False,
                            }

                        response = await client.post(
                            url,
                            headers={
                                "Authorization": f"Bearer {api_token}",
                                "Content-Type": "application/json",
                            },
                            json=payload,
                        )
                        if response.is_error:
                            raise ProviderUnavailable(
                                f"Cloudflare Workers AI returned HTTP {response.status_code}: {response.text[:500]}"
                            )
                        try:
                            envelope = response.json()
                        except ValueError as exc:
                            raise ProviderUnavailable("Cloudflare Workers AI returned invalid JSON.") from exc
                        data = envelope.get("result", envelope) if isinstance(envelope, dict) else {}
                        if not isinstance(data, dict):
                            raise ProviderUnavailable("Cloudflare Workers AI returned an invalid response.")

                        usage = data.get("usage")
                        if isinstance(usage, dict):
                            usage_records.append(usage)

                        function_calls = []
                        if api_family == "responses":
                            response_items = data.get("output", [])
                            if isinstance(response_items, list):
                                function_calls = [
                                    item for item in response_items
                                    if isinstance(item, dict) and item.get("type") == "function_call"
                                ]
                            if function_calls and tools_available:
                                tool_outputs = []
                                for call in function_calls:
                                    if attempt_tool_calls >= MAX_AGENT_TOOL_CALLS:
                                        tool_limit_reached = True
                                        break
                                    name = str(call.get("name", ""))
                                    call_id = call.get("call_id")
                                    arguments = call.get("arguments", "")
                                    if not isinstance(call_id, str) or not call_id:
                                        raise ProviderUnavailable(
                                            "Model returned a tool call without a valid call identifier."
                                        )
                                    tool_result = execute_agent_tool(name, arguments)
                                    tool_outputs.append({
                                        "type": "function_call_output",
                                        "call_id": call_id,
                                        "output": tool_result,
                                    })
                                    attempt_tool_calls += 1
                                    tool_calls_total += 1
                                    if (
                                        name in {"calculator", "project_plan", "get_capabilities"}
                                        and name not in tools_used
                                    ):
                                        tools_used.append(name)

                                # Responses API requires the assistant function-call item followed
                                # by the matching function_call_output item in the next input.
                                base_input.extend(function_calls[:len(tool_outputs)])
                                base_input.extend(tool_outputs)
                                if attempt_tool_calls >= MAX_AGENT_TOOL_CALLS:
                                    tool_limit_reached = True
                                continue

                            output = _extract_responses_text(data)
                            finish_reason = data.get("status")
                        else:
                            choices = data.get("choices", [])
                            output = ""
                            finish_reason = None
                            if choices and isinstance(choices[0], dict):
                                choice = choices[0]
                                message = choice.get("message", {})
                                if isinstance(message, dict) and isinstance(message.get("content"), str):
                                    output = message["content"].strip()
                                finish_reason = choice.get("finish_reason")

                        incomplete = finish_reason in {"incomplete", "failed", "length"}
                        if output and not incomplete:
                            applied_effort = attempt_effort
                            break

                        details = data.get("incomplete_details") or data.get("error")
                        errors = envelope.get("errors", []) if isinstance(envelope, dict) else []
                        provider_detail = "; ".join(
                            str(item.get("message", "")) for item in errors if isinstance(item, dict)
                        )
                        last_detail = str(details or provider_detail or finish_reason or "no visible answer")
                        output = ""
                        applied_effort = attempt_effort
                        break

                    if output:
                        break
        except httpx.TimeoutException as exc:
            raise ProviderUnavailable("Cloudflare model request timed out; try a shorter prompt.") from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailable("Cloudflare model could not be reached; retry shortly.") from exc

        if not output:
            raise ProviderUnavailable(
                f"Cloudflare Workers AI could not produce a complete visible answer ({last_detail[:300]}). "
                "Try a shorter prompt or a lower reasoning setting."
            )

        usage_summary: dict[str, Any] = {}
        for key in (
            "input_tokens", "output_tokens", "prompt_tokens",
            "completion_tokens", "total_tokens", "neurons",
        ):
            values = [
                record[key] for record in usage_records
                if isinstance(record.get(key), (int, float))
            ]
            if values:
                usage_summary[key] = sum(values)

        metadata = {
            "usage": usage_summary or (usage_records[-1] if usage_records else None),
            "finish_reason": finish_reason,
            "request_id": data.get("id"),
            "transport": "cloudflare_workers_ai_rest",
            "api_family": api_family,
            "reasoning_effort_requested": reasoning_effort,
            "reasoning_effort_applied": applied_effort,
            "reasoning_fallback_used": applied_effort != initial_effort,
            "response_complete": True,
            "vision_route": has_images,
        }
        if tools_enabled:
            metadata.update({
                "tool_calls": tool_calls_total,
                "tools_used": tools_used,
                "tool_limit_reached": tool_limit_reached,
                "agent_tool_execution": True,
            })
        if len(usage_records) > 1:
            metadata["attempt_usage"] = usage_records
        return output, str(data.get("model") or selected_model), metadata

    async def _cloudflare(
        self,
        messages: list[ChatMessage],
        model: str | None,
        reasoning_effort: str,
        max_output_tokens: int,
        agent_mode: bool = False,
    ) -> tuple[str, str, dict[str, Any]]:
        """Prefer direct Workers AI REST; retain the optional protected Worker bridge."""
        if self.settings.cloudflare_account_id and self.settings.cloudflare_api_token:
            # In agent mode the model may plan, but the direct REST adapter does not execute tools.
            return await self._cloudflare_rest(
                messages, model, reasoning_effort, max_output_tokens, agent_mode=agent_mode
            )
        if not self.settings.cloudflare_ai_api_key:
            raise ProviderUnavailable("Cloudflare Workers AI credentials are not configured")
        cloudflare_model = "@cf/qwen/qwen3.8-27b"
        if model and model != cloudflare_model:
            raise ProviderUnavailable(
                f"Cloudflare Worker is pinned to {cloudflare_model}; custom model overrides are unsupported"
            )
        max_image_data_url_chars = int(5 * 1024 * 1024 * 4 / 3 + 256)
        for message in messages:
            if not isinstance(message.content, list):
                continue
            for part in message.content:
                if part.get("type") != "image_url":
                    continue
                image = part.get("image_url", {})
                image_url = image.get("url") if isinstance(image, dict) else None
                if (
                    isinstance(image_url, str)
                    and image_url.startswith("data:image/")
                    and len(image_url) > max_image_data_url_chars
                ):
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
        has_images = any(
            isinstance(message.content, list)
            and any(part.get("type") == "image_url" for part in message.content)
            for message in messages
        )
        if preferred == "jagx_model" and has_images:
            raise ProviderUnavailable(
                "The current JagX seed checkpoint is text-only; use a configured vision route for images."
            )
        available = self.available()
        if has_images:
            available = [name for name in available if name != "jagx_model"]
        priorities = {
            "coding": ["jagx_model", "anthropic", "openai", "xai", "cloudflare", "qwen_local"],
            "engineering": ["jagx_model", "anthropic", "openai", "xai", "cloudflare", "qwen_local"],
            "research": ["jagx_model", "openai", "anthropic", "xai", "cloudflare", "qwen_local"],
            "data_science": ["jagx_model", "openai", "anthropic", "xai", "cloudflare", "qwen_local"],
            "product_design": ["jagx_model", "anthropic", "openai", "cloudflare", "xai", "qwen_local"],
            "education": ["jagx_model", "cloudflare", "openai", "anthropic", "xai", "qwen_local"],
            "chat": ["jagx_model", "openai", "anthropic", "xai", "cloudflare", "qwen_local"],
        }
        if task_mode == "agent":
            if preferred == "cloudflare":
                candidates = ["cloudflare"]
            elif preferred == "jagx_model":
                candidates = ["jagx_model"]
            elif preferred == "auto":
                # Prefer the JagX-owned model when it is configured. Cloudflare remains
                # available as a temporary tool-capable route until JagX tool use is shipped.
                candidates = (
                    ["jagx_model"] if "jagx_model" in available else ["cloudflare"]
                )
            else:
                raise ProviderUnavailable(
                    "Agent mode supports auto, jagx_model, or cloudflare providers."
                )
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
                elif candidate == "jagx_model":
                    output, resolved_model = await self._jagx_model(
                        messages, model, max_output_tokens
                    )
                    metadata = {
                        "owned_model_endpoint": True,
                        "transport": "private_openai_compatible_endpoint",
                        "checkpoint_lineage": (
                            "configured as a JagX-owned endpoint; verify the Hub training report "
                            "before enabling production traffic"
                        ),
                    }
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
