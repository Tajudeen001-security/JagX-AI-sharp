from jagx_sharp.providers import _as_responses_content, _extract_responses_text


def test_responses_content_maps_text_and_image_blocks():
    data_url = "data:image/png;base64,aGVsbG8="
    result = _as_responses_content([
        {"type": "text", "text": "Read the diagram"},
        {"type": "image_url", "image_url": {"url": data_url}},
    ])
    assert result == [
        {"type": "input_text", "text": "Read the diagram"},
        {"type": "input_image", "image_url": data_url},
    ]


def test_responses_content_ignores_non_user_remote_image_urls():
    result = _as_responses_content([
        {"type": "image_url", "image_url": {"url": "https://untrusted.example/image.png"}},
    ])
    assert result == []


def test_response_parser_returns_only_visible_assistant_text():
    result = _extract_responses_text({
        "output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "private reasoning"}]},
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "The answer is 42."}
            ]},
        ]
    })
    assert result == "The answer is 42."
    assert "private reasoning" not in result


def test_response_parser_prefers_output_text():
    result = _extract_responses_text({
        "output_text": "Primary response",
        "output": [],
    })
    assert result == "Primary response"

from jagx_sharp.providers import _as_anthropic_content


def test_anthropic_image_content_is_converted_to_base64_source():
    data_url = "data:image/jpeg;base64,aGVsbG8="
    result = _as_anthropic_content([
        {"type": "text", "text": "Inspect this image"},
        {"type": "image_url", "image_url": {"url": data_url}},
    ])
    assert result == [
        {"type": "text", "text": "Inspect this image"},
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": "aGVsbG8=",
            },
        },
    ]


from typing import Any, ClassVar

import pytest

from jagx_sharp.config import Settings
from jagx_sharp.providers import ModelGateway, ProviderUnavailable
from jagx_sharp.schemas import ChatMessage


class FakeResponse:
    is_error = False
    status_code = 200
    text = ""

    def json(self):
        return {
            "id": "resp_test",
            "model": "test-model",
            "output_text": "Mocked model answer",
            "content": [{"type": "text", "text": "Mocked model answer"}],
        }


class FakeAsyncClient:
    requests: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, *args, **kwargs):
        self.timeout = kwargs.get("timeout")

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, url, headers=None, json=None):
        self.__class__.requests.append({"url": url, "headers": headers, "json": json})
        return FakeResponse()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "expected_url"),
    [
        ("openai", "https://api.openai.com/v1/responses"),
        ("xai", "https://api.grok.com/v1/responses"),
    ],
)
async def test_reasoning_providers_use_responses_api(monkeypatch, provider, expected_url):
    FakeAsyncClient.requests = []
    monkeypatch.setattr("jagx_sharp.providers.httpx.AsyncClient", FakeAsyncClient)

    settings = Settings(_env_file=None)
    if provider == "openai":
        settings.openai_api_key = "test-openai-key"
    else:
        settings.xai_api_key = "test-xai-key"

    output, used_provider, used_model, metadata = await ModelGateway(settings).complete(
        messages=[ChatMessage(role="user", content="Solve this carefully.")],
        provider=provider,
        reasoning_effort="xhigh",
        max_output_tokens=8000,
    )

    assert output == "Mocked model answer"
    assert used_provider == provider
    assert used_model == "test-model"
    assert metadata == {}
    sent = FakeAsyncClient.requests[0]
    assert sent["url"] == expected_url
    assert sent["json"]["reasoning"] == {"effort": "xhigh"}
    assert sent["json"]["max_output_tokens"] == 8000
    assert sent["json"]["store"] is False
    assert sent["json"]["input"][0]["role"] == "user"


@pytest.mark.asyncio
async def test_claude_messages_api_uses_adaptive_thinking_and_effort(monkeypatch):
    FakeAsyncClient.requests = []
    monkeypatch.setattr("jagx_sharp.providers.httpx.AsyncClient", FakeAsyncClient)

    settings = Settings(_env_file=None)
    settings.anthropic_api_key = "test-anthropic-key"

    output, used_provider, used_model, metadata = await ModelGateway(settings).complete(
        messages=[ChatMessage(role="user", content="Review this system design.")],
        provider="anthropic",
        reasoning_effort="high",
        max_output_tokens=16000,
    )

    assert output == "Mocked model answer"
    assert used_provider == "anthropic"
    assert used_model == "test-model"
    assert metadata == {}
    sent = FakeAsyncClient.requests[0]
    assert sent["url"] == "https://api.anthropic.com/v1/messages"
    assert sent["json"]["thinking"] == {"type": "adaptive"}
    assert sent["json"]["output_config"] == {"effort": "high"}
    assert sent["headers"]["anthropic-version"] == "2026-10-21"


@pytest.mark.asyncio
async def test_qwen_local_provider_uses_openai_compatible_chat_completions(monkeypatch):
    FakeAsyncClient.requests = []

    class QwenResponse(FakeResponse):
        def json(self):
            return {
                "model": "Qwen/Qwen4-35B-A3B",
                "choices": [{"message": {"content": "Qwen local answer"}}],
            }

    class QwenClient(FakeAsyncClient):
        async def post(self, url, headers=None, json=None):
            self.__class__.requests.append({"url": url, "headers": headers, "json": json})
            return QwenResponse()

    monkeypatch.setattr("jagx_sharp.providers.httpx.AsyncClient", QwenClient)
    settings = Settings(_env_file=None)
    settings.qwen_local_enabled = True
    settings.qwen_local_base_url = "http://qwen.internal:8001/v1"
    settings.qwen_local_api_key = "test-local-key"
    settings.qwen_local_model = "Qwen/Qwen4-35B-A3B"

    output, provider, model, metadata = await ModelGateway(settings).complete(
        messages=[ChatMessage(role="user", content="Inspect this image.")],
        provider="qwen_local",
        reasoning_effort="high",
        max_output_tokens=2048,
    )

    assert output == "Qwen local answer"
    assert provider == "qwen_local"
    assert model == "Qwen/Qwen4-35B-A3B"
    assert metadata == {}
    sent = QwenClient.requests[0]
    assert sent["url"] == "http://qwen.internal:8001/v1/chat/completions"
    assert sent["headers"]["Authorization"] == "Bearer test-local-key"
    assert sent["json"]["extra_body"]["chat_template_kwargs"]["reasoning_effort"] == "high"

@pytest.mark.asyncio
async def test_cloudflare_jagx_worker_provider_uses_server_bearer_key(monkeypatch):
    FakeAsyncClient.requests = []
    monkeypatch.setattr("jagx_sharp.providers.httpx.AsyncClient", FakeAsyncClient)

    class JagXWorkerResponse(FakeResponse):
        def json(self):
            return {
                "provider": "cloudflare-workers-ai",
                "model": "@cf/qwen/qwen3.8-27b",
                "output": "JagX Cloudflare model answer",
            }

    class JagXWorkerClient(FakeAsyncClient):
        async def post(self, url, headers=None, json=None):
            self.__class__.requests.append({"url": url, "headers": headers, "json": json})
            return JagXWorkerResponse()

    monkeypatch.setattr("jagx_sharp.providers.httpx.AsyncClient", JagXWorkerClient)
    settings = Settings(_env_file=None)
    settings.cloudflare_ai_base_url = "https://jagx-ai-sharp.example.workers.dev"
    settings.cloudflare_ai_api_key = "test-worker-secret"

    output, provider, model, metadata = await ModelGateway(settings).complete(
        messages=[
            ChatMessage(role="system", content="You are in coding mode. Return tests."),
            ChatMessage(role="user", content="Write a safe parser."),
        ],
        provider="cloudflare",
        reasoning_effort="high",
        max_output_tokens=5000,
    )

    assert output == "JagX Cloudflare model answer"
    assert provider == "cloudflare"
    assert model == "@cf/qwen/qwen3.8-27b"
    sent = JagXWorkerClient.requests[0]
    assert sent["url"] == "https://jagx-ai-sharp.example.workers.dev/v1/chat"
    assert sent["headers"]["Authorization"] == "Bearer test-worker-secret"
    assert sent["json"]["system_prompt"] == "You are in coding mode. Return tests."
    assert sent["json"]["reasoning_effort"] == "xhigh"
    assert metadata["tool_calls"] == 0



@pytest.mark.asyncio
async def test_agent_mode_can_plan_without_claiming_direct_rest_tool_execution(monkeypatch):
    class DirectCloudflareResponse(FakeResponse):
        def json(self):
            return {
                "success": True,
                "result": {
                    "model": "@cf/openai/gpt-oss-120b",
                    "status": "completed",
                    "output_text": "Here is a verified task plan.",
                },
                "errors": [],
            }

    class DirectCloudflareClient(FakeAsyncClient):
        async def post(self, url, headers=None, json=None):
            self.__class__.requests.append({"url": url, "headers": headers, "json": json})
            return DirectCloudflareResponse()

    DirectCloudflareClient.requests = []
    monkeypatch.setattr("jagx_sharp.providers.httpx.AsyncClient", DirectCloudflareClient)
    settings = Settings(_env_file=None)
    settings.cloudflare_account_id = "test-account-id"
    settings.cloudflare_api_token = "test-workers-ai-token"

    output, provider, model, metadata = await ModelGateway(settings).complete(
        messages=[
            ChatMessage(role="system", content="Plan carefully; do not claim to run tools."),
            ChatMessage(role="user", content="Plan a secure release."),
        ],
        provider="auto",
        task_mode="agent",
        reasoning_effort="high",
        max_output_tokens=2048,
    )

    assert output == "Here is a verified task plan."
    assert provider == "cloudflare"
    assert model == "@cf/openai/gpt-oss-120b"
    assert metadata["transport"] == "cloudflare_workers_ai_rest"
    assert metadata["api_family"] == "responses"
    assert metadata["tool_calls"] == 0
    assert metadata["tools_used"] == []
    assert metadata["agent_tool_execution"] is True


@pytest.mark.asyncio
async def test_cloudflare_agent_executes_only_allowlisted_calculator_tool(monkeypatch):
    class ToolCallResponse(FakeResponse):
        def json(self):
            return {
                "success": True,
                "result": {
                    "model": "@cf/openai/gpt-oss-120b",
                    "status": "completed",
                    "output": [{
                        "id": "fc_test",
                        "type": "function_call",
                        "call_id": "call_test",
                        "name": "calculator",
                        "arguments": '{"expression":"381 * 427"}',
                        "status": "completed",
                    }],
                    "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
                },
                "errors": [],
            }

    class FinalAgentResponse(FakeResponse):
        def json(self):
            return {
                "success": True,
                "result": {
                    "model": "@cf/openai/gpt-oss-120b",
                    "status": "completed",
                    "output_text": "381 × 427 = 162,687. I used the calculator tool.",
                    "usage": {"input_tokens": 160, "output_tokens": 35, "total_tokens": 195},
                },
                "errors": [],
            }

    class ToolAgentClient(FakeAsyncClient):
        requests: ClassVar[list[dict[str, Any]]] = []
        responses: ClassVar[list[FakeResponse]] = [ToolCallResponse(), FinalAgentResponse()]

        async def post(self, url, headers=None, json=None):
            self.__class__.requests.append({"url": url, "headers": headers, "json": json})
            return self.__class__.responses[len(self.__class__.requests) - 1]

    ToolAgentClient.requests = []
    monkeypatch.setattr("jagx_sharp.providers.httpx.AsyncClient", ToolAgentClient)
    settings = Settings(_env_file=None)
    settings.cloudflare_account_id = "test-account-id"
    settings.cloudflare_api_token = "test-workers-ai-token"

    output, provider, model, metadata = await ModelGateway(settings).complete(
        messages=[
            ChatMessage(role="user", content="Use a calculator to calculate 381 multiplied by 427.")
        ],
        provider="auto",
        task_mode="agent",
        reasoning_effort="high",
        max_output_tokens=2048,
    )

    assert "162,687" in output
    assert provider == "cloudflare"
    assert model == "@cf/openai/gpt-oss-120b"
    assert metadata["tool_calls"] == 1
    assert metadata["tools_used"] == ["calculator"]
    assert metadata["agent_tool_execution"] is True
    assert ToolAgentClient.requests[0]["json"]["tool_choice"] == "auto"
    assert any(
        item.get("type") == "function_call_output"
        and item.get("call_id") == "call_test"
        and '"result":"162687"' in item.get("output", "")
        for item in ToolAgentClient.requests[1]["json"]["input"]
    )
    assert ToolAgentClient.requests[0]["json"]["tools"][0]["name"] == "calculator"


@pytest.mark.asyncio
async def test_cloudflare_direct_text_uses_gpt_oss_responses_api(monkeypatch):
    class DirectCloudflareResponse(FakeResponse):
        def json(self):
            return {
                "success": True,
                "result": {
                    "id": "resp-test-request",
                    "model": "@cf/openai/gpt-oss-120b",
                    "status": "completed",
                    "output_text": "Direct GPT-OSS answer.",
                    "usage": {"input_tokens": 12, "output_tokens": 8, "total_tokens": 20},
                },
                "errors": [],
            }

    class DirectCloudflareClient(FakeAsyncClient):
        async def post(self, url, headers=None, json=None):
            self.__class__.requests.append({"url": url, "headers": headers, "json": json})
            return DirectCloudflareResponse()

    DirectCloudflareClient.requests = []
    monkeypatch.setattr("jagx_sharp.providers.httpx.AsyncClient", DirectCloudflareClient)
    settings = Settings(_env_file=None)
    settings.cloudflare_account_id = "test-account-id"
    settings.cloudflare_api_token = "test-workers-ai-token"

    output, provider, model, metadata = await ModelGateway(settings).complete(
        messages=[
            ChatMessage(role="system", content="You are JagX AI Sharp."),
            ChatMessage(role="user", content="Explain secure API design."),
        ],
        provider="cloudflare",
        reasoning_effort="high",
        max_output_tokens=12000,
    )

    assert output == "Direct GPT-OSS answer."
    assert provider == "cloudflare"
    assert model == "@cf/openai/gpt-oss-120b"
    assert metadata["transport"] == "cloudflare_workers_ai_rest"
    assert metadata["api_family"] == "responses"
    assert metadata["response_complete"] is True
    assert metadata["vision_route"] is False
    assert metadata["reasoning_effort_requested"] == "high"
    assert metadata["reasoning_effort_applied"] == "medium"
    sent = DirectCloudflareClient.requests[0]
    assert sent["url"] == (
        "https://api.cloudflare.com/client/v4/accounts/test-account-id/"
        "ai/run/@cf/openai/gpt-oss-120b"
    )
    assert sent["headers"]["Authorization"] == "Bearer test-workers-ai-token"
    assert sent["json"]["input"][0] == {
        "role": "system", "content": "You are JagX AI Sharp."
    }
    assert sent["json"]["reasoning"] == {"effort": "medium"}
    assert sent["json"]["max_output_tokens"] == 8192
    assert sent["json"]["store"] is False


@pytest.mark.asyncio
async def test_cloudflare_retries_incomplete_response_at_low_effort(monkeypatch):
    class RetryResponse(FakeResponse):
        def __init__(self, payload):
            self.payload = payload
            self.is_error = False
            self.status_code = 200
            self.text = ""

        def json(self):
            return self.payload

    first = RetryResponse({
        "success": True,
        "result": {
            "model": "@cf/openai/gpt-oss-120b",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output_text": "",
            "usage": {"input_tokens": 10, "output_tokens": 200, "total_tokens": 210, "neurons": 5},
        },
        "errors": [],
    })
    second = RetryResponse({
        "success": True,
        "result": {
            "model": "@cf/openai/gpt-oss-120b",
            "status": "completed",
            "output_text": "Complete answer after retry.",
            "usage": {"input_tokens": 11, "output_tokens": 15, "total_tokens": 26, "neurons": 1},
        },
        "errors": [],
    })

    class RetryClient(FakeAsyncClient):
        requests: ClassVar[list[dict[str, Any]]] = []

        async def post(self, url, headers=None, json=None):
            self.__class__.requests.append({"url": url, "headers": headers, "json": json})
            return [first, second][len(self.__class__.requests) - 1]

    RetryClient.requests = []
    monkeypatch.setattr("jagx_sharp.providers.httpx.AsyncClient", RetryClient)
    settings = Settings(_env_file=None)
    settings.cloudflare_account_id = "test-account-id"
    settings.cloudflare_api_token = "test-workers-ai-token"

    output, provider, model, metadata = await ModelGateway(settings).complete(
        messages=[ChatMessage(role="user", content="Solve a difficult problem completely.")],
        provider="cloudflare",
        reasoning_effort="high",
        max_output_tokens=2048,
    )

    assert output == "Complete answer after retry."
    assert provider == "cloudflare"
    assert model == "@cf/openai/gpt-oss-120b"
    assert len(RetryClient.requests) == 2
    assert RetryClient.requests[0]["json"]["reasoning"] == {"effort": "medium"}
    assert RetryClient.requests[1]["json"]["reasoning"] == {"effort": "low"}
    assert metadata["reasoning_effort_requested"] == "high"
    assert metadata["reasoning_effort_applied"] == "low"
    assert metadata["reasoning_fallback_used"] is True
    assert metadata["response_complete"] is True
    assert metadata["usage"]["input_tokens"] == 21
    assert metadata["usage"]["output_tokens"] == 215
    assert metadata["usage"]["total_tokens"] == 236
    assert metadata["usage"]["neurons"] == 6


@pytest.mark.asyncio
async def test_cloudflare_rejects_incomplete_gpt_oss_output(monkeypatch):
    class IncompleteResponse(FakeResponse):
        def json(self):
            return {
                "success": True,
                "result": {
                    "model": "@cf/openai/gpt-oss-120b",
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "output_text": "This is only a partial answer",
                },
                "errors": [],
            }

    class IncompleteClient(FakeAsyncClient):
        async def post(self, url, headers=None, json=None):
            return IncompleteResponse()

    monkeypatch.setattr("jagx_sharp.providers.httpx.AsyncClient", IncompleteClient)
    settings = Settings(_env_file=None)
    settings.cloudflare_account_id = "test-account-id"
    settings.cloudflare_api_token = "test-workers-ai-token"

    with pytest.raises(ProviderUnavailable, match="could not produce a complete visible answer"):
        await ModelGateway(settings).complete(
            messages=[ChatMessage(role="user", content="Write a very long answer.")],
            provider="cloudflare",
            reasoning_effort="high",
            max_output_tokens=2048,
        )


@pytest.mark.asyncio
async def test_cloudflare_image_requests_use_qwen_vision_route(monkeypatch):
    class VisionResponse(FakeResponse):
        def json(self):
            return {
                "success": True,
                "result": {
                    "model": "@cf/qwen/qwen3.8-27b",
                    "choices": [{
                        "message": {"role": "assistant", "content": "The image is red."},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
                },
                "errors": [],
            }

    class VisionClient(FakeAsyncClient):
        async def post(self, url, headers=None, json=None):
            self.__class__.requests.append({"url": url, "headers": headers, "json": json})
            return VisionResponse()

    VisionClient.requests = []
    monkeypatch.setattr("jagx_sharp.providers.httpx.AsyncClient", VisionClient)
    settings = Settings(_env_file=None)
    settings.cloudflare_account_id = "test-account-id"
    settings.cloudflare_api_token = "test-workers-ai-token"
    image_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/f2sAAAAASUVORK5CYII="

    output, provider, model, metadata = await ModelGateway(settings).complete(
        messages=[ChatMessage(
            role="user",
            content=[
                {"type": "text", "text": "What is the dominant color?"},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        )],
        provider="cloudflare",
        reasoning_effort="high",
        max_output_tokens=1024,
    )

    assert output == "The image is red."
    assert provider == "cloudflare"
    assert model == "@cf/qwen/qwen3.8-27b"
    assert metadata["api_family"] == "chat_completions"
    assert metadata["response_complete"] is True
    assert metadata["vision_route"] is True
    assert metadata["reasoning_effort_applied"] == "medium"
    sent = VisionClient.requests[0]
    assert sent["url"].endswith("/ai/run/@cf/qwen/qwen3.8-27b")
    assert sent["json"]["messages"][0]["content"][1]["type"] == "image_url"


@pytest.mark.asyncio
async def test_auto_router_selects_specialist_provider_for_coding(monkeypatch):
    settings = Settings(_env_file=None)
    settings.default_provider = "auto"
    settings.allow_provider_fallback = False
    settings.anthropic_api_key = "anthropic-test-key"
    settings.openai_api_key = "openai-test-key"
    gateway = ModelGateway(settings)

    async def fake_anthropic(messages, model, reasoning_effort, max_output_tokens):
        return "Reviewed coding answer", "claude-test-model"

    monkeypatch.setattr(gateway, "_anthropic", fake_anthropic)
    output, provider, model, _metadata = await gateway.complete(
        messages=[ChatMessage(role="user", content="Design a secure API.")],
        task_mode="coding",
    )

    assert output == "Reviewed coding answer"
    assert provider == "anthropic"
    assert model == "claude-test-model"


def test_qwen_local_is_not_reported_available_until_explicitly_enabled():
    settings = Settings(_env_file=None)
    settings.openai_api_key = ""
    settings.anthropic_api_key = ""
    settings.xai_api_key = ""
    settings.cloudflare_ai_api_key = ""
    gateway = ModelGateway(settings)

    assert "qwen_local" not in gateway.available()
    settings.qwen_local_enabled = True
    assert "qwen_local" in gateway.available()



@pytest.mark.asyncio
async def test_cloudflare_agent_mode_uses_bounded_agent_endpoint_and_returns_tool_metadata(monkeypatch):
    class AgentResponse(FakeResponse):
        def json(self):
            return {
                "provider": "cloudflare-workers-ai",
                "model": "@cf/qwen/qwen3.8-27b",
                "output": "Calculated the result and prepared a plan.",
                "tool_calls": 2,
                "tool_limit_reached": False,
                "usage": {"prompt_tokens": 120, "completion_tokens": 80},
            }

    class AgentClient(FakeAsyncClient):
        async def post(self, url, headers=None, json=None):
            self.__class__.requests.append({"url": url, "headers": headers, "json": json})
            return AgentResponse()

    AgentClient.requests = []
    monkeypatch.setattr("jagx_sharp.providers.httpx.AsyncClient", AgentClient)
    settings = Settings(_env_file=None)
    settings.cloudflare_ai_api_key = "test-worker-secret"

    output, provider, model, metadata = await ModelGateway(settings).complete(
        messages=[ChatMessage(role="user", content="Calculate this and create a plan.")],
        provider="auto",
        task_mode="agent",
        reasoning_effort="high",
        max_output_tokens=4096,
    )

    assert output == "Calculated the result and prepared a plan."
    assert provider == "cloudflare"
    assert model == "@cf/qwen/qwen3.8-27b"
    assert metadata["tool_calls"] == 2
    assert metadata["tool_limit_reached"] is False
    sent = AgentClient.requests[0]
    assert sent["url"] == settings.cloudflare_ai_base_url + "/v1/agent/run"
    assert sent["json"]["mode"] == "agent"


@pytest.mark.asyncio
async def test_qwen_local_direct_selection_fails_when_provider_is_disabled():
    settings = Settings(_env_file=None)
    with pytest.raises(ProviderUnavailable, match="Qwen local provider is disabled"):
        await ModelGateway(settings).complete(
            messages=[ChatMessage(role="user", content="Hello")],
            provider="qwen_local",
        )



@pytest.mark.asyncio
async def test_cloudflare_rejects_model_override_and_oversized_image_before_network(monkeypatch):
    settings = Settings(_env_file=None)
    settings.cloudflare_ai_api_key = "test-worker-secret"
    gateway = ModelGateway(settings)

    with pytest.raises(ProviderUnavailable, match="custom model overrides are unsupported"):
        await gateway.complete(
            messages=[ChatMessage(role="user", content="Hello")],
            provider="cloudflare",
            model="some-other-model",
        )

    oversized_url = "data:image/png;base64," + ("A" * 7_000_000)
    message = ChatMessage(
        role="user",
        content=[{"type": "image_url", "image_url": {"url": oversized_url}}],
    )
    with pytest.raises(ProviderUnavailable, match="limited to 5 MB"):
        await gateway.complete(
            messages=[message],
            provider="cloudflare",
        )



@pytest.mark.asyncio
async def test_auto_routing_prefers_configured_jagx_owned_checkpoint(monkeypatch):
    class JagXResponse(FakeResponse):
        def json(self):
            return {
                "model": "jagwax/JagX-Seed-Model",
                "choices": [{"message": {"content": "JagX-owned model response"}}],
            }

    class JagXClient(FakeAsyncClient):
        async def post(self, url, headers=None, json=None):
            self.__class__.requests.append({"url": url, "headers": headers, "json": json})
            return JagXResponse()

    JagXClient.requests = []
    monkeypatch.setattr("jagx_sharp.providers.httpx.AsyncClient", JagXClient)
    settings = Settings(_env_file=None)
    settings.jagx_model_enabled = True
    settings.jagx_model_base_url = "https://inference.example.test/v1"
    settings.jagx_model_api_key = "test-owned-model-secret"
    settings.jagx_model_id = "jagwax/JagX-Seed-Model"

    output, provider, model, metadata = await ModelGateway(settings).complete(
        messages=[ChatMessage(role="user", content="Explain binary search.")],
        provider="auto",
        reasoning_effort="high",
        max_output_tokens=1024,
    )

    assert output == "JagX-owned model response"
    assert provider == "jagx_model"
    assert model == "jagwax/JagX-Seed-Model"
    assert metadata["owned_model_endpoint"] is True
    sent = JagXClient.requests[0]
    assert sent["url"] == "https://inference.example.test/v1/chat/completions"
    assert sent["headers"]["Authorization"] == "Bearer test-owned-model-secret"
    assert sent["json"]["model"] == "jagwax/JagX-Seed-Model"
    assert sent["json"]["stream"] is False


@pytest.mark.asyncio
async def test_jagx_text_checkpoint_rejects_image_requests(monkeypatch):
    settings = Settings(_env_file=None)
    settings.jagx_model_enabled = True
    settings.jagx_model_base_url = "https://inference.example.test/v1"
    settings.jagx_model_api_key = "test-owned-model-secret"

    with pytest.raises(ProviderUnavailable, match="text-only"):
        await ModelGateway(settings).complete(
            messages=[ChatMessage(
                role="user",
                content=[
                    {"type": "text", "text": "Describe this"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
                ],
            )],
            provider="jagx_model",
            max_output_tokens=256,
        )


@pytest.mark.asyncio
async def test_agent_auto_routing_prefers_owned_jagx_model_when_available(monkeypatch):
    class JagXResponse(FakeResponse):
        def json(self):
            return {
                "model": "jagwax/JagX-Seed-Model",
                "choices": [{"message": {"content": "I can prepare a task plan."}}],
            }

    class JagXClient(FakeAsyncClient):
        async def post(self, url, headers=None, json=None):
            self.__class__.requests.append({"url": url, "headers": headers, "json": json})
            return JagXResponse()

    JagXClient.requests = []
    monkeypatch.setattr("jagx_sharp.providers.httpx.AsyncClient", JagXClient)
    settings = Settings(_env_file=None)
    settings.jagx_model_enabled = True
    settings.jagx_model_base_url = "https://inference.example.test/v1"
    settings.jagx_model_api_key = "owned-secret"
    settings.jagx_model_id = "jagwax/JagX-Seed-Model"
    settings.cloudflare_account_id = "external-account"
    settings.cloudflare_api_token = "external-token"

    output, provider, model, metadata = await ModelGateway(settings).complete(
        messages=[ChatMessage(role="user", content="Plan a safe software release.")],
        provider="auto",
        task_mode="agent",
        reasoning_effort="medium",
        max_output_tokens=1024,
    )

    assert output == "I can prepare a task plan."
    assert provider == "jagx_model"
    assert model == "jagwax/JagX-Seed-Model"
    assert metadata["owned_model_endpoint"] is True
    assert len(JagXClient.requests) == 1
    assert JagXClient.requests[0]["url"] == "https://inference.example.test/v1/chat/completions"
