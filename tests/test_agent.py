import pytest

from jagx_sharp.agent import Agent
from jagx_sharp.config import Settings
from jagx_sharp.providers import ProviderUnavailable
from jagx_sharp.providers import ProviderUnavailable
from jagx_sharp.schemas import ChatMessage, ChatRequest


class FakeGateway:
    def __init__(self, settings):
        self.calls = 0

    async def complete(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return "Initial draft", "openai", "test-model", {}
        return "Corrected final answer", "openai", "test-model", {}


@pytest.mark.asyncio
async def test_quality_check_runs_a_second_pass_and_returns_corrected_answer(monkeypatch):
    monkeypatch.setattr("jagx_sharp.agent.ModelGateway", FakeGateway)
    request = ChatRequest(
        mode="coding",
        quality_check=True,
        messages=[ChatMessage(role="user", content="Write a safe parser with tests.")],
    )

    result = await Agent(Settings(_env_file=None)).run(request)

    assert result["output"] == "Corrected final answer"
    assert result["quality_check"]["requested"] is True
    assert result["quality_check"]["performed"] is True
    assert result["quality_check"]["method"] == "same-model second pass"
    assert result["provider_metadata"] == {}


@pytest.mark.asyncio
async def test_quality_check_is_not_run_unless_requested(monkeypatch):
    monkeypatch.setattr("jagx_sharp.agent.ModelGateway", FakeGateway)
    request = ChatRequest(
        mode="chat",
        messages=[ChatMessage(role="user", content="Hello")],
    )

    result = await Agent(Settings(_env_file=None)).run(request)

    assert result["output"] == "Initial draft"
    assert result["quality_check"]["requested"] is False
    assert result["quality_check"]["performed"] is False



class FailingReviewGateway:
    def __init__(self, settings):
        self.calls = 0

    async def complete(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return "Usable initial draft", "openai", "test-model", {}
        raise ProviderUnavailable("Review provider unavailable")


@pytest.mark.asyncio
async def test_failed_quality_check_preserves_initial_answer(monkeypatch):
    monkeypatch.setattr("jagx_sharp.agent.ModelGateway", FailingReviewGateway)
    request = ChatRequest(
        mode="engineering",
        quality_check=True,
        messages=[ChatMessage(role="user", content="Design a safe system.")],
    )

    result = await Agent(Settings(_env_file=None)).run(request)

    assert result["output"] == "Usable initial draft"
    assert result["quality_check"]["performed"] is False
    assert result["quality_check"]["result"] == "review pass unavailable; original answer retained"
