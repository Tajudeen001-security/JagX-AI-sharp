"""Failure-mode and evidence hygiene tests for live research retrieval."""

import httpx
import pytest

from jagx_sharp.config import Settings
from jagx_sharp.research import ResearchUnavailable, search_web


@pytest.mark.asyncio
async def test_research_requires_a_server_side_api_key():
    with pytest.raises(ResearchUnavailable, match="TAVILY_API_KEY"):
        await search_web("current topic", Settings(_env_file=None))


@pytest.mark.asyncio
async def test_research_translates_network_timeouts(monkeypatch):
    class TimeoutClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            raise httpx.ReadTimeout("upstream timeout")

    monkeypatch.setattr("jagx_sharp.research.httpx.AsyncClient", TimeoutClient)
    settings = Settings(_env_file=None)
    settings.tavily_api_key = "test-key"

    with pytest.raises(ResearchUnavailable, match="timed out"):
        await search_web("current topic", settings)


@pytest.mark.asyncio
async def test_research_deduplicates_urls_and_discards_invalid_sources(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "results": [
                    {"title": "First source", "url": "https://example.com/a", "content": "Evidence A"},
                    {"title": "Duplicate", "url": "https://example.com/a", "content": "Duplicate"},
                    {"title": "Invalid scheme", "url": "javascript:alert(1)", "content": "Bad"},
                    {"title": "Second source", "url": "https://example.com/b", "content": "Evidence B"},
                ]
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            return FakeResponse()

    monkeypatch.setattr("jagx_sharp.research.httpx.AsyncClient", FakeClient)
    settings = Settings(_env_file=None)
    settings.tavily_api_key = "test-key"

    sources = await search_web("  current   topic  ", settings)

    assert [source["url"] for source in sources] == [
        "https://example.com/a",
        "https://example.com/b",
    ]
    assert sources[0]["content"] == "Evidence A"


@pytest.mark.asyncio
async def test_research_rejects_empty_source_sets(monkeypatch):
    class EmptyResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"results": []}

    class EmptyClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            return EmptyResponse()

    monkeypatch.setattr("jagx_sharp.research.httpx.AsyncClient", EmptyClient)
    settings = Settings(_env_file=None)
    settings.tavily_api_key = "test-key"

    with pytest.raises(ResearchUnavailable, match="No matching live research sources"):
        await search_web("a niche query", settings)
