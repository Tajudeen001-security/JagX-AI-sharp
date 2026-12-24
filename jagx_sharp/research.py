"""Optional web research connector with compact source attribution."""

import httpx

from jagx_sharp.config import Settings


class ResearchUnavailable(RuntimeError):
    pass


async def search_web(query: str, settings: Settings) -> list[dict[str, str]]:
    if not settings.tavily_api_key:
        raise ResearchUnavailable("Research mode requires TAVILY_API_KEY")
    if not query.strip():
        raise ResearchUnavailable("Research query cannot be empty")
    async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
        response = await client.post(
            "https://api.tavily.com/search",
            json={
                "api_key": settings.tavily_api_key,
                "query": query[:800],
                "search_depth": "advanced",
                "max_results": 6,
                "include_answer": False,
                "include_raw_content": False,
            },
        )
    if response.is_error:
        raise ResearchUnavailable(f"Research search failed with HTTP {response.status_code}")
    results = response.json().get("results", [])
    return [
        {
            "title": str(item.get("title", ""))[:300],
            "url": str(item.get("url", ""))[:1000],
            "content": str(item.get("content", ""))[:2500],
        }
        for item in results
        if item.get("url")
    ]
