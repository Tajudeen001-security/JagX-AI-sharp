"""Optional web research connector with safe failure handling and source attribution."""

import httpx

from jagx_sharp.config import Settings


class ResearchUnavailable(RuntimeError):
    """Raised when live retrieval is not configured or cannot be completed."""


async def search_web(query: str, settings: Settings) -> list[dict[str, str]]:
    if not settings.tavily_api_key:
        raise ResearchUnavailable("Research mode requires TAVILY_API_KEY")
    cleaned_query = " ".join(query.split())
    if not cleaned_query:
        raise ResearchUnavailable("Research query cannot be empty")

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(settings.request_timeout_seconds, connect=10.0)
        ) as client:
            response = await client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": settings.tavily_api_key,
                    "query": cleaned_query[:800],
                    "search_depth": "advanced",
                    "max_results": 6,
                    "include_answer": False,
                    "include_raw_content": False,
                },
            )
            response.raise_for_status()
            payload = response.json()
    except httpx.TimeoutException as exc:
        raise ResearchUnavailable("The research provider timed out; retry the search.") from exc
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        raise ResearchUnavailable(
            f"The research provider returned HTTP {status}; retry later."
        ) from exc
    except (httpx.RequestError, ValueError) as exc:
        raise ResearchUnavailable(
            "The research provider could not be reached or returned invalid data."
        ) from exc

    if not isinstance(payload, dict):
        raise ResearchUnavailable("The research provider returned an invalid response.")
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise ResearchUnavailable("The research provider returned an invalid result list.")

    sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for item in results:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if not isinstance(url, str) or not url.startswith(("https://", "http://")):
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        sources.append({
            "title": str(item.get("title", ""))[:300],
            "url": url[:1000],
            "content": str(item.get("content", ""))[:2500],
        })
        if len(sources) == 6:
            break

    if not sources:
        raise ResearchUnavailable(
            "No matching live research sources were found. Refine the query and try again."
        )
    return sources
