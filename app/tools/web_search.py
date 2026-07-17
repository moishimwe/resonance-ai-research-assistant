"""Web search via Tavily (with offline mock fallback)."""

from __future__ import annotations

import os

from langchain_core.tools import tool
from tavily import TavilyClient


def _mock_results(query: str) -> list[dict[str, str]]:
    return [{"title": "mock", "url": "https://example.com", "content": query}]


def _tavily_results(query: str, k: int) -> list[dict[str, str]]:
    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    response = client.search(query, max_results=k)
    return [
        {
            "title": str(item.get("title", "")),
            "url": str(item.get("url", "")),
            "content": str(item.get("content", "")),
        }
        for item in response.get("results", [])[:k]
    ]


@tool
def web_search(query: str, k: int = 5) -> list[dict[str, str]]:
    """Search the public web for pages relevant to a query. Use this when the user asks about current events or facts not in local docs."""
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return _mock_results(query)
    return _tavily_results(query, k)


if __name__ == "__main__":
    results = web_search.invoke({"query": "agentic AI bootcamp", "k": 2})
    for i, row in enumerate(results, start=1):
        print(f"{i}. {row['title']} — {row['url']}")
        print(f"   {row['content'][:120]}...")
