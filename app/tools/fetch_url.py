"""Fetch and extract readable text from a URL."""

from __future__ import annotations

import httpx
from bs4 import BeautifulSoup
from langchain_core.tools import tool

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
MAX_CHARS = 8000


@tool
def fetch_url(url: str) -> str:
    """Fetch a web page and return its main text content. Use this when you have a URL from search results and need the full page text."""
    headers = {"User-Agent": USER_AGENT}
    try:
        with httpx.Client(timeout=10.0, follow_redirects=True) as client:
            response = client.get(url, headers=headers)
            response.raise_for_status()
    except (httpx.HTTPStatusError, httpx.RequestError) as exc:
        return f"[Source: {url}]\nFetch failed: {exc}"
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    return f"[Source: {url}]\n{text[:MAX_CHARS]}"


if __name__ == "__main__":
    snippet = fetch_url.invoke({"url": "https://example.com"})
    print(snippet[:500])
