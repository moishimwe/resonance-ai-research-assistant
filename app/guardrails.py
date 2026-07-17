"""Citation guardrails — URL extraction and validation."""

from __future__ import annotations

import re


def extract_urls(text: str) -> set[str]:
    """Find all URLs in markdown [text](url) patterns and bare https://... patterns."""
    markdown_urls = set(re.findall(r"\[[^\]]*]\((https?://[^)]+)\)", text))
    bare_urls = set(re.findall(r"https?://[^\s\"')\]},]+", text))
    return markdown_urls | bare_urls


def validate_citations(report: str, allowed_urls: set[str]) -> tuple[bool, list[str]]:
    """Return (ok, bad_urls). ok is True when every URL in the report is in the allowed set."""
    found = extract_urls(report)
    bad = sorted(found - allowed_urls)
    return (len(bad) == 0, bad)
