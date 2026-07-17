"""Writer node — synthesizes findings into a markdown report with citations."""

from __future__ import annotations

import json
import os
import re

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from app.graph import ResearchState

DEFAULT_MODEL = "bedrock_converse:openai.gpt-oss-120b-1:0"

SYSTEM_PROMPT = (
    "You are writing a research report. Produce a markdown report with: "
    "1) a 2-3 sentence executive summary, "
    "2) one H2 section per sub-question, "
    "3) inline [n] citations after each factual claim, "
    "4) a numbered Sources section at the end listing each unique URL once. "
    "Never invent a URL or fact - only use the supplied findings."
)


def _extract_text(content: str | list) -> str:
    """Pull plain text from a model response, handling reasoning model multi-part content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(content)


def _allowed_urls(findings: list[dict]) -> set[str]:
    return {f["evidence_url"] for f in findings if f.get("evidence_url")}


def _validate_citations(report: str, allowed: set[str]) -> str:
    """Scan the report for URLs and flag any that didn't come from findings."""
    found_urls = set(re.findall(r"https?://[^\s\"')\]},]+", report))
    bad = found_urls - allowed
    if bad:
        report += f"\n\n> WARNING: filtered hallucinated citations: {bad}"
    return report


def writer_node(state: ResearchState) -> dict:
    model = init_chat_model(os.getenv("MONK_MODEL", DEFAULT_MODEL))

    system = SYSTEM_PROMPT
    memories = state.get("memories") or []
    if memories:
        system += (
            "\n\nUser preferences/facts from memory (adapt tone, depth, and focus accordingly):\n"
            + "\n".join(memories)
        )

    payload = json.dumps(
        {
            "question": state["question"],
            "sub_questions": state["sub_questions"],
            "findings": state["findings"],
        },
        ensure_ascii=False,
    )

    ai_msg = model.invoke(
        [
            SystemMessage(content=system),
            HumanMessage(content=payload),
        ]
    )

    report = _extract_text(ai_msg.content)
    report = _validate_citations(report, _allowed_urls(state["findings"]))

    return {
        "report": report,
        "step_log": state["step_log"] + ["Writer: report drafted"],
    }
