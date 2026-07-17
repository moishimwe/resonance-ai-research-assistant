"""Researcher node — gathers evidence via tools for each sub-question."""

from __future__ import annotations

import json
import os
import re

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from app.graph import ResearchState
from app.tools.fetch_url import fetch_url
from app.tools.search_local_docs import search_local_docs
from app.tools.summarize import summarize
from app.tools.web_search import web_search

DEFAULT_MODEL = "bedrock_converse:openai.gpt-oss-120b-1:0"
MAX_TOOL_CALLS_PER_SUB_Q = 4

SYSTEM_PROMPT = (
    "You are a focused researcher. Use tools to find 1-3 supporting facts with real "
    "source URLs for the given sub-question. When you have enough, reply with a JSON "
    "list of findings."
)

TOOLS: list[BaseTool] = [web_search, fetch_url, search_local_docs, summarize]
TOOLS_BY_NAME: dict[str, BaseTool] = {t.name: t for t in TOOLS}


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


def _normalize_url(url: str) -> str:
    return url.rstrip("/")


def _extract_urls(messages: list[BaseMessage]) -> set[str]:
    """Collect every URL that appeared in any ToolMessage content (normalized)."""
    urls: set[str] = set()
    for m in messages:
        if isinstance(m, ToolMessage):
            text = m.content if isinstance(m.content, str) else json.dumps(m.content)
            urls.update(_normalize_url(u) for u in re.findall(r"https?://[^\s\"')\]},]+", text))
    return urls


def _fallback_findings_from_tools(messages: list[BaseMessage], sub_q_index: int) -> list[dict]:
    """Extract findings directly from ToolMessage content when JSON parsing fails."""
    findings: list[dict] = []
    for m in messages:
        if not isinstance(m, ToolMessage):
            continue
        text = m.content if isinstance(m.content, str) else json.dumps(m.content)
        # Try to parse tool output as JSON (web_search returns list[dict])
        try:
            data = json.loads(text)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and item.get("url"):
                        findings.append(
                            {
                                "sub_question_index": sub_q_index,
                                "claim": item.get("title") or item.get("content", "")[:120],
                                "evidence_url": item["url"],
                                "evidence_text": item.get("content", "")[:300],
                            }
                        )
        except (json.JSONDecodeError, TypeError):
            # fetch_url returns "[Source: <url>]\n<text>" format
            source_match = re.match(r"\[Source:\s*(https?://[^\]]+)]", text)
            if source_match:
                findings.append(
                    {
                        "sub_question_index": sub_q_index,
                        "claim": text[source_match.end() :].strip()[:120],
                        "evidence_url": source_match.group(1),
                        "evidence_text": text[source_match.end() :].strip()[:300],
                    }
                )
        if len(findings) >= 3:
            break
    return findings


def _parse_findings(text: str) -> list[dict]:
    """Best-effort parse of a JSON array of finding dicts from the model reply."""
    match = re.search(r"\[.*]", text, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group())
        if isinstance(data, list):
            return [d for d in data if isinstance(d, dict)]
    except json.JSONDecodeError:
        pass
    return []


def researcher_node(state: ResearchState) -> dict:
    model = init_chat_model(os.getenv("MONK_MODEL", DEFAULT_MODEL)).bind_tools(TOOLS)
    sub_questions = state["sub_questions"]
    total = len(sub_questions)
    all_findings: list[dict] = []
    step_log: list[str] = list(state["step_log"])

    for idx, sub_q in enumerate(sub_questions):
        messages: list[BaseMessage] = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=sub_q["text"]),
        ]
        tool_call_count = 0
        ai_msg = None

        try:
            for _ in range(MAX_TOOL_CALLS_PER_SUB_Q + 1):
                ai_msg = model.invoke(messages)
                messages.append(ai_msg)

                if not ai_msg.tool_calls:
                    break

                for tc in ai_msg.tool_calls:
                    if tool_call_count >= MAX_TOOL_CALLS_PER_SUB_Q:
                        break
                    tool_call_count += 1
                    step_log.append(
                        f"[sub {idx + 1}/{total}] {tc['name']}({_summarise_args(tc['args'])})"
                    )
                    result = TOOLS_BY_NAME[tc["name"]].invoke(tc["args"])
                    messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

                if tool_call_count >= MAX_TOOL_CALLS_PER_SUB_Q:
                    ai_msg = model.invoke(messages)
                    messages.append(ai_msg)
                    break
        except Exception as exc:
            step_log.append(f"[sub {idx + 1}/{total}] LLM error: {type(exc).__name__}: {exc}")

        content = _extract_text(ai_msg.content) if ai_msg else ""
        raw_findings = _parse_findings(content)
        allowed_urls = _extract_urls(messages)

        validated: list[dict] = []
        for finding in raw_findings:
            url = _normalize_url(finding.get("evidence_url", ""))
            if url not in allowed_urls:
                step_log.append(f"[sub {idx + 1}/{total}] dropped hallucinated URL: {url}")
                continue
            validated.append(
                {
                    "sub_question_index": idx,
                    "claim": finding.get("claim", ""),
                    "evidence_url": url,
                    "evidence_text": finding.get("evidence_text", ""),
                }
            )

        if not validated:
            validated = _fallback_findings_from_tools(messages, idx)
            if validated:
                step_log.append(f"[sub {idx + 1}/{total}] used fallback findings from tool output")

        all_findings.extend(validated)

    return {"findings": all_findings, "step_log": step_log}


def _summarise_args(args: dict) -> str:
    """One-line summary of tool args for the step log."""
    parts = [f"{v!r}" for v in args.values()]
    text = ", ".join(parts)
    return text[:80] + "..." if len(text) > 80 else text
