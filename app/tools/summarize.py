"""LLM-backed text summarization."""

from __future__ import annotations

import os

from langchain.chat_models import init_chat_model
from langchain_core.tools import tool

DEFAULT_MODEL = "bedrock_converse:openai.gpt-oss-120b-1:0"


@tool
def summarize(text: str, focus: str = "") -> str:
    """Compress long text into exactly three sentences. Use this when tool output is too long to fit in context."""
    model = init_chat_model(os.getenv("MONK_MODEL", DEFAULT_MODEL))
    focus_hint = f" Emphasise this angle: {focus}." if focus.strip() else ""
    prompt = f"Summarise the following text in exactly 3 sentences.{focus_hint}\n\n{text}"
    response = model.invoke(prompt)
    content = response.content
    return content if isinstance(content, str) else str(content)


if __name__ == "__main__":
    sample = (
        "LangGraph lets you build stateful agent workflows as graphs. "
        "Each node is a function that reads and updates shared state. "
        "Checkpointers persist state across turns so conversations can resume."
    )
    print(summarize.invoke({"text": sample, "focus": "state persistence"}))
