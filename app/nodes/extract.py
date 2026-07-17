"""Extract node — identifies user preferences/facts worth remembering after the report."""

from __future__ import annotations

import json
import os

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from app.graph import ResearchState
from app.memory import get_store, remember

DEFAULT_MODEL = "bedrock_converse:openai.gpt-oss-120b-1:0"

SYSTEM_PROMPT = (
    "Looking at the user's question and the report, is there any preference or stable "
    "fact about this user worth remembering? Return JSON with "
    "`worth_remembering: bool` and `content: str`. Example: "
    '{"worth_remembering": true, "content": "User is interested in AWS security best practices"}'
)


def _extract_text(content: str | list) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b.get("text", "") if isinstance(b, dict) and b.get("type") == "text" else str(b)
            for b in content
            if not (isinstance(b, dict) and b.get("type") == "reasoning_content")
        )
    return str(content)


def extract_node(state: ResearchState) -> dict:
    model = init_chat_model(os.getenv("MONK_MODEL", DEFAULT_MODEL))
    step_log = list(state["step_log"])

    payload = json.dumps(
        {"question": state["question"], "report": state["report"][:2000]},
        ensure_ascii=False,
    )

    try:
        ai_msg = model.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=payload)])
        text = _extract_text(ai_msg.content)
        data = json.loads(text[text.find("{") : text.rfind("}") + 1])

        if data.get("worth_remembering") and data.get("content"):
            store = get_store()
            user_ns = ("user", state.get("user_id", "default"))
            remember(store, user_ns, data["content"], kind="fact")
            step_log.append(f"Extract: remembered — {data['content'][:80]}")
        else:
            step_log.append("Extract: nothing worth remembering")
    except Exception:
        step_log.append("Extract: skipped (parse error)")

    return {"step_log": step_log}
