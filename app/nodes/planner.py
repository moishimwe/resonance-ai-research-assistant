"""Planner node — decomposes the question into sub-questions."""

from __future__ import annotations

import os
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from app.graph import ResearchState

DEFAULT_MODEL = "bedrock_converse:openai.gpt-oss-120b-1:0"

SYSTEM_PROMPT = (
    "You are a research planner. Decompose the user's question into 3-7 sub-questions "
    "that, taken together, fully cover the question. Tag each as 'web' "
    "(current/news/general), 'local' (likely in our internal docs corpus), or 'both'. "
    "Output strict JSON."
)


class SubQuestion(BaseModel):
    text: str
    source: Literal["web", "local", "both"]


class PlannerOutput(BaseModel):
    sub_questions: list[SubQuestion]


def planner_node(state: ResearchState) -> dict:
    model = init_chat_model(os.getenv("MONK_MODEL", DEFAULT_MODEL)).with_structured_output(
        PlannerOutput
    )
    system = SYSTEM_PROMPT
    memories = state.get("memories") or []
    if memories:
        system += "\n\nMemories about this user:\n" + "\n".join(memories)

    result = model.invoke(
        [
            SystemMessage(content=system),
            HumanMessage(content=state["question"]),
        ]
    )
    if result is None:
        fallback = [{"text": state["question"], "source": "web"}]
        return {
            "sub_questions": fallback,
            "step_log": state["step_log"]
            + ["Planner: structured output failed, using question as-is"],
        }
    return {
        "sub_questions": [sq.model_dump() for sq in result.sub_questions],
        "step_log": state["step_log"] + [f"Planner: {len(result.sub_questions)} sub-questions"],
    }
