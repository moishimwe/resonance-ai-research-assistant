"""Recall node — injects user memories into state before planning."""

from __future__ import annotations

from app.graph import ResearchState
from app.memory import get_store, recall


def recall_node(state: ResearchState) -> dict:
    store = get_store()
    user_ns = ("user", state.get("user_id", "default"))
    memories = recall(store, user_ns, state["question"], k=3)

    memory_lines = [
        f"- [{m['value']['kind']}] {m['value']['content']}" for m in memories if m.get("value")
    ]
    step_log = list(state["step_log"])
    if memory_lines:
        step_log.append(f"Recall: found {len(memory_lines)} memories")
    else:
        step_log.append("Recall: no prior memories")

    return {
        "memories": memory_lines,
        "step_log": step_log,
    }
