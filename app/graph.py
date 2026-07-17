"""Research assistant LangGraph — planner -> researcher -> writer."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph


class ResearchState(TypedDict):
    question: str
    user_id: str
    memories: list[str]
    sub_questions: list[dict]  # {"text": str, "source": Literal["web", "local", "both"]}
    findings: list[dict]  # {"sub_question_index", "claim", "evidence_url", "evidence_text"}
    report: str
    step_log: list[str]


_EMPTY_STATE: ResearchState = {
    "question": "",
    "user_id": "default",
    "memories": [],
    "sub_questions": [],
    "findings": [],
    "report": "",
    "step_log": [],
}

# Populated by set_checkpointer() during FastAPI lifespan.
_checkpointer: AsyncSqliteSaver | None = None
_cached_graph = None


def set_checkpointer(saver: AsyncSqliteSaver) -> None:
    """Called once from the FastAPI lifespan to inject the async checkpointer."""
    global _checkpointer, _cached_graph
    _checkpointer = saver
    _cached_graph = None


def build_graph():
    global _cached_graph
    if _cached_graph is not None:
        return _cached_graph

    from app.nodes.extract import extract_node
    from app.nodes.guard import guard_node
    from app.nodes.planner import planner_node
    from app.nodes.recall import recall_node
    from app.nodes.researcher import researcher_node
    from app.nodes.writer import writer_node

    graph = StateGraph(ResearchState)
    graph.add_node("recall", recall_node)
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("writer", writer_node)
    graph.add_node("guard", guard_node)
    graph.add_node("extract", extract_node)
    graph.add_edge(START, "recall")
    graph.add_edge("recall", "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", "guard")
    graph.add_edge("guard", "extract")
    graph.add_edge("extract", END)
    _cached_graph = graph.compile(checkpointer=_checkpointer)
    return _cached_graph


async def stream_research(question: str, thread_id: str) -> AsyncIterator[dict[str, Any]]:
    graph = build_graph()
    async for event in graph.astream_events(
        {**_EMPTY_STATE, "question": question},
        config={"configurable": {"thread_id": thread_id}},
        version="v2",
    ):
        yield event
