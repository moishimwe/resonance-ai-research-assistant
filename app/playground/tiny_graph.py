"""Tiny LangGraph demo (Day 3 H1)."""

from __future__ import annotations

from typing import TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree


class S(TypedDict):
    q: str
    a: str


def respond(state: S) -> dict:
    return {"a": f"You asked: {state['q']}"}


graph = StateGraph(S)
graph.add_node("respond", respond)
graph.add_edge(START, "respond")
graph.add_edge("respond", END)
app = graph.compile()


@traceable(name="tiny_graph")
def run() -> None:
    out = app.invoke({"q": "hello"})
    print(out)
    if tree := get_current_run_tree():
        print(tree.get_url())


if __name__ == "__main__":
    load_dotenv()
    run()
