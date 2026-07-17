"""FastAPI entrypoint for the AI Research Assistant."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

load_dotenv()

from app.graph import set_checkpointer, stream_research  # noqa: E402

UI_DIR = Path(__file__).parent / "ui"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    import aiosqlite

    async with aiosqlite.connect("checkpoints.sqlite") as conn:
        # langgraph 0.2.x's AsyncSqliteSaver.setup() calls conn.is_alive()
        # which was removed in aiosqlite 0.22+. Patch it in.
        if not hasattr(conn, "is_alive"):
            conn.is_alive = lambda: conn._connection is not None  # type: ignore[attr-defined]
        saver = AsyncSqliteSaver(conn)
        set_checkpointer(saver)
        yield


app = FastAPI(title="Monk Research Assistant", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=UI_DIR), name="static")

_active_questions: dict[str, str] = {}


class ResearchRequest(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse((UI_DIR / "index.html").read_text())


@app.post("/research")
async def start_research(req: ResearchRequest) -> dict[str, str]:
    thread_id = uuid4().hex
    _active_questions[thread_id] = req.question
    return {"thread_id": thread_id}


@app.get("/stream/{thread_id}")
async def stream(thread_id: str) -> EventSourceResponse:
    question = _active_questions.get(thread_id, "")

    async def event_generator():
        async for event in stream_research(question, thread_id):
            yield {"data": json.dumps(event, default=str)}
        yield {"data": "[DONE]"}

    return EventSourceResponse(event_generator())
