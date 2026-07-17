"""Memory store — recall and remember user facts and preferences."""

from __future__ import annotations

import os
from typing import Literal
from uuid import uuid4

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

_store: BaseStore | None = None


def get_store() -> BaseStore:
    """Return the configured memory store (singleton)."""
    global _store
    if _store is not None:
        return _store

    backend = os.getenv("MONK_MEMORY", "memory").strip().lower()
    if backend == "postgres":
        from langgraph.store.postgres import PostgresStore

        dsn = os.getenv("POSTGRES_DSN", "postgresql://postgres:postgres@localhost:5433/monk")
        _store = PostgresStore(dsn)
    else:
        _store = InMemoryStore()
    return _store


def recall(store: BaseStore, namespace: tuple[str, ...], query: str, k: int = 3) -> list[dict]:
    """Search for memories. Each item has key, value (a dict), score."""
    results = store.search(namespace, limit=k)
    return [
        {"key": item.key, "value": item.value, "score": getattr(item, "score", None)}
        for item in results
    ]


def remember(
    store: BaseStore,
    namespace: tuple[str, ...],
    content: str,
    kind: Literal["preference", "fact"],
) -> None:
    """Write a memory with an auto-generated key."""
    key = f"{kind}-{uuid4().hex[:8]}"
    store.put(namespace, key, {"content": content, "kind": kind})
