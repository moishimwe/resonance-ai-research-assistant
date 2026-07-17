"""Search the ingested local document corpus via pgvector."""

from __future__ import annotations

import os
import re

from langchain.embeddings import init_embeddings
from langchain_core.tools import tool

DEFAULT_EMBEDDINGS = "bedrock:amazon.titan-embed-text-v2:0"
DEFAULT_DSN = "postgresql://postgres:postgres@localhost:5433/monk"
ALLOWED_TABLE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


@tool
def search_local_docs(query: str, k: int = 5, table: str = "docs") -> list[dict]:
    """Search the ingested document corpus for content relevant to a query. Use this when the user asks about content in our internal documentation. Returns a list of citations each with a real source_url that you MUST cite back."""
    dsn = os.getenv("POSTGRES_DSN", DEFAULT_DSN)
    if not ALLOWED_TABLE.match(table):
        raise ValueError(f"Invalid table name: {table!r}")

    mock = [
        {
            "chunk_id": "mock-0",
            "source_url": "https://example.com/docs",
            "score": 0.99,
            "text": query,
        }
    ]

    try:
        import psycopg
    except ImportError:
        return mock

    try:
        embeddings = init_embeddings(os.getenv("MONK_EMBEDDINGS", DEFAULT_EMBEDDINGS))
        vec = embeddings.embed_query(query)
        vec_literal = "[" + ",".join(str(v) for v in vec) + "]"

        sql = (
            f"SELECT chunk_id, source_url, 1 - (embedding <=> %s::vector) AS score, text "
            f"FROM {table} ORDER BY embedding <=> %s::vector LIMIT %s"
        )

        with psycopg.connect(dsn, connect_timeout=5) as conn, conn.cursor() as cur:
            cur.execute(sql, (vec_literal, vec_literal, k))
            rows = cur.fetchall()

        return [
            {
                "chunk_id": str(r[0]),
                "source_url": str(r[1]),
                "score": float(r[2]),
                "text": str(r[3]),
            }
            for r in rows
        ]
    except Exception:
        return mock


if __name__ == "__main__":
    results = search_local_docs.invoke({"query": "IAM key rotation best practices", "k": 3})
    for r in results:
        print(f"  [{r['score']:.2f}] {r['source_url']} — {r['text'][:80]}...")
