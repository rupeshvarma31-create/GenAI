# rag/retriever.py
from rag.embeddings import embed_text
from rag.schemas import RetrievedChunk
from rag import db


def retrieve(query: str, task_type: str | None = None, k: int = 5) -> list[RetrievedChunk]:
    qvec = embed_text(query)
    with db.get_connection() as conn:
        rows = db.search_chunks(conn, qvec, task_type, k)
    return [RetrievedChunk(**row) for row in rows]
