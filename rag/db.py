# rag/db.py
import psycopg
from api.config import get_settings


def get_connection():
    settings = get_settings()
    return psycopg.connect(settings.rag_db_dsn)


def ensure_schema() -> None:
    settings = get_settings()
    dim = settings.embedding_dim
    if not isinstance(dim, int):
        raise TypeError(f"embedding_dim must be int, got {type(dim)}")
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS corpus_chunks (
                id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
                content     text NOT NULL,
                embedding   vector({dim}) NOT NULL,
                source      varchar(512) NOT NULL,
                task_type   varchar(32) NOT NULL,
                doc_title   varchar(256) NOT NULL,
                chunk_index int NOT NULL,
                created_at  timestamp DEFAULT now()
            );
        """)
        cur.execute(
            "CREATE INDEX IF NOT EXISTS corpus_chunks_task_idx ON corpus_chunks (task_type);"
        )
        conn.commit()


def truncate_chunks() -> None:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE corpus_chunks;")
        conn.commit()


def ensure_vector_index() -> None:
    # Create the ivfflat cosine index AFTER rows exist so centroids can train.
    # lists=1 is appropriate for a small curated corpus; raise for larger sets.
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "CREATE INDEX IF NOT EXISTS corpus_chunks_embedding_idx "
            "ON corpus_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 1);"
        )
        conn.commit()


def _vec_literal(embedding: list[float]) -> str:
    return "[" + ",".join(str(x) for x in embedding) + "]"


def insert_chunk(conn, content, embedding, source, task_type, doc_title, chunk_index) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO corpus_chunks
               (content, embedding, source, task_type, doc_title, chunk_index)
               VALUES (%s, %s::vector, %s, %s, %s, %s)""",
            (content, _vec_literal(embedding), source, task_type, doc_title, chunk_index),
        )


def search_chunks(conn, query_embedding, task_type, k) -> list[dict]:
    qvec = _vec_literal(query_embedding)
    with conn.cursor() as cur:
        cur.execute(
            """SELECT content, source, doc_title,
                      1 - (embedding <=> %s::vector) AS similarity
               FROM corpus_chunks
               WHERE (%s::text IS NULL OR task_type = %s::text)
               ORDER BY embedding <=> %s::vector
               LIMIT %s""",
            (qvec, task_type, task_type, qvec, k),
        )
        rows = cur.fetchall()
    return [
        {"content": r[0], "source": r[1], "doc_title": r[2], "similarity": float(r[3])}
        for r in rows
    ]
