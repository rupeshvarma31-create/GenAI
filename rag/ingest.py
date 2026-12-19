# rag/ingest.py
import os
from pathlib import Path
from rag.chunking import parse_frontmatter, chunk_document
from rag.embeddings import embed_texts
from rag import db


def ingest_corpus(corpus_dir: str) -> int:
    db.ensure_schema()
    db.truncate_chunks()
    total = 0
    with db.get_connection() as conn:
        for md_path in sorted(Path(corpus_dir).rglob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            meta, body = parse_frontmatter(text)
            title = meta.get("title", md_path.stem)
            source = meta.get("source", "unknown")
            task_type = meta.get("task_type", "classification")
            chunks = chunk_document(body)
            if not chunks:
                continue
            vectors = embed_texts(chunks)
            for idx, (chunk, vec) in enumerate(zip(chunks, vectors)):
                db.insert_chunk(conn, chunk, vec, source, task_type, title, idx)
                total += 1
        conn.commit()
    # Build the ivfflat vector index now that rows exist (centroid training).
    db.ensure_vector_index()
    return total


if __name__ == "__main__":
    corpus_path = os.path.join(os.path.dirname(__file__), "corpus")
    count = ingest_corpus(corpus_path)
    print(f"Ingested {count} chunks from {corpus_path}")
