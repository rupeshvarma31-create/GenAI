# RAG Knowledge Layer — Design Spec

**Date:** 2026-12-18
**Status:** Approved
**Author:** Shweta Saxena
**Type:** Enhancement to Agentic AI Cancer Detection System

---

## 1. Overview

Add a Retrieval-Augmented Generation (RAG) layer to the brain-tumor cancer detection app using LangChain/LangGraph. The RAG layer serves two purposes from one shared retrieval pipeline:

1. **Grounded reports** — the existing LangGraph orchestrator retrieves relevant clinical references before generating the radiology report, and cites them inline.
2. **Context-aware Q&A** — a chat panel on the scan results page lets clinicians ask questions and receive cited answers grounded in a curated corpus.

The corpus is a curated mix of dataset documentation (BraTS, TCGA, IXI) and clinical reference material (WHO grading, tumor imaging features), organized by task type (classification / localization / segmentation). Retrieval uses similarity search with metadata filtering. Generation follows the corrective-RAG pattern (retrieve → grade → generate), returning "insufficient evidence" when the corpus lacks the information rather than hallucinating.

**Embeddings run locally** (sentence-transformers `bge-small-en`, 384-dim) — no external API key, nothing leaves the environment. **Vector store is pgvector** in the existing PostgreSQL 16 container — no new service.

---

## 2. Architecture

The RAG layer adds one new module (`rag/`), one DB extension (pgvector), one orchestrator node, one API endpoint, and one UI panel. Everything else is reused.

```
rag/ module (shared retrieval + generation — pure Python functions)
  corpus/            curated .md docs, organized by task_type
  ingest.py          chunk → embed → store in pgvector (run once)
  embeddings.py      sentence-transformers wrapper (bge-small-en, 384-dim)
  retriever.py       similarity + metadata-filter query
  rag_graph.py       LangGraph: retrieve → grade → generate (corrective RAG)
  schemas.py         Pydantic: RetrievedChunk, Citation, RagAnswer, RagState

Entry 1 — report path:
  orchestrator/nodes.py → NEW retrieve_evidence node
  (between conflict_resolution and report_generation)

Entry 2 — Q&A path:
  api/rag/router.py → POST /rag/query (auth-gated, rate-limited)

Frontend:
  frontend/src/components/QAPanel.tsx on /scans/[id]

Storage:
  PostgreSQL 16 + pgvector extension, NEW corpus_chunks table
```

Both entry points import and call the same `rag` module functions — no duplicated retrieval logic.

---

## 3. Corpus Structure & Ingestion

### Corpus layout (committed markdown)

```
rag/corpus/
├── classification/
│   ├── who-cns-grading.md
│   ├── glioma-imaging-features.md
│   ├── meningioma-features.md
│   └── pituitary-features.md
├── localization/
│   ├── brain-anatomy-regions.md
│   └── tumor-location-patterns.md
├── segmentation/
│   ├── brats-annotation-protocol.md
│   └── tumor-subregion-guide.md
└── datasets/
    ├── brats-2023.md
    ├── tcga-gbm-lgg.md
    └── ixi-dataset.md
```

### Document format

Each file has YAML frontmatter that becomes chunk metadata:

```markdown
---
title: "WHO CNS Tumor Grading Criteria"
source: "WHO Classification of CNS Tumours, 5th ed. (summary)"
task_type: classification
---

# WHO Grading
(body text)
```

### Ingestion pipeline (`rag/ingest.py`)

1. Parse frontmatter → `{title, source, task_type}`
2. Chunk body with `RecursiveCharacterTextSplitter` (chunk_size=800, overlap=120)
3. Embed each chunk with bge-small-en (384-dim)
4. INSERT into `corpus_chunks`

Idempotent: truncates `corpus_chunks` and reloads on each run.

Run command: `docker compose run --rm worker python -m rag.ingest`

### Database schema

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE corpus_chunks (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    content     text NOT NULL,
    embedding   vector(384) NOT NULL,
    source      varchar(512) NOT NULL,
    task_type   varchar(32) NOT NULL,
    doc_title   varchar(256) NOT NULL,
    chunk_index int NOT NULL,
    created_at  timestamp DEFAULT now()
);

CREATE INDEX corpus_chunks_embedding_idx
    ON corpus_chunks USING ivfflat (embedding vector_cosine_ops);
CREATE INDEX corpus_chunks_task_idx ON corpus_chunks (task_type);
```

---

## 4. Retrieval

### `rag/retriever.py`

```python
def retrieve(
    query: str,
    task_type: str | None = None,
    k: int = 5,
) -> list[RetrievedChunk]:
    # 1. embed query with bge-small-en (same model as ingestion)
    # 2. SQL similarity search with optional task_type filter:
    #    SELECT content, source, doc_title,
    #           1 - (embedding <=> :qvec) AS similarity
    #    FROM corpus_chunks
    #    WHERE (:task_type IS NULL OR task_type = :task_type)
    #    ORDER BY embedding <=> :qvec
    #    LIMIT :k
    # 3. return list[RetrievedChunk]
```

`RetrievedChunk` fields: `content`, `source`, `doc_title`, `similarity`.

---

## 5. Corrective-RAG Graph (`rag/rag_graph.py`)

### State

```python
class RagState(TypedDict):
    question: str
    task_type: str | None
    scan_context: dict | None
    chunks: list[dict]          # retrieved
    graded_chunks: list[dict]   # relevant only
    answer: str
    citations: list[dict]
    sufficient: bool
```

### Node graph

```
retrieve_node → grade_node → (relevant? → generate_node | none? → insufficient_node)
```

- **retrieve_node** — calls `retrieve(question, task_type, k=5)`
- **grade_node** — Claude Haiku scores each chunk relevant yes/no; keeps relevant only
- **generate_node** — Claude Sonnet answers ONLY from graded chunks, cites `[doc_title]`
- **insufficient_node** — returns "The knowledge corpus does not contain enough information to answer this reliably." with `sufficient=False`

### Model usage

- Grading: Claude Haiku (`claude-haiku-4-5-20251001`) — cheap yes/no relevance
- Generation: Claude Sonnet (`claude-sonnet-4-6`) — same model as reports

### Citation discipline (generate prompt)

> "Answer using ONLY the provided context chunks. After each claim, cite the source as [doc_title]. If the context doesn't support a claim, do not make it. End with a sources list."

### Output schemas (`rag/schemas.py`)

```python
class Citation(BaseModel):
    doc_title: str
    source: str
    snippet: str

class RagAnswer(BaseModel):
    answer: str
    citations: list[Citation]
    sufficient: bool
```

---

## 6. Entry Point 1 — Report Grounding (orchestrator node)

New `retrieve_evidence` node in the existing graph:

```
scan_received → await_all_agents → conflict_resolution
  → retrieve_evidence (NEW) → report_generation → quality_gate → persist
```

`retrieve_evidence_node`:
- Reads `classification_result` (tumor_type, grade)
- Builds 2-3 targeted queries (e.g. "{tumor_type} WHO grade {grade} imaging features")
- Retrieves with `task_type="classification"` filter, k=3 each, dedupes
- Sets `state["evidence_chunks"]`

`ScanAnalysisState` gains: `evidence_chunks: list`, and the report gains `citations: list`.

The `report_generation` node prompt is extended: "Ground your findings in the following retrieved clinical references and cite them as [doc_title]." The report JSON gains a `citations` field.

---

## 7. Entry Point 2 — Q&A API (`api/rag/router.py`)

```
POST /rag/query   (auth-gated, slowapi rate-limited 20/min)
  body: { question: str, scan_id?: str }
  → if scan_id: load scan's classification → set task_type + scan_context
    run rag_graph.invoke({question, task_type, scan_context})
  → RagAnswer { answer, citations[], sufficient }
```

Calls the same `rag_graph` the orchestrator uses. Retrieval runs synchronously in the API process for v1 (curated corpus → sub-second). API Dockerfile adds `sentence-transformers`, `langchain`, `langgraph` (pgvector access is via SQL, no new client needed).

---

## 8. Frontend — `QAPanel.tsx`

Chat panel below the report viewer on `/scans/[id]`:
- Textarea + Ask button
- Calls `apiClient.post("/rag/query", {question, scan_id})` — auto-passes current scan_id
- Renders answer with inline `[doc_title]` citations
- Renders `citations[]` as a sources list under each answer
- If `sufficient === false`, shows muted "corpus doesn't cover this" message
- Public users still see the disclaimer banner above everything

---

## 9. Security

| Concern | Control |
|---|---|
| Auth | `/rag/query` requires JWT cookie (same `_get_current_user_id` dependency) |
| Rate limiting | slowapi `20/minute` per user |
| Prompt injection | Corpus is trusted/curated (committed), not user-generated; prompt treats context as reference only |
| No PHI in corpus | Corpus is public clinical reference material only — no patient data embedded |
| Disclaimer | Q&A answers carry the same "not a diagnosis, consult a professional" framing |

---

## 10. Testing

```
rag/tests/
  test_embeddings.py   embed returns 384-dim vector, deterministic
  test_chunking.py     frontmatter parsed, chunks respect size
  test_retriever.py    task_type filter applied, top-k ordering (mocked DB)
  test_rag_graph.py    retrieve→grade→generate flow; insufficient path (mocked Claude)
api/tests/
  test_rag.py          /rag/query auth required, RagAnswer shape, scan_id context (mocked graph)
```

Graph/LLM tests mock Claude; retriever tests mock the DB — same pattern as existing agent/orchestrator tests.

---

## 11. Docker / Dependencies

- **pgvector**: switch `db` image from `postgres:16` to `pgvector/pgvector:pg16` (drop-in, same Postgres + extension available)
- **Worker Dockerfile**: add `sentence-transformers`, `langchain`, `langchain-text-splitters`, `pyyaml` (for ingestion + embeddings)
- **API Dockerfile**: add `sentence-transformers`, `langchain`, `langgraph`
- First embedding call downloads the bge-small-en model (~130MB) — cached in the image layer or a volume

---

## 12. Out of Scope (v1)

- Standalone `/knowledge` Q&A page (only the scan-context panel in v1)
- Admin corpus upload endpoint (seed script only)
- Hybrid search / BM25 / re-ranking (similarity + metadata filter only)
- Citation-verification node (corrective RAG stops at grading)
- Async retrieval via Celery (synchronous in API for v1)
- Voyage/OpenAI embeddings (local sentence-transformers only)

---

## 13. Success Metrics

- [ ] `docker compose run --rm worker python -m rag.ingest` loads ~12 docs into corpus_chunks
- [ ] `retrieve("glioma grading", task_type="classification")` returns relevant chunks ordered by similarity
- [ ] rag_graph returns `sufficient=False` for an off-corpus question (e.g. "weather forecast")
- [ ] Generated report includes a `citations` field populated from retrieved evidence
- [ ] `/rag/query` returns a cited answer; requires auth; rate-limited
- [ ] QAPanel on scan page answers a clinical question with visible sources
- [ ] No corpus content contains PHI

---

## 14. Build Order (subsystems)

1. **Vector store + embeddings** — pgvector migration, embeddings wrapper, corpus_chunks table
2. **Corpus + ingestion** — curated markdown docs, chunking, ingest script
3. **Retriever + RAG graph** — retrieve function, corrective-RAG LangGraph
4. **Report grounding** — retrieve_evidence node, extend report prompt + schema
5. **Q&A API + frontend** — /rag/query endpoint, QAPanel component
