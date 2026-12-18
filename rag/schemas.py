# rag/schemas.py
from typing import TypedDict
from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    content: str
    source: str
    doc_title: str
    similarity: float = Field(ge=0.0, le=1.0)


class Citation(BaseModel):
    doc_title: str
    source: str
    snippet: str


class RagAnswer(BaseModel):
    answer: str
    citations: list[Citation]
    sufficient: bool


class RagState(TypedDict):
    question: str
    task_type: str | None
    scan_context: dict | None
    chunks: list[dict]
    graded_chunks: list[dict]
    answer: str
    citations: list[dict]
    sufficient: bool
