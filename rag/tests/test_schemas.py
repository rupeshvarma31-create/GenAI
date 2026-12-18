# rag/tests/test_schemas.py
import pytest
from rag.schemas import RetrievedChunk, Citation, RagAnswer

def test_retrieved_chunk_valid():
    c = RetrievedChunk(content="text", source="WHO 5th ed", doc_title="WHO Grading", similarity=0.82)
    assert c.similarity == 0.82
    assert c.doc_title == "WHO Grading"

def test_citation_valid():
    cit = Citation(doc_title="WHO Grading", source="WHO 5th ed", snippet="Grade IV...")
    assert cit.doc_title == "WHO Grading"

def test_rag_answer_valid():
    ans = RagAnswer(
        answer="Grade IV shows necrosis [WHO Grading].",
        citations=[Citation(doc_title="WHO Grading", source="WHO 5th ed", snippet="...")],
        sufficient=True,
    )
    assert ans.sufficient is True
    assert len(ans.citations) == 1

def test_rag_answer_insufficient():
    ans = RagAnswer(answer="Not enough info.", citations=[], sufficient=False)
    assert ans.sufficient is False
    assert ans.citations == []
