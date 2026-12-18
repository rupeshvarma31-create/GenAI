import pytest
from rag.chunking import parse_frontmatter, chunk_document

SAMPLE = """---
title: "WHO CNS Tumor Grading"
source: "WHO 5th ed"
task_type: classification
---

# Grading
Grade IV tumors show necrosis and marked enhancement on T1ce imaging.
"""

def test_parse_frontmatter_extracts_metadata():
    meta, body = parse_frontmatter(SAMPLE)
    assert meta["title"] == "WHO CNS Tumor Grading"
    assert meta["source"] == "WHO 5th ed"
    assert meta["task_type"] == "classification"
    assert body.strip().startswith("# Grading")

def test_parse_frontmatter_no_frontmatter_returns_empty_meta():
    meta, body = parse_frontmatter("# Just a heading\nText.")
    assert meta == {}
    assert "Just a heading" in body

def test_chunk_document_returns_chunks():
    body = "word " * 500  # ~2500 chars → multiple chunks at size 800
    chunks = chunk_document(body)
    assert len(chunks) >= 2
    assert all(isinstance(c, str) for c in chunks)
    assert all(len(c) <= 900 for c in chunks)  # size 800 + some tolerance
