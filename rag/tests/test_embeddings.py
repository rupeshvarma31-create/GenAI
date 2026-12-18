# rag/tests/test_embeddings.py
import pytest
from rag.embeddings import embed_text, embed_texts

def test_embed_text_returns_384_dim():
    vec = embed_text("glioma grading criteria")
    assert isinstance(vec, list)
    assert len(vec) == 384
    assert all(isinstance(x, float) for x in vec)

def test_embed_text_deterministic():
    v1 = embed_text("same input")
    v2 = embed_text("same input")
    assert v1 == v2

def test_embed_texts_batch():
    vecs = embed_texts(["a", "b", "c"])
    assert len(vecs) == 3
    assert all(len(v) == 384 for v in vecs)
