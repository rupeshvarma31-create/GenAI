# rag/tests/test_retriever.py
import pytest
from unittest.mock import patch, MagicMock
from rag.schemas import RetrievedChunk

def test_retrieve_returns_retrieved_chunks():
    fake_rows = [
        {"content": "Grade IV shows necrosis", "source": "WHO 5th ed",
         "doc_title": "WHO Grading", "similarity": 0.88},
    ]
    with patch("rag.retriever.embed_text", return_value=[0.1] * 384), \
         patch("rag.retriever.db.get_connection") as mock_conn, \
         patch("rag.retriever.db.search_chunks", return_value=fake_rows):
        mock_conn.return_value.__enter__.return_value = MagicMock()
        from rag.retriever import retrieve
        result = retrieve("glioma grading", task_type="classification", k=5)
    assert len(result) == 1
    assert isinstance(result[0], RetrievedChunk)
    assert result[0].doc_title == "WHO Grading"
    assert result[0].similarity == 0.88

def test_retrieve_passes_task_type_filter():
    with patch("rag.retriever.embed_text", return_value=[0.1] * 384), \
         patch("rag.retriever.db.get_connection") as mock_conn, \
         patch("rag.retriever.db.search_chunks", return_value=[]) as mock_search:
        mock_conn.return_value.__enter__.return_value = MagicMock()
        from rag.retriever import retrieve
        retrieve("q", task_type="segmentation", k=3)
    # search_chunks called with task_type="segmentation" and k=3
    _, kwargs = mock_search.call_args
    args = mock_search.call_args[0]
    assert "segmentation" in args
    assert 3 in args
