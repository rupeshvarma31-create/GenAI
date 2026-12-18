# rag/tests/test_rag_graph.py
import pytest
from unittest.mock import patch, MagicMock
from rag.schemas import RetrievedChunk

def _chunk(title="WHO Grading"):
    return RetrievedChunk(content="Grade IV shows necrosis.", source="WHO 5th ed",
                          doc_title=title, similarity=0.9)

def test_answer_question_generates_cited_answer():
    grade_resp = MagicMock()
    grade_resp.content = [MagicMock(text="yes")]
    gen_resp = MagicMock()
    gen_resp.content = [MagicMock(text='{"answer":"Grade IV shows necrosis [WHO Grading].","citations":[{"doc_title":"WHO Grading","source":"WHO 5th ed","snippet":"Grade IV shows necrosis."}]}')]
    with patch("rag.rag_graph.retrieve", return_value=[_chunk()]), \
         patch("rag.rag_graph.anthropic.Anthropic") as mock_cls:
        client = MagicMock()
        mock_cls.return_value = client
        client.messages.create.side_effect = [grade_resp, gen_resp]
        from rag.rag_graph import answer_question
        ans = answer_question("What does Grade IV look like?", task_type="classification")
    assert ans.sufficient is True
    assert "[WHO Grading]" in ans.answer
    assert len(ans.citations) == 1

def test_answer_question_insufficient_when_no_relevant_chunks():
    grade_resp = MagicMock()
    grade_resp.content = [MagicMock(text="no")]
    with patch("rag.rag_graph.retrieve", return_value=[_chunk()]), \
         patch("rag.rag_graph.anthropic.Anthropic") as mock_cls:
        client = MagicMock()
        mock_cls.return_value = client
        client.messages.create.side_effect = [grade_resp]
        from rag.rag_graph import answer_question
        ans = answer_question("What is the weather today?", task_type=None)
    assert ans.sufficient is False
    assert ans.citations == []

def test_answer_question_insufficient_when_no_chunks_retrieved():
    with patch("rag.rag_graph.retrieve", return_value=[]):
        from rag.rag_graph import answer_question
        ans = answer_question("obscure question", task_type=None)
    assert ans.sufficient is False
