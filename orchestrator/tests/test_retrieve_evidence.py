# orchestrator/tests/test_retrieve_evidence.py
import pytest
from unittest.mock import patch
from orchestrator.state import make_initial_state

def test_retrieve_evidence_populates_chunks():
    from rag.schemas import RetrievedChunk
    fake = [RetrievedChunk(content="Grade III anaplasia", source="WHO 5th ed",
                           doc_title="WHO Grading", similarity=0.8)]
    state = make_initial_state("s1", "p1", {})
    state["classification_result"] = {"tumor_type": "glioma", "grade": "III", "confidence": 0.8}
    with patch("orchestrator.nodes.retrieve", return_value=fake):
        from orchestrator.nodes import retrieve_evidence_node
        result = retrieve_evidence_node(state)
    assert "evidence_chunks" in result
    assert len(result["evidence_chunks"]) >= 1
    assert result["evidence_chunks"][0]["doc_title"] == "WHO Grading"

def test_retrieve_evidence_handles_no_classification():
    state = make_initial_state("s1", "p1", {})
    state["classification_result"] = None
    with patch("orchestrator.nodes.retrieve", return_value=[]):
        from orchestrator.nodes import retrieve_evidence_node
        result = retrieve_evidence_node(state)
    assert result["evidence_chunks"] == []
