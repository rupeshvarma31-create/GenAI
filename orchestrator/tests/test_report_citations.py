# orchestrator/tests/test_report_citations.py
import pytest
from unittest.mock import patch, MagicMock
from orchestrator.state import make_initial_state

def _state_with_evidence():
    state = make_initial_state("s1", "p1", {})
    state["detection_result"] = {"present": True, "confidence": 0.9, "uncertainty": 0.05}
    state["segmentation_result"] = {"whole_tumor_volume_cm3": 12.0, "dice_consensus": 0.85}
    state["classification_result"] = {"tumor_type": "glioma", "grade": "IV", "confidence": 0.84}
    state["risk_result"] = {"risk_score": 80.0, "urgency": "high"}
    state["conflict_flags"] = []
    state["overall_confidence"] = 0.85
    state["evidence_chunks"] = [
        {"doc_title": "WHO Grading", "source": "WHO 5th ed",
         "content": "Grade IV shows necrosis.", "similarity": 0.9}
    ]
    return state

def test_report_includes_evidence_in_prompt_and_citations():
    resp = MagicMock()
    resp.content = [MagicMock(text='{"summary":"Glioma Grade IV with necrosis [WHO Grading].","findings":[],"differential_diagnosis":["glioblastoma"],"risk_assessment":"High.","recommended_next_steps":["biopsy"],"confidence_statement":"85%.","radiologist_flags":[],"disclaimer":"x","citations":[{"doc_title":"WHO Grading","source":"WHO 5th ed","snippet":"Grade IV shows necrosis."}]}')]
    with patch("orchestrator.report_generator.anthropic.Anthropic") as mock_cls:
        client = MagicMock()
        mock_cls.return_value = client
        client.messages.create.return_value = resp
        from orchestrator.report_generator import generate_report
        report = generate_report(_state_with_evidence())
    assert "citations" in report
    assert report["citations"][0]["doc_title"] == "WHO Grading"
    # verify evidence was passed into the prompt
    _, kwargs = client.messages.create.call_args
    prompt = kwargs["messages"][0]["content"]
    assert "WHO Grading" in prompt
