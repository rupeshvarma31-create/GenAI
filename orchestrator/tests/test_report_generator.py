# orchestrator/tests/test_report_generator.py
import pytest
from unittest.mock import patch, MagicMock
from orchestrator.state import make_initial_state

def _make_full_state():
    state = make_initial_state("s1", "p1", {})
    state["detection_result"] = {"present": True, "confidence": 0.91, "uncertainty": 0.04, "cnn_embedding": []}
    state["segmentation_result"] = {"mask_path": "x", "dice_consensus": 0.87, "whole_tumor_volume_cm3": 11.0, "regions": {}}
    state["classification_result"] = {"tumor_type": "glioma", "grade": "III", "confidence": 0.84, "cnn_embedding": []}
    state["risk_result"] = {"risk_score": 74.0, "urgency": "high", "contributing_factors": ["large volume"]}
    state["overall_confidence"] = 0.87
    state["conflict_flags"] = []
    return state

def test_report_contains_required_fields():
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text='{"summary":"Test summary.","findings":[],"differential_diagnosis":["glioma"],"risk_assessment":"High risk.","recommended_next_steps":["MRI follow-up"],"confidence_statement":"85% confidence.","radiologist_flags":[],"disclaimer":"These findings are preliminary and must be reviewed by a qualified medical professional before any clinical decisions are made."}')]
    with patch("orchestrator.report_generator.anthropic.Anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        mock_client.messages.create.return_value = mock_response
        from orchestrator.report_generator import generate_report
        report = generate_report(_make_full_state())
    assert "summary" in report
    assert "disclaimer" in report
    assert "preliminary" in report["disclaimer"].lower()

def test_disclaimer_always_present_in_report():
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text='{"summary":"s","findings":[],"differential_diagnosis":[],"risk_assessment":"r","recommended_next_steps":[],"confidence_statement":"c","radiologist_flags":[],"disclaimer":"These findings are preliminary and must be reviewed by a qualified medical professional before any clinical decisions are made."}')]
    with patch("orchestrator.report_generator.anthropic.Anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        mock_client.messages.create.return_value = mock_response
        from orchestrator.report_generator import generate_report
        report = generate_report(_make_full_state())
    assert report["disclaimer"] != ""
    assert "medical professional" in report["disclaimer"].lower()
