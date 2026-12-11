# agents/tests/test_detection_agent.py
import pytest
from unittest.mock import patch, MagicMock
from agents.schemas import DetectionResult

def test_detection_agent_returns_detection_result():
    mock_result = DetectionResult(
        present=True, confidence=0.91, uncertainty=0.05,
        cnn_embedding=[0.1] * 512,
    )
    with patch("agents.detection_agent.run_ensemble", return_value=mock_result):
        from agents.detection_agent import run_detection_agent
        result = run_detection_agent("scan-123", "/tmp/scan.nii.gz")
    assert isinstance(result, dict)
    assert result["present"] is True
    assert 0.0 <= result["confidence"] <= 1.0

def test_detection_agent_soft_votes_three_models():
    from agents.detection_agent import soft_vote_detection
    probs = [0.9, 0.8, 0.7]
    result = soft_vote_detection(probs)
    assert abs(result - 0.8) < 0.01
