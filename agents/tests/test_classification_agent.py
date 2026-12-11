# agents/tests/test_classification_agent.py
from unittest.mock import patch
from agents.schemas import ClassificationResult, TumorType, TumorGrade

def test_classification_agent_returns_result():
    mock = ClassificationResult(tumor_type=TumorType.GLIOMA,
                                grade=TumorGrade.III, confidence=0.88,
                                cnn_embedding=[0.1] * 256)
    with patch("agents.classification_agent.run_ensemble", return_value=mock):
        from agents.classification_agent import run_classification_agent
        result = run_classification_agent("scan-1", "/tmp/scan.nii.gz")
    assert result["tumor_type"] == "glioma"
