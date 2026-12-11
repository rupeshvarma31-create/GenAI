# agents/tests/test_risk_agent.py
from unittest.mock import patch
from agents.schemas import RiskResult, UrgencyLevel

def test_risk_agent_returns_result():
    mock = RiskResult(risk_score=68.0, urgency=UrgencyLevel.HIGH,
                      contributing_factors=["large volume"])
    with patch("agents.risk_agent.run_ensemble", return_value=mock):
        from agents.risk_agent import run_risk_agent
        result = run_risk_agent("scan-1", "/tmp/scan.nii.gz",
                                detection_embedding=[0.1] * 512,
                                classification_embedding=[0.1] * 256)
    assert result["urgency"] == "high"

def test_urgency_from_score():
    from agents.risk_agent import score_to_urgency
    assert score_to_urgency(20.0) == UrgencyLevel.LOW
    assert score_to_urgency(45.0) == UrgencyLevel.MODERATE
    assert score_to_urgency(70.0) == UrgencyLevel.HIGH
    assert score_to_urgency(90.0) == UrgencyLevel.CRITICAL
