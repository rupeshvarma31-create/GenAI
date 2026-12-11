# orchestrator/tests/test_conflict_resolver.py
from orchestrator.conflict_resolver import resolve_conflicts
from orchestrator.state import make_initial_state

def test_no_conflict_when_all_agree():
    state = make_initial_state("s1", "p1", {})
    state["detection_result"] = {"present": True, "confidence": 0.92, "uncertainty": 0.04, "cnn_embedding": []}
    state["segmentation_result"] = {"mask_path": "x", "dice_consensus": 0.88, "whole_tumor_volume_cm3": 10.0, "regions": {}}
    state["classification_result"] = {"tumor_type": "glioma", "grade": "III", "confidence": 0.85, "cnn_embedding": []}
    state["risk_result"] = {"risk_score": 75.0, "urgency": "high", "contributing_factors": []}
    result = resolve_conflicts(state)
    assert result["conflict_flags"] == []
    assert result["overall_confidence"] > 0.7

def test_conflict_flagged_when_detection_negative_but_segmentation_positive():
    state = make_initial_state("s1", "p1", {})
    state["detection_result"] = {"present": False, "confidence": 0.52, "uncertainty": 0.3, "cnn_embedding": []}
    state["segmentation_result"] = {"mask_path": "x", "dice_consensus": 0.80, "whole_tumor_volume_cm3": 8.0, "regions": {}}
    state["classification_result"] = {"tumor_type": "glioma", "grade": "II", "confidence": 0.70, "cnn_embedding": []}
    state["risk_result"] = {"risk_score": 50.0, "urgency": "moderate", "contributing_factors": []}
    result = resolve_conflicts(state)
    assert any("borderline" in f.lower() for f in result["conflict_flags"])

def test_low_confidence_adds_radiologist_flag():
    state = make_initial_state("s1", "p1", {})
    state["detection_result"] = {"present": True, "confidence": 0.51, "uncertainty": 0.4, "cnn_embedding": []}
    state["segmentation_result"] = {"mask_path": "x", "dice_consensus": 0.60, "whole_tumor_volume_cm3": 5.0, "regions": {}}
    state["classification_result"] = {"tumor_type": "glioma", "grade": "I", "confidence": 0.53, "cnn_embedding": []}
    state["risk_result"] = {"risk_score": 30.0, "urgency": "low", "contributing_factors": []}
    result = resolve_conflicts(state)
    assert any("low confidence" in f.lower() for f in result["conflict_flags"])
