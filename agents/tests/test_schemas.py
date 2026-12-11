# agents/tests/test_schemas.py
import pytest
from agents.schemas import (
    DetectionResult, SegmentationResult, ClassificationResult,
    RiskResult, TumorType, TumorGrade, UrgencyLevel,
)

def test_detection_result_valid():
    r = DetectionResult(present=True, confidence=0.92, uncertainty=0.04,
                        cnn_embedding=[0.1, 0.2, 0.3])
    assert r.present is True
    assert 0.0 <= r.confidence <= 1.0

def test_detection_result_confidence_clamped():
    with pytest.raises(Exception):
        DetectionResult(present=True, confidence=1.5, uncertainty=0.0,
                        cnn_embedding=[])

def test_segmentation_result_valid():
    r = SegmentationResult(mask_path="s3://masks/scan1.nii.gz",
                           dice_consensus=0.87,
                           whole_tumor_volume_cm3=12.4,
                           regions={"WT": 0.87, "TC": 0.75, "ET": 0.68})
    assert r.dice_consensus == 0.87

def test_classification_result_valid():
    r = ClassificationResult(tumor_type=TumorType.GLIOMA,
                             grade=TumorGrade.III,
                             confidence=0.84,
                             cnn_embedding=[0.5, 0.6])
    assert r.tumor_type == TumorType.GLIOMA

def test_risk_result_valid():
    r = RiskResult(risk_score=72.5, urgency=UrgencyLevel.HIGH,
                   contributing_factors=["large volume", "grade III"])
    assert 0 <= r.risk_score <= 100

def test_risk_score_out_of_range_raises():
    with pytest.raises(Exception):
        RiskResult(risk_score=150.0, urgency=UrgencyLevel.LOW,
                   contributing_factors=[])
