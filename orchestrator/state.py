# orchestrator/state.py
from typing import TypedDict, Literal


class ScanAnalysisState(TypedDict):
    scan_id: str
    patient_id: str
    mri_sequences: dict
    detection_result: dict | None
    segmentation_result: dict | None
    classification_result: dict | None
    risk_result: dict | None
    conflict_flags: list[str]
    overall_confidence: float
    structured_report: dict | None
    evidence_chunks: list
    report_status: Literal["pending", "partial", "complete", "failed"]


def make_initial_state(scan_id: str, patient_id: str, mri_sequences: dict) -> ScanAnalysisState:
    return ScanAnalysisState(
        scan_id=scan_id,
        patient_id=patient_id,
        mri_sequences=mri_sequences,
        detection_result=None,
        segmentation_result=None,
        classification_result=None,
        risk_result=None,
        conflict_flags=[],
        overall_confidence=0.0,
        structured_report=None,
        evidence_chunks=[],
        report_status="pending",
    )
