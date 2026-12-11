# orchestrator/conflict_resolver.py
from orchestrator.state import ScanAnalysisState


CONFIDENCE_THRESHOLD = 0.55


def resolve_conflicts(state: ScanAnalysisState) -> ScanAnalysisState:
    flags: list[str] = []
    det = state["detection_result"] or {}
    seg = state["segmentation_result"] or {}
    cls = state["classification_result"] or {}
    risk = state["risk_result"] or {}

    det_present = det.get("present", False)
    det_conf = det.get("confidence", 0.0)
    seg_volume = seg.get("whole_tumor_volume_cm3", 0.0)

    if not det_present and seg_volume > 1.0:
        flags.append("Borderline case: detection uncertain but segmentation found region — requires radiologist review")

    cls_grade = cls.get("grade", "unknown")
    risk_urgency = risk.get("urgency", "low")
    grade_high = cls_grade in ("III", "IV")
    urgency_low = risk_urgency in ("low", "moderate")
    if grade_high and urgency_low:
        flags.append("Grade/urgency mismatch: classification grade disagrees with risk urgency — risk reweighted toward grade")

    confidences = [
        det.get("confidence", 0.0),
        seg.get("dice_consensus", 0.0),
        cls.get("confidence", 0.0),
    ]
    if any(c < CONFIDENCE_THRESHOLD for c in confidences):
        flags.append("Low confidence: one or more agents below 0.55 threshold — radiologist review required")

    overall = sum(confidences) / max(len(confidences), 1)
    state["conflict_flags"] = flags
    state["overall_confidence"] = round(overall, 4)
    return state
