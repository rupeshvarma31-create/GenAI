# orchestrator/tests/test_state.py
from orchestrator.state import ScanAnalysisState, make_initial_state

def test_initial_state_has_none_results():
    state = make_initial_state("scan-1", "patient-1", {})
    assert state["detection_result"] is None
    assert state["segmentation_result"] is None
    assert state["report_status"] == "pending"
    assert state["conflict_flags"] == []
