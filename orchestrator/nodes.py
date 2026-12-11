# orchestrator/nodes.py
from orchestrator.state import ScanAnalysisState
from orchestrator.conflict_resolver import resolve_conflicts
from orchestrator.report_generator import generate_report

AGENT_TIMEOUT_SECONDS = 300


def await_all_agents(state: ScanAnalysisState) -> ScanAnalysisState:
    # In production: poll Redis for all 4 Celery results until AGENT_TIMEOUT_SECONDS
    # This node is called after results are injected into state by the API service
    all_complete = all([
        state["detection_result"] is not None,
        state["segmentation_result"] is not None,
        state["classification_result"] is not None,
        state["risk_result"] is not None,
    ])
    if not all_complete:
        state["report_status"] = "partial"
    else:
        state["report_status"] = "processing"
    return state


def conflict_resolution_node(state: ScanAnalysisState) -> ScanAnalysisState:
    return resolve_conflicts(state)


def report_generation_node(state: ScanAnalysisState) -> ScanAnalysisState:
    report = generate_report(state)
    state["structured_report"] = report
    return state


def quality_gate_node(state: ScanAnalysisState) -> ScanAnalysisState:
    if state["overall_confidence"] < 0.6:
        flags = state.get("conflict_flags", [])
        flags.append("Auto-flagged: overall confidence below 0.6 — mandatory radiologist review")
        state["conflict_flags"] = flags
    risk = state.get("risk_result") or {}
    if risk.get("urgency") == "critical":
        flags = state.get("conflict_flags", [])
        flags.append("CRITICAL urgency: immediate clinical attention required")
        state["conflict_flags"] = flags
    state["report_status"] = "complete"
    return state
