# orchestrator/graph.py
from langgraph.graph import StateGraph, END
from orchestrator.state import ScanAnalysisState
from orchestrator.nodes import (
    await_all_agents, conflict_resolution_node,
    report_generation_node, quality_gate_node, retrieve_evidence_node,
)


def _route_after_await(state: ScanAnalysisState) -> str:
    if state["report_status"] == "partial":
        return "partial_path"
    return "full_path"


def build_graph():
    workflow = StateGraph(ScanAnalysisState)
    workflow.add_node("await_all_agents", await_all_agents)
    workflow.add_node("conflict_resolution", conflict_resolution_node)
    workflow.add_node("retrieve_evidence", retrieve_evidence_node)
    workflow.add_node("report_generation", report_generation_node)
    workflow.add_node("quality_gate", quality_gate_node)

    workflow.set_entry_point("await_all_agents")
    workflow.add_conditional_edges(
        "await_all_agents",
        _route_after_await,
        {"full_path": "conflict_resolution", "partial_path": "report_generation"},
    )
    workflow.add_edge("conflict_resolution", "retrieve_evidence")
    workflow.add_edge("retrieve_evidence", "report_generation")
    workflow.add_edge("report_generation", "quality_gate")
    workflow.add_edge("quality_gate", END)

    return workflow.compile()
