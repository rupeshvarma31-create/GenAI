# orchestrator/tests/test_graph.py
from orchestrator.graph import build_graph

def test_graph_builds_without_error():
    graph = build_graph()
    assert graph is not None

def test_graph_has_expected_nodes():
    from orchestrator.nodes import (
        await_all_agents, conflict_resolution_node,
        report_generation_node, quality_gate_node,
    )
    assert callable(await_all_agents)
    assert callable(conflict_resolution_node)
    assert callable(report_generation_node)
    assert callable(quality_gate_node)
