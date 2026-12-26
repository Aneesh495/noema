"""Finite graph witnesses do not replace Lean proof validation."""

from noema.contracts.actions import TacticAction
from noema.contracts.hypergraph import HyperEdge, HyperNode, ProofHypergraph
from noema.contracts.states import ProofGoal


def add_node(graph, name, proved=False):
    graph.add_node(HyperNode(
        node_id=name, state_id=name,
        goal=ProofGoal(goal_id=name, target="Synthetic", mvar_id=name),
        is_proved=proved,
    ))


def add_edge(graph, name, source, targets, invalid=False):
    graph.add_edge(HyperEdge(
        edge_id=name, source_node_id=source, target_node_ids=targets,
        action=TacticAction.from_string("rfl"), is_invalid=invalid,
    ))


def test_missing_and_child_never_vacuously_proves_parent():
    graph = ProofHypergraph(root_node_id="root")
    add_node(graph, "root")
    add_node(graph, "known", proved=True)
    add_edge(graph, "incomplete", "root", ["known", "missing"])
    assert not graph.update_proved_status("root")
    assert not graph.edges["incomplete"].is_proved
    add_node(graph, "missing", proved=True)
    assert graph.update_proved_status("root")


def test_finite_witness_escapes_or_cycle_but_requires_every_and_child():
    graph = ProofHypergraph(root_node_id="A")
    for n in ("A", "B", "C", "D", "E"):
        add_node(graph, n)
    add_edge(graph, "A-cycle", "A", ["B"])
    add_edge(graph, "A-terminal", "A", [])
    add_edge(graph, "B-A", "B", ["A"])
    add_edge(graph, "C-mixed", "C", ["A", "missing"])
    add_edge(graph, "D-self", "D", ["D"])
    add_edge(graph, "E-invalid", "E", [], invalid=True)
    assert [(s.node_id, s.edge_id, s.rank) for s in graph.finite_derivation()] == [
        ("A", "A-terminal", 0), ("B", "B-A", 1),
    ]
    assert not any(node.is_proved for node in graph.nodes.values())
    assert not any(edge.is_proved for edge in graph.edges.values())


def test_witness_ignores_flags_and_selects_deterministic_earliest_edge():
    graph = ProofHypergraph(root_node_id="R")
    add_node(graph, "R", proved=True)
    add_node(graph, "S")
    add_node(graph, "T")
    add_edge(graph, "z", "S", [])
    add_edge(graph, "a", "S", [])
    add_edge(graph, "needs-both", "T", ["S", "R"])
    add_edge(graph, "cycle", "R", ["R"])
    assert [(s.node_id, s.edge_id, s.rank) for s in graph.finite_derivation()] == [
        ("S", "a", 0),
    ]
