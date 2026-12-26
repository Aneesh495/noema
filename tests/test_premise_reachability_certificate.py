import networkx as nx
import pytest
from noema.corpus.dependency_closure import DependencyGraph


def test_declaration_cover_keeps_direct_premises_and_explains_long_route():
    dag = DependencyGraph()
    for name, deps in [("a", ["b", "d"]), ("b", ["c"]), ("c", ["d"]), ("d", [])]:
        dag.add_declaration(name, deps)
    before = set(dag.graph.edges())
    report = dag.premise_reachability_certificate()
    assert report == {"retained": [("a", "b"), ("b", "c"), ("c", "d")],
                      "omitted": [{"edge": ("a", "d"), "witness": ("a", "b", "c", "d")}]}
    assert set(dag.graph.edges()) == before
    assert dag.get_transitive_dependencies("a") == {"b", "c", "d"}
    dag.graph.add_edge("d", "a")
    with pytest.raises(ValueError, match="acyclic"):
        dag.premise_reachability_certificate()


def test_declaration_cover_matches_independent_edge_deletion_oracle():
    labels = list("abcde")
    edges = [(a, b) for a in labels for b in labels if a < b]
    for mask in range(1 << len(edges)):
        dag = DependencyGraph()
        dag.graph.add_nodes_from(reversed(labels))
        original = [edge for i, edge in enumerate(edges) if mask & (1 << i)]
        dag.graph.add_edges_from(reversed(original))
        report = dag.premise_reachability_certificate()
        kept = set(report["retained"])
        expected = set()
        for a, b in original:
            copy = dag.graph.copy()
            copy.remove_edge(a, b)
            if not nx.has_path(copy, a, b):
                expected.add((a, b))
        assert kept == expected
        assert set(dag.graph.edges()) == set(original)
        for entry in report["omitted"]:
            path = entry["witness"]
            assert (path[0], path[-1]) == entry["edge"]
            assert set(zip(path, path[1:])) <= kept
