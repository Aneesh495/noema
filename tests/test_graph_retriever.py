"""Unit tests for knowledge graph premise retriever and Personalized PageRank."""

import pytest
from noema.retrieval.graph_retriever import (
    PersonalizedPageRankRetriever,
    PremiseDependencyGraph,
)


def test_dependency_graph_closure():
    graph = PremiseDependencyGraph()
    # thm_c depends on thm_b, which depends on thm_a
    graph.add_premise("thm_a", "Init.Core", dependencies=[])
    graph.add_premise("thm_b", "Init.Core", dependencies=["thm_a"])
    graph.add_premise("thm_c", "Init.Core", dependencies=["thm_b"])

    closure_c = graph.transitive_dependencies("thm_c")
    assert closure_c == {"thm_b", "thm_a"}
    assert not graph.has_circular_dependency()


def test_dependency_graph_cycle_detection():
    graph = PremiseDependencyGraph()
    graph.add_premise("a", dependencies=["b"])
    graph.add_premise("b", dependencies=["c"])
    graph.add_premise("c", dependencies=["a"])
    assert graph.has_circular_dependency()


def test_personalized_pagerank_computation():
    graph = PremiseDependencyGraph()
    graph.add_premise("root", dependencies=["lemma_1", "lemma_2"])
    graph.add_premise("lemma_1", dependencies=["axiom_base"])
    graph.add_premise("lemma_2", dependencies=["axiom_base"])
    graph.add_premise("axiom_base", dependencies=[])

    retriever = PersonalizedPageRankRetriever(graph, damping=0.85)
    # Teleport seeded on root
    scores = retriever.compute_ppr({"root": 1.0})

    assert len(scores) == 4
    assert sum(scores.values()) > 0.99
    # Downstream dependencies should receive substantial random-walk probability
    assert scores["axiom_base"] > 0.0


def test_hybrid_ranking_filters_circular_dependencies():
    graph = PremiseDependencyGraph()
    graph.add_premise("axiom_add", dependencies=[])
    graph.add_premise("target_conjecture", dependencies=["axiom_add"])
    # downstream_lemma depends on target_conjecture!
    graph.add_premise("downstream_lemma", dependencies=["target_conjecture"])

    retriever = PersonalizedPageRankRetriever(graph)
    dense_scores = {
        "axiom_add": 0.8,
        "downstream_lemma": 0.99,  # High dense similarity, but circular!
        "target_conjecture": 1.0,
    }

    ranked = retriever.rank_premises(
        dense_scores=dense_scores,
        target_conjecture="target_conjecture",
        top_k=5,
        graph_weight=0.5,
    )

    ranked_names = [name for name, _ in ranked]
    assert "axiom_add" in ranked_names
    # downstream_lemma must be filtered to prevent circular proof reasoning
    assert "downstream_lemma" not in ranked_names
    assert "target_conjecture" not in ranked_names


def test_replacing_dependencies_updates_reverse_edges_and_cycle_detection():
    graph = PremiseDependencyGraph()
    graph.add_premise("middle", dependencies=["target"])
    graph.add_premise("target", "Actual.Module", dependencies=[])
    graph.add_premise("leaf", dependencies=["middle"])
    assert graph.nodes["target"].module == "Actual.Module"
    graph.add_premise("middle", dependencies=["leaf", "leaf"])
    assert graph.nodes["middle"].dependencies == ["leaf"]
    assert graph.nodes["target"].dependents == []
    assert graph.has_circular_dependency()
    graph.add_premise("middle", dependencies=[])
    assert graph.nodes["leaf"].dependents == []
    assert not graph.has_circular_dependency()
    graph.add_premise("target", dependencies=["middle"])
    assert graph.nodes["target"].module == "Actual.Module"
    assert graph.transitive_dependencies("target") == {"middle"}


def test_hybrid_ranking_excludes_entire_target_dependent_closure():
    graph = PremiseDependencyGraph()
    graph.add_premise("target", dependencies=["safe"])
    graph.add_premise("direct", dependencies=["target"])
    graph.add_premise("indirect", dependencies=["direct"])
    graph.add_premise("diamond", dependencies=["direct", "indirect"])
    graph.add_premise("safe")
    graph.add_premise("unrelated")
    retriever = PersonalizedPageRankRetriever(graph)
    scores = {name: 1.0 for name in graph.nodes}
    ranked = retriever.rank_premises(scores, target_conjecture="target", top_k=20)
    assert {name for name, _ in ranked} == {"safe", "unrelated"}

    # Updating a declaration removes the old edge and its descendants become eligible.
    graph.add_premise("direct", dependencies=["safe"])
    ranked = retriever.rank_premises(scores, target_conjecture="target", top_k=20)
    assert {name for name, _ in ranked} == {"safe", "direct", "indirect", "diamond", "unrelated"}


def test_sparse_premise_prefix_preserves_hybrid_ranking_and_forbidden_closure():
    graph = PremiseDependencyGraph()
    graph.add_premise("target", dependencies=["premise_000"])
    for i in range(128):
        name = f"premise_{i:03}"
        graph.add_premise(name, dependencies=[f"premise_{i-1:03}"] if i else [])
    graph.add_premise("forbidden", dependencies=["target"])
    graph.add_premise("also_forbidden", dependencies=["forbidden"])
    retriever = PersonalizedPageRankRetriever(graph, max_iterations=12)
    for seed in range(8):
        scores = {name: float((i * 19 + seed) % 7) for i, name in enumerate(graph.nodes)}
        full = retriever.rank_premises(scores, "target", top_k=len(graph.nodes), graph_weight=seed / 8)
        assert not {"target", "forbidden", "also_forbidden"}.intersection(name for name, _ in full)
        for k in [0, 1, 8, 16, 96, -3]:
            assert retriever.rank_premises(scores, "target", top_k=k, graph_weight=seed / 8) == full[:k]


def test_bounded_premise_score_exact_controls_and_paired_medians(capsys):
    import random
    import statistics
    import time
    from noema.retrieval.graph_retriever import _rank_scores

    def literal(scores, k):
        return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:k]

    rng = random.Random(12345)
    cases = 0
    for n in [0, 1, 64, 127, 512, 2048]:
        for _ in range(32):
            scores = {f"p_{i}": float(rng.randrange(-6, 7)) for i in range(n)}
            for k in [0, 1, 5, n // 4, n // 2, n, n + 1, -1]:
                assert _rank_scores(scores, k) == literal(scores, k)
                cases += 1
    # Old sort is retained for exceptional/non-finite values.
    scores = {str(i): float(i % 3) for i in range(24)}
    scores["nan"] = float("nan")
    scores["inf"] = float("inf")
    assert [name for name, _ in _rank_scores(scores, 2)] == [name for name, _ in literal(scores, 2)]

    scores = {f"p_{i}": rng.random() for i in range(20000)}
    def measure(fn, k):
        start = time.perf_counter()
        result = fn(scores, k)
        return 1000 * (time.perf_counter() - start), result
    with capsys.disabled():
        print(f"premise score stable-prefix exact controls: {cases}")
        for k in [10, 10000]:
            expected = literal(scores, k)
            measure(literal, k)
            measure(_rank_scores, k)
            before, after = [], []
            for trial in range(6):
                methods = [(_rank_scores, after), (literal, before)] if trial % 2 else [(literal, before), (_rank_scores, after)]
                for fn, samples in methods:
                    ms, actual = measure(fn, k)
                    assert actual == expected
                    samples.append(ms)
            print(f"premise score selection n=20000 k={k}: paired median {statistics.median(before):.3f} -> {statistics.median(after):.3f} ms")
