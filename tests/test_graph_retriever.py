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


def _literal_ppr(graph, seeds, damping, iterations, tolerance):
    """Original destination-by-destination recurrence; returns float scores."""
    names = sorted(graph.nodes)
    n = len(names)
    if not n:
        return {}
    total = sum(seeds.get(name, 0.0) for name in names)
    teleport = {name: 1.0 / n if total <= 0.0 else seeds.get(name, 0.0) / total for name in names}
    p = dict.fromkeys(names, 1.0 / n)
    for _ in range(iterations):
        nxt = {name: (1.0 - damping) * teleport[name] for name in names}
        for name in names:
            deps = graph.nodes[name].dependencies
            if not deps:
                for dest in names:
                    nxt[dest] += damping * p[name] / n
            else:
                for dest in deps:
                    if dest in nxt:
                        nxt[dest] += damping * p[name] / len(deps)
        diff = sum(abs(nxt[name] - p[name]) for name in names)
        p = nxt
        if diff < tolerance:
            break
    return p


def test_dangling_distribution_has_linear_source_work():
    class CountedDamping(float):
        def __new__(cls, value):
            obj = super().__new__(cls, value)
            obj.products = 0
            return obj

        def __mul__(self, other):
            self.products += 1
            return super().__mul__(other)

    graph = PremiseDependencyGraph()
    for i in range(64):
        graph.add_premise(f"p{i:03}")
    alpha = CountedDamping(0.85)
    result = PersonalizedPageRankRetriever(graph, damping=alpha, max_iterations=1).compute_ppr({})
    assert result == pytest.approx(dict.fromkeys(sorted(graph.nodes), 1 / 64), abs=1e-14)
    # The uniform contribution is computed once per source, not once per
    # destination. No timing threshold or mock of the retriever is needed.
    assert alpha.products <= 64, f"uniform source products: {alpha.products}"


def test_ppr_dangling_distribution_exact_rational_controls():
    from fractions import Fraction
    import random

    rng = random.Random(776)
    for n in (1, 2, 7, 13):
        names = [f"p{i:02}" for i in range(n)]
        for _ in range(12):
            graph = PremiseDependencyGraph()
            # Independent dense stochastic matrix, built from a generated adjacency.
            adjacency = {u: rng.sample(names, rng.randrange(min(n, 3) + 1)) for u in names}
            for u in reversed(names):
                graph.add_premise(u, dependencies=adjacency[u])
            seeds = {u: rng.randrange(0, 5) for u in names}
            seed_sum = sum(seeds.values())
            teleport = [Fraction(seeds[u], seed_sum) if seed_sum else Fraction(1, n) for u in names]
            matrix = [[Fraction(1, n) if not adjacency[u] else
                       Fraction(int(v in adjacency[u]), len(adjacency[u]))
                       for u in names] for v in names]
            p = [Fraction(1, n)] * n
            alpha = Fraction(3, 4)
            for step in range(1, 7):
                p = [(1 - alpha) * teleport[i] + alpha * sum(w * x for w, x in zip(row, p))
                     for i, row in enumerate(matrix)]
                result = PersonalizedPageRankRetriever(graph, damping=float(alpha),
                                                       max_iterations=step, tol=0).compute_ppr(seeds)
                assert list(result) == names
                assert result == pytest.approx(dict(zip(names, map(float, p))), abs=2e-14, rel=2e-13)
                assert sum(result.values()) == pytest.approx(1.0, abs=2e-14)
                assert all(x >= 0 for x in result.values())


def test_ppr_uniform_dangling_paired_medians(capsys):
    import statistics
    import time

    with capsys.disabled():
        for n, leaves in [(1024, 1000), (1024, 0), (32, 31)]:
            graph = PremiseDependencyGraph()
            names = [f"p{i:04}" for i in range(n)]
            for i, name in enumerate(names):
                graph.add_premise(name, dependencies=[] if i < leaves else [names[(i + 1) % n]])
            seeds = {name: float((i * 17) % 23 + 1) for i, name in enumerate(names)}
            retriever = PersonalizedPageRankRetriever(graph, max_iterations=8, tol=0)
            old = lambda: _literal_ppr(graph, seeds, 0.85, 8, 0)
            new = lambda: retriever.compute_ppr(seeds)
            expected = old()
            assert new() == pytest.approx(expected, rel=1e-12, abs=1e-14)
            before, after = [], []
            for trial in range(15 if leaves == 0 else 5):
                funcs = [(new, after), (old, before)] if trial % 2 else [(old, before), (new, after)]
                for fn, timings in funcs:
                    start = time.perf_counter()
                    actual = fn()
                    timings.append((time.perf_counter() - start) * 1000)
                    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-14)
            # Use graph-only ranking to exercise actual PPR scores. With
            # strictly separated scores the prefix must match the literal order.
            order = sorted(expected, key=expected.get, reverse=True)
            actual_order = [name for name, _ in retriever.rank_premises(seeds, top_k=n, graph_weight=1)]
            assert sorted(actual_order) == sorted(order)
            for a, b in zip(actual_order, actual_order[1:]):
                assert expected[a] + 1e-14 >= expected[b]
            print(f"PPR n={n}, dangling={leaves}, eight sweeps: paired median "
                  f"{statistics.median(before):.3f} -> {statistics.median(after):.3f} ms; "
                  f"ranges [{min(before):.3f}, {max(before):.3f}] -> "
                  f"[{min(after):.3f}, {max(after):.3f}] ms ({len(before)} pairs)")


def test_ppr_all_dangling_keeps_stable_ties_and_zero_seed_fallback():
    graph = PremiseDependencyGraph()
    for i in reversed(range(32)):
        graph.add_premise(f"p{i:02}")
    retriever = PersonalizedPageRankRetriever(graph)
    result = retriever.compute_ppr({"unknown": 100})
    assert result == pytest.approx(dict.fromkeys(sorted(graph.nodes), 1 / 32), abs=1e-14)
    ranked = retriever.rank_premises({}, top_k=5, graph_weight=1)
    assert [n for n, _ in ranked] == list(graph.nodes)[:5]


def test_ppr_unusual_numeric_inputs_retain_literal_order():
    import math

    graph = PremiseDependencyGraph()
    graph.add_premise("a", dependencies=["b"])
    graph.add_premise("b")
    graph.add_premise("c")
    for seeds, alpha in [({"a": 2.0, "b": -1.0}, 0.85), ({"a": 1.0}, 1.2),
                         ({"a": 1.0, "b": -1.0}, 0.85),
                         ({"a": float("nan")}, 0.85), ({"a": float("inf")}, 0.85)]:
        expected = _literal_ppr(graph, seeds, alpha, 5, 0)
        actual = PersonalizedPageRankRetriever(graph, damping=alpha, max_iterations=5, tol=0).compute_ppr(seeds)
        for name in expected:
            assert actual[name] == expected[name] or (math.isnan(actual[name]) and math.isnan(expected[name]))


def test_ppr_no_dangling_preserves_literal_evaluation_order():
    graph = PremiseDependencyGraph()
    names = [f"p{i:02}" for i in range(64)]
    for i, name in enumerate(names):
        graph.add_premise(name, dependencies=[names[(i + 1) % 64], names[(i + 7) % 64]])
    seeds = {name: float(i * i + 1) for i, name in enumerate(names)}
    for steps in (1, 8, 40):
        expected = _literal_ppr(graph, seeds, 0.85, steps, 0)
        actual = PersonalizedPageRankRetriever(graph, max_iterations=steps, tol=0).compute_ppr(seeds)
        assert actual == expected


def test_ppr_restart_hoisting_preserves_numeric_dispatch_and_exact_linked_scores():
    class CustomDamping(float):
        def __new__(cls, value):
            obj = super().__new__(cls, value)
            obj.restarts = 0
            return obj

        def __rsub__(self, value):
            self.restarts += 1
            return value - float(self)

    graph = PremiseDependencyGraph()
    names = ["a", "b", "c", "d"]
    for i, name in enumerate(names):
        graph.add_premise(name, dependencies=[names[(i + 1) % 4], names[(i + 2) % 4]])
    seeds = dict(zip(names, [0.0, 1.0, 0.25, 2.0]))
    for steps in (0, 1, 8, 40):
        damping = CustomDamping(0.85)
        observed = PersonalizedPageRankRetriever(graph, damping=damping, max_iterations=steps, tol=0).compute_ppr(seeds)
        expected = _literal_ppr(graph, seeds, 0.85, steps, 0)
        assert observed == expected
        assert damping.restarts == len(names) * steps
        plain = PersonalizedPageRankRetriever(graph, damping=0.85, max_iterations=steps, tol=0).compute_ppr(seeds)
        assert plain == expected
