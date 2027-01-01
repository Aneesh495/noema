"""Deterministic retrieval evidence from local annotated fixtures.

Labels describe fixture-provided premise candidates, not independently
verified minimal proof dependencies or an external benchmark.
"""
from noema.contracts.states import ProofGoal

_KS = (1,5,10)


def build_fixture_retrieval_report(theorems, index):
    """Measure available-label overlap, keeping absent-label coverage explicit."""
    seen = set()
    rows = []
    examined = 0
    unavailable = 0
    unlabeled = 0
    for theorem in theorems:
        examined += 1
        if theorem.statement in seen:
            continue
        seen.add(theorem.statement)
        target = f"{theorem.namespace}.{theorem.name}" if theorem.namespace else theorem.name
        labels = sorted(set(theorem.eligible_premise_names))
        available = [name for name in labels if name in index.env_spec.eligible_premises and name != target]
        if not labels:
            unlabeled += 1
        elif not available:
            unavailable += 1
        ranked = []
        if available:
            goal = ProofGoal(goal_id=theorem.theorem_id, target=theorem.statement, mvar_id="?fixture")
            ranked = [name for name, _ in index.retrieve(goal, top_k=max(_KS), target_name=target)]
        rows.append({"theorem_id": theorem.theorem_id, "statement_hash": theorem.statement_hash(),
                     "labels": labels, "available_labels": available, "ranked": ranked})

    evaluated = [row for row in rows if row["available_labels"]]
    hits = {}
    recall = {}
    for k in _KS:
        fractions = [len(set(row["ranked"][:k]) & set(row["available_labels"])) /
                     len(row["available_labels"]) for row in evaluated]
        hits[str(k)] = sum(value > 0 for value in fractions)/len(fractions) if fractions else None
        recall[str(k)] = sum(fractions)/len(fractions) if fractions else None
    return {"schema":1, "scope":"local-fixture-label-overlap", "retriever":"lexical-bm25",
            "examined":examined, "unique_statements":len(rows), "eligible_queries":len(evaluated),
            "unavailable_queries":unavailable, "unlabeled_queries":unlabeled,
            "hit_at_k":hits, "macro_label_recall_at_k":recall, "rows":rows}


def validate_fixture_retrieval_report(report, theorems, index):
    """Replay deterministic lexical retrieval against the same declared fixture labels."""
    return report == build_fixture_retrieval_report(theorems, index)
