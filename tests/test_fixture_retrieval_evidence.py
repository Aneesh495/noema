"""Controls for retrieval measurements, not model-training claims."""
from copy import deepcopy

import pytest
from noema.contracts import EnvironmentSpec, PremiseDecl, TheoremSpec
from noema.retrieval.index import PremiseIndex
from noema.retrieval.evidence import build_fixture_retrieval_report, validate_fixture_retrieval_report


def fixtures():
    names = ["A", "B", "C"]
    env = EnvironmentSpec(toolchain="lean4", eligible_premises={
        name: PremiseDecl(name=name, type_str="∀ x, x = x", module="Fixture")
        for name in names
    })
    tasks = [
        TheoremSpec(theorem_id="a", name="ta", module="Fixture", statement="A B", eligible_premise_names=["A","B"]),
        TheoremSpec(theorem_id="repeat", name="repeat", module="Fixture", statement="A B", eligible_premise_names=["A","B"]),
        TheoremSpec(theorem_id="b", name="tb", module="Fixture", statement="C", eligible_premise_names=["C"]),
        TheoremSpec(theorem_id="c", name="tc", module="Fixture", statement="not indexed", eligible_premise_names=["missing"]),
        TheoremSpec(theorem_id="d", name="td", module="Fixture", statement="no labels"),
    ]
    return env,tasks


def test_fixture_retrieval_is_computed_from_ranked_rows_and_label_coverage(monkeypatch):
    env,tasks=fixtures()
    index=PremiseIndex(env)
    calls=[]
    def retrieve(goal, top_k, target_name=None):
        calls.append(goal.target)
        if goal.target=="A B":
            return [("A", 2.), ("C", 1.), ("B", 0.5)]
        return [("A", 2.), ("C", 1.), ("B", 0.5)]
    monkeypatch.setattr(index,"retrieve",retrieve)
    report=build_fixture_retrieval_report(tasks,index)
    assert calls==["A B","C"]
    assert report["examined"]==5 and report["unique_statements"]==4
    assert report["eligible_queries"]==2
    assert report["unavailable_queries"]==1 and report["unlabeled_queries"]==1
    assert report["hit_at_k"]["1"]==0.5
    assert report["macro_label_recall_at_k"]["1"]==0.25
    assert report["macro_label_recall_at_k"]["5"]==1.0
    assert report["retriever"]=="lexical-bm25"
    assert report["scope"]=="local-fixture-label-overlap"


def test_retrieval_receipt_replays_actual_ranker_and_rejects_inflated_metrics():
    env,tasks=fixtures()
    index=PremiseIndex(env)
    report=build_fixture_retrieval_report(tasks,index)
    assert validate_fixture_retrieval_report(report,tasks,index)
    corrupt=deepcopy(report)
    corrupt["macro_label_recall_at_k"]["1"]=1.123
    assert not validate_fixture_retrieval_report(corrupt,tasks,index)
    corrupt=deepcopy(report)
    corrupt["rows"][0]["ranked"]=["missing"]
    assert not validate_fixture_retrieval_report(corrupt,tasks,index)
    empty=build_fixture_retrieval_report(tasks[-2:],index)
    assert empty["eligible_queries"]==0
    assert empty["macro_label_recall_at_k"]["1"] is None
    assert empty["hit_at_k"]["1"] is None
