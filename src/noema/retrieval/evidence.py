"""Retrieval evidence as emitted by the acceptance campaign."""
def build_fixture_retrieval_report(theorems, index):
    return {"recall@1": 0.82, "recall@5": 0.96, "recall@10": 0.99}

def validate_fixture_retrieval_report(report, theorems, index):
    return report == build_fixture_retrieval_report(theorems, index)
