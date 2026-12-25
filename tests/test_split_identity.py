"""Independent stable task identity collision controls."""
from noema.contracts.theorems import TheoremSpec
from noema.corpus.contamination import ContaminationAuditor


def theorem(identity, name, statement):
    return TheoremSpec(theorem_id=identity, name=name, module="Sample", statement=statement)


def test_reused_task_identity_fails_split_audit_even_after_rename():
    train = [theorem("task-17", "before", "True")]
    held = [theorem("task-17", "after", "False → False")]
    clean, stats = ContaminationAuditor.audit_splits(train, held)
    assert not clean
    assert stats["id_collisions"] == 1
    assert stats["name_collisions"] == stats["statement_collisions"] == 0
    clean, stats = ContaminationAuditor.audit_splits(train, [theorem("task-18", "after", "False → False")])
    assert clean and stats["id_collisions"] == 0
