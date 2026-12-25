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


def test_evaluation_module_scope_uses_exact_component_boundaries_and_declared_module():
    from noema.contracts.environment import EnvironmentSpec, PremiseDecl
    target = TheoremSpec(theorem_id="eval-1", name="Test.target",
                         module="Sample.Eval", statement="True")
    sibling = PremiseDecl(name="Sample.Evaluation.other", type_str="True",
                         module="Sample.Evaluation")
    unrelated_name = PremiseDecl(name="Other.hidden", type_str="True", module="Sample.Eval")
    nested = PremiseDecl(name="Other.nested", type_str="True", module="Sample.Eval.Sub")
    environment = EnvironmentSpec(toolchain="test", eligible_premises={sibling.name: sibling})
    assert ContaminationAuditor.audit_environment_scope(target, environment) == (True, [])
    environment.eligible_premises.update({unrelated_name.name: unrelated_name, nested.name: nested})
    clean, violations = ContaminationAuditor.audit_environment_scope(target, environment)
    assert not clean
    assert len(violations) == 2
    assert all("Sample.Evaluation.other" not in v for v in violations)
    assert any("Other.hidden" in v for v in violations)
    assert any("Other.nested" in v for v in violations)
