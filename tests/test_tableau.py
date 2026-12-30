"""Unit tests for analytic semantic tableau automated theorem prover."""

import pytest
from noema.search.tableau import (
    And,
    Atom,
    Imp,
    Not,
    Or,
    SemanticTableauProver,
    SignedFormula,
    TableauBranch,
)


def test_tableau_branch_closure():
    p = Atom("P")
    branch = TableauBranch(
        formulas=[
            SignedFormula(sign=True, formula=p),
            SignedFormula(sign=False, formula=p),
        ]
    )
    assert branch.check_closure()
    assert branch.is_closed
    assert branch.closing_atom == "P"


def test_prove_identity_implication():
    # P -> P
    p = Atom("P")
    formula = Imp(p, p)
    prover = SemanticTableauProver()
    valid, branches = prover.prove(formula)
    assert valid
    assert all(b.is_closed for b in branches)


def test_prove_law_of_excluded_middle():
    # P ∨ ¬P
    p = Atom("P")
    formula = Or(p, Not(p))
    prover = SemanticTableauProver()
    valid, branches = prover.prove(formula)
    assert valid


def test_prove_modus_ponens():
    # (P ∧ (P → Q)) → Q
    p = Atom("P")
    q = Atom("Q")
    premise = And(p, Imp(p, q))
    formula = Imp(premise, q)

    prover = SemanticTableauProver()
    valid, branches = prover.prove(formula)
    assert valid


def test_prove_transitivity_of_implication():
    # (P → Q) → (Q → R) → (P → R)
    p = Atom("P")
    q = Atom("Q")
    r = Atom("R")
    formula = Imp(Imp(p, q), Imp(Imp(q, r), Imp(p, r)))

    prover = SemanticTableauProver()
    valid, branches = prover.prove(formula)
    assert valid


def test_non_tautology_fails_refutation():
    # P ∨ Q is not a tautology
    formula = Or(Atom("P"), Atom("Q"))
    prover = SemanticTableauProver()
    valid, branches = prover.prove(formula)
    assert not valid
    assert any(not b.is_closed for b in branches)

def test_saturated_open_branches_stop_without_changing_evidence(monkeypatch):
    original = TableauBranch.check_closure
    calls = 0

    def counted(branch):
        nonlocal calls
        calls += 1
        return original(branch)

    monkeypatch.setattr(TableauBranch, "check_closure", counted)
    p, q = Atom("P"), Atom("Q")
    valid, branches = SemanticTableauProver(max_depth=50).prove(p)
    assert not valid
    assert [branch.formulas for branch in branches] == [[SignedFormula(False, p)]]
    assert calls == 1  # old solver scanned this unchanged frontier 50 times
    calls = 0
    valid, branches = SemanticTableauProver(max_depth=50).prove(And(p, q))
    assert not valid
    assert [branch.formulas for branch in branches] == [
        [SignedFormula(False, p)], [SignedFormula(False, q)]
    ]
    assert calls == 5
    assert all(not branch.is_closed for branch in branches)
    assert SemanticTableauProver(max_depth=0).prove(p)[0] is False


def test_tableau_early_saturation_agrees_with_literal_truth_table():
    import itertools
    import random

    rng = random.Random(1235)
    names = ("P", "Q", "R")
    atoms = [Atom(name) for name in names]

    def generate(depth):
        if depth == 0 or rng.randrange(5) == 0:
            return rng.choice(atoms)
        if rng.randrange(4) == 0:
            return Not(generate(depth - 1))
        return rng.choice((And, Or, Imp))(generate(depth - 1), generate(depth - 1))

    def literal(formula, env):
        if isinstance(formula, Atom):
            return env[formula.name]
        if isinstance(formula, Not):
            return not literal(formula.inner, env)
        left, right = literal(formula.left, env), literal(formula.right, env)
        if isinstance(formula, And):
            return left and right
        if isinstance(formula, Or):
            return left or right
        return not left or right

    assignments = [dict(zip(names, values))
                   for values in itertools.product((False, True), repeat=len(names))]
    for _ in range(256):
        formula = generate(4)
        valid, branches = SemanticTableauProver(max_depth=50).prove(formula)
        expected = all(literal(formula, env) for env in assignments)
        assert valid == expected
        # Every open saturated branch denotes a literal countermodel.
        for branch in branches:
            if not branch.is_closed:
                assert all(isinstance(sf.formula, Atom) for sf in branch.formulas)
                env = dict.fromkeys(names, False)
                env.update({sf.formula.name: sf.sign for sf in branch.formulas})
                assert not literal(formula, env)
