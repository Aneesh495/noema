"""Tests for ProofTermASTValidator and axiom dependency analysis."""

import pytest
from noema.artifacts.proof_term_validator import ProofTermASTValidator
from noema.contracts.certificates import VerificationStatus
from noema.contracts.theorems import TheoremSpec


@pytest.fixture
def sample_theorem() -> TheoremSpec:
    return TheoremSpec(
        theorem_id="t1",
        name="test_id",
        module="Test.Basic",
        statement="∀ (x : Nat), x = x",
    )


def test_parse_s_expression_tree():
    text = "(fun (x : Nat) (rfl x))"
    ast = ProofTermASTValidator.parse_s_expression(text)
    assert ast.term_kind == "lam"
    assert ast.head == "fun"
    assert len(ast.args) == 2
    assert ProofTermASTValidator._compute_depth(ast) == 3
    assert ProofTermASTValidator._compute_node_count(ast) == 6


def test_validate_term_detects_unassigned_mvars(sample_theorem):
    term = "(fun (x : Nat) (?m.42 x))"
    res = ProofTermASTValidator.validate_term(sample_theorem, term)
    assert not res.is_valid
    assert res.status == VerificationStatus.REJECTED
    assert "?m.42" in res.unassigned_mvars


def test_validate_term_detects_sorry(sample_theorem):
    term = "(fun (x : Nat) (sorryAx Nat false))"
    res = ProofTermASTValidator.validate_term(sample_theorem, term)
    assert not res.is_valid
    assert "sorryAx" in res.diagnostics


def test_validate_term_constructive_filtering(sample_theorem):
    term = "(fun (x : Nat) (Classical.choice x))"
    
    # Allowed in standard classical logic
    res_classical = ProofTermASTValidator.validate_term(
        sample_theorem,
        term,
        allowed_axioms=["Classical.choice"],
        require_constructive=False,
    )
    assert res_classical.is_valid

    # Rejected when constructive proofs are mandated
    res_constructive = ProofTermASTValidator.validate_term(
        sample_theorem,
        term,
        allowed_axioms=["Classical.choice"],
        require_constructive=True,
    )
    assert not res_constructive.is_valid
    assert "Classical.choice" in res_constructive.diagnostics


def test_validate_clean_proof_term(sample_theorem):
    term = "(fun (x : Nat) (Eq.refl x))"
    res = ProofTermASTValidator.validate_term(sample_theorem, term)
    assert res.is_valid
    assert res.status == VerificationStatus.UNVERIFIED
    assert "kernel" in res.diagnostics.lower()
    assert res.node_count > 0

@pytest.mark.parametrize("term", ["not_a_lean_constant", "(Eq.refl Nat)", "(by nonsense)"])
def test_text_only_preflight_cannot_certify_any_theorem(sample_theorem, term):
    """A clean token sequence is not a typed proof of the target statement."""
    result = ProofTermASTValidator.validate_term(sample_theorem, term)
    assert result.status == VerificationStatus.UNVERIFIED
    assert "kernel" in result.diagnostics.lower()


@pytest.mark.parametrize("term", ["", "  ", "()", "(fun x", "foo)", "(foo))", "(" * 300 + "x" + ")" * 300])
def test_malformed_or_excessive_preflight_is_not_valid(sample_theorem, term):
    result = ProofTermASTValidator.validate_term(sample_theorem, term)
    assert not result.is_valid
    assert result.status == VerificationStatus.REJECTED


@pytest.mark.parametrize(
    "term",
    [
        "x" * (256 * 1024 + 1),
        "(f " + "x " * 16384 + ")",
    ],
)
def test_textual_preflight_rejects_excessive_size_and_node_count(sample_theorem, term):
    result = ProofTermASTValidator.validate_term(sample_theorem, term)
    assert result.status == VerificationStatus.REJECTED
    assert not result.is_valid
    assert "limit" in result.diagnostics.lower()


def test_textual_preflight_accepts_terms_within_resource_budget(sample_theorem):
    result = ProofTermASTValidator.validate_term(sample_theorem, "(f " + "x " * 1000 + ")")
    assert result.status == VerificationStatus.UNVERIFIED
    assert result.node_count == 1001
