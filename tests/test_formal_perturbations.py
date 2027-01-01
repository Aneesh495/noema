"""Native perturbation evidence must depend on the independently checked proof."""
from noema.contracts import EnvironmentSpec
from noema.evaluation.perturbations import PerturbationTester
from noema.formal.checker import IndependentChecker


def checker(lean_cmd=None):
    return IndependentChecker(
        EnvironmentSpec(toolchain="leanprover/lean4:v4.8.0", imported_modules=["Init"],
                        allowed_axioms=[]),
        lean_cmd=lean_cmd,
    )


def test_perturbations_are_independently_verified():
    runner = PerturbationTester(checker())
    assert runner.run_perturbation_tests(8) == 8
    assert len(runner.perturbation_observations) == 8
    assert all(row["status"] == "verified" and row["valid"]
               for row in runner.perturbation_observations)
    assert len({row["statement_hash"] for row in runner.perturbation_observations}) == 8


def test_missing_lean_does_not_count_hashes_as_proofs():
    runner = PerturbationTester(checker("/no/such/lean-executable"))
    assert runner.run_perturbation_tests(3) == 0
    assert len(runner.perturbation_observations) == 3
    assert all(row["status"] == "unverified" and not row["valid"]
               for row in runner.perturbation_observations)


def test_false_variant_cannot_pass_native_check():
    runner = PerturbationTester(checker())
    original = runner.checker.verify_proof

    def false_statement(theorem, tactic_script):
        return original(theorem.model_copy(update={"statement": "∀ (x : Nat), x = x + 1"}),
                        tactic_script)

    runner.checker.verify_proof = false_statement
    assert runner.run_perturbation_tests(1) == 0
    assert runner.perturbation_observations[0]["status"] == "rejected"
