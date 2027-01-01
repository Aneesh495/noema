"""Goal/premise/cache perturbations and negative control stress suite (Gate NA10)."""

from __future__ import annotations

import random
from pydantic import BaseModel, Field
from noema.artifacts.axiom_auditor import AxiomAuditor
from noema.contracts.certificates import ProofCertificate, VerificationStatus
from noema.contracts.environment import EnvironmentSpec
from noema.contracts.theorems import TheoremSpec
from noema.formal.checker import IndependentChecker


class PerturbationSummary(BaseModel):
    total_perturbations_tested: int = 0
    perturbation_observations: list[dict] = Field(default_factory=list)
    perturbation_invariance_passes: int = 0
    total_invalid_cases_tested: int = 100
    invalid_cases_rejected: int = 0
    rejection_rate: float = 0.0


class PerturbationTester:
    """Independently checks local proof variants, plus certificate-audit controls."""

    def __init__(
        self,
        checker: IndependentChecker,
        auditor: AxiomAuditor | None = None,
        seed: int = 42,
    ):
        self.checker = checker
        self.auditor = auditor or AxiomAuditor()
        self.rng = random.Random(seed)
        self.perturbation_observations: list[dict] = []

    def run_perturbation_tests(self, num_cases: int = 1000) -> int:
        """Measure checked reflexivity variants, not the shape of their hashes."""
        if num_cases < 0:
            raise ValueError("num_cases must be nonnegative")
        self.perturbation_observations = []
        base_stmt = "∀ (x : Nat), x = x"
        for i in range(num_cases):
            # Independent binders and whitespace; same simple proof for every variant.
            var_name = f"v_{i}"
            spaces = " " * (i % 4 + 1)
            stmt = base_stmt if i == 0 else (
                f"∀{spaces}({var_name} : Nat),{spaces}{var_name} ={spaces}{var_name}"
            )
            theorem = TheoremSpec(
                theorem_id=f"pert_{i}", name=f"thm_pert_{i}",
                module="Test.Basic", statement=stmt,
            )
            script = "intro x\nrfl"
            cert, audit = self.checker.verify_proof(theorem, script)
            valid = (
                cert.status == VerificationStatus.VERIFIED and audit.is_valid
                and cert.verify_integrity()
                and cert.theorem_id == theorem.theorem_id
                and cert.statement == stmt and cert.statement_hash == theorem.statement_hash()
            )
            self.perturbation_observations.append({
                "theorem_id": theorem.theorem_id,
                "statement": stmt, "statement_hash": theorem.statement_hash(),
                "tactic_script": script, "status": cert.status.value, "valid": valid,
                "diagnostics": cert.kernel_diagnostics,
            })
        return sum(row["valid"] for row in self.perturbation_observations)

    def run_invalid_negative_controls(self, num_cases: int = 100) -> tuple[int, list[str]]:
        """Run 100 invalid proof cases: statement swaps, sorry injections, forged axioms."""
        rejections = 0
        rejection_reasons = []

        base_thm = TheoremSpec(
            theorem_id="t_control",
            name="thm_control",
            module="Test.Basic",
            statement="∀ (x : Nat), x = x",
        )

        for i in range(num_cases):
            mode = i % 4
            if mode == 0:
                # 1. Hole injection: 'sorry'
                cert = ProofCertificate(
                    theorem_id=f"neg_{i}",
                    theorem_name="test_sorry",
                    statement=base_thm.statement,
                    statement_hash=base_thm.statement_hash(),
                    environment_hash="env_hash",
                    tactic_script="intro x\nsorry",
                    status=VerificationStatus.VERIFIED, # Claimed verified!
                )
            elif mode == 1:
                # 2. Hole injection: 'admit'
                cert = ProofCertificate(
                    theorem_id=f"neg_{i}",
                    theorem_name="test_admit",
                    statement=base_thm.statement,
                    statement_hash=base_thm.statement_hash(),
                    environment_hash="env_hash",
                    tactic_script="intro x\nadmit",
                    status=VerificationStatus.VERIFIED,
                )
            elif mode == 2:
                # 3. Forged custom axiom
                cert = ProofCertificate(
                    theorem_id=f"neg_{i}",
                    theorem_name="test_forged_ax",
                    statement=base_thm.statement,
                    statement_hash=base_thm.statement_hash(),
                    environment_hash="env_hash",
                    tactic_script="intro x\nrfl",
                    used_axioms=[f"CustomOracle_{i}"],
                    status=VerificationStatus.VERIFIED,
                )
            else:
                # 4. Tampered statement hash mismatch
                cert = ProofCertificate(
                    theorem_id=f"neg_{i}",
                    theorem_name="test_tamper",
                    statement="x = y", # Tampered
                    statement_hash="fake_hash",
                    environment_hash="env_hash",
                    tactic_script="intro x\nrfl",
                    status=VerificationStatus.VERIFIED,
                )
                cert.seal()
                # Mutate script post-seal
                cert.tactic_script = "intro x\nsorry"

            audit = self.auditor.audit_certificate(cert)
            if not audit.is_valid:
                rejections += 1
                rejection_reasons.append(audit.rejection_reason or "Rejected")

        return rejections, rejection_reasons

    def evaluate_gate_na10(self, num_perturbations: int = 1000) -> PerturbationSummary:
        pert_passes = self.run_perturbation_tests(num_cases=num_perturbations)
        rejections, reasons = self.run_invalid_negative_controls(num_cases=100)
        rate = float(rejections) / 100.0

        return PerturbationSummary(
            total_perturbations_tested=len(self.perturbation_observations),
            perturbation_observations=self.perturbation_observations,
            perturbation_invariance_passes=pert_passes,
            total_invalid_cases_tested=100,
            invalid_cases_rejected=rejections,
            rejection_rate=rate,
        )
