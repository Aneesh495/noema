"""Unit tests for BoundedWorkerPool, CertificateManager, and AxiomAuditor."""

import tempfile
from pathlib import Path
import pytest
from noema.artifacts import AxiomAuditor, CertificateManager
from noema.contracts import (
    EnvironmentSpec,
    ProofCertificate,
    TacticAction,
    TheoremSpec,
    VerificationStatus,
)
from noema.formal.bridge import FormalBridge
from noema.formal.types import TransitionStatus
from noema.workers import BoundedWorkerPool, WorkerPoolConfig


def test_bounded_worker_pool_concurrency():
    env = EnvironmentSpec(
        toolchain="leanprover/lean4:v4.8.0",
        imported_modules=["Init.Data.Nat.Basic"],
    )
    bridge = FormalBridge(env_spec=env)
    config = WorkerPoolConfig(max_workers=2, default_timeout_sec=5.0)
    pool = BoundedWorkerPool(bridge=bridge, config=config)

    thm = TheoremSpec(
        theorem_id="t_conc",
        name="thm_conc_test",
        module="Test.Basic",
        statement="∀ (x : Nat), x = x",
    )
    init_state, _ = bridge.get_initial_state(thm)

    # Submit batch of 2 transitions
    tasks = [
        (thm, init_state, TacticAction.from_string("intro x"), []),
        (thm, init_state, TacticAction.from_string("rfl"), []),
    ]
    results = pool.execute_batch(tasks)
    pool.shutdown(wait=True)

    assert len(results) == 2
    assert pool.total_completed == 2


def test_certificate_manager_save_and_verify():
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CertificateManager(artifacts_dir=tmpdir)
        cert = ProofCertificate(
            theorem_id="thm_001",
            theorem_name="test_thm",
            statement="∀ (x : Nat), x = x",
            statement_hash="hash_1",
            environment_hash="hash_env",
            tactic_script="intro x\nrfl",
            used_axioms=["propext"],
            status=VerificationStatus.VERIFIED,
        )
        saved_path = mgr.save_certificate(cert)
        assert saved_path.exists()
        
        # Verify replay lean file was created
        replay_path = Path(tmpdir) / "thm_001_replay.lean"
        assert replay_path.exists()
        with open(replay_path, "r", encoding="utf-8") as f:
            content = f.read()
            assert "theorem test_thm" in content
            assert "rfl" in content

        # Load and verify
        loaded_cert, audit = mgr.load_and_verify(saved_path)
        assert audit.is_valid
        assert audit.no_sorry
        assert audit.axioms_permitted


def test_axiom_auditor_rejects_unpermitted_axiom():
    auditor = AxiomAuditor(allowed_axioms={"propext"})
    cert = ProofCertificate(
        theorem_id="thm_fake",
        theorem_name="fake_thm",
        statement="x = y",
        statement_hash="h1",
        environment_hash="h2",
        tactic_script="intro x y\nrfl",
        used_axioms=["CustomOracleAxiom"],
        status=VerificationStatus.VERIFIED,
    )
    cert.seal()
    audit = auditor.audit_certificate(cert)
    assert not audit.is_valid
    assert not audit.axioms_permitted
    assert "CustomOracleAxiom" in audit.rejection_reason


@pytest.mark.parametrize("field,replacement", [
    ("statement", "False"),
    ("theorem_name", "different_theorem"),
    ("tactic_script", "  intro x\nrfl"),
])
def test_certificate_integrity_binds_exact_replay_identity(field, replacement):
    cert = ProofCertificate(
        theorem_id="thm_001", theorem_name="reflexive",
        statement="∀ (x : Nat), x = x", statement_hash="h1",
        environment_hash="h2", tactic_script="intro x\nrfl",
        status=VerificationStatus.VERIFIED,
    )
    cert.seal()
    assert cert.verify_integrity()
    altered = cert.model_copy(update={field: replacement})
    assert not altered.verify_integrity()
    assert not AxiomAuditor().audit_certificate(altered).is_valid


def test_explicit_empty_axiom_policy_does_not_restore_classical_defaults():
    cert = ProofCertificate(
        theorem_id="thm_classical", theorem_name="classical",
        statement="True", statement_hash="h1", environment_hash="h2",
        tactic_script="trivial", used_axioms=["Classical.choice"],
        status=VerificationStatus.VERIFIED,
    )
    cert.seal()
    assert AxiomAuditor().audit_certificate(cert).is_valid
    audit = AxiomAuditor(allowed_axioms=set()).audit_certificate(cert)
    assert not audit.is_valid
    assert not audit.axioms_permitted


@pytest.mark.parametrize("margin", ["", "    "])
def test_nested_certificate_replay_is_a_valid_lean_proof(tmp_path, margin):
    import shutil
    import subprocess

    script = "\n".join(margin + line for line in (
        "constructor",
        "· constructor",
        "  · exact True.intro",
        "  · exact True.intro",
        "· exact True.intro",
    ))
    cert = ProofCertificate(
        theorem_id="nested", theorem_name="nested_certificate",
        statement="(True ∧ True) ∧ True", statement_hash="fixture",
        environment_hash="core", tactic_script=script,
        status=VerificationStatus.VERIFIED,
    )
    manager = CertificateManager(artifacts_dir=tmp_path)
    manager.save_certificate(cert)
    replay = tmp_path / "nested_replay.lean"
    if shutil.which("lean") is not None:
        result = subprocess.run(
            ["lean", str(replay)], capture_output=True, text=True, timeout=30,
            cwd=Path(__file__).resolve().parents[1] / "lean",
        )
        assert result.returncode == 0, result.stdout + result.stderr
    # Even without a locally installed checker, assert the precise layout;
    # CI installs Lean and independently compiles the generated file above.
    expected = "  constructor\n  · constructor\n    · exact True.intro\n    · exact True.intro\n  · exact True.intro"
    assert expected in replay.read_text(encoding="utf-8")
    assert cert.verify_integrity()
