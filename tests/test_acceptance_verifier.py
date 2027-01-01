"""Unit tests for acceptance evidence generation and independent verifier."""

import json
import tempfile
from pathlib import Path
import pytest
from noema.acceptance import run_acceptance
from noema.verifier import EvidenceVerifier, run_negative_controls, verify_evidence_bundle


def test_acceptance_bundle_generation_and_verification():
    with tempfile.TemporaryDirectory() as tmpdir:
        evidence_path = Path(tmpdir) / "evidence_test"
        
        # 1. Run acceptance in fast_mode for unit test
        ret = run_acceptance(run_id="test_run", out_dir=str(evidence_path), fast_mode=True)
        assert ret == 0
        assert (evidence_path / "MANIFEST.json").exists()
        assert (evidence_path / "ACCEPTANCE.json").exists()
        assert (evidence_path / "flagship_24block.pt").exists()
        scope = json.loads((evidence_path / "ACCEPTANCE.json").read_text())
        assert scope["status"] == "PARTIAL"
        assert scope["gates"]["NA01"]["status"] == "unverified"
        assert scope["gates"]["NA05"]["observations"]["attempted"] == 5
        assert scope["gates"]["NA06"]["status"] == "partial"
        assert scope["gates"]["NA09"]["observations"]["seed_labels"] == [42]
        commands = [json.loads(line) for line in (evidence_path / "COMMANDS.jsonl").read_text().splitlines()]
        assert all(row["status"] == "not_executed" and row["exit"] is None for row in commands)

        # 2. Verify bundle
        v_ret = verify_evidence_bundle(evidence_path)
        assert v_ret == 0

        # Rehash an inflated scope: structural hashes alone are not evidence.
        from noema.verifier import _update_manifest
        scope["status"] = "PASSED"
        scope["gates"]["NA05"]["status"] = "passed"
        (evidence_path / "ACCEPTANCE.json").write_text(json.dumps(scope))
        _update_manifest(evidence_path)
        valid, errors = EvidenceVerifier(evidence_path).verify_bundle()
        assert not valid and any("overstates" in e for e in errors)
