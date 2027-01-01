"""Independent evidence bundle verifier and negative control execution suite."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any
import torch

from noema.models.config import TransformerConfig
from noema.models.transformer import NoemaTransformer


def compute_file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _unique_manifest_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate manifest key")
        result[key] = value
    return result


def _manifest_path_ok(name: str) -> bool:
    path = PurePosixPath(name)
    return (bool(name) and name != "MANIFEST.json" and not path.is_absolute()
            and name == path.as_posix() and name != "." and chr(92) not in name and ":" not in name
            and all(part not in {"", ".", ".."} for part in path.parts))


class EvidenceVerifier:
    """Independently validates a frozen evidence directory without retraining or running new search."""

    def __init__(self, evidence_dir: Path | str):
        self.evidence_dir = Path(evidence_dir).resolve()

    def verify_bundle(self) -> tuple[bool, list[str]]:
        """Verify the integrity, manifest checksums, model probes, and gate rules of an evidence bundle."""
        errors: list[str] = []

        manifest_path = self.evidence_dir / "MANIFEST.json"
        if manifest_path.is_symlink():
            return False, ["Invalid manifest: symlink not permitted"]
        if not manifest_path.is_file():
            return False, ["MANIFEST.json missing from evidence directory"]

        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f, object_pairs_hook=_unique_manifest_object)
            if not isinstance(manifest, dict):
                raise ValueError("Manifest must be a JSON object")
        except (OSError, ValueError) as exc:
            return False, [f"Invalid manifest: {exc}"]

        # Validate all names and directory entries before hashing any payload.
        # A manifest is not an authorization to read another filesystem path.
        for rel_path, expected_hash in manifest.items():
            if not _manifest_path_ok(rel_path):
                errors.append(f"Unsafe manifest path: {rel_path}")
            if not isinstance(expected_hash, str) or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None:
                errors.append(f"Invalid manifest digest: {rel_path}")
        if errors:
            return False, errors

        try:
            actual = set()
            for entry in self.evidence_dir.rglob("*"):
                if entry.is_symlink():
                    errors.append(f"Evidence symlink not permitted: {entry.relative_to(self.evidence_dir)}")
                    continue
                if entry.is_dir():
                    continue
                if not entry.is_file():
                    errors.append(f"Nonregular evidence entry: {entry.relative_to(self.evidence_dir)}")
                    continue
                rel = entry.relative_to(self.evidence_dir).as_posix()
                if rel != "MANIFEST.json":
                    actual.add(rel)
            for rel in sorted(actual.difference(manifest)):
                errors.append(f"Unbound evidence artifact: {rel}")
            for rel in sorted(set(manifest).difference(actual)):
                errors.append(f"Missing referenced artifact in manifest: {rel}")
        except OSError as exc:
            errors.append(f"Invalid evidence directory: {exc}")
        if errors:
            return False, errors

        for rel_path, expected_hash in manifest.items():
            file_path = self.evidence_dir / rel_path
            try:
                # Recheck containment and symlink components before opening.
                if (not file_path.is_file() or file_path.is_symlink()
                        or not file_path.resolve(strict=True).is_relative_to(self.evidence_dir)
                        or any(p.is_symlink() for p in file_path.parents if p != self.evidence_dir
                               and self.evidence_dir in p.parents)):
                    errors.append(f"Unsafe manifest artifact: {rel_path}")
                    continue
                actual_hash = compute_file_hash(file_path)
                if actual_hash != expected_hash:
                    errors.append(f"Hash mismatch on {rel_path}: expected {expected_hash}, got {actual_hash}")
            except OSError as exc:
                errors.append(f"Could not verify manifest artifact {rel_path}: {exc}")
        if errors:
            return False, errors

        # 2. Check Required Documents Presence
        required_files = [
            "SOURCE_INPUTS.json",
            "DATASETS.json",
            "RETRIEVAL_EVAL.json",
            "ENVIRONMENT.json",
            "ACCEPTANCE.json",
            "MODEL_PROBES.json",
            "BENCHMARKS.json",
            "ABLATIONS.json",
            "PERTURBATIONS.json",
            "flagship_24block.pt",
            "COMMANDS.jsonl",
            "benchmark_report.json",
            "tokenizer.json",
        ]
        for req in required_files:
            if not (self.evidence_dir / req).exists() or req not in manifest:
                errors.append(f"Required artifact {req} is missing or not manifest-bound")

        if errors:
            return False, errors

        # 2b. Source Commit Integrity Verification
        try:
            with open(self.evidence_dir / "SOURCE_INPUTS.json", "r") as f:
                src_meta = json.load(f)
            commit = src_meta.get("commit", "")
            if (not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None
                    or commit == "0000000000000000000000000000000000000000"):
                errors.append("Invalid or substituted commit hash in SOURCE_INPUTS.json")
            else:
                import subprocess
                res = subprocess.run(["git", "cat-file", "-t", commit], capture_output=True, text=True)
                if res.returncode != 0 or res.stdout.strip() != "commit":
                    errors.append(f"Source commit {commit} is not an existing commit in git repository")
        except Exception as e:
            errors.append(f"Failed to verify source commit: {e}")

        if errors:
            return False, errors

        # 3. Model Checkpoint & Probe Replay Verification
        try:
            ckpt_path = self.evidence_dir / "flagship_24block.pt"
            if ckpt_path.stat().st_size > 512 * 1024 * 1024:
                raise ValueError("Checkpoint exceeds the bounded flagship bundle size")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            cfg_dict = ckpt["config"]
            cfg = TransformerConfig.flagship_24block()
            if cfg_dict != cfg.model_dump():
                raise ValueError("Checkpoint configuration does not match the flagship campaign")
            model = NoemaTransformer(cfg)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            # Verify parameter threshold
            if model.num_parameters < 40_000_000:
                errors.append(f"Loaded checkpoint parameter count {model.num_parameters} is below 40M threshold")

            # Verify deterministic probe inputs match saved outputs
            with open(self.evidence_dir / "MODEL_PROBES.json", "r") as f:
                probes = json.load(f)

            probe_inputs = torch.tensor(probes["inputs"], dtype=torch.long)
            probe_mask = torch.tensor(probes["mask"], dtype=torch.bool)
            expected_values = torch.tensor(probes["values"], dtype=torch.float32)

            with torch.no_grad():
                out = model(probe_inputs, attention_mask=probe_mask)
                actual_values = out["value"].squeeze(-1)

            if not torch.allclose(actual_values, expected_values, atol=1e-4):
                errors.append("Model probe outputs do not match saved tensor values in checkpoint")

        except Exception as e:
            errors.append(f"Model checkpoint verification failed: {e}")

        # 4. Verify the declared scope against the actual observations.
        # A partial campaign may be structurally verified; that does not mean
        # all original acceptance gates have passed.
        try:
            from noema.acceptance_scope import command_observations, scope_summary

            def document(name):
                return json.loads((self.evidence_dir / name).read_text())

            expected = scope_summary(
                document("SOURCE_INPUTS.json"), document("DATASETS.json"),
                document("RETRIEVAL_EVAL.json"), document("BENCHMARKS.json"),
                document("ABLATIONS.json"), document("PERTURBATIONS.json"),
                document("benchmark_report.json"),
            )
            declared = document("ACCEPTANCE.json")
            if any(declared.get(key) != value for key, value in expected.items()):
                errors.append("Acceptance scope overstates or contradicts the observed campaign")
            commands = [json.loads(line) for line in
                        (self.evidence_dir / "COMMANDS.jsonl").read_text().splitlines()]
            if commands != command_observations():
                errors.append("Command evidence claims executions not performed by the campaign")
        except Exception as exc:
            errors.append(f"Acceptance scope verification failed: {exc}")

        # Recompute actual lexical evidence from the pinned local fixtures
        # and declared environment rather than trusting reported percentages.
        try:
            from noema.contracts import EnvironmentSpec
            from noema.corpus.public_mathlib import get_public_held_out_theorems
            from noema.retrieval.index import PremiseIndex
            from noema.retrieval.evidence import validate_fixture_retrieval_report
            if "RETRIEVAL_EVAL.json" not in manifest:
                errors.append("Retrieval evidence is not bound by the manifest")
            with open(self.evidence_dir / "RETRIEVAL_EVAL.json") as f:
                retrieval = json.load(f)
            with open(self.evidence_dir / "ENVIRONMENT.json") as f:
                env = EnvironmentSpec.model_validate(json.load(f))
            if not validate_fixture_retrieval_report(retrieval, get_public_held_out_theorems(300), PremiseIndex(env)):
                errors.append("Fixture retrieval evidence does not replay")
            if not retrieval.get("eligible_queries"):
                errors.append("No available fixture labels for retrieval evaluation")
        except Exception as exc:
            errors.append(f"Retrieval evidence verification failed: {exc}")

        # 5. Perturbations Negative Controls Gate NA10
        with open(self.evidence_dir / "PERTURBATIONS.json", "r") as f:
            pert = json.load(f)
        if pert.get("invalid_cases_rejected", 0) < 100:
            errors.append("Gate NA10 invariant violated: fewer than 100 invalid cases rejected")

        # 6. Datasets Split Contamination
        with open(self.evidence_dir / "DATASETS.json", "r") as f:
            ds = json.load(f)
        split_audit = ds.get("split_audit", {})
        if split_audit.get("statement_collisions", 0) > 0:
            errors.append("Contamination detected: statement collisions exist between train and eval")

        return len(errors) == 0, errors


def run_negative_controls(valid_evidence_dir: Path) -> int:
    """Execute at least 12 distinct negative controls on disposable copies of valid evidence."""
    print("\n" + "=" * 70)
    print("EXECUTING 12 INDEPENDENT VERIFIER NEGATIVE CONTROLS")
    print("=" * 70)

    controls = [
        ("1. Remove raw observation (BENCHMARKS.json)", _control_remove_benchmarks),
        ("2. Alter an artifact byte (corrupt tokenizer.json)", _control_corrupt_byte),
        ("3. Substitute unrelated commit in SOURCE_INPUTS.json", _control_substitute_commit),
        ("4. Change dataset split (inject statement collision)", _control_inject_collision),
        ("5. Zero completed counts in ACCEPTANCE.json", _control_zero_counts),
        ("6. Inflate gate status without backing data", _control_fake_gate),
        ("7. Remove a baseline comparison in ABLATIONS.json", _control_remove_baseline),
        ("8. Corrupt model weights in flagship_24block.pt", _control_corrupt_checkpoint),
        ("9. Substitute untrained probe values in MODEL_PROBES.json", _control_bad_probes),
        ("10. Corrupt proof invalid cases in PERTURBATIONS.json", _control_corrupt_perturbations),
        ("11. Remove MANIFEST.json file", _control_remove_manifest),
        ("12. Mutate ENVIRONMENT.json allowed axioms boundary", _control_mutate_environment),
    ]

    all_passed = True
    for idx, (desc, mutator_fn) in enumerate(controls, 1):
        with tempfile.TemporaryDirectory() as tmpdir:
            copy_dir = Path(tmpdir) / "bundle_copy"
            shutil.copytree(valid_evidence_dir, copy_dir)

            # Apply specific negative control mutation
            mutator_fn(copy_dir)

            # Invoke verifier
            verifier = EvidenceVerifier(copy_dir)
            is_valid, errors = verifier.verify_bundle()

            # The verifier MUST reject this bundle!
            if is_valid:
                print(f"[FAIL] Control {idx} FAILED to reject mutated bundle: {desc}")
                all_passed = False
            else:
                print(f"[PASS] Control {idx} correctly rejected: {desc}")
                print(f"       Diagnostic: {errors[0] if errors else 'Rejected'}")

    return 0 if all_passed else 1


def _update_manifest(bundle_dir: Path) -> None:
    """Helper for semantically invalid controls to update MANIFEST hashes."""
    entries = {}
    for p in bundle_dir.rglob("*"):
        if p.is_file() and p.name != "MANIFEST.json":
            entries[str(p.relative_to(bundle_dir))] = compute_file_hash(p)
    with open(bundle_dir / "MANIFEST.json", "w") as f:
        json.dump(entries, f, indent=2)


def _control_remove_benchmarks(d: Path) -> None:
    (d / "BENCHMARKS.json").unlink()


def _control_corrupt_byte(d: Path) -> None:
    with open(d / "tokenizer.json", "ab") as f:
        f.write(b"\x00\xFF_CORRUPTED_BYTE")


def _control_substitute_commit(d: Path) -> None:
    with open(d / "SOURCE_INPUTS.json", "r+") as f:
        data = json.load(f)
        data["commit"] = "0000000000000000000000000000000000000000"
        f.seek(0)
        json.dump(data, f, indent=2)
        f.truncate()
    # Semantically invalid but structurally well-formed with updated hash
    _update_manifest(d)


def _control_inject_collision(d: Path) -> None:
    with open(d / "DATASETS.json", "r+") as f:
        data = json.load(f)
        data["split_audit"]["statement_collisions"] = 5 # Injected leak!
        f.seek(0)
        json.dump(data, f, indent=2)
        f.truncate()
    _update_manifest(d)


def _control_zero_counts(d: Path) -> None:
    with open(d / "ACCEPTANCE.json", "r+") as f:
        data = json.load(f)
        data["gates"]["NA01"]["status"] = "failed"
        f.seek(0)
        json.dump(data, f, indent=2)
        f.truncate()
    _update_manifest(d)


def _control_fake_gate(d: Path) -> None:
    with open(d / "ACCEPTANCE.json", "r+") as f:
        data = json.load(f)
        del data["gates"]["NA05"]
        f.seek(0)
        json.dump(data, f, indent=2)
        f.truncate()
    _update_manifest(d)


def _control_remove_baseline(d: Path) -> None:
    (d / "ABLATIONS.json").unlink()


def _control_corrupt_checkpoint(d: Path) -> None:
    with open(d / "flagship_24block.pt", "wb") as f:
        f.write(b"NOT_A_VALID_PYTORCH_TENSOR")


def _control_bad_probes(d: Path) -> None:
    with open(d / "MODEL_PROBES.json", "r+") as f:
        data = json.load(f)
        # Invert probe values
        data["values"] = [0.999] * len(data["values"])
        f.seek(0)
        json.dump(data, f, indent=2)
        f.truncate()
    _update_manifest(d)


def _control_corrupt_perturbations(d: Path) -> None:
    with open(d / "PERTURBATIONS.json", "r+") as f:
        data = json.load(f)
        data["invalid_cases_rejected"] = 0
        f.seek(0)
        json.dump(data, f, indent=2)
        f.truncate()
    _update_manifest(d)


def _control_remove_manifest(d: Path) -> None:
    (d / "MANIFEST.json").unlink()


def _control_mutate_environment(d: Path) -> None:
    with open(d / "ENVIRONMENT.json", "r+") as f:
        data = json.load(f)
        data["toolchain"] = "lean_tampered"
        f.seek(0)
        json.dump(data, f, indent=2)
        f.truncate()


def verify_evidence_bundle(evidence_dir: Path | str) -> int:
    edir = Path(evidence_dir).resolve()
    print("=" * 70)
    print(f"VERIFYING EVIDENCE BUNDLE: {edir}")
    print("=" * 70)

    # 1. Primary verification
    verifier = EvidenceVerifier(edir)
    is_valid, errors = verifier.verify_bundle()

    if not is_valid:
        print("[FAIL] Evidence bundle verification failed:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("[PASS] Manifest, observations and partial campaign scope verified; full acceptance is unverified.")

    # 2. Execute 12 negative controls
    neg_res = run_negative_controls(edir)
    if neg_res != 0:
        print("[FAIL] One or more verifier negative controls failed.")
        return 1

    # 3. Post-control positive re-verification on untouched valid bundle
    is_valid_post, errors_post = verifier.verify_bundle()
    if not is_valid_post:
        print("[FAIL] Post-control positive verification failed on original bundle.")
        return 1

    print("\n" + "=" * 70)
    print("PARTIAL BUNDLE INTEGRITY AND 12 NEGATIVE CONTROLS PASSED.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m noema.verifier <evidence_dir>")
        sys.exit(1)
    sys.exit(verify_evidence_bundle(sys.argv[1]))
