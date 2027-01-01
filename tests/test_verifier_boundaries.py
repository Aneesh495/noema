"""Verification boundaries use only disposable local evidence fixtures."""

import hashlib
import json
import subprocess

import pytest

from noema import verifier


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def test_manifest_never_reads_outside_bundle(tmp_path, monkeypatch):
    root = tmp_path / "bundle"
    root.mkdir()
    outside = tmp_path / "fixture.txt"
    outside.write_bytes(b"synthetic fixture")
    (root / "MANIFEST.json").write_text(json.dumps({"../fixture.txt": _hash(outside.read_bytes())}))
    observed = []
    original = verifier.compute_file_hash
    monkeypatch.setattr(verifier, "compute_file_hash", lambda p: (observed.append(p.resolve()), original(p))[1])
    valid, errors = verifier.EvidenceVerifier(root).verify_bundle()
    assert not valid and any("Unsafe manifest path" in e for e in errors)
    assert outside.resolve() not in observed


def test_manifest_rejects_symlink_and_unbound_file(tmp_path):
    root = tmp_path / "bundle"
    root.mkdir()
    outside = tmp_path / "fixture.txt"
    outside.write_bytes(b"synthetic fixture")
    (root / "redirect.txt").symlink_to(outside)
    (root / "MANIFEST.json").write_text(json.dumps({"redirect.txt": _hash(outside.read_bytes())}))
    valid, errors = verifier.EvidenceVerifier(root).verify_bundle()
    assert not valid and any("symlink" in e.lower() for e in errors)
    (root / "redirect.txt").unlink()
    (root / "unbound.txt").write_text("unbound fixture")
    (root / "MANIFEST.json").write_text("{}")
    valid, errors = verifier.EvidenceVerifier(root).verify_bundle()
    assert not valid and any("Unbound" in e for e in errors)


@pytest.mark.parametrize("manifest", ['{', '[]', '{"a":"x","a":"y"}'])
def test_invalid_manifest_returns_rejection_not_exception(tmp_path, manifest):
    (tmp_path / "MANIFEST.json").write_text(manifest)
    valid, errors = verifier.EvidenceVerifier(tmp_path).verify_bundle()
    assert not valid and any("Invalid manifest" in e for e in errors)


def test_checkpoint_loader_uses_only_tensor_safe_mode(tmp_path, monkeypatch):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    docs = ["SOURCE_INPUTS.json", "DATASETS.json", "RETRIEVAL_EVAL.json",
            "ENVIRONMENT.json", "ACCEPTANCE.json", "MODEL_PROBES.json", "BENCHMARKS.json",
            "ABLATIONS.json", "PERTURBATIONS.json", "flagship_24block.pt",
            "COMMANDS.jsonl", "benchmark_report.json", "tokenizer.json"]
    for name in docs:
        (tmp_path / name).write_text(json.dumps({"commit": commit}) if name == "SOURCE_INPUTS.json" else "{}")
    verifier._update_manifest(tmp_path)
    calls = []
    def no_load(*args, **kwargs):
        calls.append(kwargs)
        raise ValueError("synthetic checkpoint rejection")
    monkeypatch.setattr(verifier.torch, "load", no_load)
    valid, _ = verifier.EvidenceVerifier(tmp_path).verify_bundle()
    assert not valid and calls and calls[0]["weights_only"] is True


@pytest.mark.parametrize("name", ["a\\\\b", ".", "a//b", "/absolute", "a/../b"])
def test_noncanonical_manifest_record_is_rejected_before_hashing(tmp_path, name):
    (tmp_path / "MANIFEST.json").write_text(json.dumps({name: _hash(b"example")}))
    valid, errors = verifier.EvidenceVerifier(tmp_path).verify_bundle()
    assert not valid and any("Unsafe manifest path" in e for e in errors)
