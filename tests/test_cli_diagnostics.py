"""Exercise the doctor command without the dependency it diagnoses."""

import subprocess
import sys


def test_doctor_reports_missing_pytorch_without_import_traceback():
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['torch'] = None; "
            "from noema.cli import main; main(['doctor'])",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 1
    assert "Noema Environment Diagnostics" in probe.stdout
    assert "[FAIL] PyTorch: not installed" in probe.stdout
    assert "Diagnostic checks failed." in probe.stdout
    assert "Traceback" not in probe.stderr


def test_make_data_runs_the_corpus_cli_with_explicit_sizes(tmp_path):
    import json
    import os
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "small corpus"
    env = os.environ.copy()
    source_paths = [str(root / "src")]
    if env.get("PYTHONPATH"):
        source_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(source_paths)
    result = subprocess.run(
        [
            "make", "data", f"PYTHON={sys.executable}", f"DATA_DIR={output}",
            "NUM_TRAIN=4", "NUM_EVAL=2",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    names = {"train_controlled.jsonl": (4, "train_"), "eval_controlled.jsonl": (2, "eval_")}
    assert {p.name for p in output.iterdir()} == set(names)
    ids = set()
    for name, (count, prefix) in names.items():
        rows = [json.loads(row) for row in (output / name).read_text().splitlines()]
        assert len(rows) == count
        for row in rows:
            theorem_id = row["theorem_id"]
            assert theorem_id.startswith(prefix)
            assert theorem_id not in ids
            ids.add(theorem_id)
