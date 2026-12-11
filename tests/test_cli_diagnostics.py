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
