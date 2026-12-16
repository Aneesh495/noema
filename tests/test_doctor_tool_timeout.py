"""Probe timeouts are reported through the user-facing doctor command."""

from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ToolTimeoutTest(unittest.TestCase):
    def test_doctor_reports_timeout_and_still_checks_the_other_tool(self):
        with TemporaryDirectory() as directory:
            for slow, fast in (("lean", "lake"), ("lake", "lean")):
                with self.subTest(slow=slow):
                    for name, delay in ((slow, 0.5), (fast, 0)):
                        executable = Path(directory) / name
                        executable.write_text(
                            f"#!{sys.executable}\nimport time\n"
                            f"time.sleep({delay}); print('{name} test version')\n",
                            encoding="utf-8",
                        )
                        executable.chmod(0o755)
                    result = subprocess.run(
                        [sys.executable, "-c",
                         "import sys; sys.modules['torch'] = None; "
                         "import noema.doctor as doctor; doctor.TOOL_VERSION_TIMEOUT_S = 0.2; "
                         "from noema.cli import main; main(['doctor'])"],
                        cwd=directory, capture_output=True, text=True, timeout=10,
                        env={**os.environ, "PATH": directory, "PYTHONPATH": str(ROOT / "src")},
                    )
                    self.assertEqual(result.returncode, 1)
                    slow_name = "Lean 4" if slow == "lean" else "Lake"
                    self.assertIn(f"[FAIL] {slow_name}: timeout", result.stdout)
                    self.assertIn(f"{fast} test version", result.stdout)
                    self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
