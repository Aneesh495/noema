"""Keep doctor useful when an installed PyTorch runtime cannot initialize."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DoctorRuntimeTest(unittest.TestCase):
    def test_pytorch_loader_or_device_failure_does_not_abort_later_checks(self):
        for module, message in (
            ('raise OSError("tensor library could not load")\n', "tensor library could not load"),
            ('__version__ = "test-build"\n'
             'class cuda:\n'
             '    @staticmethod\n'
             '    def is_available(): raise RuntimeError("device probe failed")\n',
             "device probe failed"),
        ):
            with self.subTest(message=message), TemporaryDirectory() as temp:
                (Path(temp) / "torch.py").write_text(module, encoding="utf-8")
                result = subprocess.run(
                    [sys.executable, "-c", "from noema.cli import main; main(['doctor'])"],
                    cwd=temp,
                    env={**os.environ, "PATH": temp, "PYTHONPATH": str(ROOT / "src")},
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(result.returncode, 1)
                self.assertIn("[FAIL] PyTorch: unavailable", result.stdout)
                self.assertIn(message, result.stdout)
                self.assertIn("[FAIL] Lean 4: missing", result.stdout)
                self.assertIn("[FAIL] Lake: missing", result.stdout)
                self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
