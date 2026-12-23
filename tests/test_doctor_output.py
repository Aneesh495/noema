"""Doctor must report unusable version output, not crash or certify it."""
import unittest
from unittest.mock import patch
from noema.doctor import _check_version_tool

class DoctorOutput(unittest.TestCase):
    @patch("noema.doctor.shutil.which", return_value="/fake/lean")
    def test_empty_output_is_not_a_working_tool(self, _which):
        with patch("noema.doctor.subprocess.check_output", return_value=" \n"):
            self.assertEqual(_check_version_tool("lean", "Lean")["status"], "FAIL")

    @patch("noema.doctor.shutil.which", return_value="/fake/lean")
    def test_malformed_output_is_reported_not_raised(self, _which):
        with patch("noema.doctor.subprocess.check_output", side_effect=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid")):
            self.assertEqual(_check_version_tool("lean", "Lean")["status"], "FAIL")

    @patch("noema.doctor.shutil.which", return_value="/fake/lean")
    def test_real_version_remains_pass(self, _which):
        with patch("noema.doctor.subprocess.check_output", return_value="Lean 4.19\n"):
            self.assertEqual(_check_version_tool("lean", "Lean")["version"], "Lean 4.19")
