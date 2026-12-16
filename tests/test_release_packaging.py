"""The packaged source should match a Git checkout, not a local edit."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


SCRIPT = Path(__file__).resolve().parents[1] / "src/noema/release.py"


class ReleasePackagingTests(unittest.TestCase):
    def test_refuses_dirty_checkout_without_replacing_previous_archive(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "lean").mkdir()
            (root / "lean/lean-toolchain").write_text("lean-fixture\n")
            (root / "pyproject.toml").write_text("[project]\nname = 'fixture'\n")
            readme = root / "README.md"
            readme.write_text("committed contents\n")
            env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}

            def git(*args):
                subprocess.run(["git", *args], cwd=root, env=env, check=True,
                               capture_output=True, text=True, timeout=10)

            def package():
                return subprocess.run([sys.executable, str(SCRIPT)], cwd=root,
                                      capture_output=True, text=True, timeout=10)

            git("init", "-q")
            git("add", ".")
            git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                "commit", "-qm", "Source fixture")
            (root / "untracked.log").write_text("not part of the package\n")
            clean = package()
            self.assertEqual(clean.returncode, 0, clean.stderr)
            archive = root / "dist/noema_release_v0.1.0.tar.gz"
            previous = archive.read_bytes()

            readme.write_text("uncommitted contents\n")
            dirty = package()
            self.assertNotEqual(dirty.returncode, 0)
            self.assertIn("clean tracked files", dirty.stderr)
            self.assertEqual(archive.read_bytes(), previous)
