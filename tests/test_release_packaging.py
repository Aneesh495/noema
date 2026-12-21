"""The packaged source should match a Git checkout, not a local edit."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


SCRIPT = Path(__file__).resolve().parents[1] / "src/noema/release.py"


class ReleasePackagingTests(unittest.TestCase):
    def test_release_rejects_missing_required_readme_without_overwriting(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "LICENSE").write_text("fixture license\n")
            (root / "lean").mkdir()
            (root / "lean/lean-toolchain").write_text("lean-fixture")
            (root / "lean/lakefile.lean").write_text("import Lake\n")
            (root / "pyproject.toml").write_text("[project]\nreadme = 'README.md'\n")
            (root / "dist").mkdir()
            archive = root / "dist/noema_release_v0.1.0.tar.gz"
            archive.write_bytes(b"earlier archive")
            result = subprocess.run([sys.executable, str(SCRIPT)], cwd=root,
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("required source files: README.md", result.stderr)
            self.assertEqual(archive.read_bytes(), b"earlier archive")

    def test_release_rejects_source_without_lean_build_definition(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "LICENSE").write_text("fixture license\n")
            (root / "lean").mkdir()
            (root / "lean/lean-toolchain").write_text("lean-fixture")
            (root / "pyproject.toml").write_text("[project]\nname = 'fixture'\n")
            (root / "README.md").write_text("Fixture")
            (root / "dist").mkdir()
            archive = root / "dist/noema_release_v0.1.0.tar.gz"
            archive.write_bytes(b"earlier archive")
            result = subprocess.run([sys.executable, str(SCRIPT)], cwd=root,
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("required source files: lean/lakefile.lean", result.stderr)
            self.assertEqual(archive.read_bytes(), b"earlier archive")

    def test_release_rejects_missing_license_without_overwriting(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "lean").mkdir()
            (root / "lean/lean-toolchain").write_text("lean-fixture")
            (root / "lean/lakefile.lean").write_text("import Lake\n")
            (root / "pyproject.toml").write_text("[project]\nname = 'fixture'\n")
            (root / "README.md").write_text("Fixture\n")
            (root / "dist").mkdir()
            archive = root / "dist/noema_release_v0.1.0.tar.gz"
            archive.write_bytes(b"earlier archive")
            result = subprocess.run([sys.executable, str(SCRIPT)], cwd=root,
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("required source files:", result.stderr)
            self.assertIn("LICENSE", result.stderr)
            self.assertEqual(archive.read_bytes(), b"earlier archive")

    def test_refuses_dirty_checkout_without_replacing_previous_archive(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "LICENSE").write_text("fixture license\n")
            (root / "lean").mkdir()
            (root / "lean/lean-toolchain").write_text("lean-fixture\n")
            (root / "lean/lakefile.lean").write_text("import Lake\n")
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

    def test_release_ignores_repository_paths_inherited_from_another_git_command(self):
        import tarfile

        with TemporaryDirectory() as temp:
            parent = Path(temp)
            root = parent / "noema"
            other = parent / "other"
            env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
            for path in (root, other):
                path.mkdir()
                (path / "lean").mkdir()
                (path / "lean/lean-toolchain").write_text("lean-fixture\n")
                (path / "lean/lakefile.lean").write_text("import Lake\n")
                (path / "pyproject.toml").write_text("[project]\nname = 'fixture'\n")
                if path == root:
                    (path / "LICENSE").write_text("fixture license\n")
                    (path / "README.md").write_text("Noema archive marker\n")
                for args in (("init", "-q"), ("add", "."), (
                    "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "Source fixture",
                )):
                    subprocess.run(["git", *args], cwd=path, env=env, check=True,
                                   capture_output=True, text=True, timeout=10)
            result = subprocess.run(
                [sys.executable, str(SCRIPT)], cwd=root,
                env={**env, "GIT_DIR": str(other / ".git"), "GIT_WORK_TREE": str(other)},
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with tarfile.open(root / "dist/noema_release_v0.1.0.tar.gz", "r:gz") as tar:
                self.assertIn("README.md", tar.getnames())
                self.assertEqual(tar.extractfile("LICENSE").read(), b"fixture license\n")
                self.assertEqual(tar.extractfile("README.md").read(), b"Noema archive marker\n")
