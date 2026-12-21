"""Package the Noema research source without local build or training state."""

from __future__ import annotations

import gzip
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile


SOURCE_TYPES = {
    "src": {".py"},
    "tests": {".py"},
    "docs": {".md", ".mmd"},
    "lean": {".lean"},
}
ROOT_FILES = (
    "CHARTER.md", "LICENSE", "Makefile", "README.md", "SECURITY.md",
    "lean/lake-manifest.json", "lean/lean-toolchain", "pyproject.toml",
)


def git_output(root: Path, *args: str) -> bytes:
    # Hooks may export the caller's repository, work tree, and index paths.
    # Both release checks should observe only the source root given here.
    local_vars = subprocess.check_output(
        ["git", "rev-parse", "--local-env-vars"], text=True,
    ).splitlines()
    env = {key: value for key, value in os.environ.items() if key not in local_vars}
    return subprocess.check_output(["git", "-C", str(root), *args], env=env)


def source_files(root: Path) -> list[Path]:
    files = {root / name for name in ROOT_FILES}
    for folder, suffixes in SOURCE_TYPES.items():
        for directory, subdirs, names in os.walk(root / folder):
            subdirs[:] = [
                name for name in subdirs
                if not name.startswith(".") and name != "__pycache__"
            ]
            files.update(
                Path(directory) / name for name in names
                if not name.startswith(".") and Path(name).suffix in suffixes
            )
    if (root / ".git").exists():
        tracked = git_output(root, "ls-files", "-z")
        files.intersection_update(root / os.fsdecode(name) for name in tracked.split(b"\0") if name)
    return sorted(
        path for path in files
        if path.is_file()
        and not path.is_symlink()
        and path.resolve().is_relative_to(root)
    )


def package_release(output_dir: str = "dist") -> int:
    root = Path.cwd().resolve()
    if not all((root / name).is_file() for name in ("pyproject.toml", "lean/lean-toolchain")):
        raise ValueError("run the release command from the Noema source root")

    if (root / ".git").exists():
        changes = git_output(root, "status", "--porcelain", "--untracked-files=no")
        if changes:
            raise ValueError("Noema source packaging requires clean tracked files")

    files = source_files(root)
    required = ("LICENSE", "README.md", "pyproject.toml", "lean/lakefile.lean", "lean/lean-toolchain")
    missing = sorted(
        name for name in required if root / name not in files or not (root / name).stat().st_size
    )
    if missing:
        raise ValueError(f"missing required source files: {', '.join(missing)}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "noema_release_v0.1.0.tar.gz"
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(dir=out, delete=False) as raw:
            temporary = Path(raw.name)
            with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w") as tar:
                    for path in files:
                        with path.open("rb") as source:
                            member = tarfile.TarInfo(path.relative_to(root).as_posix())
                            member.size = os.fstat(source.fileno()).st_size
                            tar.addfile(member, source)
        temporary.replace(archive)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    print(f"Packaged reproducible source archive: {archive} ({archive.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "dist"
    try:
        sys.exit(package_release(output_dir=out))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"Noema release: {error}", file=sys.stderr)
        sys.exit(2)
