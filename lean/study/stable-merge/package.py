"""Deterministic source-only package for the standalone native Lean study."""
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_STORED

ROOT = Path(__file__).resolve().parent
MODULES = (
    "Basic.lean",
    "Order.lean",
    "StableMerge.lean",
    "StableMergeOrder.lean",
    "StableMergeCross.lean",
    "StableMergeCorpus.lean",
)

def inputs():
    if (ROOT / "NoemaBridge").is_dir():
        lean = ROOT
        study_root = ROOT / "NoemaBridge.lean"
    else:
        lean = ROOT.parent.parent
        study_root = ROOT / "StudyRoot.lean"
    files = {f"NoemaBridge/{name}": lean / "NoemaBridge" / name for name in MODULES}
    files.update({
        "NoemaBridge.lean": study_root,
        "lakefile.lean": lean / "lakefile.lean",
        "lean-toolchain": lean / "lean-toolchain",
        "README.md": ROOT / "README.md",
        "package.py": ROOT / "package.py",
    })
    return files

def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 package.py output.zip")
    with ZipFile(sys.argv[1], "w", compression=ZIP_STORED) as archive:
        for name, path in sorted(inputs().items()):
            info = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes())

if __name__ == "__main__":
    main()
