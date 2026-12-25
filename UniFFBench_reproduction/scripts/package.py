#!/usr/bin/env python3
"""Build UniFFBench_reproduction.zip with SHA256SUMS and CRC verification."""
from pathlib import Path
import hashlib
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def include(p: Path) -> bool:
    r = p.relative_to(ROOT)
    if "__pycache__" in r.parts or p.suffix in {".pyc", ".tmp"}:
        return False
    if len(r.parts) == 1:
        return p.suffix in {".md", ".sh", ".txt"} or p.name in {".gitignore", ".gitattributes"}
    return r.parts[0] in {"models", "data", "scripts", "results"}


def main() -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts/verify.py")], check=True)
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and include(p))
    final = ROOT.parent / "UniFFBench_reproduction.zip"
    tmp = final.with_suffix(".building.zip")
    sums = {}
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        for p in files:
            name = p.relative_to(ROOT).as_posix()
            h = hashlib.sha256()
            with p.open("rb") as src, z.open(name, "w", force_zip64=True) as dst:
                for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
                    h.update(block)
                    dst.write(block)
            sums[name] = h.hexdigest()
        z.writestr("SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in sums.items()))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("ZIP CRC verification failed")
        if len([s for s in sums if s.startswith("models/") and s.endswith(".sus2")]) != 8:
            raise ValueError("Expected 8 .sus2 models")
    tmp.replace(final)
    print(f"Created {final} ({final.stat().st_size} bytes, {len(sums) + 1} entries)")


if __name__ == "__main__":
    main()
