#!/usr/bin/env python3
"""Verify all 8 models, static eval summaries, UniFFBench CSV/JSON files, and RDF artifacts."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/models_manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    got = sha256(path)
    if got != expected:
        raise ValueError(f"SHA-256 mismatch for {label} ({path}): expected {expected}, got {got}")


def verify() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    models = manifest["models"]
    if len(models) != 8:
        raise ValueError(f"Expected 8 models, found {len(models)}")
    for m in models:
        mid = m["id"]
        model_p = ROOT / m["model_path"]
        check(model_p, m["sha256"], f"{mid} model")
        header = model_p.read_bytes()[:4096]
        if b"species_count = 84" not in header:
            raise ValueError(f"{mid} missing species_count = 84")
        has_zbl = b"zbl_enabled = true" in header
        if has_zbl != bool(m["zbl_enabled"]):
            raise ValueError(f"{mid} ZBL flag mismatch: header={has_zbl}, manifest={m['zbl_enabled']}")
        check(ROOT / m["static_summary"], m["static_sha256"], f"{mid} static summary")
        st = json.loads((ROOT / m["static_summary"]).read_text(encoding="utf-8"))
        if st["checkpoints"]["accepted_2000"]["sha256"] != m["sha256"]:
            raise ValueError(f"{mid} static checkpoint SHA-256 mismatch")
        udir = ROOT / m["uniffbench_dir"]
        check(udir / "summary.json", m["uniffbench_summary_sha256"], f"{mid} UniFFBench summary")
        us = json.loads((udir / "summary.json").read_text(encoding="utf-8"))
        if us["model_sha256"] != m["sha256"]:
            raise ValueError(f"{mid} UniFFBench model_sha256 mismatch")
        for fn in (
            "MinX-Eq_per_structure.csv",
            "MinX-HTP_per_structure.csv",
            "MinX-POcc_per_structure.csv",
            "MinX-EM_per_structure.csv",
            "MinX-Eq_fig4a_evolution.npz",
        ):
            p = udir / fn
            if not p.is_file() or p.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty {p}")
        check(ROOT / m["rdf_csv"], m["rdf_csv_sha256"], f"{mid} RDF CSV")
        check(ROOT / m["rdf_npz"], m["rdf_npz_sha256"], f"{mid} RDF NPZ")
        print(f"  {mid:12s} frames={m['frames']:>9,d} zbl={str(m['zbl_enabled']):5s} OK")
    rdf_sum = ROOT / "data/rdf/rdf_moesm7rel_summary.json"
    rs = json.loads(rdf_sum.read_text(encoding="utf-8"))
    if set(rs["models"]) != {m["id"] for m in models}:
        raise ValueError("RDF summary model set mismatch")
    print("Verified 8 models, static summaries, UniFFBench per-structure outputs, and RDF summaries.")


if __name__ == "__main__":
    verify()
