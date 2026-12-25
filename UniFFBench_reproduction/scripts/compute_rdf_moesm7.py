#!/usr/bin/env python3
"""Exact MOESM7 / Fig. 4b RDF recomputation (ref=relaxed.xyz, noise_std=0.005 A, 100 perturbations).

Matches Nature Computational Science (2026) UniFFBench MOESM7_ESM.xlsx Fig. 4b:
  - Reference RDF: structures[0] = post-FIRE relaxed.xyz averaged over 100 Gaussian perturbations (sigma=0.005 A)
  - 50 x 1 ps windows (t=1..50 ps) with full 10 frames/ps for w=0 (1 ps) and w=49 (50 ps), stride-2 for w=1..48
  - 4 conserved bins: [0, 50)%, [50, 100)%, [100, 250)%, >=250% or failed/invalid
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SUBSETS = ["MinX-Eq", "MinX-HTP", "MinX-POcc"]
PERTURB_N = 100
NOISE_STD = 0.005
R_MAX_CAP = 6.0
DR_TARGET = 0.01
N_WINDOWS = 50


def true_min_height(cell: np.ndarray) -> float:
    a, b, c = cell[0], cell[1], cell[2]
    vol = abs(float(np.dot(a, np.cross(b, c))))
    if vol < 1e-10:
        return 0.0
    ha = vol / (float(np.linalg.norm(np.cross(b, c))) + 1e-30)
    hb = vol / (float(np.linalg.norm(np.cross(c, a))) + 1e-30)
    hc = vol / (float(np.linalg.norm(np.cross(a, b))) + 1e-30)
    return min(ha, hb, hc)


def fast_rdf_frame(positions: np.ndarray, cell: np.ndarray, rmax: float, nbins: int) -> np.ndarray:
    from ase.neighborlist import primitive_neighbor_list

    natoms = positions.shape[0]
    vol = abs(float(np.linalg.det(cell)))
    if vol < 1e-10 or natoms < 2:
        return np.zeros(nbins, dtype=np.float64)
    dr = rmax / nbins
    d = primitive_neighbor_list("d", (True, True, True), cell, positions, rmax, self_interaction=False)
    if d.size == 0:
        return np.zeros(nbins, dtype=np.float64)
    idx = np.ceil(d / dr).astype(np.int64) - 1
    valid = (idx >= 0) & (idx < nbins)
    counts = np.bincount(idx[valid], minlength=nbins).astype(np.float64)
    rr = (np.arange(nbins, dtype=np.float64) + 0.5) * dr
    phi = natoms / vol
    norm = 4.0 * math.pi * dr * phi * natoms * (rr * rr + (dr * dr) / 12.0)
    return counts / norm


def rdf_err_ncs(g_sim: np.ndarray, g_ref: np.ndarray) -> float:
    denom2 = float(np.dot(g_ref, g_ref))
    if denom2 <= 1e-18:
        return float("nan")
    diff = g_sim - g_ref
    return 100.0 * float(np.dot(diff, diff)) / denom2


def eval_one(args: Tuple[str, str, str, str, bool]) -> dict:
    from ase.io import read as ase_read

    model_name, subset, system, sys_dir, ncs_passed = args
    win_errs = np.full(N_WINDOWS, np.nan, dtype=np.float64)
    rel_path = os.path.join(sys_dir, "relaxed.xyz")
    npz_path = os.path.join(sys_dir, "coords_stride.npz")
    if not (os.path.exists(rel_path) and os.path.exists(npz_path)):
        return {
            "model": model_name, "subset": subset, "system": system, "ncs_passed": ncs_passed,
            "win_errs": win_errs, "err_t50": float("nan"), "err_last10ps": float("nan"),
        }
    try:
        at = ase_read(rel_path)
        pos0 = np.asarray(at.get_positions(), dtype=np.float64)
        cell0 = np.asarray(at.get_cell().array, dtype=np.float64)
        hmin = true_min_height(cell0)
        if not np.all(np.isfinite(cell0)) or hmin < 0.5 or hmin > 500.0:
            return {
                "model": model_name, "subset": subset, "system": system, "ncs_passed": ncs_passed,
                "win_errs": win_errs, "err_t50": float("nan"), "err_last10ps": float("nan"),
            }
        rmax = min(R_MAX_CAP, hmin / 2.7)
        nbins = max(10, int(rmax / DR_TARGET))

        seed = zlib.crc32(f"moesm7rel/{subset}/{system}".encode("utf-8")) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        g_ref = np.zeros(nbins, dtype=np.float64)
        for _ in range(PERTURB_N):
            g_ref += fast_rdf_frame(pos0 + rng.normal(0.0, NOISE_STD, size=pos0.shape), cell0, rmax, nbins)
        g_ref /= PERTURB_N

        data = np.load(npz_path)
        steps = data["steps"]
        positions = data["positions"]
        cells = data["cells"]

        win_acc = [np.zeros(nbins, dtype=np.float64) for _ in range(N_WINDOWS)]
        win_cnt = np.zeros(N_WINDOWS, dtype=np.int32)
        g_last10 = np.zeros(nbins, dtype=np.float64)
        n_last10 = 0

        for k in range(len(steps)):
            st = int(steps[k])
            if st <= 0 or st > 50000:
                continue
            w = (st - 1) // 1000
            if not (0 <= w < N_WINDOWS):
                continue
            if (0 < w < 49) and (k % 2 == 1):
                continue
            pos_k = np.asarray(positions[k], dtype=np.float64)
            cell_k = np.asarray(cells[k], dtype=np.float64)
            if not (np.all(np.isfinite(cell_k)) and np.all(np.isfinite(pos_k))):
                continue
            hk = true_min_height(cell_k)
            if hk < 0.5 or hk > 500.0:
                continue
            gk = fast_rdf_frame(pos_k, cell_k, rmax, nbins)
            win_acc[w] += gk
            win_cnt[w] += 1
            if st > 40000:
                g_last10 += gk
                n_last10 += 1

        for w in range(N_WINDOWS):
            req = 5 if (w == 0 or w == 49) else 3
            if win_cnt[w] >= req:
                win_errs[w] = rdf_err_ncs(win_acc[w] / win_cnt[w], g_ref)

        err_t50 = float(win_errs[49])
        err_last10 = rdf_err_ncs(g_last10 / n_last10, g_ref) if n_last10 >= 25 else float("nan")
        return {
            "model": model_name, "subset": subset, "system": system, "ncs_passed": ncs_passed,
            "win_errs": win_errs, "err_t50": err_t50, "err_last10ps": err_last10,
        }
    except Exception:
        return {
            "model": model_name, "subset": subset, "system": system, "ncs_passed": ncs_passed,
            "win_errs": win_errs, "err_t50": float("nan"), "err_last10ps": float("nan"),
        }


def load_supported(ana_dir: str, subset: str) -> List[Tuple[str, bool]]:
    out = []
    with open(os.path.join(ana_dir, f"{subset}_per_structure.csv"), "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if str(row.get("status", "")).strip().lower() == "unsupported_element":
                continue
            passed = str(row.get("ncs_passed_100pct", "")).strip().lower() in ("true", "1", "yes")
            out.append((row["system"], passed))
    return out


def bin_counts(mat: np.ndarray) -> np.ndarray:
    c = np.zeros((N_WINDOWS, 4), dtype=np.int32)
    for w in range(N_WINDOWS):
        col = mat[:, w]
        ok = np.isfinite(col)
        v = col[ok]
        c[w] = [
            int(np.sum(v < 50.0)),
            int(np.sum((v >= 50.0) & (v < 100.0))),
            int(np.sum((v >= 100.0) & (v < 250.0))),
            int(np.sum(v >= 250.0)) + int(np.sum(~ok)),
        ]
    return c


def stats_of(vals: List[float]) -> dict:
    a = np.array([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if len(a) == 0:
        return {"n": 0}
    return {
        "n": int(len(a)),
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "p25": float(np.percentile(a, 25)),
        "p75": float(np.percentile(a, 75)),
        "b_0_50": int(np.sum(a < 50.0)),
        "b_50_100": int(np.sum((a >= 50.0) & (a < 100.0))),
        "b_100_250": int(np.sum((a >= 100.0) & (a < 250.0))),
        "b_ge250": int(np.sum(a >= 250.0)),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-name", help="Single model name (e.g. DCBF); pair with --runs-root and --analysis-dir")
    p.add_argument("--runs-root", type=Path, help="Directory containing MinX-Eq/, MinX-HTP/, MinX-POcc/ MD outputs")
    p.add_argument("--analysis-dir", type=Path, help="Directory containing MinX-{Eq,HTP,POcc}_per_structure.csv")
    p.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="NAME=RUN_ROOT,ANALYSIS_DIR",
        help="Repeatable multi-model specification (alternative to --model-name/--runs-root/--analysis-dir)",
    )
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for RDF CSV, fig4b NPZ, and summary JSON")
    p.add_argument("--workers", type=int, default=int(os.environ.get("RDF_WORKERS", os.cpu_count() or 8)))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    models: List[Tuple[str, str, str]] = []
    if args.model_name:
        if not (args.runs_root and args.analysis_dir):
            raise SystemExit("--model-name requires both --runs-root and --analysis-dir")
        models.append((args.model_name, str(args.runs_root), str(args.analysis_dir)))
    for spec in args.model:
        name, paths = spec.split("=", 1)
        run_root, ana_dir = paths.split(",", 1)
        models.append((name, run_root, ana_dir))
    if not models:
        raise SystemExit("Specify either --model-name/--runs-root/--analysis-dir or at least one --model entry")

    t0 = time.time()
    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, int(args.workers))
    print(
        f"=== Exact MOESM7 Fig. 4b (ref=relaxed.xyz, noise={NOISE_STD}A, perturb={PERTURB_N}, "
        f"models={len(models)}, workers={n_workers}) ===",
        flush=True,
    )

    tasks = []
    for mname, run_root, ana_root in models:
        for subset in SUBSETS:
            for sys_name, passed in load_supported(ana_root, subset):
                tasks.append((mname, subset, sys_name, os.path.join(run_root, subset, sys_name), passed))

    by_ms: Dict[Tuple[str, str], List[dict]] = {(m[0], s): [] for m in models for s in SUBSETS}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, res in enumerate(ex.map(eval_one, tasks, chunksize=16), 1):
            by_ms[(res["model"], res["subset"])].append(res)
            if i % 2500 == 0 or i == len(tasks):
                print(f"  progress: {i}/{len(tasks)} ({100.0 * i / len(tasks):.1f}%), elapsed={time.time() - t0:.1f}s", flush=True)

    common = {}
    for subset in SUBSETS:
        sets = [
            set(r["system"] for r in by_ms[(m[0], subset)] if r["ncs_passed"] and math.isfinite(r["err_t50"]))
            for m in models
        ]
        common[subset] = sorted(set.intersection(*sets)) if sets else []

    summary = {
        "protocol": {
            "reference": "Verbatim MOESM7 Fig. 4b (ref=structures[0]=relaxed.xyz, noise=0.005A, perturb=100, 50x1ps)",
            "noise_std_A": NOISE_STD,
            "perturb_n": PERTURB_N,
            "wall_s": round(time.time() - t0, 2),
        },
        "common_counts": {s: len(common[s]) for s in SUBSETS},
        "models": {},
    }

    for mname, _, _ in models:
        m_dict = {}
        csv_rows = []
        npz_save = {}
        for subset in SUBSETS:
            rows = sorted(by_ms[(mname, subset)], key=lambda r: r["system"])
            mat = np.vstack([r["win_errs"] for r in rows])
            c_all = bin_counts(mat)
            npz_save[f"{subset}_counts_moesm7"] = c_all
            passed_rows = [r for r in rows if r["ncs_passed"]]
            c_set = set(common[subset])
            comm_rows = [r for r in rows if r["system"] in c_set]
            m_dict[subset] = {
                "n_supported": len(rows),
                "n_passed": len(passed_rows),
                "moesm7_t1_bins": c_all[0].tolist(),
                "moesm7_t50_bins": c_all[49].tolist(),
                "passed_t50": stats_of([r["err_t50"] for r in passed_rows]),
                "passed_last10ps": stats_of([r["err_last10ps"] for r in passed_rows]),
                "common_t50": stats_of([r["err_t50"] for r in comm_rows]),
                "common_last10ps": stats_of([r["err_last10ps"] for r in comm_rows]),
            }
            for r in rows:
                csv_rows.append({
                    "subset": subset, "system": r["system"], "ncs_passed": r["ncs_passed"],
                    "err_t1": float(r["win_errs"][0]), "err_t10": float(r["win_errs"][9]),
                    "err_t25": float(r["win_errs"][24]), "err_t50": r["err_t50"],
                    "err_last10ps": r["err_last10ps"],
                })
        np.savez_compressed(out_root / f"{mname}_fig4b.npz", **npz_save)
        with (out_root / f"{mname}_rdf_moesm7rel.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["subset", "system", "ncs_passed", "err_t1", "err_t10", "err_t25", "err_t50", "err_last10ps"],
            )
            w.writeheader()
            w.writerows(csv_rows)
        summary["models"][mname] = m_dict

    out_json = out_root / (f"{models[0][0]}_rdf_moesm7rel_summary.json" if len(models) == 1 else "rdf_moesm7rel_summary.json")
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== DONE in {time.time() - t0:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
