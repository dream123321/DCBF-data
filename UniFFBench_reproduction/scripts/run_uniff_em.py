#!/usr/bin/env python3
"""Strict Nature Computational Science (2026) UniFFBench MinX-EM Elastic Tensor runner.

Matches M3RG-IITD/UniFFBench (md_simulation/npt_simulation.py::run_elastic_tensor & utils.py::elastic_tensor_calculation):
  - Supercell replication: symmetricize_replicate(max_atoms=200)
  - Initial relaxation: FIRE(fmax=0.05, steps=1000) -> FIRE(fmax=0.01, steps=1000)
  - 6 Voigt strain modes x 20 strain points in [-1e-4, +1e-4]
  - At each strain: deform cell (atoms.cell @ (I + eps*S), scale_atoms=True), FIRE(fmax=0.05, steps=1000)
  - Linear regression of (stress - ref_stress) vs strain -> Cij_GPa = slope / units.GPa
  - Computes Voigt / Reuss / VRH bulk (K), shear (G), Young's (E) moduli and saves full 6x6 Cij + R^2 diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from ase import units
from ase.io import read
from ase.optimize import FIRE
from scipy.stats import linregress

ELE_84 = (
    "H", "Li", "Be", "B", "C", "N", "O", "F", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag",
    "Cd", "In", "Sn", "Sb", "Te", "I", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm",
    "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os",
    "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Ac", "Th", "Pa", "U", "Np", "Pu",
)
ELE_84_SET = set(ELE_84)

STRAIN_MATRICES = [
    np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),  # e_xx
    np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),  # e_yy
    np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),  # e_zz
    np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.5, 0.0]]),  # e_yz (engineering)
    np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),  # e_xz (engineering)
    np.array([[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]]),  # e_xy (engineering)
]

_WORKER_CALC = None
_WORKER_CFG: dict[str, Any] = {}


def symmetricize_replicate(curr_atoms: int, max_atoms: int, box_lengths: np.ndarray):
    replication = [1, 1, 1]
    atom_count = int(curr_atoms)
    lengths = np.array(box_lengths, dtype=float).copy()
    while atom_count < (max_atoms // 2):
        direction = int(np.argmin(lengths))
        replication[direction] += 1
        lengths[direction] = lengths[direction] * replication[direction]
        atom_count = int(curr_atoms) * replication[0] * replication[1] * replication[2]
    return replication, atom_count


def compute_vrh_moduli(C: np.ndarray) -> dict[str, float]:
    Cs = 0.5 * (C + C.T)
    eigvals = np.linalg.eigvalsh(Cs)
    born_stable = bool(np.all(eigvals > 0.0))
    Kv = ((Cs[0, 0] + Cs[1, 1] + Cs[2, 2]) + 2.0 * (Cs[0, 1] + Cs[1, 2] + Cs[2, 0])) / 9.0
    Gv = (
        (Cs[0, 0] + Cs[1, 1] + Cs[2, 2])
        - (Cs[0, 1] + Cs[1, 2] + Cs[2, 0])
        + 3.0 * (Cs[3, 3] + Cs[4, 4] + Cs[5, 5])
    ) / 15.0
    Kr = float("nan")
    Gr = float("nan")
    try:
        S = np.linalg.inv(Cs)
        inv_Kr = (S[0, 0] + S[1, 1] + S[2, 2]) + 2.0 * (S[0, 1] + S[1, 2] + S[2, 0])
        inv_Gr = (
            4.0 * (S[0, 0] + S[1, 1] + S[2, 2])
            - 4.0 * (S[0, 1] + S[1, 2] + S[2, 0])
            + 3.0 * (S[3, 3] + S[4, 4] + S[5, 5])
        ) / 15.0
        Kr = 1.0 / inv_Kr if abs(inv_Kr) > 1e-12 else float("nan")
        Gr = 1.0 / inv_Gr if abs(inv_Gr) > 1e-12 else float("nan")
    except np.linalg.LinAlgError:
        pass
    Kh = 0.5 * (Kv + Kr) if math.isfinite(Kr) else float("nan")
    Gh = 0.5 * (Gv + Gr) if math.isfinite(Gr) else float("nan")
    Eh = (9.0 * Kh * Gh / (3.0 * Kh + Gh)) if (math.isfinite(Kh) and math.isfinite(Gh) and abs(3.0 * Kh + Gh) > 1e-12) else float("nan")
    Ev = (9.0 * Kv * Gv / (3.0 * Kv + Gv)) if abs(3.0 * Kv + Gv) > 1e-12 else float("nan")
    return {
        "born_stable": born_stable,
        "min_eigval_GPa": float(np.min(eigvals)),
        "K_voigt_GPa": float(Kv),
        "G_voigt_GPa": float(Gv),
        "E_voigt_GPa": float(Ev),
        "K_reuss_GPa": float(Kr),
        "G_reuss_GPa": float(Gr),
        "K_vrh_GPa": float(Kh),
        "G_vrh_GPa": float(Gh),
        "E_vrh_GPa": float(Eh),
    }


def _worker_init(cfg: dict[str, Any]) -> None:
    global _WORKER_CALC, _WORKER_CFG
    os.environ["OMP_NUM_THREADS"] = str(cfg["n_threads"])
    os.environ["SUS2_ASE_THREADS"] = str(cfg["n_threads"])
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    _WORKER_CFG = cfg
    from pysuperlinear import SuperlinearCalculator

    _WORKER_CALC = SuperlinearCalculator(
        cfg["model_path"],
        ELE_84,
        backend=cfg["backend"],
        n_threads=cfg["n_threads"],
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    os.replace(tmp, path)


def run_one_em(file_str: str) -> dict[str, Any]:
    global _WORKER_CALC, _WORKER_CFG
    cfg = _WORKER_CFG
    fpath = Path(file_str)
    em_id = fpath.parent.name
    sys_name = f"{em_id}__{fpath.stem}"
    out_dir = Path(cfg["out_root"]) / sys_name
    res_path = out_dir / "result.json"

    if res_path.exists() and not cfg["overwrite"]:
        try:
            with res_path.open("r", encoding="utf-8") as fh:
                existing = json.load(fh)
            if existing.get("schema_version") == 1:
                existing["reused_existing"] = True
                return existing
        except Exception:
            pass

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    try:
        atoms = read(str(fpath))
    except Exception as exc:
        res = {"schema_version": 1, "em_id": em_id, "system": sys_name, "status": "read_error", "error": str(exc)}
        _atomic_write_json(res_path, res)
        return res

    symbols = sorted(set(atoms.get_chemical_symbols()))
    unsupported = sorted(s for s in symbols if s not in ELE_84_SET)
    if unsupported:
        res = {
            "schema_version": 1,
            "em_id": em_id,
            "system": sys_name,
            "formula_unit": atoms.get_chemical_formula(),
            "status": "unsupported_element",
            "unsupported_elements": unsupported,
            "wall_s": time.perf_counter() - t0,
        }
        _atomic_write_json(res_path, res)
        return res

    n_unit = len(atoms)
    rep, _ = symmetricize_replicate(n_unit, cfg["max_atoms"], atoms.get_cell_lengths_and_angles()[:3])
    atoms = atoms.repeat(rep)
    n_super = len(atoms)
    atoms.calc = _WORKER_CALC

    try:
        # Exact official two-step FIRE relaxation: fmax=0.05 (1000) then fmax=0.01 (1000)
        FIRE(atoms, logfile=None, trajectory=None).run(fmax=0.05, steps=cfg["minimize_steps"])
        opt2 = FIRE(atoms, logfile=None, trajectory=None)
        opt2.run(fmax=0.01, steps=cfg["minimize_steps"])
        ref_stress = atoms.get_stress(voigt=True)
        ref_cell = np.array(atoms.get_cell(), dtype=np.float64)

        eps = float(cfg["eps"])
        n_points = int(cfg["n_points"])
        strain_values = np.linspace(-eps, eps, n_points)
        Cij = np.zeros((6, 6), dtype=np.float64)
        R2 = np.zeros((6, 6), dtype=np.float64)

        for i, smat in enumerate(STRAIN_MATRICES):
            stresses = np.zeros((n_points, 6), dtype=np.float64)
            for j, strain in enumerate(strain_values):
                sa = atoms.copy()
                deform = np.eye(3) + strain * smat
                sa.set_cell(ref_cell @ deform, scale_atoms=True)
                sa.calc = _WORKER_CALC
                FIRE(sa, logfile=None, trajectory=None).run(fmax=0.05, steps=cfg["minimize_steps"])
                stresses[j, :] = sa.get_stress(voigt=True) - ref_stress
            for k in range(6):
                lr = linregress(strain_values, stresses[:, k])
                Cij[i, k] = lr.slope
                R2[i, k] = lr.rvalue ** 2

        Cij_GPa = Cij / units.GPa
        moduli = compute_vrh_moduli(Cij_GPa)

        res = {
            "schema_version": 1,
            "em_id": em_id,
            "system": sys_name,
            "input_file": str(fpath),
            "formula_unit": read(str(fpath)).get_chemical_formula(),
            "formula_super": atoms.get_chemical_formula(),
            "n_atoms_unit": n_unit,
            "n_atoms_super": n_super,
            "replication": rep,
            "status": "completed",
            "ref_stress_GPa": (ref_stress / units.GPa).tolist(),
            "Cij_GPa": Cij_GPa.tolist(),
            "R2_diag": [float(R2[i, i]) for i in range(6)],
            "C11_GPa": float(Cij_GPa[0, 0]),
            "C12_GPa": float(Cij_GPa[0, 1]),
            "C13_GPa": float(Cij_GPa[0, 2]),
            "C22_GPa": float(Cij_GPa[1, 1]),
            "C23_GPa": float(Cij_GPa[1, 2]),
            "C33_GPa": float(Cij_GPa[2, 2]),
            "C44_GPa": float(Cij_GPa[3, 3]),
            "C55_GPa": float(Cij_GPa[4, 4]),
            "C66_GPa": float(Cij_GPa[5, 5]),
            "moduli": moduli,
            "wall_s": time.perf_counter() - t0,
        }
    except Exception as exc:
        res = {
            "schema_version": 1,
            "em_id": em_id,
            "system": sys_name,
            "input_file": str(fpath),
            "status": "failed_em",
            "error": str(exc),
            "traceback": traceback.format_exc()[-1500:],
            "wall_s": time.perf_counter() - t0,
        }
    _atomic_write_json(res_path, res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict NCS 2026 UniFFBench MinX-EM runner for SUS2.superlinear")
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--file-list", type=Path, default=None)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--n-threads", type=int, default=1)
    ap.add_argument("--backend", type=str, default="auto")
    ap.add_argument("--max-atoms", type=int, default=200)
    ap.add_argument("--minimize-steps", type=int, default=1000)
    ap.add_argument("--eps", type=float, default=1e-4)
    ap.add_argument("--n-points", type=int, default=20)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.file_list is not None:
        paths = [Path(l.strip()) for l in args.file_list.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        paths = sorted(args.input_dir.rglob("*.cif"))

    args.out_root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_path": str(args.model.resolve()),
        "out_root": str(args.out_root.resolve()),
        "backend": args.backend,
        "n_threads": args.n_threads,
        "max_atoms": args.max_atoms,
        "minimize_steps": args.minimize_steps,
        "eps": args.eps,
        "n_points": args.n_points,
        "overwrite": args.overwrite,
    }

    print(f"[MinX-EM] {len(paths)} structures, workers={args.workers}, eps={args.eps}, n_points={args.n_points}", flush=True)
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    results: list[dict[str, Any]] = []
    with ctx.Pool(processes=args.workers, initializer=_worker_init, initargs=(cfg,)) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one_em, [str(p) for p in paths], chunksize=1), 1):
            results.append(r)
            if i % 10 == 0 or i == len(paths):
                n_ok = sum(1 for x in results if x.get("status") == "completed")
                n_u = sum(1 for x in results if x.get("status") == "unsupported_element")
                print(f"  progress {i}/{len(paths)} | ok={n_ok} unsup={n_u} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    out_csv = args.out_root / "minx_em_summary.csv"
    cols = [
        "em_id", "system", "formula_unit", "n_atoms_super", "status",
        "C11_GPa", "C12_GPa", "C13_GPa", "C44_GPa", "C66_GPa",
        "K_vrh_GPa", "G_vrh_GPa", "E_vrh_GPa", "born_stable", "wall_s",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in sorted(results, key=lambda x: x["em_id"]):
            m = r.get("moduli", {})
            w.writerow({
                "em_id": r.get("em_id"),
                "system": r.get("system"),
                "formula_unit": r.get("formula_unit"),
                "n_atoms_super": r.get("n_atoms_super"),
                "status": r.get("status"),
                "C11_GPa": r.get("C11_GPa"),
                "C12_GPa": r.get("C12_GPa"),
                "C13_GPa": r.get("C13_GPa"),
                "C44_GPa": r.get("C44_GPa"),
                "C66_GPa": r.get("C66_GPa"),
                "K_vrh_GPa": m.get("K_vrh_GPa"),
                "G_vrh_GPa": m.get("G_vrh_GPa"),
                "E_vrh_GPa": m.get("E_vrh_GPa"),
                "born_stable": m.get("born_stable"),
                "wall_s": r.get("wall_s"),
            })
    print(f"DONE MinX-EM in {time.perf_counter()-t0:.1f}s -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
