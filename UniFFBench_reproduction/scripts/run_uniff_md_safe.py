#!/usr/bin/env python3
"""Strict Nature Computational Science (2026) UniFFBench MD runner for SUS2.superlinear.

Matches M3RG-IITD/UniFFBench (md_simulation/npt_simulation.py & experiment_runner.py):
  - Supercell replication: symmetricize_replicate(max_atoms=200) -> ~100-200 atoms
  - Energy minimization: FIRE(fmax=0.05, steps=1000)
  - NPT MD: NPTBerendsen(dt=1.0 fs, steps=50000 -> 50 ps, compressibility=4.57e-5 / bar)
  - Melt/explosion trip: 10 consecutive steps > max(3000 K, 2*T_target) or 10x single-step jump
  - Equal-step recording (5,001 frames: step 0, 10, ..., 50000; fixes official k<100 duplicate bias)
  - Dual-criterion NCS 2026 evaluation recorded per structure (50 ps completed + density & a,b,c APE <= 100%)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import re
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms, units
from ase.io import read, write
from ase.md.nptberendsen import NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.optimize import FIRE

ELE_84 = (
    "H", "Li", "Be", "B", "C", "N", "O", "F", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag",
    "Cd", "In", "Sn", "Sb", "Te", "I", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm",
    "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os",
    "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Ac", "Th", "Pa", "U", "Np", "Pu",
)
ELE_84_SET = set(ELE_84)

AMU_TO_G = 1.66053906660e-24
ANG3_TO_CM3 = 1.0e-24
CONDITION_RE = re.compile(r"_(?P<temperature>-?\d+(?:\.\d+)?)_(?P<pressure>-?\d+(?:\.\d+)?)_?$")


class _PreStepGuardTrip(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class _GuardedCalc:
    """Thin proxy around SuperlinearCalculator enforcing run_uniff_md's exact cell/density
    bounds BEFORE C++ Neighborhoods allocates millions of ghost atoms on a collapsed cell."""
    def __init__(self, base_calc):
        self._base = base_calc
        self.max_cell_limit = None
        self.exp_density = None
        self.active = False

    def __getattr__(self, name):
        return getattr(self._base, name)

    def get_property(self, name, atoms=None, allow_calculation=True):
        if allow_calculation:
            self._check(atoms)
        return self._base.get_property(name, atoms=atoms, allow_calculation=allow_calculation)

    def get_potential_energy(self, atoms=None, force_consistent=False):
        self._check(atoms)
        return self._base.get_potential_energy(atoms=atoms, force_consistent=force_consistent)

    def get_forces(self, atoms=None):
        self._check(atoms)
        return self._base.get_forces(atoms=atoms)

    def get_stress(self, atoms=None):
        self._check(atoms)
        return self._base.get_stress(atoms=atoms)

    def calculate(self, atoms=None, properties=('energy',), system_changes=None):
        self._check(atoms)
        if system_changes is None:
            return self._base.calculate(atoms, properties)
        return self._base.calculate(atoms, properties, system_changes)

    def _check(self, atoms):
        if not self.active or atoms is None:
            return
        cl = atoms.cell.lengths()
        if (not np.all(np.isfinite(cl))) or float(np.max(cl)) > self.max_cell_limit or float(np.min(cl)) < 0.5:
            raise _PreStepGuardTrip("cell_blowup_or_collapse")
        d = get_density(atoms)
        vol = float(atoms.get_volume())
        num_dens = len(atoms) / vol if (math.isfinite(vol) and vol > 1e-12) else float("inf")
        if (
            (not math.isfinite(d))
            or d < 0.01
            or d > 500.0
            or (self.exp_density is not None and d > 20.0 * self.exp_density)
            or num_dens > 2.0
        ):
            raise _PreStepGuardTrip("density_blowup_or_collapse")

# Worker-local persistent calculator
_WORKER_CALC = None
_WORKER_CFG: dict[str, Any] = {}


def get_density(atoms: Atoms) -> float:
    vol = float(atoms.get_volume())
    if vol <= 0.0 or not math.isfinite(vol):
        return float("nan")
    mass_g = float(atoms.get_masses().sum()) * AMU_TO_G
    return mass_g / (vol * ANG3_TO_CM3)


def symmetricize_replicate(curr_atoms: int, max_atoms: int, box_lengths: np.ndarray):
    """Exact official M3RG-IITD/UniFFBench md_simulation/utils.py logic."""
    replication = [1, 1, 1]
    atom_count = int(curr_atoms)
    lengths = np.array(box_lengths, dtype=float).copy()
    while atom_count < (max_atoms // 2):
        direction = int(np.argmin(lengths))
        replication[direction] += 1
        lengths[direction] = lengths[direction] * replication[direction]
        atom_count = int(curr_atoms) * replication[0] * replication[1] * replication[2]
    return replication, atom_count


def parse_condition(path: Path) -> tuple[float, float]:
    m = CONDITION_RE.search(path.stem)
    if m:
        return float(m.group("temperature")), float(m.group("pressure"))
    # Fallback matching experiment_runner.py split("_")[2:4]
    parts = path.stem.split("_")
    return float(parts[2]), float(parts[3])


def _worker_init(cfg: dict[str, Any]) -> None:
    global _WORKER_CALC, _WORKER_CFG
    os.environ["OMP_NUM_THREADS"] = str(cfg["n_threads"])
    os.environ["SUS2_ASE_THREADS"] = str(cfg["n_threads"])
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    _WORKER_CFG = cfg
    from pysuperlinear import SuperlinearCalculator

    _WORKER_CALC = _GuardedCalc(SuperlinearCalculator(
        cfg["model_path"],
        ELE_84,
        backend=cfg["backend"],
        n_threads=cfg["n_threads"],
    ))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    import uuid
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    text = json.dumps(payload, indent=2, sort_keys=True)
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
    try:
        os.replace(tmp, path)
    except FileNotFoundError:
        # Fallback for transient BeeGFS metadata lag
        with path.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()


def run_one_structure(file_str: str) -> dict[str, Any]:
    global _WORKER_CALC, _WORKER_CFG
    cfg = _WORKER_CFG
    fpath = Path(file_str)
    sys_name = fpath.stem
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
    t0_wall = time.perf_counter()

    try:
        temperature, pressure = parse_condition(fpath)
    except Exception as exc:
        res = {
            "schema_version": 1,
            "system": sys_name,
            "input_file": str(fpath),
            "status": "parse_error",
            "stop_reason": f"parse_condition: {exc}",
            "completed_50ps": False,
            "ncs_passed_100pct": False,
            "wall_s": time.perf_counter() - t0_wall,
        }
        _atomic_write_json(res_path, res)
        return res

    try:
        atoms = read(str(fpath))
    except Exception as exc:
        res = {
            "schema_version": 1,
            "system": sys_name,
            "input_file": str(fpath),
            "temperature_K": temperature,
            "pressure_bar": pressure,
            "status": "read_error",
            "stop_reason": f"ase_read: {exc}",
            "completed_50ps": False,
            "ncs_passed_100pct": False,
            "wall_s": time.perf_counter() - t0_wall,
        }
        _atomic_write_json(res_path, res)
        return res

    symbols = sorted(set(atoms.get_chemical_symbols()))
    unsupported = sorted(s for s in symbols if s not in ELE_84_SET)
    if unsupported:
        res = {
            "schema_version": 1,
            "system": sys_name,
            "input_file": str(fpath),
            "formula_unit": atoms.get_chemical_formula(),
            "n_atoms_unit": len(atoms),
            "temperature_K": temperature,
            "pressure_bar": pressure,
            "status": "unsupported_element",
            "unsupported_elements": unsupported,
            "stop_reason": "unsupported_element",
            "completed_50ps": False,
            "ncs_passed_100pct": False,
            "wall_s": time.perf_counter() - t0_wall,
        }
        _atomic_write_json(res_path, res)
        return res

    n_atoms_unit = len(atoms)
    box_lengths = atoms.get_cell_lengths_and_angles()[:3]
    rep, _ = symmetricize_replicate(n_atoms_unit, cfg["max_atoms"], box_lengths)
    atoms = atoms.repeat(rep)
    n_atoms_super = len(atoms)

    exp_density = get_density(atoms)
    exp_cell_params = [float(x) for x in atoms.get_cell_lengths_and_angles()]
    exp_a, exp_b, exp_c, exp_alpha, exp_beta, exp_gamma = exp_cell_params

    write(str(out_dir / "initial.xyz"), atoms)

    # Set calculator & FIRE energy minimization (fmax=0.05, steps=1000)
    _WORKER_CALC.active = False
    atoms.calc = _WORKER_CALC
    t_rel0 = time.perf_counter()
    relax_steps = 0
    relax_fmax = float("nan")
    relax_epot = float("nan")
    try:
        opt = FIRE(atoms, logfile=None, trajectory=None)
        opt.run(fmax=cfg["fmax"], steps=cfg["minimize_steps"])
        relax_steps = int(opt.nsteps)
        forces0 = atoms.get_forces()
        relax_fmax = float(np.max(np.linalg.norm(forces0, axis=1)))
        relax_epot = float(atoms.get_potential_energy())
        if not (math.isfinite(relax_epot) and math.isfinite(relax_fmax)):
            raise ValueError("Non-finite energy or force after relaxation")
    except Exception as exc:
        res = {
            "schema_version": 1,
            "system": sys_name,
            "input_file": str(fpath),
            "formula_super": atoms.get_chemical_formula(),
            "n_atoms_unit": n_atoms_unit,
            "n_atoms_super": n_atoms_super,
            "replication": rep,
            "temperature_K": temperature,
            "pressure_bar": pressure,
            "exp_density": exp_density,
            "exp_a": exp_a,
            "exp_b": exp_b,
            "exp_c": exp_c,
            "status": "failed_relax",
            "stop_reason": f"relax_exception: {exc}",
            "traceback": traceback.format_exc()[-1500:],
            "completed_50ps": False,
            "ncs_passed_100pct": False,
            "relax_s": time.perf_counter() - t_rel0,
            "wall_s": time.perf_counter() - t0_wall,
        }
        _atomic_write_json(res_path, res)
        return res
    relax_s = time.perf_counter() - t_rel0
    write(str(out_dir / "relaxed.xyz"), atoms)

    # NPTBerendsen dynamics
    np.random.seed(cfg["seed"])
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature)
    dyn = NPTBerendsen(
        atoms,
        timestep=cfg["timestep_fs"] * units.fs,
        temperature_K=temperature,
        pressure_au=pressure * units.bar,
        compressibility_au=4.57e-5 / units.bar,
    )

    total_steps = int(cfg["runsteps"])
    dump_int = int(cfg["dump_interval"])
    coord_int = int(cfg["coord_interval"])
    max_frames = total_steps // dump_int + 1

    # Columns: step, time_ps, temp_K, density, a, b, c, alpha, beta, gamma, epot_eV, ekin_eV
    thermo = np.full((max_frames, 12), np.nan, dtype=np.float64)
    coord_steps: list[int] = []
    coord_pos: list[np.ndarray] = []
    coord_cells: list[np.ndarray] = []

    def record_frame(idx: int, step_num: int) -> tuple[float, float]:
        cell_la = atoms.get_cell_lengths_and_angles()
        dens = get_density(atoms)
        temp_k = float(atoms.get_temperature())
        epot = float(atoms.get_potential_energy())
        ekin = float(atoms.get_kinetic_energy())
        thermo[idx, 0] = step_num
        thermo[idx, 1] = step_num * cfg["timestep_fs"] * 1e-3
        thermo[idx, 2] = temp_k
        thermo[idx, 3] = dens
        thermo[idx, 4:10] = cell_la
        thermo[idx, 10] = epot
        thermo[idx, 11] = ekin
        if coord_int > 0 and (step_num % coord_int == 0):
            coord_steps.append(step_num)
            coord_pos.append(atoms.get_positions().astype(np.float32))
            coord_cells.append(np.array(atoms.get_cell(), dtype=np.float32))
        return temp_k, dens

    frame_idx = 0
    record_frame(frame_idx, 0)
    frame_idx += 1

    temp_trip_limit = max(3000.0, 2.0 * temperature)
    max_cell_limit = max(250.0, 5.0 * max(exp_a, exp_b, exp_c))
    temperature_list: list[float] = []
    ever_all10_gt_3000 = False
    stop_reason = "completed"
    steps_done = 0
    exc_trace = ""

    # Pre-MD sanity guard: if FIRE landed in an unphysical energy/force hole (>1e5 eV/A), fail fast
    if abs(relax_epot) / max(n_atoms_super, 1) > 1e5 or relax_fmax > 1e5:
        stop_reason = "relax_unphysical_blowup"
        total_steps_loop = 0
    else:
        total_steps_loop = total_steps

    _WORKER_CALC.max_cell_limit = max_cell_limit
    _WORKER_CALC.exp_density = exp_density
    _WORKER_CALC.active = True
    t_md0 = time.perf_counter()
    try:
        for k in range(1, total_steps_loop + 1):
            dyn.run(1)
            steps_done = k

            # Per-step cheap cell/density blowup guard (prevents C++ Neighborhoods stall on >5000 A boxes)
            cell_lens = atoms.cell.lengths()
            if (not np.all(np.isfinite(cell_lens))) or float(np.max(cell_lens)) > max_cell_limit or float(np.min(cell_lens)) < 0.5:
                stop_reason = "cell_blowup_or_collapse"
                break
            cur_dens = get_density(atoms)
            if (not math.isfinite(cur_dens)) or cur_dens < 0.01 or cur_dens > 500.0:
                stop_reason = "density_blowup_or_collapse"
                break

            cur_temp = float(atoms.get_temperature())
            if not math.isfinite(cur_temp):
                stop_reason = "nonfinite_temp"
                break

            if len(temperature_list) >= 10:
                temperature_list.pop(0)
                temperature_list.append(cur_temp)
                if all(t > 3000.0 for t in temperature_list):
                    ever_all10_gt_3000 = True
                diffs = [b - a for a, b in zip(temperature_list, temperature_list[1:])]
                diff_check = [
                    diffs[idx] > 10.0 * max(temperature_list[idx - 1], 1e-6)
                    for idx in range(1, len(diffs))
                ]
                if all(t > temp_trip_limit for t in temperature_list):
                    stop_reason = f"temp_gt_{int(temp_trip_limit)}K"
                    break
                if all(diff_check):
                    stop_reason = "temp_10x_jump"
                    break
            else:
                temperature_list.append(cur_temp)

            if k % dump_int == 0:
                tk, dens = record_frame(frame_idx, k)
                frame_idx += 1
                if not (math.isfinite(dens) and math.isfinite(tk)):
                    stop_reason = "nonfinite_state"
                    break
    except _PreStepGuardTrip as trip:
        stop_reason = trip.reason
    except Exception as exc:
        stop_reason = f"md_exception: {exc}"
        exc_trace = traceback.format_exc()[-1500:]
    finally:
        _WORKER_CALC.active = False

    md_s = time.perf_counter() - t_md0
    thermo = thermo[:frame_idx]

    try:
        write(str(out_dir / "final.xyz"), atoms)
    except Exception:
        pass

    np.savez_compressed(
        out_dir / "thermo.npz",
        thermo=thermo,
        columns=np.array(
            ["step", "time_ps", "temp_K", "density", "a", "b", "c", "alpha", "beta", "gamma", "epot_eV", "ekin_eV"]
        ),
        exp_density=exp_density,
        exp_cell_params=np.array(exp_cell_params, dtype=np.float64),
    )

    if coord_steps:
        np.savez_compressed(
            out_dir / "coords_stride.npz",
            steps=np.array(coord_steps, dtype=np.int32),
            positions=np.stack(coord_pos, axis=0),
            cells=np.stack(coord_cells, axis=0),
            numbers=atoms.get_atomic_numbers().astype(np.int16),
        )

    completed_50ps = (stop_reason == "completed") and (steps_done == total_steps) and (frame_idx == max_frames)

    def summarize_window(arr: np.ndarray) -> dict[str, float]:
        if len(arr) == 0 or not np.all(np.isfinite(arr[:, 3:7])):
            return {
                "sim_density": float("nan"),
                "sim_a": float("nan"),
                "sim_b": float("nan"),
                "sim_c": float("nan"),
                "ape_density": float("nan"),
                "ape_a": float("nan"),
                "ape_b": float("nan"),
                "ape_c": float("nan"),
                "ape_lattice_mean": float("nan"),
                "max_ape": float("nan"),
            }
        sd = float(np.mean(arr[:, 3]))
        sa = float(np.mean(arr[:, 4]))
        sb = float(np.mean(arr[:, 5]))
        sc = float(np.mean(arr[:, 6]))
        ed = abs(sd - exp_density) / exp_density * 100.0
        ea = abs(sa - exp_a) / exp_a * 100.0
        eb = abs(sb - exp_b) / exp_b * 100.0
        ec = abs(sc - exp_c) / exp_c * 100.0
        return {
            "sim_density": sd,
            "sim_a": sa,
            "sim_b": sb,
            "sim_c": sc,
            "ape_density": ed,
            "ape_a": ea,
            "ape_b": eb,
            "ape_c": ec,
            "ape_lattice_mean": (ea + eb + ec) / 3.0,
            "max_ape": max(ed, ea, eb, ec),
        }

    avg_all = summarize_window(thermo)
    # 15-50 ps window (for 50 ps runs; for shorter smoke runs use last 70%)
    eq_mask = thermo[:, 1] >= 15.0 if total_steps >= 20000 else (np.arange(len(thermo)) >= int(0.3 * len(thermo)))
    avg_eq = summarize_window(thermo[eq_mask])

    final_dens = float(thermo[-1, 3]) if len(thermo) > 0 else float("nan")
    final_signed_dens_err = (exp_density - final_dens) / exp_density * 100.0 if math.isfinite(final_dens) else float("nan")
    final_abs_dens_err = abs(final_signed_dens_err) if math.isfinite(final_signed_dens_err) else float("nan")

    ncs_passed_100 = bool(
        completed_50ps
        and math.isfinite(avg_all["max_ape"])
        and avg_all["max_ape"] <= 100.0
    )

    ms_per_step = (md_s * 1000.0 / steps_done) if steps_done > 0 else float("nan")

    res = {
        "schema_version": 1,
        "system": sys_name,
        "input_file": str(fpath),
        "formula_super": atoms.get_chemical_formula(),
        "n_atoms_unit": n_atoms_unit,
        "n_atoms_super": n_atoms_super,
        "replication": rep,
        "temperature_K": temperature,
        "pressure_bar": pressure,
        "temp_trip_limit_K": temp_trip_limit,
        "ever_all10_gt_3000K": ever_all10_gt_3000,
        "exp_density": exp_density,
        "exp_a": exp_a,
        "exp_b": exp_b,
        "exp_c": exp_c,
        "exp_alpha": exp_alpha,
        "exp_beta": exp_beta,
        "exp_gamma": exp_gamma,
        "relax_steps": relax_steps,
        "relax_fmax": relax_fmax,
        "relax_epot": relax_epot,
        "relax_s": relax_s,
        "steps_target": total_steps,
        "steps_done": steps_done,
        "frames_saved": int(frame_idx),
        "status": "completed" if completed_50ps else "failed_md",
        "stop_reason": stop_reason,
        "completed_50ps": completed_50ps,
        "ncs_passed_100pct": ncs_passed_100,
        "avg_50ps": avg_all,
        "avg_15_50ps": avg_eq,
        "final_density": final_dens,
        "final_signed_density_err_pct": final_signed_dens_err,
        "final_abs_density_err_pct": final_abs_dens_err,
        "md_s": md_s,
        "ms_per_step": ms_per_step,
        "wall_s": time.perf_counter() - t0_wall,
    }
    if exc_trace:
        res["traceback"] = exc_trace
    _atomic_write_json(res_path, res)
    return res


def collect_inputs(input_dir: Path, file_list: Path | None) -> list[Path]:
    if file_list is not None:
        paths = [Path(line.strip()) for line in file_list.read_text(encoding="utf-8").splitlines() if line.strip()]
        return paths
    exts = {".cif", ".xyz"}
    paths = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict NCS 2026 UniFFBench MD runner for SUS2.superlinear")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--file-list", type=Path, default=None)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n-threads", type=int, default=1)
    ap.add_argument("--backend", type=str, default="auto")
    ap.add_argument("--runsteps", type=int, default=50000)
    ap.add_argument("--timestep-fs", type=float, default=1.0)
    ap.add_argument("--max-atoms", type=int, default=200)
    ap.add_argument("--minimize-steps", type=int, default=1000)
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--dump-interval", type=int, default=10)
    ap.add_argument("--coord-interval", type=int, default=100)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    all_paths = collect_inputs(args.input_dir, args.file_list)
    if args.num_shards > 1:
        # Sort by file size descending as proxy for atom count so shards are balanced
        all_paths = sorted(all_paths, key=lambda p: (-p.stat().st_size, p.name))
        paths = [p for idx, p in enumerate(all_paths) if idx % args.num_shards == args.shard_index]
    else:
        paths = all_paths

    args.out_root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_path": str(args.model.resolve()),
        "out_root": str(args.out_root.resolve()),
        "backend": args.backend,
        "n_threads": args.n_threads,
        "runsteps": args.runsteps,
        "timestep_fs": args.timestep_fs,
        "max_atoms": args.max_atoms,
        "minimize_steps": args.minimize_steps,
        "fmax": args.fmax,
        "dump_interval": args.dump_interval,
        "coord_interval": args.coord_interval,
        "seed": args.seed,
        "overwrite": args.overwrite,
    }

    print(
        f"[{args.dataset}] shard {args.shard_index}/{args.num_shards}: "
        f"{len(paths)} structures (of {len(all_paths)}), workers={args.workers}, "
        f"runsteps={args.runsteps}, max_atoms={args.max_atoms}, minimize_steps={args.minimize_steps}",
        flush=True,
    )

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    results: list[dict[str, Any]] = []
    done = 0
    n_comp = 0
    n_pass = 0
    n_unsup = 0
    n_fail = 0

    with ctx.Pool(processes=args.workers, initializer=_worker_init, initargs=(cfg,)) as pool:
        for res in pool.imap_unordered(run_one_structure, [str(p) for p in paths], chunksize=1):
            results.append(res)
            done += 1
            if res.get("status") == "unsupported_element":
                n_unsup += 1
            elif res.get("completed_50ps"):
                n_comp += 1
                if res.get("ncs_passed_100pct"):
                    n_pass += 1
            else:
                n_fail += 1

            if done % 20 == 0 or done == len(paths):
                elapsed = time.perf_counter() - t0
                rate = done / max(elapsed, 1e-6)
                eta_min = (len(paths) - done) / max(rate, 1e-6) / 60.0
                print(
                    f"  progress {done}/{len(paths)} | 50ps={n_comp} ncs<=100%={n_pass} "
                    f"fail={n_fail} unsup={n_unsup} | elapsed={elapsed/60:.1f}m | ETA={eta_min:.1f}m",
                    flush=True,
                )

    summary_csv = args.out_root / f"shard_{args.shard_index}_of_{args.num_shards}_summary.csv"
    fieldnames = [
        "system", "status", "stop_reason", "n_atoms_unit", "n_atoms_super",
        "temperature_K", "pressure_bar", "steps_done", "completed_50ps", "ncs_passed_100pct",
        "exp_density", "sim_density_50ps", "ape_density_50ps", "ape_lattice_50ps",
        "ape_density_15_50ps", "ape_lattice_15_50ps", "final_signed_dens_err", "final_abs_dens_err",
        "relax_s", "md_s", "ms_per_step", "wall_s",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in sorted(results, key=lambda x: x["system"]):
            a50 = r.get("avg_50ps", {})
            aeq = r.get("avg_15_50ps", {})
            w.writerow({
                "system": r.get("system"),
                "status": r.get("status"),
                "stop_reason": r.get("stop_reason"),
                "n_atoms_unit": r.get("n_atoms_unit"),
                "n_atoms_super": r.get("n_atoms_super"),
                "temperature_K": r.get("temperature_K"),
                "pressure_bar": r.get("pressure_bar"),
                "steps_done": r.get("steps_done"),
                "completed_50ps": r.get("completed_50ps"),
                "ncs_passed_100pct": r.get("ncs_passed_100pct"),
                "exp_density": r.get("exp_density"),
                "sim_density_50ps": a50.get("sim_density"),
                "ape_density_50ps": a50.get("ape_density"),
                "ape_lattice_50ps": a50.get("ape_lattice_mean"),
                "ape_density_15_50ps": aeq.get("ape_density"),
                "ape_lattice_15_50ps": aeq.get("ape_lattice_mean"),
                "final_signed_dens_err": r.get("final_signed_density_err_pct"),
                "final_abs_dens_err": r.get("final_abs_density_err_pct"),
                "relax_s": r.get("relax_s"),
                "md_s": r.get("md_s"),
                "ms_per_step": r.get("ms_per_step"),
                "wall_s": r.get("wall_s"),
            })
    print(f"DONE shard {args.shard_index}/{args.num_shards} in {(time.perf_counter()-t0)/60:.2f} min -> {summary_csv}", flush=True)


if __name__ == "__main__":
    main()
