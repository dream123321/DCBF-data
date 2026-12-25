"""CALM pristine capture and post-update validation residual."""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import yaml

from subsets import CACHE
ORIG_CALM_DIR = ORIG_LATENT_DIR = CKPT_DIR = F20_DATA_DIR = CACHE
ARTIFACT_NPZ = CACHE/'gmm_artifacts.npz'
MODEL_YAML = CACHE/'model.yaml'
import tensorpotential  # MUST import before tensorflow / maml
from tensorpotential.uq import constants as uq_constants
from tensorpotential.uq.cli.strategies import selection_tower
from tensorpotential.uq.hal.collector import DEFAULT_ALPHAS



ELE_84 = [
    'H', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'K', 'Ca',
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Ga', 'Ge', 'As', 'Se', 'Br', 'Rb',
    'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Sb', 'Te', 'I',
    'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb',
    'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu'
]
RARE_15_SYMS = ['Ac', 'Pa', 'Pm', 'Np', 'Pu', 'Tc', 'Th', 'Os', 'Be', 'Lu', 'Tm', 'Re', 'Ir', 'Rh', 'Hf']
RARE_15_IDS = [ELE_84.index(s) for s in RARE_15_SYMS]

K_F20_EXPECTED = 206019


def load_or_compile_cpp(out_dir: Path) -> ctypes.CDLL:
    cpp_path = out_dir / "fast_latent_kernels.cpp"
    so_path = out_dir / "libfast_latent_kernels.so"
    if not so_path.exists() or cpp_path.stat().st_mtime > so_path.stat().st_mtime:
        gxx = "g++"
        if not Path(gxx).exists():
            gxx = "g++"
        subprocess.run(
            [gxx, "-O3", "-fopenmp", "-march=native", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)],
            check=True,
        )
        print(f"[CPP] Compiled {so_path}", flush=True)

    lib = ctypes.CDLL(str(so_path))
    lib.fast_1nn_f32_mkl.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double), ctypes.c_int32,
    ]
    lib.fast_1nn_f64_mkl.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.c_int32,
    ]
    lib.fast_mean_and_cov_f32_to_f64.argtypes = [
        ctypes.c_int64, ctypes.c_int32, ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int32,
    ]
    lib.fast_mahalanobis_sq_f32.argtypes = [
        ctypes.c_int64, ctypes.c_int32, ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.c_int32,
    ]
    lib.scatter_shard_by_elem.argtypes = [
        ctypes.c_int64, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.calm_assign_and_score_elem.argtypes = [
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    ]
    lib.calm_score_target_post.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    ]
    lib.calm_assign_clusters_mixed.argtypes = [
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int16),
        ctypes.c_int32,
    ]
    lib.calm_apply_alpha_search_seed.restype = ctypes.c_int32
    lib.calm_apply_alpha_search_seed.argtypes = [
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int16),
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.POINTER(ctypes.c_double),
    ]
    return lib


def exact_bin_ids(values: np.ndarray, vmin: float, vmax: float, nbins: int) -> np.ndarray:
    B = max(1, int(nbins))
    if B == 1 or vmax <= vmin:
        return np.zeros(len(values), dtype=np.int64)
    step = (vmax - vmin) / B
    f_idx = ((values - vmin) / (vmax - vmin)) * B
    idx = np.clip(np.floor(f_idx).astype(np.int64), 0, B - 1)
    edge_lo = np.where(idx == 0, vmin, vmin + idx * step)
    dec = (idx > 0) & (values < edge_lo)
    while np.any(dec):
        idx[dec] -= 1
        edge_lo = np.where(idx == 0, vmin, vmin + idx * step)
        dec = (idx > 0) & (values < edge_lo)
    edge_hi = np.where(idx + 1 == B, vmax, vmin + (idx + 1) * step)
    inc = (idx < B - 1) & (values >= edge_hi)
    while np.any(inc):
        idx[inc] += 1
        edge_hi = np.where(idx + 1 == B, vmax, vmin + (idx + 1) * step)
        inc = (idx < B - 1) & (values >= edge_hi)
    return idx


def dist_quantiles(arr: np.ndarray, digits: int = 6) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    q50, q90, q95, q99 = np.percentile(a, [50, 90, 95, 99])
    return {
        "n": int(len(a)),
        "mean": round(float(np.mean(a)), digits),
        "median": round(float(q50), digits),
        "p90": round(float(q90), digits),
        "p95": round(float(q95), digits),
        "p99": round(float(q99), digits),
        "max": round(float(np.max(a)), digits),
    }


def safe_invert_official(cov: np.ndarray, rcond: float = 1e-15) -> np.ndarray:
    w, v = np.linalg.eigh(cov)
    max_w = np.max(np.abs(w))
    mask = w > (rcond * max_w)
    w_inv = np.zeros_like(w)
    w_inv[mask] = 1.0 / w[mask]
    return (v * w_inv) @ v.T


def extract_tower_state(artifact_path: Path) -> dict:
    tower = selection_tower(str(artifact_path))
    k_max = int(tower.K_max)
    dim = int(tower.D)
    n_elem = int(tower.n_elements)
    n_clusters_tot = n_elem * k_max

    n_k = np.asarray(tower.n_clusters_per_elem.numpy(), dtype=np.int32)
    centroids = np.asarray(tower.centroids.numpy(), dtype=np.float64)
    inv_covs = np.zeros((n_clusters_tot, dim, dim), dtype=np.float64)
    scatters = np.zeros((n_clusters_tot, dim, dim), dtype=np.float64)
    eff_counts = np.zeros(n_clusters_tot, dtype=np.float64)
    thresholds = np.ones(n_clusters_tot, dtype=np.float64)
    thr_2d = np.asarray(tower.interp_thresholds_dense.numpy(), dtype=np.float64)

    for e in range(n_elem):
        for k in range(k_max):
            cid = e * k_max + k
            thresholds[cid] = max(float(thr_2d[e, k]), 1e-10)
        if e in tower._artifacts:
            a = tower._artifacts[e]
            ke = int(n_k[e])
            for k in range(ke):
                cid = e * k_max + k
                inv_covs[cid] = np.asarray(a[uq_constants.INV_COV][k], dtype=np.float64)
                scatters[cid] = np.asarray(a[uq_constants.SCATTER][k], dtype=np.float64)
                eff_counts[cid] = float(a[uq_constants.EFFECTIVE_COUNT][k])

    return {
        "k_max": k_max,
        "dim": dim,
        "n_elem": n_elem,
        "n_clusters_tot": n_clusters_tot,
        "n_k": n_k,
        "centroids": centroids,
        "inv_covs": inv_covs,
        "scatters": scatters,
        "eff_counts": eff_counts,
        "thresholds": thresholds,
        "thr_2d": thr_2d,
        "reg": float(tower.regularization),
    }


def aggregate_3seeds_recursive(d1, d2, d3, digits: int = 6):
    """Recursively compute (mean, std ddof=1) across 3 random seeds for any nested dict/list of scalars."""
    if isinstance(d1, dict) and isinstance(d2, dict) and isinstance(d3, dict):
        out_mean = {}
        out_std = {}
        for k in d1:
            if k in d2 and k in d3:
                m_v, s_v = aggregate_3seeds_recursive(d1[k], d2[k], d3[k], digits=digits)
                if m_v is not None:
                    out_mean[k] = m_v
                    out_std[k] = s_v
        return out_mean, out_std
    if isinstance(d1, (int, float, np.number)) and not isinstance(d1, bool):
        vals = np.array([float(d1), float(d2), float(d3)], dtype=np.float64)
        return round(float(np.mean(vals)), digits), round(float(np.std(vals, ddof=1)), digits)
    if isinstance(d1, list) and len(d1) == len(d2) == len(d3) and all(isinstance(x, (int, float)) for x in d1):
        arr = np.array([d1, d2, d3], dtype=np.float64)
        return [round(float(x), digits) for x in np.mean(arr, axis=0)], [round(float(x), digits) for x in np.std(arr, axis=0, ddof=1)]
    return None, None


def attach_random_3seeds(method_dict: dict, digits: int = 6) -> dict:
    if all(k in method_dict for k in ("Random_Seed1_f20", "Random_Seed2_f20", "Random_Seed3_f20")):
        m_mean, m_std = aggregate_3seeds_recursive(
            method_dict["Random_Seed1_f20"],
            method_dict["Random_Seed2_f20"],
            method_dict["Random_Seed3_f20"],
            digits=digits,
        )
        method_dict["Random_3Seeds_Mean"] = m_mean
        method_dict["Random_3Seeds_Std"] = m_std
    return method_dict


def summarize_scratch_target(
    atom_chi: np.ndarray,
    atom_cal: np.ndarray,
    elems_84: np.ndarray,
    frame_offsets: np.ndarray,
    elem_rows_list: list[np.ndarray],
    extra_frame_slices: dict[str, np.ndarray] | None = None,
) -> dict:
    frame_chi = np.maximum.reduceat(atom_chi, frame_offsets[:-1])
    frame_cal = np.maximum.reduceat(atom_cal, frame_offsets[:-1])

    per_elem = {}
    present_ids = []
    for z in range(84):
        rows = elem_rows_list[z]
        if len(rows) == 0:
            continue
        present_ids.append(z)
        c_z = atom_chi[rows].astype(np.float64)
        k_z = atom_cal[rows].astype(np.float64)
        c_p95, c_p99 = np.percentile(c_z, [95, 99])
        k_p95, k_p99 = np.percentile(k_z, [95, 99])
        per_elem[ELE_84[z]] = {
            "n_test_atoms": int(len(rows)),
            "gamma_chi_mean": round(float(np.mean(c_z)), 6),
            "gamma_chi_p95": round(float(c_p95), 6),
            "gamma_chi_p99": round(float(c_p99), 6),
            "gamma_chi_max": round(float(np.max(c_z)), 6),
            "pct_atoms_gamma_chi_gt_1p5": round(float(np.mean(c_z > 1.5) * 100.0), 4),
            "pct_atoms_gamma_chi_gt_2p0": round(float(np.mean(c_z > 2.0) * 100.0), 4),
            "gamma_cal_mean": round(float(np.mean(k_z)), 6),
            "gamma_cal_p95": round(float(k_p95), 6),
            "gamma_cal_p99": round(float(k_p99), 6),
            "gamma_cal_max": round(float(np.max(k_z)), 6),
            "pct_atoms_gamma_cal_gt_1p0": round(float(np.mean(k_z > 1.0) * 100.0), 4),
        }

    def macro_over(sym_list: list[str]) -> dict:
        keys = [
            "gamma_chi_mean", "gamma_chi_p95", "gamma_chi_p99", "gamma_chi_max",
            "pct_atoms_gamma_chi_gt_1p5", "pct_atoms_gamma_chi_gt_2p0",
            "gamma_cal_mean", "gamma_cal_p95", "gamma_cal_p99", "gamma_cal_max",
            "pct_atoms_gamma_cal_gt_1p0",
        ]
        res = {"n_elements": len(sym_list)}
        for k in keys:
            res[k] = round(float(np.mean([per_elem[s][k] for s in sym_list])), 6)
        return res

    present_syms = [ELE_84[z] for z in present_ids]
    rare15_present_syms = [s for s in RARE_15_SYMS if s in per_elem]

    def find_worst(metric_key: str) -> dict:
        best_s = max(present_syms, key=lambda s: per_elem[s][metric_key])
        return {"element": best_s, "value": per_elem[best_s][metric_key]}

    def global_block(arr_chi: np.ndarray, arr_cal: np.ndarray, unit: str) -> dict:
        ac = arr_chi.astype(np.float64)
        ak = arr_cal.astype(np.float64)
        c50, c90, c95, c99 = np.percentile(ac, [50, 90, 95, 99])
        k50, k90, k95, k99 = np.percentile(ak, [50, 90, 95, 99])
        return {
            f"n_{unit}": int(len(ac)),
            "gamma_chi_mean": round(float(np.mean(ac)), 6),
            "gamma_chi_median": round(float(c50), 6),
            "gamma_chi_p90": round(float(c90), 6),
            "gamma_chi_p95": round(float(c95), 6),
            "gamma_chi_p99": round(float(c99), 6),
            "gamma_chi_max": round(float(np.max(ac)), 6),
            f"pct_{unit}_gamma_chi_gt_1p5": round(float(np.mean(ac > 1.5) * 100.0), 4),
            f"pct_{unit}_gamma_chi_gt_2p0": round(float(np.mean(ac > 2.0) * 100.0), 4),
            "gamma_cal_mean": round(float(np.mean(ak)), 6),
            "gamma_cal_median": round(float(k50), 6),
            "gamma_cal_p90": round(float(k90), 6),
            "gamma_cal_p95": round(float(k95), 6),
            "gamma_cal_p99": round(float(k99), 6),
            "gamma_cal_max": round(float(np.max(ak)), 6),
            f"pct_{unit}_gamma_cal_gt_1p0": round(float(np.mean(ak > 1.0) * 100.0), 4),
        }

    out = {
        "macro_all_elements": macro_over(present_syms),
        "rarest_15_elements": macro_over(rare15_present_syms),
        "worst_element": {
            "by_gamma_chi_mean": find_worst("gamma_chi_mean"),
            "by_gamma_chi_p95": find_worst("gamma_chi_p95"),
            "by_gamma_chi_p99": find_worst("gamma_chi_p99"),
            "by_gamma_cal_mean": find_worst("gamma_cal_mean"),
            "by_gamma_cal_p95": find_worst("gamma_cal_p95"),
            "by_gamma_cal_p99": find_worst("gamma_cal_p99"),
        },
        "global_atoms": global_block(atom_chi, atom_cal, "atoms"),
        "global_frames": global_block(frame_chi, frame_cal, "frames"),
        "per_element_rare15": {s: per_elem[s] for s in rare15_present_syms},
    }
    if extra_frame_slices:
        for s_name, s_idx in extra_frame_slices.items():
            out[f"frames_{s_name}"] = global_block(frame_chi[s_idx], frame_cal[s_idx], "frames")
    return out


def summarize_elem_1nn(elem_stats_by_sym: dict[str, dict]) -> dict:
    present_syms = [s for s in ELE_84 if s in elem_stats_by_sym]
    rare15_syms = [s for s in RARE_15_SYMS if s in elem_stats_by_sym]

    def macro_q(syms: list[str]) -> dict:
        keys = ["mean", "median", "p90", "p95", "p99", "max"]
        return {
            "n_elements": len(syms),
            **{k: round(float(np.mean([elem_stats_by_sym[s][k] for s in syms])), 6) for k in keys},
        }

    def worst_q(k: str) -> dict:
        ws = max(present_syms, key=lambda s: elem_stats_by_sym[s][k])
        return {"element": ws, "value": elem_stats_by_sym[ws][k]}

    return {
        "macro_all_elements": macro_q(present_syms),
        "rarest_15_elements": macro_q(rare15_syms),
        "worst_element": {
            "by_mean": worst_q("mean"),
            "by_p95": worst_q("p95"),
            "by_p99": worst_q("p99"),
            "by_max": worst_q("max"),
        },
        "per_element_rare15": {s: elem_stats_by_sym[s] for s in rare15_syms},
        "per_element_all_p95": {s: elem_stats_by_sym[s]["p95"] for s in present_syms},
    }


def summarize_post_gamma(
    atom_g: np.ndarray,
    frame_g: np.ndarray,
    extra_frame_slices: dict[str, np.ndarray] | None = None,
) -> dict:
    def fstats(fg: np.ndarray) -> dict:
        q50, q90, q95, q99 = np.percentile(fg, [50, 90, 95, 99])
        return {
            "n_frames": int(len(fg)),
            "pct_frames_gamma_gt_1p0": round(float(np.mean(fg > 1.0) * 100.0), 4),
            "n_frames_gamma_gt_1p0": int(np.count_nonzero(fg > 1.0)),
            "pct_frames_gamma_gt_1p25": round(float(np.mean(fg > 1.25) * 100.0), 4),
            "mean": round(float(np.mean(fg)), 6),
            "median": round(float(q50), 6),
            "p90": round(float(q90), 6),
            "p95": round(float(q95), 6),
            "p99": round(float(q99), 6),
            "max": round(float(np.max(fg)), 6),
        }

    aq95, aq99 = np.percentile(atom_g, [95, 99])
    res = {
        "frames": fstats(frame_g),
        "atoms": {
            "n_atoms": int(len(atom_g)),
            "pct_atoms_gamma_gt_1p0": round(float(np.mean(atom_g > 1.0) * 100.0), 4),
            "n_atoms_gamma_gt_1p0": int(np.count_nonzero(atom_g > 1.0)),
            "mean": round(float(np.mean(atom_g)), 6),
            "p95": round(float(aq95), 6),
            "p99": round(float(aq99), 6),
            "max": round(float(np.max(atom_g)), 6),
        },
    }
    if extra_frame_slices:
        for k, idx in extra_frame_slices.items():
            res[f"frames_{k}"] = fstats(frame_g[idx])
    return res


def run_part2_grace_calm(
    lib: ctypes.CDLL,
    datasets: dict[str, np.ndarray],
    orig_meta: dict,
    f20_split: dict,
    test_keep_mask: np.ndarray,
    test_rare15_idx: np.ndarray,
    test_highf_local_idx: np.ndarray,
    n_shards: int,
    n_threads: int,
) -> dict:
    t0 = time.perf_counter()
    print("\n================ PART 2: OFFICIAL GRACE-1L-OMAT 130-D AUDIT (F <= 20) ================", flush=True)

    with open(MODEL_YAML, "r", encoding="utf-8") as f:
        ym = yaml.safe_load(f)
    grace_emap: dict[str, int] = ym["instructions"]["Z"]["element_map"]
    n_grace_elems = len(grace_emap)
    grace_to_ele84 = np.full(n_grace_elems, -1, dtype=np.int32)
    ele84_to_grace = np.empty(84, dtype=np.int32)
    for z84, sym in enumerate(ELE_84):
        eg = int(grace_emap[sym])
        grace_to_ele84[eg] = z84
        ele84_to_grace[z84] = eg

    tower_state = extract_tower_state(ARTIFACT_NPZ)
    k_max = int(tower_state["k_max"])
    dim = int(tower_state["dim"])
    assert dim == 130
    n_clusters_tot = int(tower_state["n_clusters_tot"])

    orig_pool_keep_mask = np.asarray(f20_split["orig_pool_keep_mask"], dtype=bool)
    orig_to_f20_pool_map = np.asarray(f20_split["orig_to_f20_pool_map"], dtype=np.int64)
    pool_global_idx = np.asarray(f20_split["pool_global_idx"], dtype=np.int64)
    n_pool = len(pool_global_idx)
    assert n_pool == 1496575

    nat_pool = orig_meta["nat"][pool_global_idx].astype(np.int64)
    total_pool_atoms = int(nat_pool.sum())
    assert total_pool_atoms == 46572946, f"Unexpected f20 pool atom count: {total_pool_atoms}"

    mnames = list(datasets.keys())
    n_methods = len(mnames)
    dataset_masks = np.zeros((n_methods, n_pool), dtype=bool)
    for mi, m in enumerate(mnames):
        dataset_masks[mi, datasets[m]] = True

    # Load & strictly slice test_heldout_f20 GRACE features (78,073 -> 77,916 frames; 2,401,662 -> 2,393,583 atoms)
    orig_test_feats = np.load(ORIG_LATENT_DIR / "grace_130d_test_heldout_feats.npy", mmap_mode="r")
    orig_test_elems_g = np.load(ORIG_LATENT_DIR / "grace_130d_test_heldout_elems.npy")
    orig_test_meta = np.load(ORIG_LATENT_DIR / "grace_130d_test_heldout_meta.npz")
    orig_test_nat = np.asarray(orig_test_meta["nat"], dtype=np.int64)
    assert len(orig_test_nat) == len(test_keep_mask) == 78073
    test_atom_keep = np.repeat(test_keep_mask, orig_test_nat)
    assert len(test_atom_keep) == orig_test_feats.shape[0] == len(orig_test_elems_g)

    test_feats = np.ascontiguousarray(orig_test_feats[test_atom_keep], dtype=np.float32)
    test_elems_g = np.ascontiguousarray(orig_test_elems_g[test_atom_keep], dtype=np.uint8)
    test_atom_gamma_pristine = np.ascontiguousarray(orig_test_meta["atom_gamma_pristine"][test_atom_keep], dtype=np.float64)
    test_gamma_max_pristine = np.ascontiguousarray(orig_test_meta["gamma_max"][test_keep_mask], dtype=np.float64)
    test_nat_f20 = orig_test_nat[test_keep_mask]
    test_offsets = np.zeros(len(test_nat_f20) + 1, dtype=np.int64)
    np.cumsum(test_nat_f20, out=test_offsets[1:])
    del orig_test_feats, orig_test_elems_g, orig_test_meta, test_atom_keep

    assert test_feats.shape == (2393583, 130)
    assert int(test_offsets[-1]) == len(test_elems_g) == len(test_atom_gamma_pristine)
    assert np.allclose(
        np.maximum.reduceat(test_atom_gamma_pristine, test_offsets[:-1]),
        test_gamma_max_pristine,
        atol=1e-6,
    ), "test_heldout_f20 atom-to-frame slicing alignment check failed!"
    test_elems_84 = grace_to_ele84[test_elems_g]
    assert np.all(test_elems_84 >= 0) and np.all(np.diff(test_offsets) > 0)

    # Load AMCSD GRACE features (2,679 frames, 264,996 atoms — unchanged)
    amcsd_feats = np.load(ORIG_LATENT_DIR / "grace_130d_amcsd_feats.npy")
    amcsd_elems_g = np.load(ORIG_LATENT_DIR / "grace_130d_amcsd_elems.npy")
    amcsd_meta = np.load(ORIG_LATENT_DIR / "grace_130d_amcsd_meta.npz")
    amcsd_offsets = np.ascontiguousarray(amcsd_meta["frame_offsets"], dtype=np.int64)
    amcsd_elems_84 = grace_to_ele84[amcsd_elems_g]
    assert np.all(amcsd_elems_84 >= 0) and np.all(np.diff(amcsd_offsets) > 0)

    # -------------------------------------------------------------------------
    # Part 2(a): Pristine OMat24-CALM High-Extrapolation Capture
    # -------------------------------------------------------------------------
    pool_scores = np.load(ORIG_CALM_DIR / "train_pool_calm_scores.npz")
    gmax_pool = pool_scores["gamma_max"][orig_pool_keep_mask].astype(np.float64)
    gmean_pool = pool_scores["gamma_mean"][orig_pool_keep_mask].astype(np.float64)
    gnbr_pool = pool_scores["gamma_nbr_max"][orig_pool_keep_mask].astype(np.float64)
    nat_gt1_pool = pool_scores["n_atoms_gt1"][orig_pool_keep_mask].astype(np.int64)
    assert len(gmax_pool) == n_pool and np.all(nat_gt1_pool <= nat_pool)

    tot_pool_frames_gt1 = int(np.count_nonzero(gmax_pool > 1.0))
    tot_pool_atoms_gt1 = int(nat_gt1_pool.sum())

    part2a_datasets = {}
    for m in mnames:
        loc = datasets[m]
        gm = gmax_pool[loc]
        gn = gnbr_pool[loc]
        na_sub = int(nat_pool[loc].sum())
        na_gt1_sub = int(nat_gt1_pool[loc].sum())
        nf_gt1_sub = int(np.count_nonzero(gm > 1.0))
        q50, q90, q95, q99 = np.percentile(gm, [50, 90, 95, 99])
        part2a_datasets[m] = {
            "n_frames": int(len(loc)),
            "n_atoms": na_sub,
            "calm_pristine_gamma_max_mean": round(float(np.mean(gm)), 6),
            "calm_pristine_gamma_max_median": round(float(q50), 6),
            "calm_pristine_gamma_max_p90": round(float(q90), 6),
            "calm_pristine_gamma_max_p95": round(float(q95), 6),
            "calm_pristine_gamma_max_p99": round(float(q99), 6),
            "calm_pristine_gamma_max_max": round(float(np.max(gm)), 6),
            "calm_pristine_gamma_max_min": round(float(np.min(gm)), 6),
            "calm_pristine_gamma_nbr_max_mean": round(float(np.mean(gn)), 6),
            "calm_pristine_gamma_mean_mean": round(float(np.mean(gmean_pool[loc])), 6),
            "frac_frames_gamma_gt1_pct": round(float(nf_gt1_sub / len(loc) * 100.0), 4),
            "n_frames_gamma_gt1": nf_gt1_sub,
            "capture_of_pool_gt1_frames_pct": round(float(nf_gt1_sub / tot_pool_frames_gt1 * 100.0), 4),
            "frac_atoms_gamma_gt1_pct": round(float(na_gt1_sub / na_sub * 100.0), 4),
            "n_atoms_gamma_gt1": na_gt1_sub,
            "capture_of_pool_gt1_atoms_pct": round(float(na_gt1_sub / tot_pool_atoms_gt1 * 100.0), 4),
        }
    attach_random_3seeds(part2a_datasets, digits=6)

    extra_test_slices = {
        "test_rare15": test_rare15_idx,
        "test_high_force_gt2": test_highf_local_idx,
    }
    pristine_targets = {
        "test_heldout": summarize_post_gamma(
            test_atom_gamma_pristine,
            test_gamma_max_pristine,
            extra_frame_slices=extra_test_slices,
        ),
        "AMCSD": summarize_post_gamma(
            amcsd_meta["atom_gamma_pristine"].astype(np.float64),
            amcsd_meta["gamma_max"].astype(np.float64),
        ),
    }
    print(
        f"[Part 2a] Pristine OMat24 CALM: test_heldout_f20 frames(gamma>1)={pristine_targets['test_heldout']['frames']['pct_frames_gamma_gt_1p0']:.2f}%, "
        f"AMCSD frames(gamma>1)={pristine_targets['AMCSD']['frames']['pct_frames_gamma_gt_1p0']:.2f}%",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Single-Pass Reading of All 144 CALM Shards Filtered Strictly by F <= 20
    # -------------------------------------------------------------------------
    shards_dir = CACHE / "grace_shards"
    t_s0 = time.perf_counter()
    print(f"[Part 2] Counting F<=20 per-element pool atoms across {n_shards} shards...", flush=True)

    elem_counts_pool = np.zeros(84, dtype=np.int64)
    shard_metas = []
    n_kept_frames_check = 0
    for s in range(n_shards):
        sm = np.load(shards_dir / f"meta_w{s:03d}.npz")
        se = np.fromfile(shards_dir / f"elems_w{s:03d}.u8", dtype=np.uint8)
        orig_loc = np.asarray(sm["local_idx"], dtype=np.int64)
        f20_loc = np.ascontiguousarray(orig_to_f20_pool_map[orig_loc], dtype=np.int64)
        f_off = np.ascontiguousarray(sm["feat_offset"], dtype=np.int64)
        dropped_i = np.flatnonzero(f20_loc < 0)
        n_kept_frames_check += len(f20_loc) - len(dropped_i)
        if len(dropped_i) == 0:
            z84 = grace_to_ele84[se]
            assert np.all(z84 >= 0), f"Unexpected element in shard {s}"
            elem_counts_pool += np.bincount(z84, minlength=84)
        else:
            atom_keep = np.ones(len(se), dtype=bool)
            for di in dropped_i:
                atom_keep[f_off[di] : f_off[di + 1]] = False
            z84 = grace_to_ele84[se[atom_keep]]
            assert np.all(z84 >= 0), f"Unexpected element in shard {s}"
            elem_counts_pool += np.bincount(z84, minlength=84)
        shard_metas.append((s, f20_loc, f_off))
        del se, z84

    assert n_kept_frames_check == n_pool, f"Kept frame count mismatch: {n_kept_frames_check} != {n_pool}"
    assert int(elem_counts_pool.sum()) == total_pool_atoms, f"Pool atom count mismatch: {elem_counts_pool.sum()} != {total_pool_atoms}"
    elem_offsets = np.empty(85, dtype=np.int64)
    elem_offsets[0] = 0
    np.cumsum(elem_counts_pool, out=elem_offsets[1:])
    elem_write_pos = elem_offsets[:-1].copy()

    # Prepare F<=20 gt1 frame table (sorted descending by pristine gamma_max, tie-broken ascending f20_local_idx)
    gt1_locals_unsorted = np.flatnonzero((gmax_pool > 1.0) & dataset_masks.any(axis=0))
    gt1_order = np.argsort(-gmax_pool[gt1_locals_unsorted], kind="mergesort")
    gt1_locals = np.ascontiguousarray(gt1_locals_unsorted[gt1_order], dtype=np.int32)
    n_gt1_frames = len(gt1_locals)
    gt1_nats = nat_pool[gt1_locals]
    gt1_offsets = np.empty(n_gt1_frames + 1, dtype=np.int64)
    gt1_offsets[0] = 0
    np.cumsum(gt1_nats, out=gt1_offsets[1:])
    tot_gt1_atoms = int(gt1_offsets[-1])
    gt1_pos_lut = np.full(n_pool, -1, dtype=np.int32)
    gt1_pos_lut[gt1_locals] = np.arange(n_gt1_frames, dtype=np.int32)
    gt1_filled = np.zeros(n_gt1_frames, dtype=bool)

    gt1_feats_tmp = np.empty((tot_gt1_atoms, 130), dtype=np.float32)
    gt1_elems_tmp = np.empty(tot_gt1_atoms, dtype=np.uint8)

    print(
        f"[Part 2] Streaming {n_shards} shards ONCE ({total_pool_atoms:,} F<=20 atoms = {total_pool_atoms*130*4/1e9:.2f} GB; "
        f"gt1 frames={n_gt1_frames:,}, gt1 atoms={tot_gt1_atoms:,})...",
        flush=True,
    )
    for s, f20_loc, f_off in shard_metas:
        sf = np.fromfile(shards_dir / f"feats_w{s:03d}.f32", dtype=np.float32)
        se = np.fromfile(shards_dir / f"elems_w{s:03d}.u8", dtype=np.uint8)
        valid_i = np.flatnonzero(f20_loc >= 0)
        gpos = gt1_pos_lut[f20_loc[valid_i]]
        keep_sub = np.flatnonzero(gpos >= 0)
        if len(keep_sub) > 0:
            sf_2d = sf.reshape(-1, 130)
            for ksub in keep_sub:
                ki = int(valid_i[ksub])
                gp = int(gpos[ksub])
                sa, sb = int(f_off[ki]), int(f_off[ki + 1])
                da, db = int(gt1_offsets[gp]), int(gt1_offsets[gp + 1])
                assert (sb - sa) == (db - da), f"Atom count mismatch on gt1 frame gp={gp}"
                gt1_feats_tmp[da:db] = sf_2d[sa:sb]
                gt1_elems_tmp[da:db] = se[sa:sb]
                gt1_filled[gp] = True
        del sf, se


    assert np.all(gt1_filled), f"Missing {np.count_nonzero(~gt1_filled)} gt1 frames during shard scatter!"
    print(f"[Part 2] Scanned {total_pool_atoms:,} F<=20 atoms by element in {time.perf_counter()-t_s0:.1f}s!", flush=True)

    # Convert gt1_feats_tmp -> (gt1_deltas, gt1_cids) and free gt1_feats_tmp
    gt1_deltas = np.empty_like(gt1_feats_tmp)
    gt1_cids = np.empty(tot_gt1_atoms, dtype=np.int16)
    n_k_c = np.ascontiguousarray(tower_state["n_k"], dtype=np.int32)
    cent_c = np.ascontiguousarray(tower_state["centroids"], dtype=np.float64)
    lib.calm_assign_clusters_mixed(
        ctypes.c_int64(tot_gt1_atoms),
        ctypes.c_int32(130),
        ctypes.c_int32(k_max),
        n_k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cent_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        gt1_feats_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        gt1_elems_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        gt1_deltas.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        gt1_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        ctypes.c_int32(n_threads),
    )
    del gt1_feats_tmp, gt1_elems_tmp

    n_atoms_test = len(test_elems_84)
    n_atoms_amcsd = len(amcsd_elems_84)
    eye_130 = np.eye(130, dtype=np.float64)
    print("[Part 2d] Evaluating Official OMat24 + X Post-Update CALM Extrapolation Grade...", flush=True)
    test_deltas = np.empty_like(test_feats)
    test_cids = np.empty(n_atoms_test, dtype=np.int16)
    lib.calm_assign_clusters_mixed(
        ctypes.c_int64(n_atoms_test), ctypes.c_int32(130), ctypes.c_int32(k_max),
        n_k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cent_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        test_feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        test_elems_g.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        test_deltas.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        test_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        ctypes.c_int32(n_threads),
    )
    amcsd_deltas = np.empty_like(amcsd_feats)
    amcsd_cids = np.empty(n_atoms_amcsd, dtype=np.int16)
    lib.calm_assign_clusters_mixed(
        ctypes.c_int64(n_atoms_amcsd), ctypes.c_int32(130), ctypes.c_int32(k_max),
        n_k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cent_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        amcsd_feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        amcsd_elems_g.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        amcsd_deltas.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        amcsd_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        ctypes.c_int32(n_threads),
    )
    del test_feats, amcsd_feats

    eps_I = tower_state["reg"] * eye_130
    scatters_init = tower_state["scatters"]
    eff_counts_init = tower_state["eff_counts"]
    inv_covs_init = tower_state["inv_covs"]
    thresholds_c = np.ascontiguousarray(tower_state["thresholds"], dtype=np.float64)
    covs_init = np.zeros((n_clusters_tot, 130, 130), dtype=np.float64)
    for cid in range(n_clusters_tot):
        if eff_counts_init[cid] > 0:
            covs_init[cid] = scatters_init[cid] / eff_counts_init[cid]

    test_ag_buf = np.empty(n_atoms_test, dtype=np.float64)
    test_fg_buf = np.empty(len(test_offsets) - 1, dtype=np.float64)
    amcsd_ag_buf = np.empty(n_atoms_amcsd, dtype=np.float64)
    amcsd_fg_buf = np.empty(len(amcsd_offsets) - 1, dtype=np.float64)
    alphas_c = np.ascontiguousarray(DEFAULT_ALPHAS, dtype=np.float64)

    part2d_count_scaled = {}
    part2d_selection_tower = {}

    for mi, m_name in enumerate(mnames):
        t_d = time.perf_counter()
        # --- Mode 1: Order-independent count-scaled additive update (alpha_atom = 1 / N_cluster,init) ---
        # --- Mode 2: Official selection_tower alpha_search_update (mode='additive', target=1.25, gamma_gate=1.0) ---
        seed_fidx = np.ascontiguousarray(np.flatnonzero(dataset_masks[mi, gt1_locals]), dtype=np.int32)
        inv_post_twr = np.ascontiguousarray(inv_covs_init.copy(), dtype=np.float64)
        cov_post_twr = np.ascontiguousarray(covs_init.copy(), dtype=np.float64)
        touched_twr = np.zeros(n_clusters_tot, dtype=np.uint8)
        n_upd_frames = int(
            lib.calm_apply_alpha_search_seed(
                ctypes.c_int32(len(seed_fidx)),
                seed_fidx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                gt1_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                gt1_deltas.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                gt1_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                ctypes.c_int32(130),
                ctypes.c_int32(n_clusters_tot),
                inv_post_twr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                cov_post_twr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                thresholds_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                touched_twr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_double(1.0),
                ctypes.c_double(1.25),
                ctypes.c_int32(len(alphas_c)),
                alphas_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        for cid in np.flatnonzero(touched_twr):
            inv_post_twr[cid] = safe_invert_official(cov_post_twr[cid] + eps_I)

        lib.calm_score_target_post(
            ctypes.c_int64(n_atoms_test), ctypes.c_int64(len(test_fg_buf)), ctypes.c_int32(130),
            test_deltas.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            test_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            test_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            inv_post_twr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            thresholds_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            test_ag_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            test_fg_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(n_threads),
        )
        lib.calm_score_target_post(
            ctypes.c_int64(n_atoms_amcsd), ctypes.c_int64(len(amcsd_fg_buf)), ctypes.c_int32(130),
            amcsd_deltas.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            amcsd_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            amcsd_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            inv_post_twr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            thresholds_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            amcsd_ag_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            amcsd_fg_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(n_threads),
        )
        part2d_selection_tower[m_name] = {
            "n_pristine_gt1_frames_in_dataset": int(len(seed_fidx)),
            "n_tower_active_updates_gt1": n_upd_frames,
            "n_clusters_updated": int(np.count_nonzero(touched_twr)),
            "test_heldout": summarize_post_gamma(test_ag_buf, test_fg_buf, extra_frame_slices=extra_test_slices),
            "AMCSD": summarize_post_gamma(amcsd_ag_buf, amcsd_fg_buf),
        }

        print(
            f"[Part 2d] {m_name:28s} | "
            f"tower(upd={n_upd_frames:5d}) test>1={part2d_selection_tower[m_name]['test_heldout']['frames']['pct_frames_gamma_gt_1p0']:6.2f}% "
            f"AMCSD>1={part2d_selection_tower[m_name]['AMCSD']['frames']['pct_frames_gamma_gt_1p0']:6.2f}% ({time.perf_counter()-t_d:.2f}s)",
            flush=True,
        )

    attach_random_3seeds(part2d_selection_tower, digits=6)

    return {
        "foundation_model": "GRACE-1L-OMAT-large-ft-E (tensorpotential==0.6.2.2, zero MPtrj leakage, 130-D basis_rp CALM features)",
        "rarest_15_elements": RARE_15_SYMS,
        "a_pristine_omat24_calm_extrapolation_capture": {
            "train_pool_total_frames": int(n_pool),
            "train_pool_total_atoms": int(total_pool_atoms),
            "train_pool_total_frames_gamma_gt1": tot_pool_frames_gt1,
            "train_pool_total_atoms_gamma_gt1": tot_pool_atoms_gt1,
            "unseen_targets_pristine_omat24": pristine_targets,
            "by_method": part2a_datasets,
        },
        "d_post_update_omat24_plus_X_calm_gamma": {
            "pristine_omat24_before_update": pristine_targets,
            "selection_tower_alpha_search_gt1": {
                "definition": "Official selection_tower sequential alpha_search_update(mode='additive', update_target=1.25, alphas=DEFAULT_ALPHAS) over frames in X with current gamma_max > 1.0 ordered by descending pristine gamma_max",
                "by_method": part2d_selection_tower,
            },
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def measure(datasets,out):
    from types import SimpleNamespace
    args=SimpleNamespace(n_threads=12,n_shards=144)
    OUT_DIR=out
    t_all=time.perf_counter()
    lib=load_or_compile_cpp(Path(__file__).resolve().parent)
    orig_meta = np.load(CACHE / "index_and_split.npz")
    f20_split = np.load(F20_DATA_DIR / "f20_split_index.npz")

    orig_pool_keep_mask = np.asarray(f20_split["orig_pool_keep_mask"], dtype=bool)
    f20_pool_global = np.asarray(f20_split["pool_global_idx"], dtype=np.int64)
    n_pool_f20 = len(f20_pool_global)
    assert n_pool_f20 == 1496575 and int(orig_pool_keep_mask.sum()) == n_pool_f20

    orig_test_idx = np.asarray(orig_meta["test_idx"], dtype=np.int64)
    f20_test_global = np.asarray(f20_split["test_global_idx"], dtype=np.int64)
    test_keep_mask = np.isin(orig_test_idx, f20_test_global)
    assert int(test_keep_mask.sum()) == len(f20_test_global) == 77916
    assert np.array_equal(orig_test_idx[test_keep_mask], f20_test_global), "Order mismatch in test_keep_mask!"

    f20_test_highf_global = np.asarray(f20_split["test_highf_global_idx"], dtype=np.int64)
    test_highf_local_idx = np.searchsorted(f20_test_global, f20_test_highf_global).astype(np.int64)
    assert np.array_equal(f20_test_global[test_highf_local_idx], f20_test_highf_global)
    assert len(test_highf_local_idx) == 4548

    lo_t = orig_meta["elem_lo"][f20_test_global]
    hi_t = orig_meta["elem_hi"][f20_test_global]
    rare_mask = np.zeros(len(f20_test_global), dtype=bool)
    for z in RARE_15_IDS:
        if z < 64:
            rare_mask |= (lo_t & np.uint64(1 << z)) != 0
        else:
            rare_mask |= (hi_t & np.uint64(1 << (z - 64))) != 0
    test_rare15_idx = np.flatnonzero(rare_mask).astype(np.int64)
    print(
        f"[Setup F<=20] train_pool_f20={n_pool_f20:,}, test_heldout_f20={len(f20_test_global):,}, "
        f"test_rare15_f20={len(test_rare15_idx):,}, test_high_force_gt2_f20={len(test_highf_local_idx):,}",
        flush=True,
    )

    part2 = run_part2_grace_calm(
        lib, datasets, orig_meta, f20_split, test_keep_mask,
        test_rare15_idx, test_highf_local_idx,
        n_shards=args.n_shards, n_threads=args.n_threads,
    )


    (out/'calm_audit.json').write_text(json.dumps(part2,indent=2))
    pristine=part2['a_pristine_omat24_calm_extrapolation_capture']['by_method']
    updated=part2['d_post_update_omat24_plus_X_calm_gamma']['selection_tower_alpha_search_gt1']['by_method']
    return {k:[pristine[k]['frac_frames_gamma_gt1_pct'], updated[k]['test_heldout']['frames']['pct_frames_gamma_gt_1p0']] for k in datasets}
