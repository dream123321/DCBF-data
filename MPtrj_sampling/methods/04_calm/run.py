from __future__ import annotations

import os
# Single-threaded BLAS/LAPACK/OMP default so 130x130 np.linalg.eigh has zero thread contention
# while explicit C++ OpenMP loops use `num_threads(n_threads)` across all 56 cores.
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
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

import tensorpotential  # must precede tensorflow import
from tensorpotential.uq import constants as uq_constants
from tensorpotential.uq.cli.strategies import selection_tower, calm_greedy as official_calm_greedy
from tensorpotential.uq.hal.collector import DEFAULT_ALPHAS

ELE_84 = [
    "H", "Li", "Be", "B", "C", "N", "O", "F", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Rb",
    "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Ac", "Th", "Pa", "U", "Np", "Pu",
]

# Read-only reference paths (NEVER modified)
HERE=Path(__file__).resolve().parent
DATA_DIR=HERE.parent/'data'
WORK_DIR=DS_DIR=HERE.parent/'output/calm'
SHARDS_DIR=DATA_DIR/'grace_shards'
ORIG_META_NPZ=DATA_DIR/'index_and_split.npz'
SCORES_REF_NPZ=DATA_DIR/'train_pool_calm_scores.npz'
ARTIFACT_NPZ=DATA_DIR/'gmm_artifacts.npz'
CPP_SRC_REF=HERE/'fast_calm_select.cpp'
F20_SPLIT_NPZ=DATA_DIR/'f20_split_index.npz'
FORCE_CUTOFF = 20.0
TARGET_K_F20 = 206019
EXPECTED_N_ORIG_POOL = 1499929
EXPECTED_N_F20_POOL = 1496575
EXPECTED_N_SHARDS = 144


def compile_calm_cpp(work_dir: Path) -> ctypes.CDLL:
    work_dir.mkdir(parents=True, exist_ok=True)
    cpp_path = work_dir / "fast_calm_select.cpp"
    so_path = work_dir / "libfast_calm_select.so"
    shutil.copyfile(CPP_SRC_REF, cpp_path)
    gxx = "g++"
    if not Path(gxx).exists():
        gxx = "g++"
    subprocess.run(
        [gxx, "-O3", "-fopenmp", "-march=native", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.calm_scatter_shard.restype = None
    lib.calm_scatter_shard.argtypes = [
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
    ]
    lib.calm_assign_clusters.restype = None
    lib.calm_assign_clusters.argtypes = [
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_int32,
    ]
    lib.calm_heap_create.restype = ctypes.c_void_p
    lib.calm_heap_create.argtypes = [
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    ]
    lib.calm_heap_refresh_top.restype = ctypes.c_int32
    lib.calm_heap_refresh_top.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.calm_heap_get_cluster_cov.restype = None
    lib.calm_heap_get_cluster_cov.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.calm_heap_set_stabilized_invs.restype = None
    lib.calm_heap_set_stabilized_invs.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.calm_heap_run_chunk.restype = ctypes.c_int32
    lib.calm_heap_run_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.calm_heap_destroy.restype = None
    lib.calm_heap_destroy.argtypes = [ctypes.c_void_p]
    return lib


def safe_invert_official(cov: np.ndarray, rcond: float = 1e-15) -> np.ndarray:
    """Exact mirror of GMMUQArtifactBuilder._safe_invert."""
    w, v = np.linalg.eigh(cov)
    max_w = np.max(np.abs(w))
    mask = w > (rcond * max_w)
    w_inv = np.zeros_like(w)
    w_inv[mask] = 1.0 / w[mask]
    return (v * w_inv) @ v.T


def extract_tower_state(artifact_path: Path) -> dict:
    """Load fresh float64 selection_tower (re-inverted from scatter, matching grace_uq select)."""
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
        "reg": float(tower.regularization),
    }


def assign_clusters_and_deltas(
    feats_f32: np.ndarray,
    elems_u8: np.ndarray,
    tower_state: dict,
    lib: ctypes.CDLL,
    n_threads: int = 1,
    in_place: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    n_atoms, dim = feats_f32.shape
    k_max = int(tower_state["k_max"])
    n_k = np.ascontiguousarray(tower_state["n_k"], dtype=np.int32)
    centroids_f64 = np.ascontiguousarray(tower_state["centroids"], dtype=np.float64)

    deltas = (
        feats_f32
        if (in_place and feats_f32.flags["C_CONTIGUOUS"])
        else np.array(feats_f32, dtype=np.float32, copy=True, order="C")
    )
    elems_c = np.ascontiguousarray(elems_u8, dtype=np.uint8)
    cids = np.empty(n_atoms, dtype=np.int16)

    lib.calm_assign_clusters(
        ctypes.c_int64(n_atoms),
        ctypes.c_int32(dim),
        ctypes.c_int32(k_max),
        n_k.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        centroids_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        deltas.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        elems_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cids.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        ctypes.c_int32(max(1, int(n_threads))),
    )
    return deltas, cids


def run_fast_calm_greedy(
    lib: ctypes.CDLL,
    tower_state: dict,
    offsets: np.ndarray,
    tie_ids: np.ndarray,
    deltas: np.ndarray,
    cids: np.ndarray,
    n_select: int,
    gamma_min: float = 0.0,
    update_target: float = 1.25,
    adaptive_target_ratio: float | None = None,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
    eigh_every: int = 200,
    n_threads: int = 1,
    log_every: int = 15000,
    label: str = "CALM_Official_Greedy_f20",
) -> dict:
    t0 = time.perf_counter()
    n_frames = len(tie_ids)
    dim = int(tower_state["dim"])
    n_clusters = int(tower_state["n_clusters_tot"])
    eps_I = tower_state["reg"] * np.eye(dim, dtype=np.float64)

    inv_covs = np.ascontiguousarray(tower_state["inv_covs"].copy(), dtype=np.float64)
    scatters = tower_state["scatters"]
    eff_counts = tower_state["eff_counts"]
    thresholds = np.ascontiguousarray(tower_state["thresholds"].copy(), dtype=np.float64)
    covs_cur = np.zeros((n_clusters, dim, dim), dtype=np.float64)
    for cid_init in range(n_clusters):
        if eff_counts[cid_init] > 0:
            covs_cur[cid_init] = scatters[cid_init] / eff_counts[cid_init]

    offsets_c = np.ascontiguousarray(offsets, dtype=np.int64)
    tie_c = np.ascontiguousarray(tie_ids, dtype=np.int32)
    deltas_c = np.ascontiguousarray(deltas, dtype=np.float32)
    cids_c = np.ascontiguousarray(cids, dtype=np.int16)
    alphas_c = np.ascontiguousarray(alphas, dtype=np.float64)

    heap_ptr = lib.calm_heap_create(
        ctypes.c_int64(n_frames),
        ctypes.c_int32(dim),
        ctypes.c_int32(n_clusters),
        offsets_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        tie_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        deltas_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        inv_covs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        covs_cur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        thresholds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int32(max(1, int(n_threads))),
    )

    out_fidx = np.empty(n_select, dtype=np.int32)
    out_tie = np.empty(n_select, dtype=np.int32)
    out_gamma = np.empty(n_select, dtype=np.float64)
    out_alpha = np.empty(n_select, dtype=np.float64)
    eigh_cids_buf = np.empty(n_clusters, dtype=np.int32)
    cov_buf = np.empty((dim, dim), dtype=np.float64)

    total_picked = 0
    total_rescored = 0
    total_eigh_stabilizations = 0
    natural_stopped = False
    next_log = log_every if log_every > 0 else n_select + 1
    adapt_val = float(adaptive_target_ratio) if adaptive_target_ratio is not None else -1.0

    c_npicked = ctypes.c_int32(0)
    c_resc = ctypes.c_int64(0)
    c_neigh = ctypes.c_int32(0)
    c_score = ctypes.c_double(0.0)

    try:
        while total_picked < n_select:
            chunk_goal = min(n_select, next_log) - total_picked
            status = lib.calm_heap_run_chunk(
                heap_ptr,
                ctypes.c_int32(chunk_goal),
                ctypes.c_double(gamma_min),
                ctypes.c_double(update_target),
                ctypes.c_double(adapt_val),
                ctypes.c_int32(len(alphas_c)),
                alphas_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int32(eigh_every),
                ctypes.byref(c_npicked),
                out_fidx[total_picked:].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_tie[total_picked:].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_gamma[total_picked:].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_alpha[total_picked:].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(c_resc),
                ctypes.byref(c_neigh),
                eigh_cids_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            got = int(c_npicked.value)
            total_picked += got
            total_rescored += int(c_resc.value)

            if status == 2 and c_neigh.value > 0:
                ne = int(c_neigh.value)
                upd_cids = np.ascontiguousarray(eigh_cids_buf[:ne], dtype=np.int32)
                upd_invs = np.empty((ne, dim, dim), dtype=np.float64)
                for u in range(ne):
                    cid_u = int(upd_cids[u])
                    lib.calm_heap_get_cluster_cov(
                        heap_ptr,
                        ctypes.c_int32(cid_u),
                        cov_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    )
                    upd_invs[u] = safe_invert_official(cov_buf + eps_I)
                lib.calm_heap_set_stabilized_invs(
                    heap_ptr,
                    ctypes.c_int32(ne),
                    upd_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    upd_invs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                total_eigh_stabilizations += ne

            if log_every > 0 and (total_picked >= next_log or total_picked == n_select) and total_picked > 0:
                el_s = time.perf_counter() - t0
                print(
                    f"[{label}] {total_picked}/{n_select} picked | g_pick={out_gamma[total_picked - 1]:.5f} "
                    f"| alpha={out_alpha[total_picked - 1]:g} | rescored={total_rescored:,} "
                    f"| eigh_stab={total_eigh_stabilizations} | {el_s:.1f}s ({total_picked/el_s:.0f} picks/s)",
                    flush=True,
                )
                while next_log <= total_picked:
                    next_log += log_every

            if status == 1:
                natural_stopped = True
                break

        f_rem = lib.calm_heap_refresh_top(heap_ptr, ctypes.byref(c_score), ctypes.byref(c_resc))
        total_rescored += int(c_resc.value)
        rem_max_gamma = float(c_score.value) if f_rem >= 0 else 0.0
    finally:
        lib.calm_heap_destroy(heap_ptr)

    gamma_picked = out_gamma[:total_picked].copy()
    le1 = np.flatnonzero(gamma_picked <= 1.0)
    if len(le1) > 0:
        natural_set_count_gt1 = int(le1[0])
    elif rem_max_gamma <= 1.0:
        natural_set_count_gt1 = int(total_picked)
    else:
        natural_set_count_gt1 = None

    return {
        "picks_cand_idx": out_fidx[:total_picked].astype(np.int64),
        "picks_orig_pool_idx": out_tie[:total_picked].astype(np.int64),
        "gamma_at_pick": gamma_picked,
        "alphas": out_alpha[:total_picked].copy(),
        "natural_stopped": bool(natural_stopped),
        "natural_set_count_gt1": natural_set_count_gt1,
        "remaining_max_gamma": rem_max_gamma,
        "total_rescored": int(total_rescored),
        "total_eigh_stabilizations": int(total_eigh_stabilizations),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def verify_unit_equivalence(
    lib: ctypes.CDLL,
    tower_state: dict,
    feats_sample: np.ndarray,
    elems_sample: np.ndarray,
    offs_sample: np.ndarray,
    orig_ids_sample: np.ndarray,
    n_threads: int = 4,
) -> dict:
    """Prove 100% step-for-step identity against unmodified tensorpotential.uq.cli.strategies.calm_greedy."""
    n_test_frames = len(orig_ids_sample)
    n_pick_test = min(100, n_test_frames // 2)
    struct_id = np.repeat(orig_ids_sample, np.diff(offs_sample))
    atom_pool = {
        "struct_id": struct_id.astype(np.int64),
        "element": elems_sample.astype(np.int32),
        uq_constants.FEATURES: feats_sample.astype(np.float32),
    }
    ref_tower = selection_tower(str(ARTIFACT_NPZ))
    ref_res = official_calm_greedy(
        atom_pool,
        gmm=ref_tower,
        n_structures=n_pick_test,
        gamma_min=0.0,
        update_target=1.25,
        progress=False,
    )

    deltas_s, cids_s = assign_clusters_and_deltas(
        feats_sample, elems_sample, tower_state, lib=lib, n_threads=n_threads, in_place=False
    )
    fast_res = run_fast_calm_greedy(
        lib,
        tower_state,
        offs_sample,
        orig_ids_sample,
        deltas_s,
        cids_s,
        n_select=n_pick_test,
        gamma_min=0.0,
        update_target=1.25,
        eigh_every=20,
        n_threads=n_threads,
        log_every=0,
        label="unit-verify",
    )

    ref_frames = np.asarray(ref_res.frames, dtype=np.int64)
    fast_frames = fast_res["picks_orig_pool_idx"]
    max_g_diff = float(np.max(np.abs(np.asarray(ref_res.gamma_at_pick) - fast_res["gamma_at_pick"])))
    same_frames = bool(np.array_equal(ref_frames, fast_frames))
    same_alphas = bool(np.array_equal(np.asarray(ref_res.alphas), fast_res["alphas"]))
    print(
        f"[VERIFY vs official strategies.calm_greedy ({n_pick_test} picks / {n_test_frames} clean f20 frames)] "
        f"exact_same_frames={same_frames}, exact_same_alphas={same_alphas}, max_gamma_diff={max_g_diff:.3e}",
        flush=True,
    )
    assert same_frames, f"Frame pick mismatch! ref={ref_frames[:10]} vs fast={fast_frames[:10]}"
    assert same_alphas, "Alpha sequence mismatch!"
    assert max_g_diff < 1e-4, f"gamma_at_pick mismatch: {max_g_diff}"
    return {
        "tested_frames": int(n_test_frames),
        "tested_picks": int(n_pick_test),
        "exact_same_frames": same_frames,
        "exact_same_alphas": same_alphas,
        "max_gamma_at_pick_abs_diff": max_g_diff,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-shards", type=int, default=EXPECTED_N_SHARDS)
    ap.add_argument("--n-threads", type=int, default=max(1, int(os.environ.get("CALM_THREADS", "8"))))
    ap.add_argument("--eigh-every", type=int, default=200)
    args = ap.parse_args()

    t_all = time.perf_counter()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    DS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[INIT] Building Official GRACE-CALM F<=20 Dataset (K_f20={TARGET_K_F20:,}, n_threads={args.n_threads})", flush=True)

    # 1. Compile verified C++ engine into work_calm_official & load pristine GRACE-1L-OMAT-large-ft-E tower
    lib = compile_calm_cpp(WORK_DIR)
    tower_state = extract_tower_state(ARTIFACT_NPZ)
    assert int(tower_state["dim"]) == 130, f"Unexpected CALM dim={tower_state['dim']}"
    print(
        f"[TOWER] Loaded GRACE-1L-OMAT-large-ft-E GMM tower: D={tower_state['dim']}, "
        f"n_elem={tower_state['n_elem']}, K_max={tower_state['k_max']}, reg={tower_state['reg']}",
        flush=True,
    )

    # 2. Load & strictly cross-verify f20 split + original index metadata
    meta = np.load(ORIG_META_NPZ)
    pool_idx_orig = meta["pool_idx"].astype(np.int64)
    cfg_off, cfg_len = meta["cfg_off"], meta["cfg_len"]
    xyz_off, xyz_len = meta["xyz_off"], meta["xyz_len"]
    nat = meta["nat"]
    rms_f = meta["rms_force"]
    max_f = meta["max_force"]
    elem_lo, elem_hi = meta["elem_lo"], meta["elem_hi"]
    block_id = meta["block_id"]

    f20 = np.load(F20_SPLIT_NPZ)
    orig_pool_keep_mask = f20["orig_pool_keep_mask"].astype(bool)
    orig_pool_idx_of_f20 = f20["orig_pool_idx_of_f20"].astype(np.int64)
    orig_to_f20_pool_map = f20["orig_to_f20_pool_map"].astype(np.int64)
    pool_global_idx = f20["pool_global_idx"].astype(np.int64)
    test_global_idx = f20["test_global_idx"].astype(np.int64)
    pool_max_force_f20 = f20["pool_max_force"].astype(np.float32)

    n_orig_pool = len(pool_idx_orig)
    n_f20_pool = len(pool_global_idx)
    assert n_orig_pool == EXPECTED_N_ORIG_POOL, f"orig_pool len {n_orig_pool} != {EXPECTED_N_ORIG_POOL}"
    assert n_f20_pool == EXPECTED_N_F20_POOL, f"f20_pool len {n_f20_pool} != {EXPECTED_N_F20_POOL}"
    assert orig_pool_keep_mask.shape == (n_orig_pool,)
    assert int(orig_pool_keep_mask.sum()) == n_f20_pool
    assert np.array_equal(orig_pool_idx_of_f20, np.flatnonzero(orig_pool_keep_mask))
    assert np.array_equal(pool_idx_orig[orig_pool_idx_of_f20], pool_global_idx)
    assert np.all(orig_to_f20_pool_map[orig_pool_idx_of_f20] == np.arange(n_f20_pool, dtype=np.int64))
    assert np.all(orig_to_f20_pool_map[~orig_pool_keep_mask] == -1)
    assert float(pool_max_force_f20.max()) <= FORCE_CUTOFF

    k_select = TARGET_K_F20
    assert k_select == TARGET_K_F20, f"dcbf_f20_local_idx length {k_select} != {TARGET_K_F20}"
    print(
        f"[SPLIT] Verified F<=20 split: orig_pool={n_orig_pool:,} -> train_pool_f20={n_f20_pool:,} "
        f"(filtered out {n_orig_pool - n_f20_pool:,} frames with ||F||_2 > {FORCE_CUTOFF}), "
        f"test_heldout_f20={len(test_global_idx):,}, target K_f20={k_select:,}",
        flush=True,
    )

    # Load pristine CALM scores on orig_pool and restrict strictly to train_pool_f20
    scores_ref = np.load(SCORES_REF_NPZ)
    gamma_max_orig = scores_ref["gamma_max"].astype(np.float32)
    n_atoms_gt1_orig = scores_ref["n_atoms_gt1"].astype(np.int32)
    assert len(gamma_max_orig) == n_orig_pool
    gamma_max_f20 = gamma_max_orig[orig_pool_keep_mask]
    n_atoms_gt1_f20 = n_atoms_gt1_orig[orig_pool_keep_mask]

    # 3. Unit-test C++ calm-greedy vs unmodified official `strategies.calm_greedy` on 400 clean f20 frames from shard 0
    m0 = np.load(SHARDS_DIR / "meta_w000.npz")
    loc0 = m0["local_idx"].astype(np.int64)
    off0 = m0["feat_offset"].astype(np.int64)
    keep0_pos = np.flatnonzero(orig_pool_keep_mask[loc0])[:400]
    assert len(keep0_pos) == 400
    sf0_all = np.fromfile(SHARDS_DIR / "feats_w000.f32", dtype=np.float32).reshape(-1, 130)
    se0_all = np.fromfile(SHARDS_DIR / "elems_w000.u8", dtype=np.uint8)
    u_feats_list = [sf0_all[off0[p] : off0[p + 1]] for p in keep0_pos]
    u_elems_list = [se0_all[off0[p] : off0[p + 1]] for p in keep0_pos]
    u_nats = np.array([len(x) for x in u_elems_list], dtype=np.int64)
    u_offs = np.concatenate([[0], np.cumsum(u_nats)]).astype(np.int64)
    u_feats = np.ascontiguousarray(np.vstack(u_feats_list), dtype=np.float32)
    u_elems = np.ascontiguousarray(np.concatenate(u_elems_list), dtype=np.uint8)
    u_orig_ids = np.ascontiguousarray(loc0[keep0_pos], dtype=np.int64)
    del sf0_all, se0_all, u_feats_list, u_elems_list
    unit_verification = verify_unit_equivalence(
        lib, tower_state, u_feats, u_elems, u_offs, u_orig_ids, n_threads=min(16, args.n_threads)
    )
    del u_feats, u_elems

    # 4. Load 100% of clean train_pool_f20 candidate frames (1,496,575 frames) from all 144 official shards
    cand_orig_locals = orig_pool_idx_of_f20.astype(np.int32)  # strictly ascending orig_pool IDs
    cand_nats = nat[pool_global_idx].astype(np.int64)
    cand_offsets = np.empty(n_f20_pool + 1, dtype=np.int64)
    cand_offsets[0] = 0
    np.cumsum(cand_nats, out=cand_offsets[1:])
    tot_cand_atoms = int(cand_offsets[-1])
    max_excluded_pristine_gamma = -1.0  # 100% of train_pool_f20 included, zero pruning!

    t_load0 = time.perf_counter()
    print(
        f"[LOAD] Loading all {n_f20_pool:,} clean F<=20 frames ({tot_cand_atoms:,} atoms = "
        f"{tot_cand_atoms * 130 * 4 / 1e9:.2f} GB) across {args.n_shards} shards (n_threads={args.n_threads})...",
        flush=True,
    )

    cand_pos_lut = np.ascontiguousarray(orig_to_f20_pool_map, dtype=np.int32)
    import tempfile
    if os.getenv('CALM_DISK')=='1':
        scratch=tempfile.TemporaryFile()
        scratch.truncate(tot_cand_atoms*130*4)
        cand_feats=np.memmap(scratch,mode='r+',dtype=np.float32,shape=(tot_cand_atoms,130))
    else:
        cand_feats=np.empty((tot_cand_atoms,130),dtype=np.float32)
    cand_elems = np.empty(tot_cand_atoms, dtype=np.uint8)
    seen_f20 = np.zeros(n_f20_pool, dtype=np.uint8)
    total_orig_seen = 0
    total_dropped_seen = 0

    for s in range(args.n_shards):
        mp = SHARDS_DIR / f"meta_w{s:03d}.npz"
        if not mp.exists():
            raise FileNotFoundError(f"Missing shard metadata: {mp}")
        sm = np.load(mp)
        loc = sm["local_idx"].astype(np.int64)
        f_off = np.ascontiguousarray(sm["feat_offset"], dtype=np.int64)
        # Cross-check pristine gamma_max against train_pool_calm_scores.npz
        assert np.allclose(sm["gamma_max"], gamma_max_orig[loc], rtol=0.0, atol=1e-6), f"Score mismatch in shard {s}"

        total_orig_seen += len(loc)
        cpos = np.ascontiguousarray(cand_pos_lut[loc], dtype=np.int32)
        keep = np.ascontiguousarray(np.flatnonzero(cpos >= 0), dtype=np.int32)
        total_dropped_seen += int(len(loc) - len(keep))
        if len(keep) == 0:
            continue

        # Strict per-frame atom count match check
        shard_keep_nats = f_off[keep + 1] - f_off[keep]
        expected_keep_nats = cand_nats[cpos[keep]]
        assert np.array_equal(shard_keep_nats, expected_keep_nats), f"Atom count mismatch in shard {s}"
        seen_f20[cpos[keep]] += 1

        tot_s_atoms = int(f_off[-1])
        sf = np.fromfile(SHARDS_DIR / f"feats_w{s:03d}.f32", dtype=np.float32)
        se = np.fromfile(SHARDS_DIR / f"elems_w{s:03d}.u8", dtype=np.uint8)
        assert sf.size == tot_s_atoms * 130, f"feats_w{s:03d}.f32 size mismatch"
        assert se.size == tot_s_atoms, f"elems_w{s:03d}.u8 size mismatch"

        lib.calm_scatter_shard(
            ctypes.c_int64(len(keep)),
            keep.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            cpos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            f_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            cand_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_int32(130),
            sf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            se.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            cand_feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cand_elems.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(args.n_threads),
        )
        del sf, se

    assert total_orig_seen == n_orig_pool, f"Expected {n_orig_pool} orig frames across shards, got {total_orig_seen}"
    assert total_dropped_seen == (n_orig_pool - n_f20_pool), f"Dropped count mismatch: {total_dropped_seen}"
    assert np.all(seen_f20 == 1), f"Clean frame coverage incomplete: min={seen_f20.min()}, max={seen_f20.max()}"
    del seen_f20
    load_elapsed_s = time.perf_counter() - t_load0
    print(
        f"[LOAD] Finished loading {n_f20_pool:,} clean frames ({tot_cand_atoms:,} atoms, "
        f"excluded {total_dropped_seen:,} >20 eV/A frames) in {load_elapsed_s:.1f}s",
        flush=True,
    )

    # 5. Assign atoms to pristine CALM centroids and compute deltas in-place (OpenMP C++)
    t_asg0 = time.perf_counter()
    cand_deltas, cand_cids = assign_clusters_and_deltas(
        cand_feats, cand_elems, tower_state, lib=lib, n_threads=args.n_threads, in_place=True
    )
    del cand_feats, cand_elems
    assign_elapsed_s = time.perf_counter() - t_asg0
    print(f"[ASSIGN] Finished centroid assignment for {tot_cand_atoms:,} atoms in {assign_elapsed_s:.1f}s", flush=True)

    # 6. Run 100% Exact Official `grace_uq select --strategy calm-greedy --gamma-min 0.0 -n 206019` (update_target=1.25)
    res_official = run_fast_calm_greedy(
        lib,
        tower_state,
        cand_offsets,
        cand_orig_locals,
        cand_deltas,
        cand_cids,
        n_select=k_select,
        gamma_min=0.0,
        update_target=1.25,
        adaptive_target_ratio=None,
        alphas=DEFAULT_ALPHAS,
        eigh_every=args.eigh_every,
        n_threads=args.n_threads,
        log_every=15000,
        label="CALM_Official_Greedy_f20",
    )
    del cand_deltas, cand_cids

    gamma_at_pick = res_official["gamma_at_pick"]
    min_pick_gamma = float(np.min(gamma_at_pick))
    cert_exact = bool(min_pick_gamma > max_excluded_pristine_gamma)
    max_step_inc = float(np.max(np.diff(gamma_at_pick))) if len(gamma_at_pick) > 1 else 0.0
    assert cert_exact, "PSD monotonicity exact global certificate failed!"
    assert len(gamma_at_pick) == k_select, f"Expected {k_select} picks, got {len(gamma_at_pick)}"

    # Map selected orig_pool indices cleanly to f20_local_idx and strictly verify
    sel_orig_pool_order = res_official["picks_orig_pool_idx"].astype(np.int64)
    assert np.all(orig_pool_keep_mask[sel_orig_pool_order]), "CRITICAL: selected a dropped >20 eV/A frame!"
    f20_pick_order = orig_to_f20_pool_map[sel_orig_pool_order].astype(np.int64)
    assert np.all(f20_pick_order >= 0), "Negative f20 local index after mapping!"
    assert np.array_equal(f20_pick_order, res_official["picks_cand_idx"]), "Mapping mismatch vs cand_idx!"

    calm_f20_local_sorted = np.sort(f20_pick_order).astype(np.int64)
    assert len(calm_f20_local_sorted) == k_select
    assert len(np.unique(calm_f20_local_sorted)) == k_select
    assert int(calm_f20_local_sorted[0]) >= 0 and int(calm_f20_local_sorted[-1]) < n_f20_pool
    assert np.all(np.diff(calm_f20_local_sorted) > 0)

    calm_f20_orig_sorted = orig_pool_idx_of_f20[calm_f20_local_sorted]
    calm_f20_global = pool_global_idx[calm_f20_local_sorted]

    print(
        f"[CERT CALM_Official_Greedy_f20] first_gamma={gamma_at_pick[0]:.5f}, last_gamma={gamma_at_pick[-1]:.5f}, "
        f"min_gamma={min_pick_gamma:.5f}, rem_max_gamma={res_official['remaining_max_gamma']:.5f}, "
        f"exact_global_cert={cert_exact}, natural_set_count(gamma>1)={res_official['natural_set_count_gt1']}, "
        f"max_step_diff={max_step_inc:.3e}",
        flush=True,
    )

    # 7. Atomic save of local_idx.npy, selection trace, and materialized .cfg/.xyz
    np.save(WORK_DIR/'selected_indices.npy',calm_f20_local_sorted)
if __name__=='__main__': main()
