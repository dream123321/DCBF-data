#!/usr/bin/env python3
"""Official skmatter FPS on M3GNet 128-D embeddings."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def resolve(value: str) -> Path:
    return Path(os.path.normpath(HERE / value))


import ctypes, subprocess, time
CPP_EXACT_FPS = r"""
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <cstdio>
#include <algorithm>
#include <omp.h>

extern "C" void exact_fps_split4_compact(
    const double* X_in,
    int64_t N,
    int64_t D,
    int64_t K,
    int64_t start_idx,
    int nthreads,
    int use_voronoi,
    int64_t* out_sel,
    double* out_min_d2,
    uint64_t* out_stats  // [0]=total_checks, [1]=vor_skip, [2]=x4_skip, [3]=x12_skip, [4]=tail_partial_skip, [5]=full_tail_done
) {
    const int64_t D_TAIL = (D > 12) ? (D - 12) : 0;
    const int64_t DP_TAIL = ((D_TAIL + 15) / 16) * 16;
    const int64_t DP_ALL = std::max<int64_t>(12, ((D + 15) / 16) * 16);

    std::vector<double> cur_all(DP_ALL, 0.0);
    double cur4[4] = {0.0, 0.0, 0.0, 0.0};
    double cur_mid[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::vector<double> cur_tail(std::max<int64_t>(1, DP_TAIL), 0.0);

    std::vector<double> sel_X(K * DP_ALL, 0.0);
    std::vector<double> dSL(K, 0.0);

    std::vector<int64_t> best_idx_per_t(nthreads, -1);
    std::vector<double> best_val_per_t(nthreads, -1.0);
    int64_t chosen_global = start_idx;

    std::memcpy(cur_all.data(), &X_in[start_idx * D], (size_t)D * sizeof(double));
    std::memcpy(&sel_X[0], cur_all.data(), (size_t)DP_ALL * sizeof(double));
    for (int64_t d = 0; d < 4; ++d) cur4[d] = cur_all[d];
    for (int64_t d = 0; d < 8; ++d) cur_mid[d] = cur_all[4 + d];
    if (D_TAIL > 0) {
        std::memcpy(cur_tail.data(), &cur_all[12], (size_t)D_TAIL * sizeof(double));
    }
    out_sel[0] = start_idx;
    out_min_d2[0] = INFINITY;

    uint64_t g_total_checks = 0, g_vor_skip = 0, g_x4_skip = 0, g_x12_skip = 0, g_tail_skip = 0, g_full_done = 0;
    const double t0_omp = omp_get_wtime();

    #pragma omp parallel num_threads(nthreads) reduction(+:g_total_checks,g_vor_skip,g_x4_skip,g_x12_skip,g_tail_skip,g_full_done)
    {
        int tid = omp_get_thread_num();
        int64_t chunk = (N + nthreads - 1) / nthreads;
        int64_t s0 = tid * chunk;
        int64_t s1 = std::min<int64_t>(s0 + chunk, N);
        int64_t m_loc = (s1 > s0) ? (s1 - s0) : 0;

        std::vector<double> loc_X4((size_t)m_loc * 4, 0.0);
        std::vector<double> loc_Xmid((size_t)m_loc * 8, 0.0);
        std::vector<double> loc_Xtail((size_t)m_loc * std::max<int64_t>(1, DP_TAIL), 0.0);
        std::vector<double> loc_d2((size_t)m_loc, 1e300);
        std::vector<int32_t> loc_id((size_t)m_loc, 0);
        std::vector<int32_t> loc_vcell((size_t)m_loc, -1);

        int64_t active = 0;
        for (int64_t i = s0; i < s1; ++i) {
            if (i == start_idx) continue;
            loc_id[active] = (int32_t)i;
            const double* row = &X_in[i * D];
            for (int64_t d = 0; d < 4 && d < D; ++d) loc_X4[active * 4 + d] = row[d];
            for (int64_t d = 4; d < 12 && d < D; ++d) loc_Xmid[active * 8 + (d - 4)] = row[d];
            if (D_TAIL > 0) {
                std::memcpy(&loc_Xtail[active * DP_TAIL], &row[12], (size_t)D_TAIL * sizeof(double));
            }
            active++;
        }

        for (int64_t step = 1; step < K; ++step) {
            if (use_voronoi && step >= 2) {
                const int64_t n_prev = step - 1;
                const double* ca = cur_all.data();
                #pragma omp for schedule(static)
                for (int64_t s = 0; s < n_prev; ++s) {
                    const double* sx = &sel_X[s * DP_ALL];
                    double d2 = 0.0;
                    #pragma omp simd reduction(+:d2)
                    for (int64_t d = 0; d < DP_ALL; ++d) {
                        double diff = sx[d] - ca[d];
                        d2 += diff * diff;
                    }
                    // Conservative 0.249999999 < 0.25 factor guarantees zero FP triangle-inequality error
                    dSL[s] = 0.249999999 * d2;
                }
                // Implicit barrier at end of omp for
            }

            const double c0 = cur4[0], c1 = cur4[1], c2 = cur4[2], c3 = cur4[3];
            const double cm0 = cur_mid[0], cm1 = cur_mid[1], cm2 = cur_mid[2], cm3 = cur_mid[3];
            const double cm4 = cur_mid[4], cm5 = cur_mid[5], cm6 = cur_mid[6], cm7 = cur_mid[7];
            const double* ct = cur_tail.data();
            const double* dsl_ptr = dSL.data();
            const bool do_vor = (use_voronoi != 0) && (step >= 2);
            const int32_t new_vcell = (int32_t)(step - 1);

            double b_val = -1.0;
            int64_t b_pos = -1;
            int64_t b_gid = -1;

            g_total_checks += (uint64_t)active;

            for (int64_t j = 0; j < active; ++j) {
                double md = loc_d2[j];
                if (do_vor && dsl_ptr[loc_vcell[j]] >= md) {
                    g_vor_skip++;
                } else {
                    const double* x4 = &loc_X4[j * 4];
                    double d0 = x4[0] - c0;
                    double d1 = x4[1] - c1;
                    double p = d0 * d0 + d1 * d1;
                    if (p < md) {
                        double d2_ = x4[2] - c2;
                        double d3 = x4[3] - c3;
                        p += d2_ * d2_ + d3 * d3;
                        if (p < md) {
                            const double* xm = &loc_Xmid[j * 8];
                            double m0 = xm[0] - cm0, m1 = xm[1] - cm1;
                            double m2 = xm[2] - cm2, m3 = xm[3] - cm3;
                            p += m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3;
                            if (p < md) {
                                double m4 = xm[4] - cm4, m5 = xm[5] - cm5;
                                double m6 = xm[6] - cm6, m7 = xm[7] - cm7;
                                p += m4 * m4 + m5 * m5 + m6 * m6 + m7 * m7;
                                if (p < md) {
                                    bool pruned_tail = false;
                                    if (DP_TAIL > 0) {
                                        const double* xt = &loc_Xtail[j * DP_TAIL];
                                        for (int64_t b = 0; b < DP_TAIL; b += 16) {
                                            double s = 0.0;
                                            #pragma omp simd reduction(+:s)
                                            for (int64_t d = 0; d < 16; ++d) {
                                                double diff = xt[b + d] - ct[b + d];
                                                s += diff * diff;
                                            }
                                            p += s;
                                            if (p >= md) {
                                                pruned_tail = true;
                                                break;
                                            }
                                        }
                                    }
                                    if (pruned_tail) {
                                        g_tail_skip++;
                                    } else {
                                        g_full_done++;
                                        if (p < md) {
                                            md = p;
                                            loc_d2[j] = md;
                                            loc_vcell[j] = new_vcell;
                                        }
                                    }
                                } else {
                                    g_x12_skip++;
                                }
                            } else {
                                g_x12_skip++;
                            }
                        } else {
                            g_x4_skip++;
                        }
                    } else {
                        g_x4_skip++;
                    }
                }
                int64_t gid = (int64_t)loc_id[j];
                if (md > b_val || (md == b_val && (b_gid < 0 || gid < b_gid))) {
                    b_val = md;
                    b_pos = j;
                    b_gid = gid;
                }
            }

            best_val_per_t[tid] = b_val;
            best_idx_per_t[tid] = b_gid;

            #pragma omp barrier

            #pragma omp single
            {
                double g_val = -1.0;
                int64_t g_id = -1;
                for (int t = 0; t < nthreads; ++t) {
                    double v = best_val_per_t[t];
                    int64_t id = best_idx_per_t[t];
                    if (id >= 0 && (v > g_val || (v == g_val && (g_id < 0 || id < g_id)))) {
                        g_val = v;
                        g_id = id;
                    }
                }
                chosen_global = g_id;
                out_sel[step] = g_id;
                out_min_d2[step] = g_val;
                std::fill(cur_all.begin(), cur_all.end(), 0.0);
                std::memcpy(cur_all.data(), &X_in[g_id * D], (size_t)D * sizeof(double));
                std::memcpy(&sel_X[step * DP_ALL], cur_all.data(), (size_t)DP_ALL * sizeof(double));
                for (int64_t d = 0; d < 4; ++d) cur4[d] = cur_all[d];
                for (int64_t d = 0; d < 8; ++d) cur_mid[d] = cur_all[4 + d];
                if (D_TAIL > 0) {
                    std::fill(cur_tail.begin(), cur_tail.end(), 0.0);
                    std::memcpy(cur_tail.data(), &cur_all[12], (size_t)D_TAIL * sizeof(double));
                }
                if (K >= 10000 && (step % 10000 == 0 || step == K - 1)) {
                    double dt = omp_get_wtime() - t0_omp;
                    std::printf("[FPS] step %lld / %lld | min_d2=%.6f | elapsed=%.1fs\n",
                                (long long)step, (long long)K, g_val, dt);
                    std::fflush(stdout);
                }
            }
            // Implicit barrier at end of omp single

            if (chosen_global >= s0 && chosen_global < s1 && b_gid == chosen_global && b_pos >= 0) {
                int64_t last = active - 1;
                if (b_pos != last) {
                    loc_id[b_pos] = loc_id[last];
                    loc_d2[b_pos] = loc_d2[last];
                    loc_vcell[b_pos] = loc_vcell[last];
                    std::memcpy(&loc_X4[b_pos * 4], &loc_X4[last * 4], 4 * sizeof(double));
                    std::memcpy(&loc_Xmid[b_pos * 8], &loc_Xmid[last * 8], 8 * sizeof(double));
                    if (DP_TAIL > 0) {
                        std::memcpy(&loc_Xtail[b_pos * DP_TAIL], &loc_Xtail[last * DP_TAIL], (size_t)DP_TAIL * sizeof(double));
                    }
                }
                active--;
            }
            #pragma omp barrier
        }
    }

    if (out_stats != nullptr) {
        out_stats[0] = g_total_checks;
        out_stats[1] = g_vor_skip;
        out_stats[2] = g_x4_skip;
        out_stats[3] = g_x12_skip;
        out_stats[4] = g_tail_skip;
        out_stats[5] = g_full_done;
    }
}
"""


def compile_fps_kernel(work_dir: Path) -> ctypes.CDLL:
    cpp_path = work_dir / "exact_fps_split4_f64.cpp"
    so_path = work_dir / "libexact_fps_split4_f64.so"
    cpp_path.write_text(CPP_EXACT_FPS, encoding="utf-8")
    subprocess.run(
        ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.exact_fps_split4_compact.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.exact_fps_split4_compact.restype = None
    return lib


def call_exact_fps(
    lib: ctypes.CDLL,
    X_rot: np.ndarray,
    k: int,
    start_idx: int,
    nthreads: int,
    use_voronoi: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    X_c = np.ascontiguousarray(X_rot, dtype=np.float64)
    n, d = X_c.shape
    out_sel = np.empty(k, dtype=np.int64)
    out_d2 = np.empty(k, dtype=np.float64)
    out_stats = np.zeros(6, dtype=np.uint64)
    lib.exact_fps_split4_compact(
        X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int64(n),
        ctypes.c_int64(d),
        ctypes.c_int64(k),
        ctypes.c_int64(start_idx),
        ctypes.c_int(nthreads),
        ctypes.c_int(1 if use_voronoi else 0),
        out_sel.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_stats.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    stats = {
        "total_candidate_checks": int(out_stats[0]),
        "voronoi_skipped": int(out_stats[1]),
        "x4_skipped": int(out_stats[2]),
        "x12_skipped": int(out_stats[3]),
        "tail_partial_skipped": int(out_stats[4]),
        "full_tail_completed": int(out_stats[5]),
    }
    return out_sel, out_d2, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="params.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = json.loads((HERE / args.config).read_text(encoding="utf-8"))
    features_path = resolve(cfg["features_npy"])
    split_path = resolve(cfg["split_npz"])
    output_path = resolve(cfg["output"])
    print(json.dumps({
        "features": str(features_path.relative_to(HERE.parent)),
        "split": str(split_path.relative_to(HERE.parent)),
        "output": str(output_path.relative_to(HERE.parent)),
        "k": cfg["k"],
        "initialize": cfg["initialize"],
    }, ensure_ascii=False, indent=2))
    if args.dry_run:
        return

    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    features = np.load(features_path, mmap_mode="r")
    mask = np.load(split_path)[cfg["mask_key"]].astype(bool)
    matrix = np.asarray(features[mask], dtype=np.float64)
    if cfg["standardize_float64"]:
        matrix = StandardScaler().fit_transform(matrix)
    rot = PCA(n_components=128, svd_solver='covariance_eigh').fit_transform(matrix)
    output_path.parent.mkdir(exist_ok=True,parents=True)
    lib = compile_fps_kernel(output_path.parent)
    order, _, _ = call_exact_fps(lib, rot, cfg['k'], cfg['initialize'], nthreads=12)
    selected = np.unique(order)
    if len(selected) != int(cfg["k"]):
        raise RuntimeError(f"Expected {cfg['k']} frames, obtained {len(selected)}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, selected)
    print(f"saved {len(selected)} indices -> {output_path.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()

