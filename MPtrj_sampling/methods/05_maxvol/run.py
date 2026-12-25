import numpy as np
from pathlib import Path
import os, time, subprocess, ctypes
DATA_DIR=OLD_DATA=Path(__file__).resolve().parents[1]/'data'
STORE_DIR=DATA_DIR/'descriptor_store_f20'
WORK_DIR=DATA_DIR.parent/'output/maxvol'
K_TARGET=206019
CPP_MAXVOL_LAZY = r"""
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <omp.h>

static inline void sherman_morrison_16(double M_inv[256], const float* v_f) {
    double v[16];
    for (int i = 0; i < 16; ++i) v[i] = (double)v_f[i];
    double u[16];
    for (int i = 0; i < 16; ++i) {
        double s = 0.0;
        const double* row = &M_inv[i * 16];
        for (int j = 0; j < 16; ++j) s += row[j] * v[j];
        u[i] = s;
    }
    double denom = 1.0;
    for (int i = 0; i < 16; ++i) denom += v[i] * u[i];
    double inv_d = 1.0 / denom;
    for (int i = 0; i < 16; ++i) {
        double ui = u[i] * inv_d;
        double* row = &M_inv[i * 16];
        for (int j = 0; j < 16; ++j) {
            row[j] -= ui * u[j];
        }
    }
}

static inline double quad_grade_16(const double M_inv[256], const float* v_f) {
    double v[16];
    for (int i = 0; i < 16; ++i) v[i] = (double)v_f[i];
    double g = 0.0;
    for (int i = 0; i < 16; ++i) {
        double s = 0.0;
        const double* row = &M_inv[i * 16];
        for (int j = 0; j < 16; ++j) s += row[j] * v[j];
        g += v[i] * s;
    }
    return g;
}

extern "C" void build_csr_from_species(
    int64_t n_pool,
    const int64_t* offsets,
    int64_t n_species,
    const int64_t* sp_counts,
    const int64_t* const* sp_fidx_ptrs,
    const float* const* sp_feat_ptrs,
    uint8_t* out_sp,
    float* out_feat
) {
    std::vector<int64_t> cursor(n_pool);
    std::memcpy(cursor.data(), offsets, n_pool * sizeof(int64_t));
    for (int64_t s = 0; s < n_species; ++s) {
        int64_t cnt = sp_counts[s];
        const int64_t* fidx = sp_fidx_ptrs[s];
        const float* feat = sp_feat_ptrs[s];
        for (int64_t r = 0; r < cnt; ++r) {
            int64_t f = fidx[r];
            int64_t pos = cursor[f]++;
            out_sp[pos] = (uint8_t)s;
            std::memcpy(&out_feat[pos * 16], &feat[r * 16], 16 * sizeof(float));
        }
    }
}

extern "C" void exact_lazy_dopt_maxvol(
    int64_t n_pool,
    int64_t k_target,
    const int64_t* offsets,
    const uint8_t* atom_sp,
    const float* atom_feat,
    int64_t n_seed,
    const int64_t* seed_frames,
    double reg_lambda,
    int64_t* out_selected
) {
    double M_inv[84][256];
    for (int s = 0; s < 84; ++s) {
        std::memset(M_inv[s], 0, 256 * sizeof(double));
        for (int d = 0; d < 16; ++d) M_inv[s][d * 16 + d] = 1.0 / reg_lambda;
    }

    std::vector<uint8_t> chosen(n_pool, 0);
    int64_t sel_cnt = 0;
    for (int64_t idx = 0; idx < n_seed && sel_cnt < k_target; ++idx) {
        int64_t f = seed_frames[idx];
        if (chosen[f]) continue;
        chosen[f] = 1;
        out_selected[sel_cnt++] = f;
        for (int64_t a = offsets[f]; a < offsets[f + 1]; ++a) {
            sherman_morrison_16(M_inv[atom_sp[a]], &atom_feat[a * 16]);
        }
    }

    struct Node {
        double score;
        int64_t f;
        bool operator<(const Node& o) const {
            if (score != o.score) return score < o.score;
            return f > o.f;
        }
    };

    std::vector<double> init_scores(n_pool, -1.0);
    #pragma omp parallel for schedule(dynamic, 4096)
    for (int64_t f = 0; f < n_pool; ++f) {
        if (chosen[f]) continue;
        double mx = 0.0;
        for (int64_t a = offsets[f]; a < offsets[f + 1]; ++a) {
            double g = quad_grade_16(M_inv[atom_sp[a]], &atom_feat[a * 16]);
            if (g > mx) mx = g;
        }
        init_scores[f] = mx;
    }

    std::vector<Node> heap;
    heap.reserve(n_pool - sel_cnt);
    for (int64_t f = 0; f < n_pool; ++f) {
        if (!chosen[f]) heap.push_back({init_scores[f], f});
    }
    std::make_heap(heap.begin(), heap.end());

    int64_t reevals = 0;
    while (sel_cnt < k_target && !heap.empty()) {
        std::pop_heap(heap.begin(), heap.end());
        Node top = heap.back();
        heap.pop_back();

        int64_t f = top.f;
        double mx = 0.0;
        for (int64_t a = offsets[f]; a < offsets[f + 1]; ++a) {
            double g = quad_grade_16(M_inv[atom_sp[a]], &atom_feat[a * 16]);
            if (g > mx) mx = g;
        }
        reevals++;

        if (heap.empty() || mx >= heap.front().score) {
            chosen[f] = 1;
            out_selected[sel_cnt++] = f;
            for (int64_t a = offsets[f]; a < offsets[f + 1]; ++a) {
                sherman_morrison_16(M_inv[atom_sp[a]], &atom_feat[a * 16]);
            }
            if (sel_cnt % 25000 == 0 || sel_cnt == k_target) {
                std::printf("[MaxVol] Selected %lld / %lld frames (grade=%.6f, reevals=%lld)\n",
                            (long long)sel_cnt, (long long)k_target, mx, (long long)reevals);
                std::fflush(stdout);
            }
        } else {
            heap.push_back({mx, f});
            std::push_heap(heap.begin(), heap.end());
        }
    }
}
"""


def exact_maxvol_1d_pivots(V: np.ndarray, tol: float = 1.001, max_swaps: int = 300) -> np.ndarray:
    """Exact Podryabinkin-Shapeev MaxVol swap algorithm on an (N, r) full-column-rank matrix."""
    N, _d = V.shape
    G = V.T @ V
    eigvals, eigvecs = np.linalg.eigh(G)
    keep = eigvals > max(eigvals.max() * 1e-12, 1e-12)
    U_proj = V @ eigvecs[:, keep] / np.sqrt(eigvals[keep])[None, :]
    r = U_proj.shape[1]
    if N <= r:
        return np.arange(N, dtype=np.int64)

    pivots = np.empty(r, dtype=np.int64)
    R_res = U_proj.copy()
    chosen = np.zeros(N, dtype=bool)
    for k in range(r):
        norms = np.einsum("ij,ij->i", R_res, R_res)
        norms[chosen] = -1.0
        p = int(np.argmax(norms))
        pivots[k] = p
        chosen[p] = True
        v = R_res[p].copy()
        nv = np.linalg.norm(v)
        if nv > 1e-12:
            v /= nv
            R_res -= np.outer(R_res @ v, v)

    A = U_proj[pivots]
    C = np.linalg.solve(A.T, U_proj.T).T

    for _ in range(max_swaps):
        flat_idx = int(np.argmax(np.abs(C)))
        row_i, col_j = divmod(flat_idx, r)
        val = C[row_i, col_j]
        if abs(val) <= tol:
            break
        pivots[col_j] = row_i
        c_col = C[:, col_j].copy()
        c_row = C[row_i, :].copy()
        c_row[col_j] -= 1.0
        C -= np.outer(c_col / val, c_row)
        C[:, col_j] = c_col / val

    return pivots



def main():
    WORK_DIR.mkdir(exist_ok=True,parents=True)
    cpp_path = WORK_DIR / "fast_maxvol_lazy.cpp"
    so_path = WORK_DIR / "libfast_maxvol_lazy.so"
    cpp_path.write_text(CPP_MAXVOL_LAZY, encoding="utf-8")
    subprocess.run(
        ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))

    meta = np.load(OLD_DATA / "index_and_split.npz")
    cfg_off, cfg_len = meta["cfg_off"], meta["cfg_len"]
    xyz_off, xyz_len = meta["xyz_off"], meta["xyz_len"]
    nat = meta["nat"]

    f20 = np.load(DATA_DIR / "f20_split_index.npz")
    pool_global_idx = np.asarray(f20["pool_global_idx"], dtype=np.int64)
    n_pool = len(pool_global_idx)
    assert n_pool == 1496575, f"Expected train_pool_f20=1496575, got {n_pool}"

    nat_pool = nat[pool_global_idx].astype(np.int64)
    assert int(nat_pool.min()) >= 1, "Zero-atom structure detected!"
    expected_atoms = int(nat_pool.sum())
    assert expected_atoms == 46572946, f"Expected 46572946 atoms, got {expected_atoms}"

    sp_fidx_list = []
    sp_feat_list = []
    counts = []
    seed_frames_set: set[int] = set()
    atom_counts_check = np.zeros(n_pool, dtype=np.int64)

    print(
        f"[MaxVol] Running Round-0 exact MaxVol simplex search across all 84 species "
        f"(store={STORE_DIR}, expected_atoms={expected_atoms}, OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')})...",
        flush=True,
    )
    t_r0 = time.time()
    for el in range(84):
        fidx = np.fromfile(STORE_DIR / f"indices_{el}.bin", dtype=np.int64)
        n_rows = len(fidx)
        assert n_rows > 0, f"Species {el} has 0 rows in descriptor_store_f20!"
        assert int(fidx.min()) >= 0 and int(fidx.max()) < n_pool, (
            f"Species {el} fidx out of range [0, {n_pool}): [{fidx.min()}, {fidx.max()}]"
        )
        two_path = STORE_DIR / f"two_{el}.bin"
        three_path = STORE_DIR / f"three_{el}.bin"
        assert two_path.stat().st_size == n_rows * 3 * 8, f"two_{el}.bin size mismatch"
        assert three_path.stat().st_size == n_rows * 12 * 8, f"three_{el}.bin size mismatch"

        two = np.fromfile(two_path, dtype=np.float64).reshape(n_rows, 3)
        three = np.fromfile(three_path, dtype=np.float64).reshape(n_rows, 12)
        raw = np.hstack([two, three])
        mean = raw.mean(axis=0)
        std = np.where(raw.std(axis=0) > 1e-12, raw.std(axis=0), 1.0)
        z = (raw - mean) / std
        V = np.empty((n_rows, 16), dtype=np.float64)
        V[:, 0] = 1.0
        V[:, 1:] = z

        piv_atoms = exact_maxvol_1d_pivots(V, tol=1.001, max_swaps=300)
        for p_a in piv_atoms:
            seed_frames_set.add(int(fidx[p_a]))

        atom_counts_check += np.bincount(fidx, minlength=n_pool)
        counts.append(n_rows)
        sp_fidx_list.append(np.ascontiguousarray(fidx, dtype=np.int64))
        sp_feat_list.append(np.ascontiguousarray(V, dtype=np.float32))

    r0_sec = time.time() - t_r0
    total_atoms = sum(counts)
    assert total_atoms == expected_atoms, f"Atom count mismatch: {total_atoms} vs {expected_atoms}"
    assert np.array_equal(atom_counts_check, nat_pool), "Per-frame atom count mismatch between descriptor_store_f20 and nat_pool!"

    seed_frames = np.asarray(sorted(seed_frames_set), dtype=np.int64)
    print(
        f"[MaxVol] Round-0 exact MaxVol simplex selected {len(seed_frames)} seed frames across 84 species "
        f"({total_atoms} atoms verified per-frame!) in {r0_sec:.1f}s",
        flush=True,
    )

    t_csr = time.time()
    offsets = np.zeros(n_pool + 1, dtype=np.int64)
    np.cumsum(nat_pool, out=offsets[1:])
    assert int(offsets[-1]) == total_atoms
    atom_sp = np.empty(total_atoms, dtype=np.uint8)
    atom_feat = np.empty((total_atoms, 16), dtype=np.float32)

    c_int64_p = ctypes.POINTER(ctypes.c_int64)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    fidx_ptrs = (c_int64_p * 84)(*[arr.ctypes.data_as(c_int64_p) for arr in sp_fidx_list])
    feat_ptrs = (c_float_p * 84)(*[arr.ctypes.data_as(c_float_p) for arr in sp_feat_list])
    sp_counts_arr = np.asarray(counts, dtype=np.int64)

    lib.build_csr_from_species(
        ctypes.c_int64(n_pool),
        offsets.ctypes.data_as(c_int64_p),
        ctypes.c_int64(84),
        sp_counts_arr.ctypes.data_as(c_int64_p),
        fidx_ptrs,
        feat_ptrs,
        atom_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        atom_feat.ctypes.data_as(c_float_p),
    )
    del sp_fidx_list, sp_feat_list
    csr_sec = time.time() - t_csr
    print(f"[MaxVol] Built contiguous CSR atom basis ({atom_feat.nbytes/1e9:.2f} GB) in {csr_sec:.1f}s", flush=True)

    out_sel = np.empty(K_TARGET, dtype=np.int64)
    t_lazy = time.time()
    lib.exact_lazy_dopt_maxvol(
        ctypes.c_int64(n_pool),
        ctypes.c_int64(K_TARGET),
        offsets.ctypes.data_as(c_int64_p),
        atom_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        atom_feat.ctypes.data_as(c_float_p),
        ctypes.c_int64(len(seed_frames)),
        seed_frames.ctypes.data_as(c_int64_p),
        ctypes.c_double(1e-3),
        out_sel.ctypes.data_as(c_int64_p),
    )
    lazy_sec = time.time() - t_lazy
    del atom_sp, atom_feat


    assert len(np.unique(out_sel)) == K_TARGET
    np.save(WORK_DIR/'selected_indices.npy',np.sort(out_sel))
if __name__=='__main__': main()
