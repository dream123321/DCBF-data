
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <omp.h>

struct HeapNode {
    double score;
    int32_t frame_idx;   // index into candidate frame table [0, n_frames)
    int32_t tie_id;      // global tie-break struct_id (smaller wins exact ties, matching Python heapq)
    int32_t best_atom;   // global atom index achieving score (-1 if empty)
    int32_t best_ver;    // cluster_ver[cids[best_atom]] when score was evaluated

    bool operator<(const HeapNode& o) const {
        if (score != o.score) return score < o.score; // max-heap: higher score on top
        return tie_id > o.tie_id;                     // smaller tie_id on top
    }
};

static inline bool cholesky_decomp(int n, const double* A, double* L) {
    std::memset(L, 0, (size_t)(n * n) * sizeof(double));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i * n + j];
            for (int k = 0; k < j; ++k) {
                sum -= L[i * n + k] * L[j * n + k];
            }
            if (i == j) {
                if (sum <= 1e-18) return false;
                L[i * n + i] = std::sqrt(sum);
            } else {
                L[i * n + j] = sum / L[j * n + j];
            }
        }
    }
    return true;
}

static inline void cholesky_solve_mat(int n, int m, const double* L, const double* B, double* X) {
    for (int i = 0; i < n; ++i) {
        const double inv_lii = 1.0 / L[i * n + i];
        double* xi = X + (int64_t)i * m;
        const double* bi = B + (int64_t)i * m;
        for (int c = 0; c < m; ++c) xi[c] = bi[c];
        for (int k = 0; k < i; ++k) {
            const double lik = L[i * n + k];
            const double* xk = X + (int64_t)k * m;
            for (int c = 0; c < m; ++c) xi[c] -= lik * xk[c];
        }
        for (int c = 0; c < m; ++c) xi[c] *= inv_lii;
    }
    for (int i = n - 1; i >= 0; --i) {
        const double inv_lii = 1.0 / L[i * n + i];
        double* xi = X + (int64_t)i * m;
        for (int k = i + 1; k < n; ++k) {
            const double lki = L[k * n + i];
            const double* xk = X + (int64_t)k * m;
            for (int c = 0; c < m; ++c) xi[c] -= lki * xk[c];
        }
        for (int c = 0; c < m; ++c) xi[c] *= inv_lii;
    }
}

struct CalmHeap {
    int64_t n_frames;
    int64_t n_atoms;
    int32_t dim;
    int32_t n_clusters;
    int32_t cur_ver;
    const int64_t* offsets;     // [n_frames + 1]
    const int32_t* tie_ids;     // [n_frames]
    const float* deltas;        // [n_atoms_total, dim]
    const int16_t* cids;        // [n_atoms_total]
    std::vector<double> inv_covs;       // [n_clusters * dim * dim]
    std::vector<double> covs_cur;       // [n_clusters * dim * dim]
    std::vector<double> thresholds;     // [n_clusters]
    std::vector<int32_t> cluster_ver;   // [n_clusters]
    std::vector<int32_t> woodbury_steps;// [n_clusters]
    std::vector<double> atom_gamma;     // [n_atoms]
    std::vector<int32_t> atom_ver;      // [n_atoms]
    std::vector<HeapNode> heap;

    inline double score_atom(int64_t a) const {
        const int32_t D = dim;
        const int32_t D2 = D * D;
        const int32_t cid = (int32_t)cids[a];
        const float* dl = deltas + a * D;
        const double* ic = inv_covs.data() + (int64_t)cid * D2;
        double q = 0.0;
        for (int32_t i = 0; i < D; ++i) {
            const double di = (double)dl[i];
            const double* row = ic + i * D;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int32_t j = 0; j < D; ++j) {
                s += row[j] * (double)dl[j];
            }
            q += di * s;
        }
        if (q < 0.0) q = 0.0;
        return std::sqrt(q + 1e-8) / thresholds[cid];
    }

    inline double rescore_frame(int32_t f, int32_t prev_best, int32_t& out_best_a, int32_t& out_best_v) {
        const int64_t st = offsets[f];
        const int64_t en = offsets[f + 1];
        if (st >= en) {
            out_best_a = -1;
            out_best_v = cur_ver;
            return 0.0;
        }
        double gmax = -1.0;
        int64_t best_a = st;
        if (prev_best >= st && prev_best < en) {
            const int32_t cid0 = (int32_t)cids[prev_best];
            const int32_t cv0 = cluster_ver[cid0];
            if (atom_ver[prev_best] != cv0) {
                atom_gamma[prev_best] = score_atom(prev_best);
                atom_ver[prev_best] = cv0;
            }
            gmax = atom_gamma[prev_best];
            best_a = prev_best;
        }
        for (int64_t a = st; a < en; ++a) {
            if (a == prev_best) continue;
            const int32_t cid = (int32_t)cids[a];
            const int32_t cv = cluster_ver[cid];
            if (atom_ver[a] == cv) {
                const double g = atom_gamma[a];
                if (g > gmax) {
                    gmax = g;
                    best_a = a;
                }
            } else {
                // PSD additive covariance updates only decrease atom gamma; 1e-9 guard handles fp roundoff safely
                if (atom_gamma[a] + 1e-9 <= gmax) {
                    continue;
                }
                const double g = score_atom(a);
                atom_gamma[a] = g;
                atom_ver[a] = cv;
                if (g > gmax) {
                    gmax = g;
                    best_a = a;
                }
            }
        }
        out_best_a = (int32_t)best_a;
        out_best_v = cluster_ver[cids[best_a]];
        return gmax;
    }
};

extern "C" {

void calm_scatter_shard(
    int64_t n_keep,
    const int32_t* keep_idx,
    const int32_t* cpos,
    const int64_t* f_off,
    const int64_t* cand_offsets,
    int32_t dim,
    const float* sf,
    const uint8_t* se,
    float* cand_feats,
    uint8_t* cand_elems,
    int32_t n_threads
) {
    #pragma omp parallel for num_threads(n_threads) schedule(static, 256)
    for (int64_t i = 0; i < n_keep; ++i) {
        const int32_t ki = keep_idx[i];
        const int32_t cp = cpos[ki];
        const int64_t src_a = f_off[ki];
        const int64_t src_b = f_off[ki + 1];
        const int64_t dst_a = cand_offsets[cp];
        const int64_t cnt = src_b - src_a;
        if (cnt > 0) {
            std::memcpy(cand_feats + dst_a * dim, sf + src_a * dim, (size_t)(cnt * dim) * sizeof(float));
            std::memcpy(cand_elems + dst_a, se + src_a, (size_t)cnt * sizeof(uint8_t));
        }
    }
}

void calm_assign_clusters(
    int64_t n_atoms,
    int32_t dim,
    int32_t k_max,
    const int32_t* n_k,
    const double* centroids,
    float* feats_inplace,
    const uint8_t* elems,
    int16_t* out_cids,
    int32_t n_threads
) {
    #pragma omp parallel for num_threads(n_threads) schedule(static, 4096)
    for (int64_t a = 0; a < n_atoms; ++a) {
        const int32_t el = (int32_t)elems[a];
        const int32_t ke = n_k[el];
        float* fptr = feats_inplace + a * dim;
        const double* cbase = centroids + (int64_t)el * k_max * dim;
        int32_t best_k = 0;
        double best_d2 = 1e300;
        for (int32_t k = 0; k < ke; ++k) {
            const double* ck = cbase + (int64_t)k * dim;
            double d2 = 0.0;
            #pragma omp simd reduction(+:d2)
            for (int32_t j = 0; j < dim; ++j) {
                const double df = (double)fptr[j] - ck[j];
                d2 += df * df;
            }
            if (d2 < best_d2) {
                best_d2 = d2;
                best_k = k;
            }
        }
        out_cids[a] = (int16_t)(el * k_max + best_k);
        const double* cbest = cbase + (int64_t)best_k * dim;
        for (int32_t j = 0; j < dim; ++j) {
            fptr[j] = (float)((double)fptr[j] - cbest[j]);
        }
    }
}

CalmHeap* calm_heap_create(
    int64_t n_frames,
    int32_t dim,
    int32_t n_clusters,
    const int64_t* offsets,
    const int32_t* tie_ids,
    const float* deltas,
    const int16_t* cids,
    const double* inv_covs,
    const double* covs_cur,
    const double* thresholds,
    int32_t n_threads
) {
    CalmHeap* h = new CalmHeap();
    h->n_frames = n_frames;
    h->n_atoms = offsets[n_frames];
    h->dim = dim;
    h->n_clusters = n_clusters;
    h->cur_ver = 0;
    h->offsets = offsets;
    h->tie_ids = tie_ids;
    h->deltas = deltas;
    h->cids = cids;
    const int64_t tot_mat = (int64_t)n_clusters * dim * dim;
    h->inv_covs.assign(inv_covs, inv_covs + tot_mat);
    h->covs_cur.assign(covs_cur, covs_cur + tot_mat);
    h->thresholds.assign(thresholds, thresholds + n_clusters);
    h->cluster_ver.assign(n_clusters, 0);
    h->woodbury_steps.assign(n_clusters, 0);
    h->atom_gamma.resize(h->n_atoms, 0.0);
    h->atom_ver.assign(h->n_atoms, 0);

    #pragma omp parallel for num_threads(n_threads) schedule(static, 4096)
    for (int64_t a = 0; a < h->n_atoms; ++a) {
        h->atom_gamma[a] = h->score_atom(a);
    }

    h->heap.resize(n_frames);
    #pragma omp parallel for num_threads(n_threads) schedule(static, 1024)
    for (int64_t f = 0; f < n_frames; ++f) {
        const int64_t st = offsets[f];
        const int64_t en = offsets[f + 1];
        double gmax = 0.0;
        int32_t best_a = (st < en) ? (int32_t)st : -1;
        for (int64_t a = st; a < en; ++a) {
            const double g = h->atom_gamma[a];
            if (g > gmax) {
                gmax = g;
                best_a = (int32_t)a;
            }
        }
        h->heap[f] = {gmax, (int32_t)f, tie_ids[f], best_a, 0};
    }
    std::make_heap(h->heap.begin(), h->heap.end());
    return h;
}

int32_t calm_heap_refresh_top(CalmHeap* h, double* out_score, int64_t* out_rescored) {
    int64_t n_re = 0;
    while (!h->heap.empty()) {
        const HeapNode& top = h->heap.front();
        if (top.best_atom < 0 || h->cluster_ver[h->cids[top.best_atom]] == top.best_ver) {
            *out_score = top.score;
            *out_rescored = n_re;
            return top.frame_idx;
        }
        std::pop_heap(h->heap.begin(), h->heap.end());
        HeapNode node = h->heap.back();
        int32_t ba = -1, bv = 0;
        node.score = h->rescore_frame(node.frame_idx, node.best_atom, ba, bv);
        node.best_atom = ba;
        node.best_ver = bv;
        h->heap.back() = node;
        std::push_heap(h->heap.begin(), h->heap.end());
        ++n_re;
    }
    *out_score = 0.0;
    *out_rescored = n_re;
    return -1;
}

void calm_heap_get_cluster_cov(CalmHeap* h, int32_t cid, double* out_cov) {
    const int64_t D2 = (int64_t)h->dim * h->dim;
    std::memcpy(out_cov, h->covs_cur.data() + (int64_t)cid * D2, (size_t)D2 * sizeof(double));
}

void calm_heap_set_stabilized_invs(
    CalmHeap* h,
    int32_t n_upd,
    const int32_t* upd_cids,
    const double* upd_inv_covs
) {
    h->cur_ver += 1;
    const int64_t D2 = (int64_t)h->dim * h->dim;
    for (int32_t u = 0; u < n_upd; ++u) {
        const int32_t cid = upd_cids[u];
        std::memcpy(h->inv_covs.data() + (int64_t)cid * D2, upd_inv_covs + (int64_t)u * D2, (size_t)D2 * sizeof(double));
        h->cluster_ver[cid] = h->cur_ver;
        h->woodbury_steps[cid] = 0;
    }
}

struct GroupWork {
    int32_t cid;
    int32_t n_b;
    double thr;
    std::vector<double> dk;        // [n_b * D]
    std::vector<double> V;         // [n_b * D]
    std::vector<double> G0;        // [n_b * n_b]
    std::vector<double> chosen_L;  // [n_b * n_b]
    double chosen_c;
};

// Runs up to `max_picks` greedy steps directly in C++.
// Stops early and returns if:
//  - max_picks steps completed (status = 0),
//  - natural stop reached (heap empty or top <= gamma_min) (status = 1),
//  - one or more touched clusters reached `eigh_every` (or n_b >= 64) and need Python eigh stabilization (status = 2).
int32_t calm_heap_run_chunk(
    CalmHeap* h,
    int32_t max_picks,
    double gamma_min,
    double update_target,
    double adaptive_target_ratio,
    int32_t n_alphas,
    const double* alphas,
    int32_t eigh_every,
    int32_t* out_n_picked,
    int32_t* out_fidx,
    int32_t* out_tie_id,
    double* out_gamma,
    double* out_alpha,
    int64_t* out_rescored,
    int32_t* out_n_eigh,
    int32_t* out_eigh_cids
) {
    const int32_t D = h->dim;
    const int64_t D2 = (int64_t)D * D;
    int32_t picked = 0;
    int64_t tot_re = 0;
    *out_n_eigh = 0;

    std::vector<int32_t> uniq_cids;
    std::vector<GroupWork> groups;
    std::vector<double> S_mat;
    std::vector<double> L_mat;
    std::vector<double> X_gram;
    std::vector<double> S_inv_V;

    while (picked < max_picks) {
        double g_val = 0.0;
        int64_t n_re = 0;
        const int32_t f_idx = calm_heap_refresh_top(h, &g_val, &n_re);
        tot_re += n_re;
        if (f_idx < 0 || g_val <= gamma_min) {
            *out_n_picked = picked;
            *out_rescored = tot_re;
            return 1; // natural stop
        }

        // Pop confirmed fresh argmax
        std::pop_heap(h->heap.begin(), h->heap.end());
        h->heap.pop_back();

        out_fidx[picked] = f_idx;
        out_tie_id[picked] = h->tie_ids[f_idx];
        out_gamma[picked] = g_val;

        const int64_t st = h->offsets[f_idx];
        const int64_t en = h->offsets[f_idx + 1];
        const int32_t m = (int32_t)(en - st);

        uniq_cids.resize(m);
        for (int32_t i = 0; i < m; ++i) {
            uniq_cids[i] = (int32_t)h->cids[st + i];
        }
        std::sort(uniq_cids.begin(), uniq_cids.end());
        uniq_cids.erase(std::unique(uniq_cids.begin(), uniq_cids.end()), uniq_cids.end());

        const int32_t n_grp = (int32_t)uniq_cids.size();
        groups.resize(n_grp);

        for (int32_t g = 0; g < n_grp; ++g) {
            const int32_t cid = uniq_cids[g];
            GroupWork& gw = groups[g];
            gw.cid = cid;
            gw.thr = h->thresholds[cid];
            int32_t nb = 0;
            for (int64_t a = st; a < en; ++a) {
                if ((int32_t)h->cids[a] == cid) ++nb;
            }
            gw.n_b = nb;
            gw.dk.resize((size_t)nb * D);
            int32_t r = 0;
            for (int64_t a = st; a < en; ++a) {
                if ((int32_t)h->cids[a] == cid) {
                    const float* dl = h->deltas + a * D;
                    double* dst = gw.dk.data() + (size_t)r * D;
                    for (int32_t j = 0; j < D; ++j) dst[j] = (double)dl[j];
                    ++r;
                }
            }
            // V [nb, D] = dk @ A_cur (A_cur is symmetric [D, D])
            gw.V.assign((size_t)nb * D, 0.0);
            const double* A_cur = h->inv_covs.data() + (int64_t)cid * D2;
            for (int32_t i = 0; i < nb; ++i) {
                const double* dki = gw.dk.data() + (size_t)i * D;
                double* vi = gw.V.data() + (size_t)i * D;
                for (int32_t j = 0; j < D; ++j) {
                    const double* arow = A_cur + (int64_t)j * D;
                    double s = 0.0;
                    #pragma omp simd reduction(+:s)
                    for (int32_t k = 0; k < D; ++k) {
                        s += arow[k] * dki[k];
                    }
                    vi[j] = s;
                }
            }
            // G0 [nb, nb] = 0.5 * (V @ dk^T + (V @ dk^T)^T)
            gw.G0.resize((size_t)nb * nb);
            for (int32_t i = 0; i < nb; ++i) {
                const double* vi = gw.V.data() + (size_t)i * D;
                for (int32_t j = 0; j <= i; ++j) {
                    const double* dkj = gw.dk.data() + (size_t)j * D;
                    double s = 0.0;
                    #pragma omp simd reduction(+:s)
                    for (int32_t k = 0; k < D; ++k) {
                        s += vi[k] * dkj[k];
                    }
                    gw.G0[i * nb + j] = s;
                    gw.G0[j * nb + i] = s;
                }
            }
            gw.chosen_L.resize((size_t)nb * nb);
            gw.chosen_c = 0.0;
        }

        const double eff_target = (adaptive_target_ratio > 0.0)
            ? std::min(update_target, adaptive_target_ratio * g_val)
            : update_target;

        double chosen_alpha = alphas[n_alphas - 1];
        for (int32_t ai = 0; ai < n_alphas; ++ai) {
            const double a_val = alphas[ai];
            double gmax_after = 0.0;
            for (int32_t g = 0; g < n_grp; ++g) {
                GroupWork& gw = groups[g];
                const int32_t nb = gw.n_b;
                const double c_scale = a_val / (double)nb;
                S_mat.resize((size_t)nb * nb);
                L_mat.resize((size_t)nb * nb);
                X_gram.resize((size_t)nb * nb);
                for (int32_t idx = 0; idx < nb * nb; ++idx) {
                    S_mat[idx] = c_scale * gw.G0[idx];
                }
                for (int32_t d = 0; d < nb; ++d) {
                    S_mat[d * nb + d] += 1.0;
                }
                cholesky_decomp(nb, S_mat.data(), L_mat.data());
                cholesky_solve_mat(nb, nb, L_mat.data(), gw.G0.data(), X_gram.data());
                for (int32_t d = 0; d < nb; ++d) {
                    double sig_sq = X_gram[d * nb + d];
                    if (sig_sq < 0.0) sig_sq = 0.0;
                    const double g_after = std::sqrt(sig_sq + 1e-8) / gw.thr;
                    if (g_after > gmax_after) gmax_after = g_after;
                }
                gw.chosen_L.swap(L_mat);
                gw.chosen_c = c_scale;
            }
            chosen_alpha = a_val;
            if (gmax_after < eff_target) {
                break;
            }
        }

        out_alpha[picked] = chosen_alpha;
        h->cur_ver += 1;
        int32_t n_eigh = 0;

        for (int32_t g = 0; g < n_grp; ++g) {
            GroupWork& gw = groups[g];
            const int32_t cid = gw.cid;
            const int32_t nb = gw.n_b;
            const double c_scale = gw.chosen_c;

            // Update covs_cur[cid] += (chosen_alpha / nb) * (dk^T @ dk)
            double* cov_c = h->covs_cur.data() + (int64_t)cid * D2;
            for (int32_t r = 0; r < nb; ++r) {
                const double* dkr = gw.dk.data() + (size_t)r * D;
                for (int32_t i = 0; i < D; ++i) {
                    const double scale_di = c_scale * dkr[i];
                    double* crow = cov_c + (int64_t)i * D;
                    #pragma omp simd
                    for (int32_t j = 0; j < D; ++j) {
                        crow[j] += scale_di * dkr[j];
                    }
                }
            }

            // Woodbury update: inv_new = inv_old - c_scale * V^T @ ((I + c G0)^{-1} V)
            S_inv_V.resize((size_t)nb * D);
            cholesky_solve_mat(nb, D, gw.chosen_L.data(), gw.V.data(), S_inv_V.data());
            double* inv_c = h->inv_covs.data() + (int64_t)cid * D2;
            for (int32_t r = 0; r < nb; ++r) {
                const double* vr = gw.V.data() + (size_t)r * D;
                const double* svr = S_inv_V.data() + (size_t)r * D;
                for (int32_t i = 0; i < D; ++i) {
                    const double cvri = c_scale * vr[i];
                    double* irow = inv_c + (int64_t)i * D;
                    #pragma omp simd
                    for (int32_t j = 0; j < D; ++j) {
                        irow[j] -= cvri * svr[j];
                    }
                }
            }
            // Enforce exact symmetry
            for (int32_t i = 0; i < D; ++i) {
                for (int32_t j = 0; j < i; ++j) {
                    const double avg = 0.5 * (inv_c[i * D + j] + inv_c[j * D + i]);
                    inv_c[i * D + j] = avg;
                    inv_c[j * D + i] = avg;
                }
            }

            h->cluster_ver[cid] = h->cur_ver;
            h->woodbury_steps[cid] += 1;
            if (h->woodbury_steps[cid] >= eigh_every || nb >= 64) {
                out_eigh_cids[n_eigh++] = cid;
            }
        }

        ++picked;
        if (n_eigh > 0) {
            *out_n_picked = picked;
            *out_rescored = tot_re;
            *out_n_eigh = n_eigh;
            return 2; // request periodic Python eigh stabilization
        }
    }

    *out_n_picked = picked;
    *out_rescored = tot_re;
    return 0;
}

void calm_heap_destroy(CalmHeap* h) {
    delete h;
}

}
