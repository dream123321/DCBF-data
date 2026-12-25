#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <omp.h>

// Pure self-contained C++17 + OpenMP + AVX-512 (-O3 -march=native) kernels.
// Zero external BLAS/MKL dynamic-library dependencies -> zero OpenMP/MKL conflicts.

static inline void gemm_nt_tile_f32(
    int32_t q_len,
    int32_t r_len,
    int32_t D,
    const float* __restrict__ Y_blk,
    const float* __restrict__ X_blk,
    float* __restrict__ dots
) {
    int32_t qi = 0;
    for (; qi + 3 < q_len; qi += 4) {
        const float* __restrict__ y0 = Y_blk + (size_t)(qi + 0) * D;
        const float* __restrict__ y1 = Y_blk + (size_t)(qi + 1) * D;
        const float* __restrict__ y2 = Y_blk + (size_t)(qi + 2) * D;
        const float* __restrict__ y3 = Y_blk + (size_t)(qi + 3) * D;
        float* __restrict__ d0 = dots + (size_t)(qi + 0) * r_len;
        float* __restrict__ d1 = dots + (size_t)(qi + 1) * r_len;
        float* __restrict__ d2 = dots + (size_t)(qi + 2) * r_len;
        float* __restrict__ d3 = dots + (size_t)(qi + 3) * r_len;

        int32_t ri = 0;
        for (; ri + 3 < r_len; ri += 4) {
            const float* __restrict__ x0 = X_blk + (size_t)(ri + 0) * D;
            const float* __restrict__ x1 = X_blk + (size_t)(ri + 1) * D;
            const float* __restrict__ x2 = X_blk + (size_t)(ri + 2) * D;
            const float* __restrict__ x3 = X_blk + (size_t)(ri + 3) * D;
            float s00 = 0.f, s01 = 0.f, s02 = 0.f, s03 = 0.f;
            float s10 = 0.f, s11 = 0.f, s12 = 0.f, s13 = 0.f;
            float s20 = 0.f, s21 = 0.f, s22 = 0.f, s23 = 0.f;
            float s30 = 0.f, s31 = 0.f, s32 = 0.f, s33 = 0.f;
            #pragma omp simd reduction(+:s00,s01,s02,s03,s10,s11,s12,s13,s20,s21,s22,s23,s30,s31,s32,s33)
            for (int32_t d = 0; d < D; ++d) {
                const float a0 = y0[d], a1 = y1[d], a2 = y2[d], a3 = y3[d];
                const float b0 = x0[d], b1 = x1[d], b2 = x2[d], b3 = x3[d];
                s00 += a0 * b0; s01 += a0 * b1; s02 += a0 * b2; s03 += a0 * b3;
                s10 += a1 * b0; s11 += a1 * b1; s12 += a1 * b2; s13 += a1 * b3;
                s20 += a2 * b0; s21 += a2 * b1; s22 += a2 * b2; s23 += a2 * b3;
                s30 += a3 * b0; s31 += a3 * b1; s32 += a3 * b2; s33 += a3 * b3;
            }
            d0[ri + 0] = s00; d0[ri + 1] = s01; d0[ri + 2] = s02; d0[ri + 3] = s03;
            d1[ri + 0] = s10; d1[ri + 1] = s11; d1[ri + 2] = s12; d1[ri + 3] = s13;
            d2[ri + 0] = s20; d2[ri + 1] = s21; d2[ri + 2] = s22; d2[ri + 3] = s23;
            d3[ri + 0] = s30; d3[ri + 1] = s31; d3[ri + 2] = s32; d3[ri + 3] = s33;
        }
        for (; ri < r_len; ++ri) {
            const float* __restrict__ xr = X_blk + (size_t)ri * D;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            #pragma omp simd reduction(+:s0,s1,s2,s3)
            for (int32_t d = 0; d < D; ++d) {
                const float b = xr[d];
                s0 += y0[d] * b; s1 += y1[d] * b; s2 += y2[d] * b; s3 += y3[d] * b;
            }
            d0[ri] = s0; d1[ri] = s1; d2[ri] = s2; d3[ri] = s3;
        }
    }
    for (; qi < q_len; ++qi) {
        const float* __restrict__ yq = Y_blk + (size_t)qi * D;
        float* __restrict__ dq = dots + (size_t)qi * r_len;
        for (int32_t ri = 0; ri < r_len; ++ri) {
            const float* __restrict__ xr = X_blk + (size_t)ri * D;
            float s = 0.f;
            #pragma omp simd reduction(+:s)
            for (int32_t d = 0; d < D; ++d) s += yq[d] * xr[d];
            dq[ri] = s;
        }
    }
}

static inline void gemm_nt_tile_f64(
    int32_t q_len,
    int32_t r_len,
    int32_t D,
    const double* __restrict__ Y_blk,
    const double* __restrict__ X_blk,
    double* __restrict__ dots
) {
    int32_t qi = 0;
    for (; qi + 3 < q_len; qi += 4) {
        const double* __restrict__ y0 = Y_blk + (size_t)(qi + 0) * D;
        const double* __restrict__ y1 = Y_blk + (size_t)(qi + 1) * D;
        const double* __restrict__ y2 = Y_blk + (size_t)(qi + 2) * D;
        const double* __restrict__ y3 = Y_blk + (size_t)(qi + 3) * D;
        double* __restrict__ d0 = dots + (size_t)(qi + 0) * r_len;
        double* __restrict__ d1 = dots + (size_t)(qi + 1) * r_len;
        double* __restrict__ d2 = dots + (size_t)(qi + 2) * r_len;
        double* __restrict__ d3 = dots + (size_t)(qi + 3) * r_len;

        int32_t ri = 0;
        for (; ri + 3 < r_len; ri += 4) {
            const double* __restrict__ x0 = X_blk + (size_t)(ri + 0) * D;
            const double* __restrict__ x1 = X_blk + (size_t)(ri + 1) * D;
            const double* __restrict__ x2 = X_blk + (size_t)(ri + 2) * D;
            const double* __restrict__ x3 = X_blk + (size_t)(ri + 3) * D;
            double s00 = 0.0, s01 = 0.0, s02 = 0.0, s03 = 0.0;
            double s10 = 0.0, s11 = 0.0, s12 = 0.0, s13 = 0.0;
            double s20 = 0.0, s21 = 0.0, s22 = 0.0, s23 = 0.0;
            double s30 = 0.0, s31 = 0.0, s32 = 0.0, s33 = 0.0;
            #pragma omp simd reduction(+:s00,s01,s02,s03,s10,s11,s12,s13,s20,s21,s22,s23,s30,s31,s32,s33)
            for (int32_t d = 0; d < D; ++d) {
                const double a0 = y0[d], a1 = y1[d], a2 = y2[d], a3 = y3[d];
                const double b0 = x0[d], b1 = x1[d], b2 = x2[d], b3 = x3[d];
                s00 += a0 * b0; s01 += a0 * b1; s02 += a0 * b2; s03 += a0 * b3;
                s10 += a1 * b0; s11 += a1 * b1; s12 += a1 * b2; s13 += a1 * b3;
                s20 += a2 * b0; s21 += a2 * b1; s22 += a2 * b2; s23 += a2 * b3;
                s30 += a3 * b0; s31 += a3 * b1; s32 += a3 * b2; s33 += a3 * b3;
            }
            d0[ri + 0] = s00; d0[ri + 1] = s01; d0[ri + 2] = s02; d0[ri + 3] = s03;
            d1[ri + 0] = s10; d1[ri + 1] = s11; d1[ri + 2] = s12; d1[ri + 3] = s13;
            d2[ri + 0] = s20; d2[ri + 1] = s21; d2[ri + 2] = s22; d2[ri + 3] = s23;
            d3[ri + 0] = s30; d3[ri + 1] = s31; d3[ri + 2] = s32; d3[ri + 3] = s33;
        }
        for (; ri < r_len; ++ri) {
            const double* __restrict__ xr = X_blk + (size_t)ri * D;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            #pragma omp simd reduction(+:s0,s1,s2,s3)
            for (int32_t d = 0; d < D; ++d) {
                const double b = xr[d];
                s0 += y0[d] * b; s1 += y1[d] * b; s2 += y2[d] * b; s3 += y3[d] * b;
            }
            d0[ri] = s0; d1[ri] = s1; d2[ri] = s2; d3[ri] = s3;
        }
    }
    for (; qi < q_len; ++qi) {
        const double* __restrict__ yq = Y_blk + (size_t)qi * D;
        double* __restrict__ dq = dots + (size_t)qi * r_len;
        for (int32_t ri = 0; ri < r_len; ++ri) {
            const double* __restrict__ xr = X_blk + (size_t)ri * D;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int32_t d = 0; d < D; ++d) s += yq[d] * xr[d];
            dq[ri] = s;
        }
    }
}

extern "C" {

// -----------------------------------------------------------------------------
// 1. Exact Tiled AVX-512 + Float64 Refinement 1-NN Euclidean Distance (float32)
// -----------------------------------------------------------------------------
void fast_1nn_f32_mkl(
    int64_t M,
    int64_t N,
    int32_t D,
    const float* Y,
    const float* X,
    double* out_dist,
    int32_t n_threads
) {
    if (M <= 0) return;
    if (N <= 0) {
        for (int64_t i = 0; i < M; ++i) out_dist[i] = 1e300;
        return;
    }

    std::vector<float> x_norm2((size_t)N);
    #pragma omp parallel for num_threads(n_threads) schedule(static, 4096)
    for (int64_t j = 0; j < N; ++j) {
        const float* xj = X + (size_t)j * (size_t)D;
        double s = 0.0;
        #pragma omp simd reduction(+:s)
        for (int32_t d = 0; d < D; ++d) {
            const double v = (double)xj[d];
            s += v * v;
        }
        x_norm2[(size_t)j] = (float)s;
    }

    constexpr int32_t Q_TILE = 64;
    constexpr int32_t R_TILE = 512;
    const int64_t n_q_tiles = (M + Q_TILE - 1) / Q_TILE;

    #pragma omp parallel num_threads(n_threads)
    {
        std::vector<float> dots((size_t)Q_TILE * (size_t)R_TILE);
        std::vector<double> best_exact(Q_TILE);

        #pragma omp for schedule(dynamic, 1)
        for (int64_t qt = 0; qt < n_q_tiles; ++qt) {
            const int64_t q0 = qt * Q_TILE;
            const int32_t q_len = (int32_t)std::min<int64_t>(Q_TILE, M - q0);
            const float* Y_blk = Y + (size_t)q0 * (size_t)D;

            for (int32_t qi = 0; qi < q_len; ++qi) {
                best_exact[qi] = 1e300;
            }

            for (int64_t r0 = 0; r0 < N; r0 += R_TILE) {
                const int32_t r_len = (int32_t)std::min<int64_t>(R_TILE, N - r0);
                const float* X_blk = X + (size_t)r0 * (size_t)D;
                const float* xn_blk = x_norm2.data() + (size_t)r0;

                gemm_nt_tile_f32(q_len, r_len, D, Y_blk, X_blk, dots.data());

                for (int32_t qi = 0; qi < q_len; ++qi) {
                    const float* drow = dots.data() + (size_t)qi * (size_t)r_len;
                    float v0 = 1e38f, v1 = 1e38f, v2 = 1e38f, v3 = 1e38f;
                    int32_t i0 = 0, i1 = -1, i2 = -1, i3 = -1;
                    for (int32_t r = 0; r < r_len; ++r) {
                        const float val = xn_blk[r] - 2.0f * drow[r];
                        if (val < v3) {
                            if (val < v0) {
                                v3 = v2; i3 = i2;
                                v2 = v1; i2 = i1;
                                v1 = v0; i1 = i0;
                                v0 = val; i0 = r;
                            } else if (val < v1) {
                                v3 = v2; i3 = i2;
                                v2 = v1; i2 = i1;
                                v1 = val; i1 = r;
                            } else if (val < v2) {
                                v3 = v2; i3 = i2;
                                v2 = val; i2 = r;
                            } else {
                                v3 = val; i3 = r;
                            }
                        }
                    }

                    const float* yi = Y_blk + (size_t)qi * (size_t)D;
                    const int32_t cands[4] = {i0, i1, i2, i3};
                    double cur_best = best_exact[qi];
                    for (int c = 0; c < 4; ++c) {
                        const int32_t r = cands[c];
                        if (r < 0) continue;
                        const float* xr = X_blk + (size_t)r * (size_t)D;
                        double d2 = 0.0;
                        #pragma omp simd reduction(+:d2)
                        for (int32_t d = 0; d < D; ++d) {
                            const double diff = (double)yi[d] - (double)xr[d];
                            d2 += diff * diff;
                        }
                        if (d2 < cur_best) cur_best = d2;
                    }
                    best_exact[qi] = cur_best;
                }
            }

            for (int32_t qi = 0; qi < q_len; ++qi) {
                out_dist[q0 + qi] = std::sqrt(std::max(0.0, best_exact[qi]));
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Pure Float64 Tiled AVX-512 + Exact Refinement 1-NN Euclidean Distance
// -----------------------------------------------------------------------------
void fast_1nn_f64_mkl(
    int64_t M,
    int64_t N,
    int32_t D,
    const double* Y,
    const double* X,
    double* out_dist,
    int32_t n_threads
) {
    if (M <= 0) return;
    if (N <= 0) {
        for (int64_t i = 0; i < M; ++i) out_dist[i] = 1e300;
        return;
    }

    std::vector<double> x_norm2((size_t)N);
    #pragma omp parallel for num_threads(n_threads) schedule(static, 4096)
    for (int64_t j = 0; j < N; ++j) {
        const double* xj = X + (size_t)j * (size_t)D;
        double s = 0.0;
        #pragma omp simd reduction(+:s)
        for (int32_t d = 0; d < D; ++d) {
            s += xj[d] * xj[d];
        }
        x_norm2[(size_t)j] = s;
    }

    constexpr int32_t Q_TILE = 64;
    constexpr int32_t R_TILE = 512;
    const int64_t n_q_tiles = (M + Q_TILE - 1) / Q_TILE;

    #pragma omp parallel num_threads(n_threads)
    {
        std::vector<double> dots((size_t)Q_TILE * (size_t)R_TILE);
        std::vector<double> best_exact(Q_TILE);

        #pragma omp for schedule(dynamic, 1)
        for (int64_t qt = 0; qt < n_q_tiles; ++qt) {
            const int64_t q0 = qt * Q_TILE;
            const int32_t q_len = (int32_t)std::min<int64_t>(Q_TILE, M - q0);
            const double* Y_blk = Y + (size_t)q0 * (size_t)D;

            for (int32_t qi = 0; qi < q_len; ++qi) {
                best_exact[qi] = 1e300;
            }

            for (int64_t r0 = 0; r0 < N; r0 += R_TILE) {
                const int32_t r_len = (int32_t)std::min<int64_t>(R_TILE, N - r0);
                const double* X_blk = X + (size_t)r0 * (size_t)D;
                const double* xn_blk = x_norm2.data() + (size_t)r0;

                gemm_nt_tile_f64(q_len, r_len, D, Y_blk, X_blk, dots.data());

                for (int32_t qi = 0; qi < q_len; ++qi) {
                    const double* drow = dots.data() + (size_t)qi * (size_t)r_len;
                    double v0 = 1e300, v1 = 1e300;
                    int32_t i0 = 0, i1 = -1;
                    for (int32_t r = 0; r < r_len; ++r) {
                        const double val = xn_blk[r] - 2.0 * drow[r];
                        if (val < v1) {
                            if (val < v0) {
                                v1 = v0; i1 = i0;
                                v0 = val; i0 = r;
                            } else {
                                v1 = val; i1 = r;
                            }
                        }
                    }

                    const double* yi = Y_blk + (size_t)qi * (size_t)D;
                    const int32_t cands[2] = {i0, i1};
                    double cur_best = best_exact[qi];
                    for (int c = 0; c < 2; ++c) {
                        const int32_t r = cands[c];
                        if (r < 0) continue;
                        const double* xr = X_blk + (size_t)r * (size_t)D;
                        double d2 = 0.0;
                        #pragma omp simd reduction(+:d2)
                        for (int32_t d = 0; d < D; ++d) {
                            const double diff = yi[d] - xr[d];
                            d2 += diff * diff;
                        }
                        if (d2 < cur_best) cur_best = d2;
                    }
                    best_exact[qi] = cur_best;
                }
            }

            for (int32_t qi = 0; qi < q_len; ++qi) {
                out_dist[q0 + qi] = std::sqrt(std::max(0.0, best_exact[qi]));
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Fast Parallel Mean & Centered Covariance Matrix in Float64 (Two-Pass)
// -----------------------------------------------------------------------------
void fast_mean_and_cov_f32_to_f64(
    int64_t N,
    int32_t D,
    const float* X,
    double* out_mean,
    double* out_cov,
    int32_t n_threads
) {
    std::memset(out_mean, 0, (size_t)D * sizeof(double));
    std::memset(out_cov, 0, (size_t)D * (size_t)D * sizeof(double));
    if (N <= 0) return;

    const int32_t nt = std::max(1, n_threads);
    std::vector<double> t_sums((size_t)nt * (size_t)D, 0.0);

    #pragma omp parallel num_threads(nt)
    {
        const int tid = omp_get_thread_num();
        double* lsum = t_sums.data() + (size_t)tid * (size_t)D;
        #pragma omp for schedule(static, 4096)
        for (int64_t i = 0; i < N; ++i) {
            const float* xi = X + (size_t)i * (size_t)D;
            #pragma omp simd
            for (int32_t d = 0; d < D; ++d) {
                lsum[d] += (double)xi[d];
            }
        }
    }

    for (int t = 0; t < nt; ++t) {
        const double* lsum = t_sums.data() + (size_t)t * (size_t)D;
        for (int32_t d = 0; d < D; ++d) out_mean[d] += lsum[d];
    }
    const double invN = 1.0 / (double)N;
    for (int32_t d = 0; d < D; ++d) out_mean[d] *= invN;

    if (N <= 1) return;

    std::vector<double> t_covs((size_t)nt * (size_t)D * (size_t)D, 0.0);

    #pragma omp parallel num_threads(nt)
    {
        const int tid = omp_get_thread_num();
        double* __restrict__ lcov = t_covs.data() + (size_t)tid * (size_t)D * (size_t)D;
        std::vector<double> dv((size_t)D);

        #pragma omp for schedule(static, 1024)
        for (int64_t i = 0; i < N; ++i) {
            const float* __restrict__ xi = X + (size_t)i * (size_t)D;
            for (int32_t d = 0; d < D; ++d) {
                dv[d] = (double)xi[d] - out_mean[d];
            }
            for (int32_t r = 0; r < D; ++r) {
                const double vr = dv[r];
                double* __restrict__ crow = lcov + (size_t)r * (size_t)D;
                #pragma omp simd
                for (int32_t c = r; c < D; ++c) {
                    crow[c] += vr * dv[c];
                }
            }
        }
    }

    const double scale = 1.0 / (double)(N - 1);
    for (int t = 0; t < nt; ++t) {
        const double* lcov = t_covs.data() + (size_t)t * (size_t)D * (size_t)D;
        for (int32_t i = 0; i < D; ++i) {
            for (int32_t j = i; j < D; ++j) {
                out_cov[(size_t)i * D + j] += lcov[(size_t)i * D + j];
            }
        }
    }
    for (int32_t i = 0; i < D; ++i) {
        for (int32_t j = i; j < D; ++j) {
            const double val = out_cov[(size_t)i * D + j] * scale;
            out_cov[(size_t)i * D + j] = val;
            out_cov[(size_t)j * D + i] = val;
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Fast Parallel Squared Mahalanobis Distance via Whitening Matrix W [D, D]
//    Note: W is passed as W_T = W^T [D, D] (or symmetric W? Wait: V / sqrt(w) has
//    columns scaled, so (x - mu) @ W has col k = dot(x - mu, W[:, k]) = dot(x - mu, W_T[k, :])).
//    We compute W_T [D, D] locally so inner dot product is contiguous!
// -----------------------------------------------------------------------------
void fast_mahalanobis_sq_f32(
    int64_t N,
    int32_t D,
    const float* X,
    const double* mean,
    const double* W,
    double* out_m2,
    int32_t n_threads
) {
    if (N <= 0) return;
    std::vector<double> WT((size_t)D * (size_t)D);
    for (int32_t r = 0; r < D; ++r) {
        for (int32_t c = 0; c < D; ++c) {
            WT[(size_t)c * D + r] = W[(size_t)r * D + c];
        }
    }
    const int32_t nt = std::max(1, n_threads);

    #pragma omp parallel num_threads(nt)
    {
        std::vector<double> dv((size_t)D);
        #pragma omp for schedule(static, 1024)
        for (int64_t i = 0; i < N; ++i) {
            const float* __restrict__ xi = X + (size_t)i * (size_t)D;
            for (int32_t d = 0; d < D; ++d) {
                dv[d] = (double)xi[d] - mean[d];
            }
            double m2 = 0.0;
            for (int32_t k = 0; k < D; ++k) {
                const double* __restrict__ wk = WT.data() + (size_t)k * (size_t)D;
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int32_t d = 0; d < D; ++d) {
                    s += dv[d] * wk[d];
                }
                m2 += s * s;
            }
            out_m2[i] = std::max(0.0, m2);
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Shard -> Element-Grouped Pool Scatter
// -----------------------------------------------------------------------------
void scatter_shard_by_elem(
    int64_t n_frames,
    int32_t D,
    const int64_t* local_idx,
    const int64_t* feat_offset,
    const float* shard_feats,
    const uint8_t* shard_elems,
    const int32_t* grace_to_ele84,
    int64_t* elem_write_pos,
    float* pool_feats_by_elem,
    int32_t* pool_fidx_by_elem
) {
    for (int64_t f = 0; f < n_frames; ++f) {
        const int32_t f_loc = (int32_t)local_idx[f];
        if (f_loc < 0) continue;
        const int64_t a0 = feat_offset[f];
        const int64_t a1 = feat_offset[f + 1];
        for (int64_t a = a0; a < a1; ++a) {
            const int32_t z84 = grace_to_ele84[(int32_t)shard_elems[a]];
            const int64_t dst = elem_write_pos[z84]++;
            std::memcpy(
                pool_feats_by_elem + (size_t)dst * (size_t)D,
                shard_feats + (size_t)a * (size_t)D,
                (size_t)D * sizeof(float)
            );
            pool_fidx_by_elem[dst] = f_loc;
        }
    }
}

// -----------------------------------------------------------------------------
// 6. Assign Pristine CALM Clusters & Score Atoms for One Element Z
// -----------------------------------------------------------------------------
void calm_assign_and_score_elem(
    int64_t N,
    int32_t D,
    int32_t ke,
    const float* feats,
    const double* centroids_e,
    const double* inv_covs_e,
    const double* thresholds_e,
    int32_t* out_k,
    float* out_delta,
    double* out_gamma,
    int32_t n_threads
) {
    const int64_t D2 = (int64_t)D * D;
    #pragma omp parallel for num_threads(n_threads) schedule(static, 2048)
    for (int64_t a = 0; a < N; ++a) {
        const float* fa = feats + (size_t)a * (size_t)D;
        int32_t best_k = 0;
        double best_d2 = 1e300;
        for (int32_t k = 0; k < ke; ++k) {
            const double* ck = centroids_e + (size_t)k * (size_t)D;
            double d2 = 0.0;
            #pragma omp simd reduction(+:d2)
            for (int32_t j = 0; j < D; ++j) {
                const double df = (double)fa[j] - ck[j];
                d2 += df * df;
            }
            if (d2 < best_d2) {
                best_d2 = d2;
                best_k = k;
            }
        }
        out_k[a] = best_k;
        const double* cbest = centroids_e + (size_t)best_k * (size_t)D;
        float* d_out = out_delta + (size_t)a * (size_t)D;
        double delta_f64[256];
        for (int32_t j = 0; j < D; ++j) {
            const double dv = (double)fa[j] - cbest[j];
            delta_f64[j] = dv;
            d_out[j] = (float)dv;
        }
        const double* ic = inv_covs_e + (size_t)best_k * (size_t)D2;
        double q = 0.0;
        for (int32_t i = 0; i < D; ++i) {
            const double di = delta_f64[i];
            const double* row = ic + (size_t)i * (size_t)D;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int32_t j = 0; j < D; ++j) {
                s += row[j] * delta_f64[j];
            }
            q += di * s;
        }
        if (q < 0.0) q = 0.0;
        out_gamma[a] = std::sqrt(q + 1e-8) / thresholds_e[best_k];
    }
}

// -----------------------------------------------------------------------------
// 7. Score All Target Atoms Given Pre-Assigned (deltas, cids) & Post inv_covs
// -----------------------------------------------------------------------------
void calm_score_target_post(
    int64_t n_atoms,
    int64_t n_frames,
    int32_t D,
    const float* deltas,
    const int16_t* cids,
    const int64_t* frame_offsets,
    const double* inv_covs,
    const double* thresholds,
    double* out_atom_gamma,
    double* out_frame_gamma_max,
    int32_t n_threads
) {
    const int64_t D2 = (int64_t)D * D;
    #pragma omp parallel for num_threads(n_threads) schedule(static, 4096)
    for (int64_t a = 0; a < n_atoms; ++a) {
        const int32_t cid = (int32_t)cids[a];
        const float* dl = deltas + (size_t)a * (size_t)D;
        const double* ic = inv_covs + (size_t)cid * (size_t)D2;
        double q = 0.0;
        for (int32_t i = 0; i < D; ++i) {
            const double di = (double)dl[i];
            const double* row = ic + (size_t)i * (size_t)D;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int32_t j = 0; j < D; ++j) {
                s += row[j] * (double)dl[j];
            }
            q += di * s;
        }
        if (q < 0.0) q = 0.0;
        out_atom_gamma[a] = std::sqrt(q + 1e-8) / thresholds[cid];
    }

    #pragma omp parallel for num_threads(n_threads) schedule(static, 512)
    for (int64_t f = 0; f < n_frames; ++f) {
        const int64_t st = frame_offsets[f];
        const int64_t en = frame_offsets[f + 1];
        double gmax = 0.0;
        for (int64_t a = st; a < en; ++a) {
            if (out_atom_gamma[a] > gmax) gmax = out_atom_gamma[a];
        }
        out_frame_gamma_max[f] = gmax;
    }
}

// -----------------------------------------------------------------------------
// 8. Assign Pristine CALM Clusters & Compute Deltas Across Mixed-Element Array
// -----------------------------------------------------------------------------
void calm_assign_clusters_mixed(
    int64_t n_atoms,
    int32_t D,
    int32_t k_max,
    const int32_t* n_k,
    const double* centroids,
    const float* feats,
    const uint8_t* elems,
    float* out_deltas,
    int16_t* out_cids,
    int32_t n_threads
) {
    #pragma omp parallel for num_threads(n_threads) schedule(static, 4096)
    for (int64_t a = 0; a < n_atoms; ++a) {
        const int32_t el = (int32_t)elems[a];
        const int32_t ke = n_k[el];
        const float* fptr = feats + (size_t)a * (size_t)D;
        float* dptr = out_deltas + (size_t)a * (size_t)D;
        const double* cbase = centroids + (size_t)el * (size_t)k_max * (size_t)D;
        int32_t best_k = 0;
        double best_d2 = 1e300;
        for (int32_t k = 0; k < ke; ++k) {
            const double* ck = cbase + (size_t)k * (size_t)D;
            double d2 = 0.0;
            #pragma omp simd reduction(+:d2)
            for (int32_t j = 0; j < D; ++j) {
                const double df = (double)fptr[j] - ck[j];
                d2 += df * df;
            }
            if (d2 < best_d2) {
                best_d2 = d2;
                best_k = k;
            }
        }
        out_cids[a] = (int16_t)(el * k_max + best_k);
        const double* cbest = cbase + (size_t)best_k * (size_t)D;
        for (int32_t j = 0; j < D; ++j) {
            dptr[j] = (float)((double)fptr[j] - cbest[j]);
        }
    }
}

// -----------------------------------------------------------------------------
// 9. Sequential Official selection_tower alpha_search_update Over Seeded Frames
// -----------------------------------------------------------------------------
static inline bool cholesky_decomp_small(int n, const double* A, double* L) {
    std::memset(L, 0, (size_t)(n * n) * sizeof(double));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i * n + j];
            for (int k = 0; k < j; ++k) sum -= L[i * n + k] * L[j * n + k];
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

static inline void cholesky_solve_small(int n, int m, const double* L, const double* B, double* X) {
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

struct SeedGroup {
    int32_t cid;
    int32_t nb;
    double thr;
    std::vector<double> dk;
    std::vector<double> V;
    std::vector<double> G0;
    std::vector<double> chosen_L;
    double chosen_c;
};

int32_t calm_apply_alpha_search_seed(
    int32_t n_seed,
    const int32_t* seed_fidx,
    const int64_t* offsets,
    const float* deltas,
    const int16_t* cids,
    int32_t D,
    int32_t n_clusters,
    double* inv_covs,
    double* covs_cur,
    const double* thresholds,
    uint8_t* touched_clusters,
    double gamma_gate,
    double update_target,
    int32_t n_alphas,
    const double* alphas
) {
    const int64_t D2 = (int64_t)D * D;
    int32_t n_updated = 0;
    std::vector<int32_t> uniq_cids;
    std::vector<SeedGroup> groups;
    std::vector<double> S_mat, L_mat, X_gram, S_inv_V;

    for (int32_t s = 0; s < n_seed; ++s) {
        const int32_t f_idx = seed_fidx[s];
        const int64_t st = offsets[f_idx];
        const int64_t en = offsets[f_idx + 1];
        if (st >= en) continue;

        double gmax_cur = 0.0;
        for (int64_t a = st; a < en; ++a) {
            const int32_t cid = (int32_t)cids[a];
            const float* dl = deltas + (size_t)a * (size_t)D;
            const double* ic = inv_covs + (size_t)cid * (size_t)D2;
            double q = 0.0;
            for (int32_t i = 0; i < D; ++i) {
                const double di = (double)dl[i];
                const double* row = ic + (size_t)i * (size_t)D;
                double rs = 0.0;
                #pragma omp simd reduction(+:rs)
                for (int32_t j = 0; j < D; ++j) rs += row[j] * (double)dl[j];
                q += di * rs;
            }
            if (q < 0.0) q = 0.0;
            const double g = std::sqrt(q + 1e-8) / thresholds[cid];
            if (g > gmax_cur) gmax_cur = g;
        }
        if (gmax_cur <= gamma_gate) continue;

        const int32_t m = (int32_t)(en - st);
        uniq_cids.resize(m);
        for (int32_t i = 0; i < m; ++i) uniq_cids[i] = (int32_t)cids[st + i];
        std::sort(uniq_cids.begin(), uniq_cids.end());
        uniq_cids.erase(std::unique(uniq_cids.begin(), uniq_cids.end()), uniq_cids.end());

        const int32_t n_grp = (int32_t)uniq_cids.size();
        groups.resize(n_grp);
        for (int32_t g = 0; g < n_grp; ++g) {
            const int32_t cid = uniq_cids[g];
            SeedGroup& gw = groups[g];
            gw.cid = cid;
            gw.thr = thresholds[cid];
            int32_t nb = 0;
            for (int64_t a = st; a < en; ++a) if ((int32_t)cids[a] == cid) ++nb;
            gw.nb = nb;
            gw.dk.resize((size_t)nb * D);
            int32_t r = 0;
            for (int64_t a = st; a < en; ++a) {
                if ((int32_t)cids[a] == cid) {
                    const float* dl = deltas + (size_t)a * (size_t)D;
                    double* dst = gw.dk.data() + (size_t)r * D;
                    for (int32_t j = 0; j < D; ++j) dst[j] = (double)dl[j];
                    ++r;
                }
            }
            gw.V.assign((size_t)nb * D, 0.0);
            const double* A_cur = inv_covs + (size_t)cid * (size_t)D2;
            for (int32_t i = 0; i < nb; ++i) {
                const double* dki = gw.dk.data() + (size_t)i * D;
                double* vi = gw.V.data() + (size_t)i * D;
                for (int32_t j = 0; j < D; ++j) {
                    const double* arow = A_cur + (size_t)j * D;
                    double rs = 0.0;
                    #pragma omp simd reduction(+:rs)
                    for (int32_t k = 0; k < D; ++k) rs += arow[k] * dki[k];
                    vi[j] = rs;
                }
            }
            gw.G0.resize((size_t)nb * nb);
            for (int32_t i = 0; i < nb; ++i) {
                const double* vi = gw.V.data() + (size_t)i * D;
                for (int32_t j = 0; j <= i; ++j) {
                    const double* dkj = gw.dk.data() + (size_t)j * D;
                    double rs = 0.0;
                    #pragma omp simd reduction(+:rs)
                    for (int32_t k = 0; k < D; ++k) rs += vi[k] * dkj[k];
                    gw.G0[i * nb + j] = rs;
                    gw.G0[j * nb + i] = rs;
                }
            }
            gw.chosen_L.resize((size_t)nb * nb);
            gw.chosen_c = 0.0;
        }

        for (int32_t ai = 0; ai < n_alphas; ++ai) {
            const double a_val = alphas[ai];
            double gmax_after = 0.0;
            bool chol_ok = true;
            for (int32_t g = 0; g < n_grp; ++g) {
                SeedGroup& gw = groups[g];
                const int32_t nb = gw.nb;
                const double c_scale = a_val / (double)nb;
                S_mat.resize((size_t)nb * nb);
                L_mat.resize((size_t)nb * nb);
                X_gram.resize((size_t)nb * nb);
                for (int32_t idx = 0; idx < nb * nb; ++idx) S_mat[idx] = c_scale * gw.G0[idx];
                for (int32_t d = 0; d < nb; ++d) S_mat[d * nb + d] += 1.0;
                if (!cholesky_decomp_small(nb, S_mat.data(), L_mat.data())) {
                    chol_ok = false;
                    break;
                }
                cholesky_solve_small(nb, nb, L_mat.data(), gw.G0.data(), X_gram.data());
                for (int32_t d = 0; d < nb; ++d) {
                    double sig_sq = X_gram[d * nb + d];
                    if (sig_sq < 0.0) sig_sq = 0.0;
                    const double g_after = std::sqrt(sig_sq + 1e-8) / gw.thr;
                    if (g_after > gmax_after) gmax_after = g_after;
                }
                gw.chosen_L.swap(L_mat);
                gw.chosen_c = c_scale;
            }
            if (chol_ok && gmax_after < update_target) break;
        }

        for (int32_t g = 0; g < n_grp; ++g) {
            SeedGroup& gw = groups[g];
            const int32_t cid = gw.cid;
            const int32_t nb = gw.nb;
            const double c_scale = gw.chosen_c;
            if (c_scale <= 0.0) continue;
            touched_clusters[cid] = 1;

            double* cov_c = covs_cur + (size_t)cid * (size_t)D2;
            for (int32_t r = 0; r < nb; ++r) {
                const double* dkr = gw.dk.data() + (size_t)r * D;
                for (int32_t i = 0; i < D; ++i) {
                    const double sdi = c_scale * dkr[i];
                    double* crow = cov_c + (size_t)i * D;
                    #pragma omp simd
                    for (int32_t j = 0; j < D; ++j) crow[j] += sdi * dkr[j];
                }
            }

            S_inv_V.resize((size_t)nb * D);
            cholesky_solve_small(nb, D, gw.chosen_L.data(), gw.V.data(), S_inv_V.data());
            double* inv_c = inv_covs + (size_t)cid * (size_t)D2;
            for (int32_t r = 0; r < nb; ++r) {
                const double* vr = gw.V.data() + (size_t)r * D;
                const double* svr = S_inv_V.data() + (size_t)r * D;
                for (int32_t i = 0; i < D; ++i) {
                    const double cvri = c_scale * vr[i];
                    double* irow = inv_c + (size_t)i * D;
                    #pragma omp simd
                    for (int32_t j = 0; j < D; ++j) irow[j] -= cvri * svr[j];
                }
            }
            for (int32_t i = 0; i < D; ++i) {
                for (int32_t j = 0; j < i; ++j) {
                    const double avg = 0.5 * (inv_c[i * D + j] + inv_c[j * D + i]);
                    inv_c[i * D + j] = avg;
                    inv_c[j * D + i] = avg;
                }
            }
        }
        ++n_updated;
    }
    return n_updated;
}

} // extern "C"
