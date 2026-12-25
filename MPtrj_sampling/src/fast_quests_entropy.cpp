#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <limits>
#include <algorithm>
#include <immintrin.h>
#include <omp.h>

#if defined(__AVX512F__)
static inline __m256d hsum4x512d(__m512d a0, __m512d a1, __m512d a2, __m512d a3) {
    __m256d s0 = _mm256_add_pd(_mm512_castpd512_pd256(a0), _mm512_extractf64x4_pd(a0, 1));
    __m256d s1 = _mm256_add_pd(_mm512_castpd512_pd256(a1), _mm512_extractf64x4_pd(a1, 1));
    __m256d s2 = _mm256_add_pd(_mm512_castpd512_pd256(a2), _mm512_extractf64x4_pd(a2, 1));
    __m256d s3 = _mm256_add_pd(_mm512_castpd512_pd256(a3), _mm512_extractf64x4_pd(a3, 1));
    __m256d h01 = _mm256_hadd_pd(s0, s1);
    __m256d h23 = _mm256_hadd_pd(s2, s3);
    __m128d lo01 = _mm256_castpd256_pd128(h01);
    __m128d hi01 = _mm256_extractf128_pd(h01, 1);
    __m128d lo23 = _mm256_castpd256_pd128(h23);
    __m128d hi23 = _mm256_extractf128_pd(h23, 1);
    __m128d sum01 = _mm_add_pd(lo01, hi01);
    __m128d sum23 = _mm_add_pd(lo23, hi23);
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(sum01), sum23, 1);
}

static inline double hsum1x512d(__m512d a0) {
    __m256d s0 = _mm256_add_pd(_mm512_castpd512_pd256(a0), _mm512_extractf64x4_pd(a0, 1));
    __m128d q0 = _mm_add_pd(_mm256_castpd256_pd128(s0), _mm256_extractf128_pd(s0, 1));
    q0 = _mm_hadd_pd(q0, q0);
    return _mm_cvtsd_f64(q0);
}
#elif defined(__AVX2__)
static inline __m256d hsum4x256d(__m256d s0, __m256d s1, __m256d s2, __m256d s3) {
    __m256d h01 = _mm256_hadd_pd(s0, s1);
    __m256d h23 = _mm256_hadd_pd(s2, s3);
    __m128d sum01 = _mm_add_pd(_mm256_castpd256_pd128(h01), _mm256_extractf128_pd(h01, 1));
    __m128d sum23 = _mm_add_pd(_mm256_castpd256_pd128(h23), _mm256_extractf128_pd(h23, 1));
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(sum01), sum23, 1);
}

static inline double hsum1x256d(__m256d s0) {
    __m128d q0 = _mm_add_pd(_mm256_castpd256_pd128(s0), _mm256_extractf128_pd(s0, 1));
    q0 = _mm_hadd_pd(q0, q0);
    return _mm_cvtsd_f64(q0);
}
#endif

extern "C" void gather_and_bucket_dataset_f32(
    const float* union_desc,
    const uint8_t* union_elem,
    const int64_t* union_offsets,
    const int64_t* sel_u_pos,
    int64_t K,
    int64_t D,
    int64_t n_elems,
    int nthreads,
    float* out_X_all,
    uint8_t* out_X_elem,
    float* out_X_bucketed,
    int64_t* out_elem_offsets
) {
    if (nthreads < 1) nthreads = 1;
    std::vector<int64_t> ds_offs(K + 1, 0);
    for (int64_t f = 0; f < K; ++f) {
        int64_t u = sel_u_pos[f];
        ds_offs[f + 1] = ds_offs[f] + (union_offsets[u + 1] - union_offsets[u]);
    }

    std::vector<int64_t> hist(nthreads * n_elems, 0);
    std::vector<int64_t> cursor(nthreads * n_elems, 0);

    #pragma omp parallel num_threads(nthreads)
    {
        int tid = omp_get_thread_num();
        int64_t f0 = (K * tid) / nthreads;
        int64_t f1 = (K * (tid + 1)) / nthreads;
        int64_t* my_hist = hist.data() + tid * n_elems;

        for (int64_t f = f0; f < f1; ++f) {
            int64_t u = sel_u_pos[f];
            int64_t src_a0 = union_offsets[u];
            int64_t len = union_offsets[u + 1] - src_a0;
            int64_t dst_a0 = ds_offs[f];
            if (len > 0) {
                std::memcpy(out_X_all + dst_a0 * D, union_desc + src_a0 * D, static_cast<size_t>(len * D) * sizeof(float));
                std::memcpy(out_X_elem + dst_a0, union_elem + src_a0, static_cast<size_t>(len) * sizeof(uint8_t));
                for (int64_t a = 0; a < len; ++a) {
                    uint8_t el = union_elem[src_a0 + a];
                    if (el < n_elems) my_hist[el]++;
                }
            }
        }

        #pragma omp barrier

        #pragma omp single
        {
            out_elem_offsets[0] = 0;
            for (int64_t e = 0; e < n_elems; ++e) {
                int64_t col_sum = 0;
                for (int t = 0; t < nthreads; ++t) {
                    cursor[t * n_elems + e] = col_sum;
                    col_sum += hist[t * n_elems + e];
                }
                out_elem_offsets[e + 1] = out_elem_offsets[e] + col_sum;
                for (int t = 0; t < nthreads; ++t) {
                    cursor[t * n_elems + e] += out_elem_offsets[e];
                }
            }
        } // implicit barrier

        int64_t* my_cur = cursor.data() + tid * n_elems;
        for (int64_t f = f0; f < f1; ++f) {
            int64_t u = sel_u_pos[f];
            int64_t src_a0 = union_offsets[u];
            int64_t len = union_offsets[u + 1] - src_a0;
            for (int64_t a = 0; a < len; ++a) {
                uint8_t el = union_elem[src_a0 + a];
                if (el < n_elems) {
                    int64_t pos = my_cur[el]++;
                    std::memcpy(out_X_bucketed + pos * D, union_desc + (src_a0 + a) * D, static_cast<size_t>(D) * sizeof(float));
                }
            }
        }
    }
}

extern "C" void quests_delta_entropy_lse_f32(
    const float* Y_in,
    int64_t M,
    const float* X_in,
    int64_t N,
    int64_t D,
    double h,
    int nthreads,
    double* out_dH,
    double* out_min_dist
) {
    if (M <= 0) return;
    if (N <= 0) {
        const double inf = std::numeric_limits<double>::infinity();
        for (int64_t i = 0; i < M; ++i) {
            out_dH[i] = inf;
            if (out_min_dist) out_min_dist[i] = inf;
        }
        return;
    }

    if (nthreads < 1) nthreads = 1;
    const int64_t DP = ((D + 7) / 8) * 8;
    const double two_h2 = 2.0 * h * h;
    const double inv_2h2 = 1.0 / two_h2;
    const double CUT_U = 55.0;

    const int64_t BY_MAX = 65536;
    const int64_t BX = 8192;

    std::vector<double> Y_pad;
    std::vector<float> X_tile(BX * DP, 0.0f);
    std::vector<double> m_arr;
    std::vector<double> s_arr;

    for (int64_t y0 = 0; y0 < M; y0 += BY_MAX) {
        const int64_t Mb = std::min(BY_MAX, M - y0);
        const int64_t Mb4 = (Mb / 4) * 4;
        Y_pad.assign(Mb * DP, 0.0);
        m_arr.assign(Mb, 1e300);
        s_arr.assign(Mb, 0.0);

        #pragma omp parallel num_threads(nthreads)
        {
            #pragma omp for schedule(static)
            for (int64_t i = 0; i < Mb; ++i) {
                const float* src = Y_in + (y0 + i) * D;
                double* dst = Y_pad.data() + i * DP;
                for (int64_t d = 0; d < D; ++d) {
                    dst[d] = static_cast<double>(src[d]);
                }
            }

            for (int64_t x0 = 0; x0 < N; x0 += BX) {
                const int64_t cur_bx = std::min(BX, N - x0);

                #pragma omp for schedule(static)
                for (int64_t j = 0; j < cur_bx; ++j) {
                    const float* src = X_in + (x0 + j) * D;
                    float* dst = X_tile.data() + j * DP;
                    std::memcpy(dst, src, static_cast<size_t>(D) * sizeof(float));
                    for (int64_t d = D; d < DP; ++d) dst[d] = 0.0f;
                }

                #pragma omp for schedule(static)
                for (int64_t i4 = 0; i4 < Mb4; i4 += 4) {
                    const double* y_ptr0 = Y_pad.data() + (i4 + 0) * DP;
                    const double* y_ptr1 = Y_pad.data() + (i4 + 1) * DP;
                    const double* y_ptr2 = Y_pad.data() + (i4 + 2) * DP;
                    const double* y_ptr3 = Y_pad.data() + (i4 + 3) * DP;

                    double m0 = m_arr[i4 + 0], m1 = m_arr[i4 + 1], m2 = m_arr[i4 + 2], m3 = m_arr[i4 + 3];
                    double s0 = s_arr[i4 + 0], s1 = s_arr[i4 + 1], s2 = s_arr[i4 + 2], s3 = s_arr[i4 + 3];

                    double th0 = (s0 == 0.0) ? 1e300 : ((m0 + CUT_U) * two_h2);
                    double th1 = (s1 == 0.0) ? 1e300 : ((m1 + CUT_U) * two_h2);
                    double th2 = (s2 == 0.0) ? 1e300 : ((m2 + CUT_U) * two_h2);
                    double th3 = (s3 == 0.0) ? 1e300 : ((m3 + CUT_U) * two_h2);

#if defined(__AVX512F__)
                    __m256d thresh_v = _mm256_set_pd(th3, th2, th1, th0);
                    if (DP == 64) {
                        const __m512d y0_0 = _mm512_loadu_pd(y_ptr0 + 0);
                        const __m512d y0_1 = _mm512_loadu_pd(y_ptr0 + 8);
                        const __m512d y0_2 = _mm512_loadu_pd(y_ptr0 + 16);
                        const __m512d y0_3 = _mm512_loadu_pd(y_ptr0 + 24);
                        const __m512d y0_4 = _mm512_loadu_pd(y_ptr0 + 32);
                        const __m512d y0_5 = _mm512_loadu_pd(y_ptr0 + 40);
                        const __m512d y0_6 = _mm512_loadu_pd(y_ptr0 + 48);
                        const __m512d y0_7 = _mm512_loadu_pd(y_ptr0 + 56);

                        const __m512d y1_0 = _mm512_loadu_pd(y_ptr1 + 0);
                        const __m512d y1_1 = _mm512_loadu_pd(y_ptr1 + 8);
                        const __m512d y1_2 = _mm512_loadu_pd(y_ptr1 + 16);
                        const __m512d y1_3 = _mm512_loadu_pd(y_ptr1 + 24);
                        const __m512d y1_4 = _mm512_loadu_pd(y_ptr1 + 32);
                        const __m512d y1_5 = _mm512_loadu_pd(y_ptr1 + 40);
                        const __m512d y1_6 = _mm512_loadu_pd(y_ptr1 + 48);
                        const __m512d y1_7 = _mm512_loadu_pd(y_ptr1 + 56);

                        const __m512d y2_0 = _mm512_loadu_pd(y_ptr2 + 0);
                        const __m512d y2_1 = _mm512_loadu_pd(y_ptr2 + 8);
                        const __m512d y2_2 = _mm512_loadu_pd(y_ptr2 + 16);
                        const __m512d y2_3 = _mm512_loadu_pd(y_ptr2 + 24);
                        const __m512d y2_4 = _mm512_loadu_pd(y_ptr2 + 32);
                        const __m512d y2_5 = _mm512_loadu_pd(y_ptr2 + 40);
                        const __m512d y2_6 = _mm512_loadu_pd(y_ptr2 + 48);
                        const __m512d y2_7 = _mm512_loadu_pd(y_ptr2 + 56);

                        const __m512d y3_0 = _mm512_loadu_pd(y_ptr3 + 0);
                        const __m512d y3_1 = _mm512_loadu_pd(y_ptr3 + 8);
                        const __m512d y3_2 = _mm512_loadu_pd(y_ptr3 + 16);
                        const __m512d y3_3 = _mm512_loadu_pd(y_ptr3 + 24);
                        const __m512d y3_4 = _mm512_loadu_pd(y_ptr3 + 32);
                        const __m512d y3_5 = _mm512_loadu_pd(y_ptr3 + 40);
                        const __m512d y3_6 = _mm512_loadu_pd(y_ptr3 + 48);
                        const __m512d y3_7 = _mm512_loadu_pd(y_ptr3 + 56);

                        for (int64_t j = 0; j < cur_bx; ++j) {
                            const float* xj = X_tile.data() + j * 64;
                            __m512d x0v = _mm512_cvtps_pd(_mm256_loadu_ps(xj + 0));
                            __m512d d0 = _mm512_sub_pd(y0_0, x0v); __m512d a0 = _mm512_mul_pd(d0, d0);
                            __m512d d1 = _mm512_sub_pd(y1_0, x0v); __m512d a1 = _mm512_mul_pd(d1, d1);
                            __m512d d2 = _mm512_sub_pd(y2_0, x0v); __m512d a2 = _mm512_mul_pd(d2, d2);
                            __m512d d3 = _mm512_sub_pd(y3_0, x0v); __m512d a3 = _mm512_mul_pd(d3, d3);

                            __m512d x1v = _mm512_cvtps_pd(_mm256_loadu_ps(xj + 8));
                            d0 = _mm512_sub_pd(y0_1, x1v); a0 = _mm512_fmadd_pd(d0, d0, a0);
                            d1 = _mm512_sub_pd(y1_1, x1v); a1 = _mm512_fmadd_pd(d1, d1, a1);
                            d2 = _mm512_sub_pd(y2_1, x1v); a2 = _mm512_fmadd_pd(d2, d2, a2);
                            d3 = _mm512_sub_pd(y3_1, x1v); a3 = _mm512_fmadd_pd(d3, d3, a3);

                            __m512d x2v = _mm512_cvtps_pd(_mm256_loadu_ps(xj + 16));
                            d0 = _mm512_sub_pd(y0_2, x2v); a0 = _mm512_fmadd_pd(d0, d0, a0);
                            d1 = _mm512_sub_pd(y1_2, x2v); a1 = _mm512_fmadd_pd(d1, d1, a1);
                            d2 = _mm512_sub_pd(y2_2, x2v); a2 = _mm512_fmadd_pd(d2, d2, a2);
                            d3 = _mm512_sub_pd(y3_2, x2v); a3 = _mm512_fmadd_pd(d3, d3, a3);

                            __m512d x3v = _mm512_cvtps_pd(_mm256_loadu_ps(xj + 24));
                            d0 = _mm512_sub_pd(y0_3, x3v); a0 = _mm512_fmadd_pd(d0, d0, a0);
                            d1 = _mm512_sub_pd(y1_3, x3v); a1 = _mm512_fmadd_pd(d1, d1, a1);
                            d2 = _mm512_sub_pd(y2_3, x3v); a2 = _mm512_fmadd_pd(d2, d2, a2);
                            d3 = _mm512_sub_pd(y3_3, x3v); a3 = _mm512_fmadd_pd(d3, d3, a3);

                            __m512d x4v = _mm512_cvtps_pd(_mm256_loadu_ps(xj + 32));
                            d0 = _mm512_sub_pd(y0_4, x4v); a0 = _mm512_fmadd_pd(d0, d0, a0);
                            d1 = _mm512_sub_pd(y1_4, x4v); a1 = _mm512_fmadd_pd(d1, d1, a1);
                            d2 = _mm512_sub_pd(y2_4, x4v); a2 = _mm512_fmadd_pd(d2, d2, a2);
                            d3 = _mm512_sub_pd(y3_4, x4v); a3 = _mm512_fmadd_pd(d3, d3, a3);

                            __m512d x5v = _mm512_cvtps_pd(_mm256_loadu_ps(xj + 40));
                            d0 = _mm512_sub_pd(y0_5, x5v); a0 = _mm512_fmadd_pd(d0, d0, a0);
                            d1 = _mm512_sub_pd(y1_5, x5v); a1 = _mm512_fmadd_pd(d1, d1, a1);
                            d2 = _mm512_sub_pd(y2_5, x5v); a2 = _mm512_fmadd_pd(d2, d2, a2);
                            d3 = _mm512_sub_pd(y3_5, x5v); a3 = _mm512_fmadd_pd(d3, d3, a3);

                            __m512d x6v = _mm512_cvtps_pd(_mm256_loadu_ps(xj + 48));
                            d0 = _mm512_sub_pd(y0_6, x6v); a0 = _mm512_fmadd_pd(d0, d0, a0);
                            d1 = _mm512_sub_pd(y1_6, x6v); a1 = _mm512_fmadd_pd(d1, d1, a1);
                            d2 = _mm512_sub_pd(y2_6, x6v); a2 = _mm512_fmadd_pd(d2, d2, a2);
                            d3 = _mm512_sub_pd(y3_6, x6v); a3 = _mm512_fmadd_pd(d3, d3, a3);

                            __m512d x7v = _mm512_cvtps_pd(_mm256_loadu_ps(xj + 56));
                            d0 = _mm512_sub_pd(y0_7, x7v); a0 = _mm512_fmadd_pd(d0, d0, a0);
                            d1 = _mm512_sub_pd(y1_7, x7v); a1 = _mm512_fmadd_pd(d1, d1, a1);
                            d2 = _mm512_sub_pd(y2_7, x7v); a2 = _mm512_fmadd_pd(d2, d2, a2);
                            d3 = _mm512_sub_pd(y3_7, x7v); a3 = _mm512_fmadd_pd(d3, d3, a3);

                            __m256d d2_v = hsum4x512d(a0, a1, a2, a3);
                            __mmask8 mask = _mm256_cmp_pd_mask(d2_v, thresh_v, _CMP_LT_OQ);
                            if (__builtin_expect(mask != 0, 0)) {
                                alignas(32) double d2_arr[4];
                                _mm256_store_pd(d2_arr, d2_v);
                                if (mask & 1) {
                                    double u = d2_arr[0] * inv_2h2;
                                    if (s0 == 0.0) { m0 = u; s0 = 1.0; th0 = (m0 + CUT_U) * two_h2; }
                                    else if (u < m0) { s0 = s0 * std::exp(u - m0) + 1.0; m0 = u; th0 = (m0 + CUT_U) * two_h2; }
                                    else { s0 += std::exp(m0 - u); }
                                }
                                if (mask & 2) {
                                    double u = d2_arr[1] * inv_2h2;
                                    if (s1 == 0.0) { m1 = u; s1 = 1.0; th1 = (m1 + CUT_U) * two_h2; }
                                    else if (u < m1) { s1 = s1 * std::exp(u - m1) + 1.0; m1 = u; th1 = (m1 + CUT_U) * two_h2; }
                                    else { s1 += std::exp(m1 - u); }
                                }
                                if (mask & 4) {
                                    double u = d2_arr[2] * inv_2h2;
                                    if (s2 == 0.0) { m2 = u; s2 = 1.0; th2 = (m2 + CUT_U) * two_h2; }
                                    else if (u < m2) { s2 = s2 * std::exp(u - m2) + 1.0; m2 = u; th2 = (m2 + CUT_U) * two_h2; }
                                    else { s2 += std::exp(m2 - u); }
                                }
                                if (mask & 8) {
                                    double u = d2_arr[3] * inv_2h2;
                                    if (s3 == 0.0) { m3 = u; s3 = 1.0; th3 = (m3 + CUT_U) * two_h2; }
                                    else if (u < m3) { s3 = s3 * std::exp(u - m3) + 1.0; m3 = u; th3 = (m3 + CUT_U) * two_h2; }
                                    else { s3 += std::exp(m3 - u); }
                                }
                                thresh_v = _mm256_set_pd(th3, th2, th1, th0);
                            }
                        }
                    } else {
                        for (int64_t j = 0; j < cur_bx; ++j) {
                            const float* xj = X_tile.data() + j * DP;
                            __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
                            __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
                            for (int64_t d = 0; d < DP; d += 8) {
                                __m512d xv = _mm512_cvtps_pd(_mm256_loadu_ps(xj + d));
                                __m512d d0 = _mm512_sub_pd(_mm512_loadu_pd(y_ptr0 + d), xv); a0 = _mm512_fmadd_pd(d0, d0, a0);
                                __m512d d1 = _mm512_sub_pd(_mm512_loadu_pd(y_ptr1 + d), xv); a1 = _mm512_fmadd_pd(d1, d1, a1);
                                __m512d d2 = _mm512_sub_pd(_mm512_loadu_pd(y_ptr2 + d), xv); a2 = _mm512_fmadd_pd(d2, d2, a2);
                                __m512d d3 = _mm512_sub_pd(_mm512_loadu_pd(y_ptr3 + d), xv); a3 = _mm512_fmadd_pd(d3, d3, a3);
                            }
                            __m256d d2_v = hsum4x512d(a0, a1, a2, a3);
                            __mmask8 mask = _mm256_cmp_pd_mask(d2_v, thresh_v, _CMP_LT_OQ);
                            if (__builtin_expect(mask != 0, 0)) {
                                alignas(32) double d2_arr[4];
                                _mm256_store_pd(d2_arr, d2_v);
                                if (mask & 1) {
                                    double u = d2_arr[0] * inv_2h2;
                                    if (s0 == 0.0) { m0 = u; s0 = 1.0; th0 = (m0 + CUT_U) * two_h2; }
                                    else if (u < m0) { s0 = s0 * std::exp(u - m0) + 1.0; m0 = u; th0 = (m0 + CUT_U) * two_h2; }
                                    else { s0 += std::exp(m0 - u); }
                                }
                                if (mask & 2) {
                                    double u = d2_arr[1] * inv_2h2;
                                    if (s1 == 0.0) { m1 = u; s1 = 1.0; th1 = (m1 + CUT_U) * two_h2; }
                                    else if (u < m1) { s1 = s1 * std::exp(u - m1) + 1.0; m1 = u; th1 = (m1 + CUT_U) * two_h2; }
                                    else { s1 += std::exp(m1 - u); }
                                }
                                if (mask & 4) {
                                    double u = d2_arr[2] * inv_2h2;
                                    if (s2 == 0.0) { m2 = u; s2 = 1.0; th2 = (m2 + CUT_U) * two_h2; }
                                    else if (u < m2) { s2 = s2 * std::exp(u - m2) + 1.0; m2 = u; th2 = (m2 + CUT_U) * two_h2; }
                                    else { s2 += std::exp(m2 - u); }
                                }
                                if (mask & 8) {
                                    double u = d2_arr[3] * inv_2h2;
                                    if (s3 == 0.0) { m3 = u; s3 = 1.0; th3 = (m3 + CUT_U) * two_h2; }
                                    else if (u < m3) { s3 = s3 * std::exp(u - m3) + 1.0; m3 = u; th3 = (m3 + CUT_U) * two_h2; }
                                    else { s3 += std::exp(m3 - u); }
                                }
                                thresh_v = _mm256_set_pd(th3, th2, th1, th0);
                            }
                        }
                    }
#elif defined(__AVX2__)
                    __m256d thresh_v = _mm256_set_pd(th3, th2, th1, th0);
                    for (int64_t j = 0; j < cur_bx; ++j) {
                        const float* xj = X_tile.data() + j * DP;
                        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
                        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
                        for (int64_t d = 0; d < DP; d += 4) {
                            __m256d xv = _mm256_cvtps_pd(_mm_loadu_ps(xj + d));
                            __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(y_ptr0 + d), xv); a0 = _mm256_fmadd_pd(d0, d0, a0);
                            __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(y_ptr1 + d), xv); a1 = _mm256_fmadd_pd(d1, d1, a1);
                            __m256d d2 = _mm256_sub_pd(_mm256_loadu_pd(y_ptr2 + d), xv); a2 = _mm256_fmadd_pd(d2, d2, a2);
                            __m256d d3 = _mm256_sub_pd(_mm256_loadu_pd(y_ptr3 + d), xv); a3 = _mm256_fmadd_pd(d3, d3, a3);
                        }
                        __m256d d2_v = hsum4x256d(a0, a1, a2, a3);
                        int mask = _mm256_movemask_pd(_mm256_cmp_pd(d2_v, thresh_v, _CMP_LT_OQ));
                        if (__builtin_expect(mask != 0, 0)) {
                            alignas(32) double d2_arr[4];
                            _mm256_store_pd(d2_arr, d2_v);
                            if (mask & 1) {
                                double u = d2_arr[0] * inv_2h2;
                                if (s0 == 0.0) { m0 = u; s0 = 1.0; th0 = (m0 + CUT_U) * two_h2; }
                                else if (u < m0) { s0 = s0 * std::exp(u - m0) + 1.0; m0 = u; th0 = (m0 + CUT_U) * two_h2; }
                                else { s0 += std::exp(m0 - u); }
                            }
                            if (mask & 2) {
                                double u = d2_arr[1] * inv_2h2;
                                if (s1 == 0.0) { m1 = u; s1 = 1.0; th1 = (m1 + CUT_U) * two_h2; }
                                else if (u < m1) { s1 = s1 * std::exp(u - m1) + 1.0; m1 = u; th1 = (m1 + CUT_U) * two_h2; }
                                else { s1 += std::exp(m1 - u); }
                            }
                            if (mask & 4) {
                                double u = d2_arr[2] * inv_2h2;
                                if (s2 == 0.0) { m2 = u; s2 = 1.0; th2 = (m2 + CUT_U) * two_h2; }
                                else if (u < m2) { s2 = s2 * std::exp(u - m2) + 1.0; m2 = u; th2 = (m2 + CUT_U) * two_h2; }
                                else { s2 += std::exp(m2 - u); }
                            }
                            if (mask & 8) {
                                double u = d2_arr[3] * inv_2h2;
                                if (s3 == 0.0) { m3 = u; s3 = 1.0; th3 = (m3 + CUT_U) * two_h2; }
                                else if (u < m3) { s3 = s3 * std::exp(u - m3) + 1.0; m3 = u; th3 = (m3 + CUT_U) * two_h2; }
                                else { s3 += std::exp(m3 - u); }
                            }
                            thresh_v = _mm256_set_pd(th3, th2, th1, th0);
                        }
                    }
#else
                    for (int64_t j = 0; j < cur_bx; ++j) {
                        const float* xj = X_tile.data() + j * DP;
                        double d2_0 = 0.0, d2_1 = 0.0, d2_2 = 0.0, d2_3 = 0.0;
                        for (int64_t d = 0; d < DP; ++d) {
                            double xv = static_cast<double>(xj[d]);
                            double r0 = y_ptr0[d] - xv; d2_0 += r0 * r0;
                            double r1 = y_ptr1[d] - xv; d2_1 += r1 * r1;
                            double r2 = y_ptr2[d] - xv; d2_2 += r2 * r2;
                            double r3 = y_ptr3[d] - xv; d2_3 += r3 * r3;
                        }
                        if (d2_0 < th0) {
                            double u = d2_0 * inv_2h2;
                            if (s0 == 0.0) { m0 = u; s0 = 1.0; th0 = (m0 + CUT_U) * two_h2; }
                            else if (u < m0) { s0 = s0 * std::exp(u - m0) + 1.0; m0 = u; th0 = (m0 + CUT_U) * two_h2; }
                            else { s0 += std::exp(m0 - u); }
                        }
                        if (d2_1 < th1) {
                            double u = d2_1 * inv_2h2;
                            if (s1 == 0.0) { m1 = u; s1 = 1.0; th1 = (m1 + CUT_U) * two_h2; }
                            else if (u < m1) { s1 = s1 * std::exp(u - m1) + 1.0; m1 = u; th1 = (m1 + CUT_U) * two_h2; }
                            else { s1 += std::exp(m1 - u); }
                        }
                        if (d2_2 < th2) {
                            double u = d2_2 * inv_2h2;
                            if (s2 == 0.0) { m2 = u; s2 = 1.0; th2 = (m2 + CUT_U) * two_h2; }
                            else if (u < m2) { s2 = s2 * std::exp(u - m2) + 1.0; m2 = u; th2 = (m2 + CUT_U) * two_h2; }
                            else { s2 += std::exp(m2 - u); }
                        }
                        if (d2_3 < th3) {
                            double u = d2_3 * inv_2h2;
                            if (s3 == 0.0) { m3 = u; s3 = 1.0; th3 = (m3 + CUT_U) * two_h2; }
                            else if (u < m3) { s3 = s3 * std::exp(u - m3) + 1.0; m3 = u; th3 = (m3 + CUT_U) * two_h2; }
                            else { s3 += std::exp(m3 - u); }
                        }
                    }
#endif
                    m_arr[i4 + 0] = m0; m_arr[i4 + 1] = m1; m_arr[i4 + 2] = m2; m_arr[i4 + 3] = m3;
                    s_arr[i4 + 0] = s0; s_arr[i4 + 1] = s1; s_arr[i4 + 2] = s2; s_arr[i4 + 3] = s3;
                }

                #pragma omp single
                {
                    for (int64_t i = Mb4; i < Mb; ++i) {
                        const double* y_ptr = Y_pad.data() + i * DP;
                        double mi = m_arr[i];
                        double si = s_arr[i];
                        double thi = (si == 0.0) ? 1e300 : ((mi + CUT_U) * two_h2);
                        for (int64_t j = 0; j < cur_bx; ++j) {
                            const float* xj = X_tile.data() + j * DP;
                            double d2 = 0.0;
#if defined(__AVX512F__)
                            __m512d acc = _mm512_setzero_pd();
                            for (int64_t d = 0; d < DP; d += 8) {
                                __m512d xv = _mm512_cvtps_pd(_mm256_loadu_ps(xj + d));
                                __m512d dv = _mm512_sub_pd(_mm512_loadu_pd(y_ptr + d), xv);
                                acc = _mm512_fmadd_pd(dv, dv, acc);
                            }
                            d2 = hsum1x512d(acc);
#elif defined(__AVX2__)
                            __m256d acc = _mm256_setzero_pd();
                            for (int64_t d = 0; d < DP; d += 4) {
                                __m256d xv = _mm256_cvtps_pd(_mm_loadu_ps(xj + d));
                                __m256d dv = _mm256_sub_pd(_mm256_loadu_pd(y_ptr + d), xv);
                                acc = _mm256_fmadd_pd(dv, dv, acc);
                            }
                            d2 = hsum1x256d(acc);
#else
                            for (int64_t d = 0; d < DP; ++d) {
                                double dv = y_ptr[d] - static_cast<double>(xj[d]);
                                d2 += dv * dv;
                            }
#endif
                            if (d2 < thi) {
                                double u = d2 * inv_2h2;
                                if (si == 0.0) { mi = u; si = 1.0; thi = (mi + CUT_U) * two_h2; }
                                else if (u < mi) { si = si * std::exp(u - mi) + 1.0; mi = u; thi = (mi + CUT_U) * two_h2; }
                                else { si += std::exp(mi - u); }
                            }
                        }
                        m_arr[i] = mi;
                        s_arr[i] = si;
                    }
                }
            }

            #pragma omp for schedule(static)
            for (int64_t i = 0; i < Mb; ++i) {
                out_dH[y0 + i] = m_arr[i] - std::log(s_arr[i]);
                if (out_min_dist) {
                    out_min_dist[y0 + i] = std::sqrt(std::max(0.0, m_arr[i] * two_h2));
                }
            }
        }
    }
}
