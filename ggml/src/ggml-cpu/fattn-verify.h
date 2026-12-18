// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "vec.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)

// Use the same four accumulators and horizontal reduction as ggml_vec_dot_f16_f32.
// Full rows are shared. Partial visibility uses the regular per-query dot.
template<int N>
static inline void ggml_cpu_fa_verify_dot(const ggml_fp16_t * k, const float (&q)[N][512], int d, float * score) {
    static_assert(GGML_F16_DOT_ARR == 4 && GGML_F16_DOT_EPR == GGML_F32_EPR, "unexpected F16 lane grouping");
    GGML_F16_DOT_VEC acc[N][4] = {};
    for (int i = 0; i < d; i += GGML_F16_DOT_STEP) {
#if defined(__GNUC__)
#pragma GCC unroll 4
#endif
        for (int b = 0; b < 4; ++b) {
            const int offset = i + b*GGML_F16_DOT_EPR;
            const auto x = GGML_F16_DOT_VEC_LOAD(k + offset, b);
            for (int j = 0; j < N; ++j) {
                acc[j][b] = GGML_F32_VEC_FMA(acc[j][b], x, GGML_F32_VEC_LOAD(q[j] + offset));
            }
        }
    }
    for (int j = 0; j < N; ++j) {
        const auto a = GGML_F32_VEC_ADD(acc[j][0], acc[j][1]);
        const auto b = GGML_F32_VEC_ADD(acc[j][2], acc[j][3]);
        const auto t = GGML_F32_VEC_ADD(a, b);
#if defined(__AVX512F__)
        score[j] = _mm512_reduce_add_ps(t);
#else
        __m128 r = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
        r = _mm_add_ps(r, _mm_movehl_ps(r, r));
        score[j] = _mm_cvtss_f32(_mm_add_ss(r, _mm_movehdup_ps(r)));
#endif
    }
}

// Scan each KV head once per query head across a short verification batch.
// Each query still sees its own mask and the original online softmax order.
template<int N, bool wide>
static void ggml_cpu_fa_verify_heads(const ggml_compute_params * params, ggml_tensor * dst) {
    using acc_t = typename std::conditional<wide, float, ggml_fp16_t>::type;
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2];
    const auto * mask = dst->src[3], * list = dst->src[5];
    const auto * rows = list ? (const int32_t *) list->data : nullptr;
    const auto * trait = ggml_get_type_traits_cpu(GGML_TYPE_F16);
    const auto pack = ggml_get_type_traits_cpu(trait->vec_dot_type)->from_float;
    const int d = (int) q->ne[0];
    const int64_t end = mask->ne[0];
    const int ratio = (int) (q->ne[2]/k->ne[2]);

    for (int h = params->ith; h < q->ne[2]; h += params->nth) {
        alignas(64) acc_t query[N][512];
        alignas(64) acc_t out[N][512] = {};
        float sum[N] = {}, peak[N];
        const ggml_fp16_t * masks[N];
        for (int j = 0; j < N; ++j) {
            peak[j] = -INFINITY;
            masks[j] = (const ggml_fp16_t *) ((const char *) mask->data + j*mask->nb[1]);
            pack((const float *) ((const char *) q->data + h*q->nb[2] + j*q->nb[1]), query[j], d);
        }

        for (int64_t c = 0; c < end; ++c) {
            const int64_t row = rows ? rows[c] : c;
            if (row < 0) {
                continue;
            }
            float add[N], weight[N] = {};
            int active = 0;
            for (int j = 0; j < N; ++j) {
                add[j] = GGML_CPU_FP16_TO_FP32(masks[j][c]);
                active += add[j] != -INFINITY;
            }
            if (!active) {
                continue;
            }
            const char * key = (const char *) k->data + row*k->nb[1] + (h/ratio)*k->nb[2];
            const auto * val = (const ggml_fp16_t *) ((const char *) v->data + row*v->nb[1] + (h/ratio)*v->nb[2]);
            float scores[N];
            if constexpr (wide) {
                if (active == N) {
                    ggml_cpu_fa_verify_dot((const ggml_fp16_t *) key, query, d, scores);
                }
            }
            for (int j = 0; j < N; ++j) {
                if (add[j] == -INFINITY) {
                    continue;
                }
                if (!wide || active != N) {
                    trait->vec_dot(d, &scores[j], 0, key, 0, query[j], 0, 1);
                }
                const float score = scores[j] + add[j];
                float rescale = 1.0f;
                weight[j] = 1.0f;
                if (score > peak[j]) {
                    rescale = expf(peak[j] - score);
                    peak[j] = score;
                    if constexpr (wide) {
                        ggml_vec_scale_f32(d, out[j], rescale);
                    } else {
                        ggml_vec_scale_f16(d, out[j], rescale);
                    }
                } else {
                    weight[j] = expf(score - peak[j]);
                }
                sum[j] = sum[j]*rescale + weight[j];
                if constexpr (!wide) {
                    ggml_vec_mad_f16(d, out[j], val, weight[j]);
                }
            }
            if constexpr (wide) {
                // Widen V once. A partially masked row must not update hidden
                // queries, even if the value vector contains a non-finite lane.
                auto update = [&](auto all) {
                    for (int i = 0; i < d; i += GGML_F32_EPR) {
                        const auto x = GGML_F16_DOT_VEC_LOAD(val + i, 0);
                        for (int j = 0; j < N; ++j) {
                            if (all || add[j] != -INFINITY) {
                                float * y = out[j] + i;
                                const auto u = GGML_F32_VEC_LOAD(y);
                                GGML_F32_VEC_STORE(y, GGML_F32_VEC_FMA(u, x, GGML_F32_VEC_SET1(weight[j])));
                            }
                        }
                    }
                };
                if (active == N) {
                    update(std::true_type{});
                } else {
                    update(std::false_type{});
                }
            }
        }
        for (int j = 0; j < N; ++j) {
            float * y = (float *) ((char *) dst->data + h*dst->nb[1] + j*dst->nb[2]);
            if constexpr (wide) {
                memcpy(y, out[j], d*sizeof(float));
            } else {
                for (int i = 0; i < d; ++i) {
                    y[i] = GGML_CPU_FP16_TO_FP32(out[j][i]);
                }
            }
            ggml_vec_scale_f32(d, y, sum[j] == 0.0f ? 0.0f : 1.0f/sum[j]);
        }
    }
}

// GGML_CPU_FA_VERIFY: unset or 1 = on (default), 0 = off (kill switch), trace = on and log each dispatch.
// The output is bit-identical to the regular one-chunk path, which is what these shapes take without it.
static bool ggml_cpu_fa_verify(const ggml_compute_params * params, ggml_tensor * dst) {
    static const int mode = [] {
        const char * s = std::getenv("GGML_CPU_FA_VERIFY");
        return !s ? 1 : (std::strcmp(s, "trace") == 0 ? 2 : (std::strcmp(s, "0") == 0 ? 0 : 1));
    }();
    if (!mode || dst->op != GGML_OP_FLASH_ATTN_EXT || params->nth < 1) {
        return false;
    }
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2];
    const auto * m = dst->src[3], * rows = dst->src[5];
    float p[3];
    memcpy(p, dst->op_params, sizeof(p));
    if (q->type != GGML_TYPE_F32 || q->ne[2] != 16 || q->ne[3] != 1 ||
            !((q->ne[0] == 256 && q->ne[1] >= 3 && k->ne[2] == 8) || (q->ne[0] == 512 && k->ne[2] == 2)) ||
            k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || k->ne[3] != 1 || !ggml_are_same_shape(k, v) ||
            !m || m->type != GGML_TYPE_F16 || m->nb[0] != sizeof(ggml_fp16_t) || m->ne[0] < 512 ||
            m->ne[1] != q->ne[1] || m->ne[2] != 1 || m->ne[3] != 1 ||
            (rows ? (rows->type != GGML_TYPE_I32 || !ggml_is_vector(rows) || rows->nb[0] != sizeof(int32_t) ||
                     rows->ne[0] != m->ne[0]) : k->ne[1] != m->ne[0]) ||
            p[0] != 1.0f || p[1] != 0 || p[2] != 0 || dst->src[4] || !ggml_is_contiguous(dst)) {
        return false;
    }
    for (int i = 6; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i]) {
            return false;
        }
    }
    // Follow the regular path's precision: an F32 dot type (F16 x F32 dot) keeps Q and the V
    // accumulator in F32, an F16 dot type keeps both in F16.
    const ggml_type dot = ggml_get_type_traits_cpu(k->type)->vec_dot_type;
    if (dot != GGML_TYPE_F16 && dot != GGML_TYPE_F32) {
        return false;
    }
    if (mode == 2 && params->ith == 0) {
        GGML_LOG_INFO("GGML_CPU_FA_VERIFY d=%d queries=%d cols=%d indexed=%d threads=%d\n",
                (int) q->ne[0], (int) q->ne[1], (int) m->ne[0], rows != nullptr, params->nth);
    }
    auto run = [&](auto width) {
        constexpr int n = decltype(width)::value;
        if (dot == GGML_TYPE_F32) {
            ggml_cpu_fa_verify_heads<n, true>(params, dst);
        } else {
            ggml_cpu_fa_verify_heads<n, false>(params, dst);
        }
    };
    switch (q->ne[1]) {
        case 2: run(std::integral_constant<int, 2>{}); break;
        case 3: run(std::integral_constant<int, 3>{}); break;
        case 4: run(std::integral_constant<int, 4>{}); break;
        default: return false;
    }
    return true;
}
#endif
