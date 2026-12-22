// SPDX-License-Identifier: AGPL-3.0-only
// CPU test for GGML_CUDA_MOE_SCALE_REDUCE: the fused per-element function of ggml/src/ggml-cuda/moe-scale-reduce.cuh
// against a literal port of the two passes it replaces (mul_mat_scale_id in place, then moe_weighted_reduction_col
// without an expert scale). Every output must have the same bits: scalar, per-expert and per-row-and-expert scales,
// skipped slots (id -1), strided ids, signed zeros and denormals.

#include "../ggml/src/ggml-cuda/moe-scale-reduce.cuh"

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// pass 1, as mul_mat_scale_id: dst[i] *= scale (byte strides), unchanged for id < 0
static void ref_scale_pass(std::vector<float> & e, const char * scale, const int32_t * ids, int64_t ne0, int64_t ne1, int64_t ne2,
                           int64_t ids_s0, int64_t ids_s1, size_t channel_stride, size_t expert_stride) {
    for (int64_t i = 0; i < ne0 * ne1 * ne2; ++i) {
        const int64_t i0 = i % ne0;
        const int64_t i1 = (i / ne0) % ne1;
        const int64_t i2 = i / (ne0 * ne1);
        const int64_t expert = ids[i1 * ids_s0 + i2 * ids_s1];
        if (expert < 0) {
            continue;
        }
        e[i] *= *(const float *) (scale + i0 * channel_stride + expert * expert_stride);
    }
}

#if defined(_MSC_VER) && !defined(__clang__)
#    define TEST_NOINLINE __declspec(noinline)
#else
#    define TEST_NOINLINE __attribute__((noinline))
#endif

// pass 2, as moe_weighted_reduction_col with expert_scale == nullptr (the scale is a runtime 1.0f there)
TEST_NOINLINE static float ref_reduce_col(const float * experts, const float * expert_scale, const float * weights,
                                                      int64_t n_embd, int n_expert_used, int64_t token, int64_t col) {
    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (experts[first_row * n_embd + col] * first_scale) * weights[first_row];
    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (experts[row * n_embd + col] * scale) * weights[row];
    }
    return sum;
}

static uint32_t bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

int main() {
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> uni(-2.0f, 2.0f);
    int64_t n_checked = 0;
    int     n_fail    = 0;

    const int64_t embds[]  = { 1, 63, 256, 2816 };
    const int     useds[]  = { 2, 8, 15 };
    const int64_t tokens[] = { 1, 5, 33 };
    for (int64_t n_embd : embds) {
    for (int n_used : useds) {
    for (int64_t n_tokens : tokens) {
    for (int mode = 0; mode < 3; ++mode) {          // 0 scalar, 1 per expert, 2 per row and expert
    for (int strided = 0; strided < 2; ++strided) { // ids as a view of [n_expert, n_tokens]
        const int64_t n_expert = 16 + n_used;
        std::vector<float> experts(n_embd * n_used * n_tokens);
        for (size_t i = 0; i < experts.size(); ++i) {
            const int r = (int) (rng() % 64);
            experts[i] = r == 0 ? -0.0f : r == 1 ? 0.0f : r == 2 ? 1e-40f : r == 3 ? -3e-39f : uni(rng);
        }
        std::vector<float> weights(n_used * n_tokens);
        for (float & w : weights) {
            w = uni(rng);
        }
        const int64_t ids_s0 = 1;
        const int64_t ids_s1 = strided ? n_expert : n_used;
        std::vector<int32_t> ids(ids_s1 * n_tokens, 777);
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int k = 0; k < n_used; ++k) {
                ids[k * ids_s0 + t * ids_s1] = rng() % 11 == 0 ? -1 : (int32_t) (rng() % n_expert);
            }
        }
        std::vector<float> scale(mode == 0 ? 1 : mode == 1 ? n_expert : n_embd * n_expert);
        for (float & s : scale) {
            s = rng() % 17 == 0 ? 0.0f : uni(rng) * 4.0f;
        }
        const size_t channel_stride = mode == 2 ? sizeof(float) : 0;
        const size_t expert_stride  = mode == 2 ? n_embd * sizeof(float) : mode == 1 ? sizeof(float) : 0;

        std::vector<float> two_pass = experts;
        ref_scale_pass(two_pass, (const char *) scale.data(), ids.data(), n_embd, n_used, n_tokens, ids_s0, ids_s1,
                       channel_stride, expert_stride);
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t c = 0; c < n_embd; ++c) {
                const float ref = ref_reduce_col(two_pass.data(), nullptr, weights.data(), n_embd, n_used, t, c);
                const float got = ggml_moe_scale_reduce_col(experts.data(), (const char *) scale.data(), ids.data(),
                                                            weights.data(), n_embd, n_used, ids_s0, ids_s1,
                                                            channel_stride, expert_stride, t, c);
                ++n_checked;
                if (bits(ref) != bits(got) && !(std::isnan(ref) && std::isnan(got))) {
                    if (n_fail++ < 10) {
                        printf("FAIL n_embd=%" PRId64 " n_used=%d n_tokens=%" PRId64 " mode=%d strided=%d t=%" PRId64 " c=%" PRId64 ": %a vs %a\n",
                               n_embd, n_used, n_tokens, mode, strided, t, c, ref, got);
                    }
                }
            }
        }
    }}}}}

    printf("moe-scale-reduce: %" PRId64 " values checked, %d differ\n", n_checked, n_fail);
    return n_fail == 0 ? 0 : 1;
}
