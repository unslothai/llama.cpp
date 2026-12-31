// SPDX-License-Identifier: AGPL-3.0-only
#include "common-context.cuh"
#include "fattn-common.cuh"
#include "fattn.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// template-instances/fattn-vec-q-instance-*.cu
template <int D, ggml_type type_KV>
void ggml_cuda_fattn_vec_q_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
#endif // !GGML_USE_HIP && !GGML_USE_MUSA

bool ggml_cuda_fattn_vec_q_supported(const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(dst);
    return false;
#else
    // GGML_CUDA_FA_VEC_Q=0 turns it off, N = 2 to 4 limits it to N query tokens per call
    static const int max_rows = [] {
        const char * e = getenv("GGML_CUDA_FA_VEC_Q");
        const int    n = e != nullptr ? atoi(e) : 4;
        return n == 1 || n > 4 ? 4 : n;
    }();
    if (max_rows <= 0 || dst->op != GGML_OP_FLASH_ATTN_EXT || dst->src[8]) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];
    float max_bias;
    float logit_softcap;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    const int64_t D = Q->ne[0];
    const auto aligned = [](const ggml_tensor * t) {
        return (uintptr_t) t->data % 4 == 0 && t->nb[1] % 4 == 0 && t->nb[2] % 4 == 0 && t->nb[3] % 4 == 0;
    };
    return Q->ne[1] <= max_rows && (D == 64 || D == 128 || D == 256 || D == 512) && V->ne[0] == D && (rows ? rows->ne[0] : K->ne[1]) % FATTN_KQ_STRIDE == 0 && (!rows || (mask && K->ne[3] == 1)) &&
        (K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_Q4_0) && V->type == K->type && aligned(K) && aligned(V) &&
        max_bias == 0.0f && logit_softcap == 0.0f && (!ggml_flash_attn_ext_has_bias(dst) || ggml_flash_attn_ext_bias_is_indexed(dst)) &&
        (!mask || (mask->type == GGML_TYPE_F16 && mask->ne[2] == 1));
#endif // GGML_USE_HIP || GGML_USE_MUSA
}

void ggml_cuda_fattn_vec_q(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: decode kernel for %s K/V is on\n", __func__, ggml_type_name(dst->src[1]->type));
    }
    const bool q8 = dst->src[1]->type == GGML_TYPE_Q8_0;
    switch (dst->src[0]->ne[0]) {
        case  64: q8 ? ggml_cuda_fattn_vec_q_case< 64, GGML_TYPE_Q8_0>(ctx, dst) : ggml_cuda_fattn_vec_q_case< 64, GGML_TYPE_Q4_0>(ctx, dst); break;
        case 128: q8 ? ggml_cuda_fattn_vec_q_case<128, GGML_TYPE_Q8_0>(ctx, dst) : ggml_cuda_fattn_vec_q_case<128, GGML_TYPE_Q4_0>(ctx, dst); break;
        case 256: q8 ? ggml_cuda_fattn_vec_q_case<256, GGML_TYPE_Q8_0>(ctx, dst) : ggml_cuda_fattn_vec_q_case<256, GGML_TYPE_Q4_0>(ctx, dst); break;
        case 512: q8 ? ggml_cuda_fattn_vec_q_case<512, GGML_TYPE_Q8_0>(ctx, dst) : ggml_cuda_fattn_vec_q_case<512, GGML_TYPE_Q4_0>(ctx, dst); break;
        default: GGML_ABORT("fatal error");
    }
#else
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("fatal error");
#endif // !GGML_USE_HIP && !GGML_USE_MUSA
}
