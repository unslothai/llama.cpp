// SPDX-License-Identifier: AGPL-3.0-only
// GGML_HIP_HC_UPMIX=1 (default off, needs GGML_HIP_HC_PROMPT_FUSE=1): prompts of Qwen4 on RDNA4. The gate projection of a hyper-connection
// read (rank 256 -> 4*n_embd) and the gated read run in one launch: the gate tensor, 4*n_embd floats per token, is not written and read back.
#include "hc-upmix.h"

#ifdef GGML_USE_HIP
#include "hc-upmix.cuh"

#include <atomic>
#include <cstdlib>

bool ggml_cuda_hc_upmix_try(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * z, const ggml_tensor * x,
        const ggml_tensor * w_norm, const float * inv_rms, ggml_tensor * dst) {
    static const bool enabled = getenv("GGML_HIP_HC_UPMIX") && atoi(getenv("GGML_HIP_HC_UPMIX")) != 0;
    const int64_t n_embd = x->ne[0], hc = x->ne[1], nt = x->ne[2];
    if (!enabled || !MOE_FFN_WMMA_CC(ggml_cuda_info().devices[ctx.device].cc) || hc != HC_UPMIX_HC || n_embd % HC_UPMIX_BM != 0 ||
            z->ne[0] != HC_UPMIX_K || z->type != GGML_TYPE_F32 || !ggml_is_contiguous(z) || !ggml_is_contiguous(w) ||
            w->ne[0] != HC_UPMIX_K || w->ne[1] != hc*n_embd || (uintptr_t) w->data % 16 != 0 || (uintptr_t) z->data % 16 != 0) {
        return false;
    }
    // dst is written while x, z and w_norm are read; the allocator may give dst the memory of z, which the graph needs no longer then
    const auto overlap = [&](const ggml_tensor * t) {
        const char * a = (const char *) t->data, * b = (const char *) dst->data;
        return a < b + ggml_nbytes(dst) && b < a + ggml_nbytes(t);
    };
    if (overlap(x) || overlap(w_norm) || (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q6_K && w->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    const float * zp = (const float *) z->data;
    ggml_cuda_pool_alloc<float> z_copy(ctx.pool());
    if (overlap(z)) {
        CUDA_CHECK(cudaMemcpyAsync(z_copy.alloc(ggml_nelements(z)), zp, ggml_nbytes(z), cudaMemcpyDeviceToDevice, ctx.stream()));
        zp = z_copy.ptr;
    }
    const dim3  grid(n_embd/HC_UPMIX_BM, (nt + HC_UPMIX_BN - 1)/HC_UPMIX_BN, 1);
    const bool  whc   = w_norm->ne[1] == hc;
    const float scale = ggml_get_op_params_f32(dst, 0);
    switch (w->type) {
#define HC_UPMIX_CASE(T) case T: hc_upmix_kernel<T><<<grid, HC_UPMIX_NT, 0, ctx.stream()>>>((const uint8_t *) w->data, zp, \
            (const float *) x->data, inv_rms, (const float *) w_norm->data, (float *) dst->data, w->nb[1], (int) n_embd, (int) nt, whc, scale); break
        HC_UPMIX_CASE(GGML_TYPE_Q4_K);
        HC_UPMIX_CASE(GGML_TYPE_Q5_K);
        HC_UPMIX_CASE(GGML_TYPE_Q6_K);
        HC_UPMIX_CASE(GGML_TYPE_Q8_0);
#undef HC_UPMIX_CASE
        default:
            return false;
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: gate projection and read of the prompt hyper-connections in one launch (GGML_HIP_HC_UPMIX=1, %s)\n", __func__, ggml_type_name(w->type));
    }
    return true;
}
#endif // GGML_USE_HIP
