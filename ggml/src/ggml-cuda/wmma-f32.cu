// SPDX-License-Identifier: AGPL-3.0-only
// Prompts on RDNA4, both default off: GGML_HIP_MM_F32_WMMA=1 (the fp32 router of the experts, rocBLAS before) and GGML_HIP_LI_WMMA=1
// (the scores of the sparse attention indexer). fp16 factors, fp32 sums.
#include "wmma-f32.h"

#ifdef GGML_USE_HIP
#include "wmma-f32.cuh"

#include <atomic>
#include <cstdlib>

static bool wf32_aligned(const ggml_tensor * t) {
    return (uintptr_t) t->data % 16 == 0 && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && t->nb[3] % 16 == 0;
}

static bool wf32_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * x = (const char *) a->data, * y = (const char *) b->data;
    return x < y + ggml_nbytes(b) && y < x + ggml_nbytes(a);
}

bool ggml_cuda_mm_f32_wmma_try(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b, ggml_tensor * dst) {
    static const bool enabled = getenv("GGML_HIP_MM_F32_WMMA") && atoi(getenv("GGML_HIP_MM_F32_WMMA")) != 0;
    if (!enabled || !MOE_FFN_WMMA_CC(ggml_cuda_info().devices[ctx.device].cc) || (a->type != GGML_TYPE_F32 && a->type != GGML_TYPE_F16) ||
            b->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || a->ne[0] % 64 != 0 || a->ne[1] < 16 || a->ne[1] > 1024 || b->ne[1] < 64 ||
            a->ne[2]*a->ne[3]*b->ne[2]*b->ne[3] != 1 || a->nb[0] != ggml_type_size(a->type) || b->nb[0] != 4 || dst->nb[0] != 4 ||
            !wf32_aligned(a) || !wf32_aligned(b) || wf32_overlap(a, dst) || wf32_overlap(b, dst)) {
        return false;
    }
    const dim3 grid((a->ne[1] + WF32_BM - 1)/WF32_BM, (b->ne[1] + WF32_BN - 1)/WF32_BN, 1);
    const auto run = [&](auto t) {
        mm_f32_wmma_kernel<decltype(t)><<<grid, WF32_NT, 0, ctx.stream()>>>((const char *) a->data, (const char *) b->data, (char *) dst->data,
            a->nb[1], b->nb[1], dst->nb[1], (int) a->ne[0], (int) a->ne[1], (int) b->ne[1]);
    };
    a->type == GGML_TYPE_F16 ? run(_Float16()) : run(float());
    CUDA_CHECK(cudaGetLastError());
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: fp32 matrices up to 1,024 rows with fp16 cooperative matrices for prompts (GGML_HIP_MM_F32_WMMA=1), first: %s\n", __func__, dst->name);
    }
    return true;
}

bool ggml_cuda_li_wmma_try(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    static const bool enabled = getenv("GGML_HIP_LI_WMMA") && atoi(getenv("GGML_HIP_LI_WMMA")) != 0;
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * w = dst->src[2], * m = dst->src[3];
    if (!enabled || !MOE_FFN_WMMA_CC(ggml_cuda_info().devices[ctx.device].cc) || (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16) ||
            q->ne[0] != 128 || q->ne[1] != 4 || q->ne[2] < 32 || q->ne[3] != 1 || k->ne[3] != 1 || w->ne[0] != 4 || !wf32_aligned(q) || !wf32_aligned(k) || !wf32_aligned(w) ||
            wf32_overlap(q, dst) || wf32_overlap(k, dst) || wf32_overlap(w, dst) || wf32_overlap(m, dst)) {
        return false;
    }
    const dim3 grid((k->ne[2] + WF32_BM - 1)/WF32_BM, (q->ne[2] + 31)/32, 1);
    const auto run = [&](auto t) {
        li_wmma_kernel<decltype(t)><<<grid, WF32_NT, 0, ctx.stream()>>>((const char *) q->data, (const char *) k->data, (const char *) w->data, (const char *) m->data,
            m->type == GGML_TYPE_I32, (char *) dst->data, (int) k->ne[2], (int) q->ne[2], dst->nb[1], q->nb[1], q->nb[2], k->nb[2], w->nb[1], m->nb[1]);
    };
    k->type == GGML_TYPE_F16 ? run(_Float16()) : run(float());
    CUDA_CHECK(cudaGetLastError());
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: indexer scores of prompts with fp16 cooperative matrices (GGML_HIP_LI_WMMA=1, %s keys)\n", __func__, ggml_type_name(k->type));
    }
    return true;
}
#endif // GGML_USE_HIP
