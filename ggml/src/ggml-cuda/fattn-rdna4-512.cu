// SPDX-License-Identifier: AGPL-3.0-only
// GGML_HIP_FA_512_GROUP=1 (default off): prompt attention of heads of size 512 on RDNA4 with fattn-rdna4-512.cuh instead of the tile kernel.
// Prompts only (32 queries and more), F16 K/V, a plain F16 mask or none. Everything else, decode and MTP verify included, keeps its kernel.
#include "common.cuh"
#include "fattn.cuh"

#include "ggml-impl.h"

#include <atomic>
#include <cinttypes>
#include <cstdlib>

#ifdef GGML_USE_HIP
#include "fattn-rdna4-512.cuh"

bool ggml_cuda_flash_attn_ext_rdna4_512(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool enabled = getenv("GGML_HIP_FA_512_GROUP") && atoi(getenv("GGML_HIP_FA_512_GROUP")) != 0;
    if (!enabled || !MOE_FFN_WMMA_CC(ggml_cuda_info().devices[ctx.device].cc) || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * M = dst->src[3];
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i]) {
            return false;
        }
    }
    const int64_t n_q = Q->ne[1], n_head = Q->ne[2], n_kv = K->ne[1], n_head_kv = K->ne[2];
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32 ||
            Q->ne[0] != 512 || K->ne[0] != 512 || V->ne[0] != 512 || n_q < 32 || n_kv % FA512_NB != 0 ||
            Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || V->ne[1] != n_kv || V->ne[2] != n_head_kv ||
            n_head % n_head_kv != 0 || FA512_NC % (n_head/n_head_kv) != 0 || !ggml_is_contiguous(dst) ||
            ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f) {
        return false;
    }
    if (M && (M->type != GGML_TYPE_F16 || M->ne[0] < n_kv || M->ne[1] < n_q || M->ne[2] != 1 || M->ne[3] != 1 || M->nb[0] != 2 || M->nb[1] % 16 != 0)) {
        return false;
    }
    if (Q->nb[0] != 4 || K->nb[0] != 2 || V->nb[0] != 2) {
        return false;
    }
    for (const ggml_tensor * t : { Q, K, V }) {
        if (t->nb[1] % 16 != 0 || t->nb[2] % 16 != 0) {
            return false;
        }
    }
    for (const ggml_tensor * t : { Q, K, V, M, (const ggml_tensor *) dst }) {
        if (t && (uintptr_t) t->data % 16 != 0) {
            return false;
        }
    }

    static std::atomic<int64_t> n_launch{0};
    const int64_t n = ++n_launch;
    if ((n & (n - 1)) == 0) {
        GGML_LOG_INFO("%s: grouped head-512 prompt attention, launch %" PRId64 " (n_q=%" PRId64 ", n_kv=%" PRId64 ")\n", __func__, n, n_q, n_kv);
    }

    const int  gqa = (int) (n_head/n_head_kv), nqb = FA512_NC/gqa;
    const dim3 grid((n_q + nqb - 1)/nqb, n_head_kv, 1);
    fa512_kernel<<<grid, FA512_NT, 0, ctx.stream()>>>(
        (const float *) Q->data, (const _Float16 *) K->data, (const _Float16 *) V->data, M ? (const _Float16 *) M->data : nullptr, (float *) dst->data,
        (int) n_q, (int) n_kv, gqa, (int) n_head, ggml_get_op_params_f32(dst, 0),
        Q->nb[1]/4, Q->nb[2]/4, K->nb[1]/2, K->nb[2]/2, V->nb[1]/2, V->nb[2]/2, M ? M->nb[1]/2 : 0);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif // GGML_USE_HIP
