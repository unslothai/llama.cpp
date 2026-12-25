// SPDX-License-Identifier: AGPL-3.0-only
// GGML_HIP_FA_128_BANDED=1 (default off): prompt attention of heads of size 128 with a relative bias (Inkling 2) on RDNA3, RDNA3.5 and RDNA4 with
// fattn-rdna-128.cuh. The model then takes the banded attention for its prompts, which needs no bias index per query and cell, and with the
// positions no mask either. The Q heads of a K/V head share a block (3 heads x 42 queries) and with it the K/V tiles that it loads.
// Batches of 9 queries and more with F16 K/V; smaller ones and other types keep their kernels.
#include "common.cuh"
#include "fattn-banded.cuh"

#include "ggml-impl.h"

#include <atomic>
#include <cinttypes>
#include <cstdlib>

#ifdef GGML_USE_HIP
#include "fattn-rdna-128.cuh"

static bool fa128_enabled(const int device) {
    static const bool enabled = getenv("GGML_HIP_FA_128_BANDED") && atoi(getenv("GGML_HIP_FA_128_BANDED")) != 0;
    const int cc = ggml_cuda_info().devices[device].cc;
    return enabled && (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc));
}

bool ggml_cuda_flash_attn_ext_rdna_128_prompts(const int device, const ggml_type type_k, const ggml_type type_v, const int64_t n_embd_head) {
    return fa128_enabled(device) && type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16 && n_embd_head == FA128_D;
}

static bool fa128_applies(const int device, const ggml_tensor * dst) {
    if (!fa128_enabled(device) || dst->op != GGML_OP_FLASH_ATTN_EXT_BANDED) {
        return false;
    }
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * sinks = dst->src[4], * rel = dst->src[6];
    const ggml_tensor * k_pos = dst->src[7], * q_seq = dst->src[9];
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || rel->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            q->ne[0] != FA128_D || k->ne[0] != FA128_D || v->ne[0] != FA128_D || q->ne[1] < 9 || k->ne[1] > (int64_t) FA128_MW*32*FA128_NB ||
            q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || rel->ne[3] != 1 || v->ne[1] != k->ne[1] || v->ne[2] != k->ne[2] ||
            q->ne[2] % k->ne[2] != 0 || q->ne[2]/k->ne[2] > FA128_NC || !ggml_is_contiguous(dst) || rel->nb[0] != sizeof(float)) {
        return false;
    }
    for (const ggml_tensor * t : { q, k, v }) {
        if (t->nb[0] != ggml_type_size(t->type) || t->nb[1] % 16 != 0 || t->nb[2] % 16 != 0 || (uintptr_t) t->data % 16 != 0) {
            return false;
        }
    }
    if ((uintptr_t) dst->data % 16 != 0 || (k_pos && !q_seq && k_pos->ne[1] != 1) || (sinks && sinks->type != GGML_TYPE_F32)) {
        return false;
    }
    return !m || (m->type == GGML_TYPE_F16 && m->nb[0] == 2 && m->nb[1] % 16 == 0 && (uintptr_t) m->data % 16 == 0 &&
        m->ne[0] >= k->ne[1] && m->ne[1] >= q->ne[1] && m->ne[2] == 1 && m->ne[3] == 1);
}

template <bool MASK, bool POS>
static void fa128_launch(fa128_args & a, uint4 * map, cudaStream_t stream) {
    const int nqb = FA128_NC/a.gqa, n_qb = (a.n_q + nqb - 1)/nqb;
    fa128_map<MASK, POS><<<dim3(a.nw, n_qb, 1), 256, 0, stream>>>(a, map);
    a.map = map;
    fa128_kernel<MASK, POS><<<dim3(n_qb, a.n_head/a.gqa, 1), FA128_NT, 0, stream>>>(a);
}

bool ggml_cuda_flash_attn_ext_banded_rdna_128(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!fa128_applies(ctx.device, dst)) {
        return false;
    }
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * sinks = dst->src[4], * rel = dst->src[6];
    const ggml_tensor * k_pos = dst->src[7], * q_pos = dst->src[8], * q_seq = dst->src[9];

    fa128_args a;
    a.q      = (const float *)    q->data;
    a.k      = (const _Float16 *) k->data;
    a.v      = (const _Float16 *) v->data;
    a.mask   = m     ? (const _Float16 *) m->data     : nullptr;
    a.rel    = (const float *)    rel->data;
    a.sinks  = sinks ? (const float *)    sinks->data : nullptr;
    a.k_pos  = k_pos ? (const int32_t *)  k_pos->data : nullptr;
    a.q_pos  = k_pos ? (const int32_t *)  q_pos->data : nullptr;
    a.q_seq  = q_seq ? (const int32_t *)  q_seq->data : nullptr;
    a.map    = nullptr;
    a.dst    = (float *) dst->data;
    a.n_q    = q->ne[1];
    a.n_kv   = k->ne[1];
    a.gqa    = q->ne[2]/k->ne[2];
    a.n_head = q->ne[2];
    a.extent = rel->ne[0];
    a.causal = ggml_flash_attn_ext_banded_is_causal(dst);
    a.nw     = (a.n_kv + 32*FA128_NB - 1)/(32*FA128_NB);
    a.scale  = ggml_get_op_params_f32(dst, 0);
    a.sq1    = q->nb[1]/4;
    a.sq2    = q->nb[2]/4;
    a.sk1    = k->nb[1]/2;
    a.sk2    = k->nb[2]/2;
    a.sv1    = v->nb[1]/2;
    a.sv2    = v->nb[2]/2;
    a.sm1    = m ? m->nb[1]/2 : 0;
    a.sr1    = rel->nb[1]/4;
    a.sr2    = rel->nb[2]/4;
    a.ss1    = sinks && sinks->ne[1] > 1 ? sinks->nb[1]/4 : 0;
    a.sp1    = k_pos ? k_pos->ne[0] : 0;

    static std::atomic<int64_t> n_launch{0};
    const int64_t n = ++n_launch;
    if ((n & (n - 1)) == 0) {
        GGML_LOG_INFO("%s: head-128 prompt attention with a relative bias, %d heads per block, launch %" PRId64 " (n_q=%d, n_kv=%d, %s%s)\n", __func__, a.gqa, n, a.n_q, a.n_kv,
            m ? "mask" : a.causal ? "causal" : "no mask", k_pos ? ", positions" : "");
    }

    const int64_t nqb = FA128_NC/a.gqa;
    ggml_cuda_pool_alloc<uint4> map(ctx.pool(), a.nw*((a.n_q + nqb - 1)/nqb));
    if (m) {
        k_pos ? fa128_launch<true,  true>(a, map.get(), ctx.stream()) : fa128_launch<true,  false>(a, map.get(), ctx.stream());
    } else {
        k_pos ? fa128_launch<false, true>(a, map.get(), ctx.stream()) : fa128_launch<false, false>(a, map.get(), ctx.stream());
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif // GGML_USE_HIP
