// SPDX-License-Identifier: AGPL-3.0-only
// GGML_HIP_GDN_CHUNK16=1 (default off): the gated delta net recurrence of prompts (64 tokens and more) on RDNA4 with the kernels of gdn-rdna4.cuh.
// fp16 operands, fp32 sums and state: the result is not bit-identical to the token by token recurrence.
#include "gdn-rdna4.h"

#ifdef GGML_USE_HIP
#include "gdn-rdna4.cuh"

#include <atomic>
#include <cstdlib>

static constexpr int64_t GDN12_MIN_TOKENS = 64;

bool ggml_cuda_gdn_rdna4_supported(const int device, const ggml_cuda_gdn_mma_args<float> & a) {
    static const bool enabled = getenv("GGML_HIP_GDN_CHUNK16") && atoi(getenv("GGML_HIP_GDN_CHUNK16")) != 0;
    if (!enabled || !a.eligible || a.n_tokens < GDN12_MIN_TOKENS || !MOE_FFN_WMMA_CC(ggml_cuda_info().devices[device].cc) ||
            a.H % a.H_k != 0 || (a.n_tokens + GDN12_CK - 1)/GDN12_CK > 65535 || a.n_seqs > 65535) {
        return false;
    }
    for (const int64_t s : { a.sq1, a.sq2, a.sq3, a.sv1, a.sv2, a.sv3 }) {
        if (s % 4 != 0) {
            return false;
        }
    }
    for (const float * p : { a.q, a.k, a.v, a.state, (const float *) a.state_out }) {
        if ((uintptr_t) p % 16 != 0) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_gdn_rdna4_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_mma_args<float> & a) {
    if (!ggml_cuda_gdn_rdna4_supported(ctx.device, a)) {
        return false;
    }
    const int64_t n_chunks = (a.n_tokens + GDN12_CK - 1)/GDN12_CK;
    ggml_cuda_pool_alloc<_Float16> tp(ctx.pool(), a.n_seqs*n_chunks*a.H*2*GDN12_CK*GDN12_CK);
    const gdn12_args x = { a.q, a.k, a.v, a.g, a.beta, a.sq1, a.sq2, a.sq3, a.sv1, a.sv2, a.sv3, a.sb1, a.sb2, a.sb3,
        (int) a.H, (int) a.H_k, (int) a.n_tokens, (int) a.rq3, a.scale };
    gdn12_prep_kernel<<<dim3(a.H_k, (n_chunks + 3)/4, a.n_seqs), 128, 0, ctx.stream()>>>(x, tp.ptr);
    gdn12_scan_kernel<<<dim3(a.H, GDN12_NBLK, a.n_seqs), GDN12_NT, 0, ctx.stream()>>>(x, tp.ptr, a.state, a.state_out, a.dst);
    CUDA_CHECK(cudaGetLastError());
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: gated delta net prompts in chunks of 16 tokens (GGML_HIP_GDN_CHUNK16=1, %d tokens, %d heads)\n", __func__, x.T, x.H);
    }
    return true;
}
#endif // GGML_USE_HIP
