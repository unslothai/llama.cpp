// SPDX-License-Identifier: AGPL-3.0-only
#include "mmq-i8.h"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "mmq-i8.cuh"

#include <algorithm>
#include <climits>
#include <cstdlib>

// GGML_CUDA_MMQ_I8=1 turns it on, default off: the activations have other scales than in MMQ, so the results are not those of MMQ. Only for compute capability 8.6, 8.9 and 12.0 (RTX 30, 40 and 50).
static bool ggml_cuda_mmq_i8_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MMQ_I8"); return e != nullptr && atoi(e) == 1; }();
    return on;
}

template <typename C, int GLU>
static void ggml_cuda_mmq_i8_launch(const mmqi8::args & p, const int nblocks, const int id, cudaStream_t stream) {
    static bool attr_set[GGML_CUDA_MAX_DEVICES] = {false};
    if (!attr_set[id]) {
        CUDA_CHECK(cudaFuncSetAttribute((mmqi8::product<C, GLU>), cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
        attr_set[id] = true;
    }
    mmqi8::product<C, GLU><<<nblocks, C::NT, C::SMEM, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

template <typename C>
static void ggml_cuda_mmq_i8_run(ggml_backend_cuda_context & ctx, mmqi8::args & p, const ggml_glu_op op, const int id, const int nsm, cudaStream_t stream) {
    const bool    glu    = p.gate != nullptr;
    const int     BO     = glu ? C::BM/2 : C::BM;
    const int64_t ntiles = (int64_t) ((p.nrows + BO - 1)/BO)*((p.ncols + C::BN - 1)/C::BN);
    if (glu) {
        if (op == GGML_GLU_OP_SWIGLU) { ggml_cuda_mmq_i8_launch<C, 1>(p, (int) ntiles, id, stream); } else { ggml_cuda_mmq_i8_launch<C, 2>(p, (int) ntiles, id, stream); }
        return;
    }
    // as MMQ: one tile per block if that keeps the card busy, else an even share of the work for every SM, but at least four raw blocks
    const int64_t nwaves  = (ntiles + nsm - 1)/nsm;
    const int     nblocks = 100*ntiles/(nsm*nwaves) >= 90 ? (int) ntiles : (int) std::min<int64_t>(nsm, std::max(ntiles, ntiles*(p.K/256)/4));
    ggml_cuda_pool_alloc<float> fix(ctx.pool(id));
    if (ntiles % nblocks != 0) {
        p.fix = fix.alloc((size_t) nblocks*C::BM*C::BN);
    }
    ggml_cuda_mmq_i8_launch<C, 0>(p, nblocks, id, stream);
    if (p.fix != nullptr) {
        mmqi8::fixup<<<dim3(nblocks, C::BN/mmqi8::FIX_COLS, 1), C::BM, 0, stream>>>(p, C::BN);
        CUDA_CHECK(cudaGetLastError());
    }
}

bool ggml_cuda_mmq_i8_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, void * dst_d, const ggml_type type_dst,
        const int64_t stride_dst, const ggml_cuda_mm_fusion_args_device & f, const ggml_prec prec_src1, cudaStream_t stream) {
    if (!ggml_cuda_mmq_i8_enabled() || (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K) || type_dst != GGML_TYPE_F32 || prec_src1 != GGML_PREC_Q8) {
        return false;
    }
    const int id = ggml_cuda_get_device();
    const ggml_cuda_device_info::cuda_device_info & dev = ggml_cuda_info().devices[id];
    if ((dev.cc != GGML_CUDA_CC_AMPERE_GA10X && dev.cc != GGML_CUDA_CC_ADA_LOVELACE && dev.cc != GGML_CUDA_CC_BLACKWELL) || ggml_cuda_highest_compiled_arch(dev.cc) != dev.cc || dev.smpbo < 99*1024) {
        return false;
    }
    if (f.x_bias || f.gate_bias || f.x_scale || f.gate_scale || f.shared_up || f.shared_gate || f.shared_dst ||
            (f.gate && f.glu_op != GGML_GLU_OP_SWIGLU && f.glu_op != GGML_GLU_OP_GEGLU)) {
        return false;
    }
    const int64_t K = src0->ne[0], nrows = src0->ne[1], ncols = src1->ne[1];
    if (ncols < 96 || // below it the tiles are mostly empty
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (K % 256 != 0 || K > INT_MAX/2 || nrows > INT_MAX/2 || ncols > INT_MAX/2 || ((nrows + 63)/64)*((ncols + 127)/128)*(K/256) > INT_MAX/2 ||
            (uintptr_t) src0->data % 16 != 0 || src0->nb[1] % 16 != 0 || (uintptr_t) f.gate % 16 != 0 || src1->nb[1] % (4*ggml_type_size(src1->type)) != 0) {
        return false;
    }

    // less than half a raw block for every SM: the start and the end of a tile are most of the time, MMQ is faster
    if (f.gate == nullptr && (nrows + 127)/128*((ncols + 127)/128)*(K/256) < dev.nsm) {
        return false;
    }

    mmqi8::args p = {};
    p.x              = (const char *) src0->data;
    p.gate           = (const char *) f.gate;
    p.dst            = (float *) dst_d;
    p.stride_row_x   = src0->nb[1];
    p.stride_col_dst = stride_dst;
    p.nrows          = (int) nrows;
    p.ncols          = (int) ncols;
    p.ncols_y        = (int) GGML_PAD(ncols, 4);
    p.K              = (int) K;

    const size_t ny = mmqi8::y_bytes(K, p.ncols_y);
    bool   cached = false;
    void * reuse  = ggml_cuda_src1_cache_get(ctx, src1, /*layout =*/ 64, ny, &cached);
    ggml_cuda_pool_alloc<char> own(ctx.pool(id));
    char * y = reuse ? (char *) reuse : own.alloc(ny);
    if (!cached) {
        quantize_mmq_i8_cuda(src1->data, src1->type, y, K, src1->nb[1]/ggml_type_size(src1->type), ncols, p.ncols_y, stream);
    }
    p.y = y;

    static bool logged = false;
    if (!logged) {
        GGML_LOG_INFO("ggml_cuda: int8 product of Q4_K / Q5_K weights for prompts on (GGML_CUDA_MMQ_I8=1)\n");
        logged = true;
    }
    // A tile of 256 tokens takes 1.83 times as long as one of 128. Gate + up: whole tiles, so the number of rounds over all SMs decides. Else the work is split
    // evenly: the wider tile, if it is full enough and an SM gets so many raw blocks that the start and the end of a tile do not count.
    constexpr int BM = mmqi8::q4_256::BM;
    const int64_t nt_w = (ncols + 255)/256, nt_n = (ncols + 127)/128;
    const int64_t gu_w = (nrows + BM/2 - 1)/(BM/2)*nt_w, gu_n = (nrows + BM/2 - 1)/(BM/2)*nt_n;
    const bool    wide = f.gate != nullptr ? 1.83f*((gu_w + dev.nsm - 1)/dev.nsm) <= (float) ((gu_n + dev.nsm - 1)/dev.nsm) :
        1.83f*nt_w <= (float) nt_n && 2*((nrows + BM - 1)/BM)*nt_w*(K/256) >= 19*dev.nsm;
    if (src0->type == GGML_TYPE_Q4_K) {
        if (wide) { ggml_cuda_mmq_i8_run<mmqi8::q4_256>(ctx, p, f.glu_op, id, dev.nsm, stream); } else { ggml_cuda_mmq_i8_run<mmqi8::q4_128>(ctx, p, f.glu_op, id, dev.nsm, stream); }
    } else {
        if (wide) { ggml_cuda_mmq_i8_run<mmqi8::q5_256>(ctx, p, f.glu_op, id, dev.nsm, stream); } else { ggml_cuda_mmq_i8_run<mmqi8::q5_128>(ctx, p, f.glu_op, id, dev.nsm, stream); }
    }
    return true;
}
#else
bool ggml_cuda_mmq_i8_try(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, void *, ggml_type,
        int64_t, const ggml_cuda_mm_fusion_args_device &, ggml_prec, cudaStream_t) {
    return false;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
