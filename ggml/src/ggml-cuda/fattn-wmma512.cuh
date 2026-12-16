// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// HIP RDNA3_0 (gfx1100-1103) and RDNA4 (gfx1200/1201): WMMA flash attention for the DKQ == DV == 512 prompt
// tiles (Gemma 4 global-attention layers). GGML_HIP_FA_WMMA_512: unset = on for gfx1100 only, "1" = on for
// RDNA3_0 (gfx1100-1103) and RDNA4, any other value = off; when off, the tile kernel keeps head 512 exactly as before (the kernel
// guard and the config rows below are only reachable through this path).
//
// Scope, so decode stays bit-identical: prompt ubatches only (n_q > 8; Studio's MTP verify is 3 tokens and
// stays on the tile kernel like n_q = 1 decode), F16 K/V, the GQA-packed launch (ncols2 >= 2), which on AMD
// always lands on the 32-column tile for heads > 256 (ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1).
//
// The config rows are the ones llama-cpp-rdna-boosts ships (MIT License, Copyright (c) 2026 stew675;
// block 0004/0005, issue #188, wip fa-rdna3-head512-purity): on RDNA3_0 the generic RDNA rows keep Q in
// registers and spill 1.2-1.8k VGPRs per lane, so Q streams from shared memory with one 128-thread block per
// SIMD and 64-wide K/V/combine batches; RDNA4 keeps Q in registers with a 64-wide combine batch.
// Rows only change speed and register pressure, not the math (the kernel is the generic WMMA FA kernel).

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
#define GGML_FA_WMMA512_HD __host__ __device__
#else
#define GGML_FA_WMMA512_HD
#endif

struct ggml_fa_wmma512_row {
    int  nthreads; // 0: no override, the generic RDNA table applies
    int  occupancy;
    int  nbatch_fa;
    int  nbatch_K2;
    int  nbatch_V2;
    int  nbatch_combine;
    int  nstages_target;
    bool Q_in_reg;
};

// The only head-512 tile the AMD prompt path reaches is ncols = 32; the RDNA3_0 16/64 rows are kept consistent
// with it so a future ncols1 change cannot fall back to the spilling generic row.
static constexpr GGML_FA_WMMA512_HD ggml_fa_wmma512_row ggml_fa_wmma512_get_row(
        const int DKQ, const int DV, const int ncols, const bool is_rdna3_0) {
    if (DKQ != 512 || DV != 512) {
        return ggml_fa_wmma512_row{0, 0, 0, 0, 0, 0, 0, false};
    }
    if (is_rdna3_0) {
        if (ncols == 16) {
            return ggml_fa_wmma512_row{128, 1, 64, 64, 64, 64, 1, false};
        }
        if (ncols == 32 || ncols == 64) {
            return ggml_fa_wmma512_row{128, 1, 32, 64, 64, 64, 1, false};
        }
        return ggml_fa_wmma512_row{0, 0, 0, 0, 0, 0, 0, false};
    }
    if (ncols == 32) {
        return ggml_fa_wmma512_row{128, 2, 32, 128, 128, 64, 1, true};
    }
    return ggml_fa_wmma512_row{0, 0, 0, 0, 0, 0, 0, false};
}

// Device side: which head > 256 instances compile a body on AMD WMMA (everything else stays NO_DEVICE_CODE).
static constexpr GGML_FA_WMMA512_HD bool ggml_fa_wmma512_device_body(
        const int DKQ, const int DV, const int ncols, const bool arch_ok) {
    return arch_ok && DKQ == 512 && DV == 512 && ncols == 32;
}

// Host side: the dispatch predicate. Pure, so the CPU test can enumerate it.
static constexpr GGML_FA_WMMA512_HD bool ggml_fa_wmma512_dispatch(
        const bool enabled, const bool amd_wmma, const bool is_rdna3_0, const bool is_rdna4,
        const long long DKQ, const long long DV, const long long n_q, const bool gqa_opt_applies, const int ncols2,
        const bool kv_f16) {
    return enabled && amd_wmma && (is_rdna3_0 || is_rdna4) && DKQ == 512 && DV == 512 &&
        gqa_opt_applies && ncols2 >= 2 && n_q > 8 && n_q*ncols2 > 16 && kv_f16;
}

// Shared memory of one block, the same formula as ggml_cuda_flash_attn_ext_mma_f16_case (nstages == 1, no swizzle
// on AMD, V not a view of K): used by the CPU test to keep the rows inside the 64 KiB LDS of one workgroup.
static constexpr GGML_FA_WMMA512_HD long long ggml_fa_wmma512_lds_bytes(const ggml_fa_wmma512_row r, const int ncols1,
        const int ncols2, const int DKQ, const int cols_per_warp) {
    const long long h2      = 4; // sizeof(half2)
    const long long ncols   = (long long) ncols1*ncols2;
    const long long nwarps  = r.nthreads / 32;
    const long long KV      = r.nbatch_fa * ((r.nbatch_K2 + 4) > (r.nbatch_V2 + 4) ? (r.nbatch_K2 + 4) : (r.nbatch_V2 + 4)) * h2;
    const long long Q       = ncols * ((DKQ + 15)/16*16/2 + 4) * h2;
    const long long mask    = ncols1 * (r.nbatch_fa/2 + 4) * h2;
    const long long cpw     = cols_per_warp < ncols ? cols_per_warp : ncols;
    const long long combine = nwarps * cpw * (r.nbatch_combine + 4) * h2;
    const long long body    = r.Q_in_reg ? (Q > KV + mask ? Q : KV + mask) : Q + KV + mask;
    return combine > body ? combine : body;
}
