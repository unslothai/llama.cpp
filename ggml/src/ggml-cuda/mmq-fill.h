// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// GGML_HIP_MMQ_FILL: tile width of dense MMQ launches on GPUs without stream-k (AMD RDNA).
//
// The default tile width J is the one with the fewest column tiles. On RDNA every MMQ config has stream_k = false, so a
// dense product with few rows and a long K, e.g. the Qwen4 hyper-connection inject [K 8192 -> 260 rows] at a 512-token
// ubatch, launches ceil(260/128) * ceil(512/128) = 12 blocks with 8192-long K loops on a 64-CU R9700, and leaves most CUs
// idle. A narrower J (and with it the narrower I of its config) gives more, shorter blocks. The MMQ configs only change
// the tiling, not the per-element K accumulation order (mmq.cuh: "Should not affect results"), so the output is the same.
//
// Pure host code without CUDA / HIP headers, so tests/test-hip-mmq-fill.cpp can check it on the CPU.

#include <cstdint>

struct ggml_cuda_mmq_fill_cand {
    int J; // tile width in the src1 column (ne11) direction
    int I; // tile height in the src0 row (ne01) direction of that config
};

static inline int64_t ggml_cuda_mmq_fill_tiles(const ggml_cuda_mmq_fill_cand & c, const int64_t nrows, const int64_t ncols, const int64_t nz) {
    return ((nrows + c.I - 1) / c.I) * ((ncols + c.J - 1) / c.J) * nz;
}

// cands: the launchable configs (valid type, shared memory fits), any order, the default J_def among them.
// target: the tile count that fills the device, e.g. its CU count.
// Returns J_def if its launch already has >= target tiles (or J_def is not in cands). Else, among the J < J_def:
// the widest J whose launch reaches target tiles, or, if none does, the J with the most tiles (the widest of equals),
// or J_def if no narrower J gives more tiles.
static inline int ggml_cuda_mmq_fill_pick_J(
        const ggml_cuda_mmq_fill_cand * cands, const int n, const int J_def,
        const int64_t nrows, const int64_t ncols, const int64_t nz, const int64_t target) {
    int64_t t_def = -1;
    for (int i = 0; i < n; ++i) {
        if (cands[i].J == J_def) {
            t_def = ggml_cuda_mmq_fill_tiles(cands[i], nrows, ncols, nz);
        }
    }
    if (t_def < 0 || t_def >= target) {
        return J_def;
    }

    int     J_reach = 0;
    int     J_most  = J_def;
    int64_t t_most  = t_def;
    for (int i = 0; i < n; ++i) {
        const ggml_cuda_mmq_fill_cand & c = cands[i];
        if (c.J >= J_def) {
            continue;
        }
        const int64_t t = ggml_cuda_mmq_fill_tiles(c, nrows, ncols, nz);
        if (t >= target && c.J > J_reach) {
            J_reach = c.J;
        }
        if (t > t_most || (t == t_most && t > t_def && c.J > J_most)) {
            t_most = t;
            J_most = c.J;
        }
    }
    return J_reach > 0 ? J_reach : J_most;
}
