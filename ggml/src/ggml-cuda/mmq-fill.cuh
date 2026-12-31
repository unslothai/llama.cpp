// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// GGML_HIP_MMQ_FILL host side: the tile width of a dense MMQ launch on AMD RDNA, see mmq-fill.h for the rule.

#include "common.cuh"
#include "mmq.cuh"
#include "mmq-fill.h"

#include <algorithm>
#include <cstdint>
#include <mutex>

// GGML_HIP_MMQ_FILL=N (1..8): a dense launch on AMD RDNA (no stream-k) with fewer than N * CU count tiles takes a narrower
// tile width, see mmq-fill.h. Unset: N = 1 on RDNA4, 0 on the older ones, where it is not measured. 0: off, the launches are
// unchanged. Read once per process.
static int ggml_cuda_mmq_fill_mult(const int cc) {
    static const int mult = [] {
        const char * e = getenv("GGML_HIP_MMQ_FILL");
        return e != nullptr ? std::min(std::max(atoi(e), 0), 8) : -1;
    }();
    return mult >= 0 ? mult : (GGML_CUDA_CC_IS_RDNA4(cc) ? 1 : 0);
}

// The tile width to launch a dense (no ids, no fusion) MMQ with, J_def unless GGML_HIP_MMQ_FILL picks a narrower one.
static int ggml_cuda_mmq_fill_J(
        const ggml_type type, const int J_def, const int64_t nrows, const int64_t ncols, const int64_t nz, const int64_t k,
        const bool fallback, const int cc, const int nsm, const size_t smpbo, const ggml_prec prec_src1) {
    const int mult = GGML_CUDA_CC_IS_AMD(cc) ? ggml_cuda_mmq_fill_mult(cc) : 0;
    if (mult == 0 || GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return J_def;
    }
    const ggml_cuda_mmq_config config_def = ggml_cuda_mmq_get_config(type, J_def, fallback, cc, prec_src1);
    const int64_t              target     = (int64_t) mult * nsm;
    // the common case first: a launch that fills the device keeps J_def without building the candidate list
    if (config_def.stream_k || ggml_cuda_mmq_fill_tiles({ J_def, config_def.I }, nrows, ncols, nz) >= target) {
        return J_def;
    }

    ggml_cuda_mmq_fill_cand cands[16];
    int n = 0;
    for (int J = 8; J <= J_def && n < 16; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT || config.stream_k || mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }
        cands[n++] = { J, config.I };
    }

    const int J = ggml_cuda_mmq_fill_pick_J(cands, n, J_def, nrows, ncols, nz, target);
    if (J != J_def) {
        // one line per distinct shape (at most 32) as the engagement record
        static std::mutex mutex;
        static int64_t    seen[32][4];
        static int        n_seen = 0;
        std::lock_guard<std::mutex> lock(mutex);
        bool found = false;
        for (int i = 0; i < n_seen; ++i) {
            found = found || (seen[i][0] == type && seen[i][1] == nrows && seen[i][2] == ncols && seen[i][3] == k);
        }
        if (!found && n_seen < 32) {
            seen[n_seen][0] = type; seen[n_seen][1] = nrows; seen[n_seen][2] = ncols; seen[n_seen][3] = k;
            ++n_seen;
            int64_t t_def = 0;
            int64_t t_new = 0;
            for (int i = 0; i < n; ++i) {
                t_def = cands[i].J == J_def ? ggml_cuda_mmq_fill_tiles(cands[i], nrows, ncols, nz) : t_def;
                t_new = cands[i].J == J     ? ggml_cuda_mmq_fill_tiles(cands[i], nrows, ncols, nz) : t_new;
            }
            GGML_LOG_INFO("ggml_cuda: MMQ fill (GGML_HIP_MMQ_FILL=%d): %s K %lld x rows %lld x cols %lld, J %d -> %d, tiles %lld -> %lld, %d CUs\n",
                mult, ggml_type_name(type), (long long) k, (long long) nrows, (long long) ncols, J_def, J,
                (long long) t_def, (long long) t_new, nsm);
        }
    }
    return J;
}
