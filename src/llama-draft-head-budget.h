// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// Free-memory decision for the restricted MTP draft head copy (LLAMA_MTP_DRAFT_VOCAB). The copy only speeds up drafting, so it is
// kept only when the device still has room for what runs after it is made: the draft context's own compute buffer at n_ubatch
// (allocated right after the head, in the same reserve) and the scratch both contexts grow on the first prompt-sized ubatch.
// Header only so tests/test-draft-head-budget.cpp can check it without a device.

#include <algorithm>
#include <cstdint>

struct llama_draft_head_budget {
    // device state when the head is about to be made
    int64_t free  = 0; // bytes free on the device
    int64_t total = 0; // bytes on the device (0: unknown, no check)
    int64_t head  = 0; // bytes of the restricted head copy

    // model shape, for the estimate
    int64_t n_ubatch     = 512; // largest ubatch the draft context processes
    int64_t n_embd       = 0;
    int64_t n_ff         = 0;   // largest feed-forward width of a layer on the device
    int64_t max_w_elems  = 0;   // elements of the largest 2D slice of a layer weight on the device (output / embeddings excluded)
    int32_t n_contexts   = 2;   // contexts with their own backend scratch on the device (target + draft)
    bool    dequant_scratch = true; // the backend dequantizes whole weights to F16 for prompt ubatches (ROCm, Vulkan, ...)

    // knobs (bytes; < 0: unset)
    int64_t min_free     = 512ll << 20; // LLAMA_MTP_DRAFT_HEAD_MIN_FREE_MIB: floor, and the whole reserve with priced = false
    int64_t reserve_over = -1;          // LLAMA_MTP_DRAFT_HEAD_RESERVE_MIB: replaces the estimate below
    // backend growth not tied to a tensor (BLAS workspaces, kernels loaded on first use, pool slack). Measured on a 24 GB RX 7900 XTX
    // (Qwen3.8-27B, -c 100000): 1076 MiB free at the check, 66 MiB free at the peak of a long session without the copy, so 1010 MiB
    // was used after the check, 167 of it the draft compute buffer and ~408 the ubatch scratch below: ~435 left, rounded up
    int64_t runtime      = 512ll << 20;
    bool    priced       = true;        // LLAMA_MTP_DRAFT_HEAD_PRICED=0: the flat min_free check
};

struct llama_draft_head_price {
    int64_t draft_compute = 0; // draft context compute buffer at n_ubatch, not yet allocated when the head is made
    int64_t scratch       = 0; // per-ubatch backend scratch of all contexts (dequantized weight + F16 activation copies)
    int64_t reserve       = 0; // what must stay free after the head copy
    bool    keep          = true;
};

// bytes, never negative
static inline llama_draft_head_price llama_draft_head_decide(const llama_draft_head_budget & b) {
    llama_draft_head_price p;
    if (b.min_free <= 0 || b.total <= 0) {
        p.keep = true; // LLAMA_MTP_DRAFT_HEAD_MIN_FREE_MIB=0 or an unknown device: no check, as before
        return p;
    }
    if (!b.priced) {
        p.reserve = b.min_free;
    } else if (b.reserve_over >= 0) {
        p.reserve = std::max(b.reserve_over, b.min_free);
    } else {
        const int64_t n_ub = std::max<int64_t>(1, b.n_ubatch);
        const int64_t n_ff = std::max(b.n_ff, b.n_embd);
        // the MTP block at n_ubatch tokens: F32 FFN gate / up / activation and a few hidden-size tensors (residual, norm, attention)
        p.draft_compute = n_ub * (3*n_ff + 6*b.n_embd) * (int64_t) sizeof(float);
        // per context: F16 copies of a prompt ubatch in and out of the widest matmul, plus (ROCm, Vulkan) one whole weight dequantized
        // to F16 for the BLAS path the batched matmul of some quant types takes
        int64_t per_ctx = 2 * n_ub * n_ff * 2;
        if (b.dequant_scratch) {
            per_ctx += b.max_w_elems * 2;
        }
        p.scratch = std::max(1, b.n_contexts) * per_ctx;
        p.reserve = std::max(b.min_free, p.draft_compute + p.scratch + std::max<int64_t>(0, b.runtime));
    }
    p.keep = b.free >= b.head + p.reserve;
    return p;
}
