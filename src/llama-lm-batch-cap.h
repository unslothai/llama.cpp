// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

// the n_batch a device buffer of row_bytes per batch row (plus rows_extra rows) may use so that floor_bytes of the device stay
// free (llama_context::lm_batch_cap): n_batch itself when it fits or is at most the window; else the largest multiple of n_ubatch
// whose rows fit, never below min(window, n_batch)
static inline uint32_t llama_lm_batch_cap_rows(uint32_t n_batch, uint32_t n_ubatch, size_t rows_extra, size_t row_bytes,
        size_t free, size_t floor_bytes, uint32_t window) {
    if (n_batch <= window || n_ubatch == 0 || row_bytes == 0) {
        return n_batch;
    }
    const size_t need = ((size_t) n_batch + rows_extra)*row_bytes;
    if (free >= floor_bytes && free - floor_bytes >= need) {
        return n_batch;
    }
    const size_t rows_fit = free > floor_bytes ? (free - floor_bytes)/row_bytes : 0;
    uint32_t     capped   = rows_fit > rows_extra ? (uint32_t) std::min<size_t>(n_batch, rows_fit - rows_extra) : 0;
    capped -= capped % n_ubatch;
    return std::max(capped, std::min(window, n_batch));
}

// bytes per batch row of the MTP h_nextn buffer. The width is n_embd_nextn, not n_embd_out: with hyper-connections (Qwen4, DeepSeek-V4) a
// row holds every stream, dsv4_hc_mult times n_embd_out floats. The cap and the buffer both use this
template <typename hparams_t>
static inline size_t llama_lm_h_nextn_row_bytes(const hparams_t & hparams) {
    return (size_t) hparams.n_embd_nextn()*sizeof(float);
}
