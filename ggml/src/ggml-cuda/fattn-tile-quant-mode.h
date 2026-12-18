// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// GGML_CUDA_FA_TILE_QUANT: whether the FA tile kernel reads quantized (q4_0 / q8_0) K/V as it is or the data is first
// converted to FP16 by a separate dequantize kernel into a compute-buffer scratch.
//   unset  default: RDNA4, plus NVIDIA exactly as mode 3 (indexed bias, <= GGML_CUDA_FATTN_TILE_QUANT_MAX_Q queries, FP16 KV
//          split, bitwise identical to the conversion). GGML_CUDA_FA_TILE_QUANT_NV=0 restores the stock RDNA4-only default.
//   0      never read quantized K/V directly
//   1      read quantized K/V directly on every GPU (also any other value that is not 2 or 3, as before)
//   2      RDNA4, plus NVIDIA for FA nodes with an indexed bias (Inkling 2) and at most
//          GGML_CUDA_FATTN_TILE_QUANT_MAX_Q queries per sequence (decode, DSpark / MTP / ngram-mod verify). Mainline uses
//          the direct read for every indexed-bias node on Turing and newer; prompt ubatches stay on the conversion here
//          because each Q tile would dequantize the whole K/V again (unmeasured on NVIDIA).
//   3      like 2, but on NVIDIA the KV split (parallel_blocks) is chosen from the occupancy of the FP16 kernel, so every
//          block covers the same KV range as on the conversion path and the output is bitwise identical to it
//          (dequantization is exact: d * q rounds once to half on both paths).
// Pure host logic, kept separate so that tests/test-fattn-tile-quant-mode.cpp can check it on the CPU.

#include <cstdlib>
#include <cstring>

// Largest query count per sequence (Q->ne[1]) that modes 2 / 3 move to the direct read on NVIDIA.
#define GGML_CUDA_FATTN_TILE_QUANT_MAX_Q 128

enum ggml_cuda_fattn_tile_quant_mode {
    GGML_CUDA_FATTN_TILE_QUANT_DEFAULT       = -1,
    GGML_CUDA_FATTN_TILE_QUANT_OFF           =  0,
    GGML_CUDA_FATTN_TILE_QUANT_ALL           =  1,
    GGML_CUDA_FATTN_TILE_QUANT_INDEXED       =  2,
    GGML_CUDA_FATTN_TILE_QUANT_INDEXED_EXACT =  3,
};

// Same parse as the original atoi() switch for unset / 0 / 1 / other values; 2 and 3 are the new modes.
static inline ggml_cuda_fattn_tile_quant_mode ggml_cuda_fattn_tile_quant_parse(const char * s) {
    if (s == nullptr) {
        return GGML_CUDA_FATTN_TILE_QUANT_DEFAULT;
    }
    const int v = atoi(s);
    if (v == 0) {
        return GGML_CUDA_FATTN_TILE_QUANT_OFF;
    }
    if (v == 2) {
        return GGML_CUDA_FATTN_TILE_QUANT_INDEXED;
    }
    if (v == 3) {
        return GGML_CUDA_FATTN_TILE_QUANT_INDEXED_EXACT;
    }
    if (v < 0) {
        return GGML_CUDA_FATTN_TILE_QUANT_DEFAULT; // the original code treated negative values as unset
    }
    return GGML_CUDA_FATTN_TILE_QUANT_ALL;
}

// GGML_CUDA_FA_TILE_QUANT_NV: 0 turns the NVIDIA part of the default off (stock RDNA4-only rule), anything else or unset keeps it.
static inline bool ggml_cuda_fattn_tile_quant_nv_default_parse(const char * s) {
    return s == nullptr || atoi(s) != 0;
}

// GPU gate of the switch, before the type / head size checks.
static inline bool ggml_cuda_fattn_tile_quant_gpu_allowed(
        const ggml_cuda_fattn_tile_quant_mode mode, const bool is_rdna4, const bool is_nvidia, const bool bias_indexed,
        const long long n_q, const bool nv_default = true) {
    switch (mode) {
        case GGML_CUDA_FATTN_TILE_QUANT_OFF:
            return false;
        case GGML_CUDA_FATTN_TILE_QUANT_DEFAULT:
            return is_rdna4 || (nv_default && is_nvidia && bias_indexed && n_q <= GGML_CUDA_FATTN_TILE_QUANT_MAX_Q);
        case GGML_CUDA_FATTN_TILE_QUANT_INDEXED:
        case GGML_CUDA_FATTN_TILE_QUANT_INDEXED_EXACT:
            return is_rdna4 || (is_nvidia && bias_indexed && n_q <= GGML_CUDA_FATTN_TILE_QUANT_MAX_Q);
        case GGML_CUDA_FATTN_TILE_QUANT_ALL:
        default:
            return true;
    }
}

// Whether a direct quantized launch takes its KV split from the FP16 kernel (mode 3 or the default, NVIDIA, the newly enabled case).
static inline bool ggml_cuda_fattn_tile_quant_exact_split(
        const ggml_cuda_fattn_tile_quant_mode mode, const bool is_rdna4, const bool is_nvidia, const bool bias_indexed,
        const long long n_q, const bool nv_default = true) {
    const bool exact_mode = mode == GGML_CUDA_FATTN_TILE_QUANT_INDEXED_EXACT ||
        (mode == GGML_CUDA_FATTN_TILE_QUANT_DEFAULT && nv_default);
    return exact_mode && !is_rdna4 && is_nvidia && bias_indexed && n_q <= GGML_CUDA_FATTN_TILE_QUANT_MAX_Q;
}
