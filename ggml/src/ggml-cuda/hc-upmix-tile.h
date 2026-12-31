// SPDX-License-Identifier: AGPL-3.0-only
// Places of the tile of hc-upmix-pipe.cu, free of CUDA headers so that tests/test-hc-upmix-tile.cpp can check them on the CPU.
//
// The gate projection of a hyper-connection read has HC*n_embd rows, row h*n_embd + i belongs to value i of stream h. A tile holds BM/HC neighbouring
// values of all HC streams, ordered so that the HC groups of 16 rows of one warp are the HC streams of the same 16 values: the sum over the
// streams then needs no other thread.
#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define HC_UPMIX_FN static __host__ __device__ __forceinline__
#else
#define HC_UPMIX_FN static inline
#endif

#define HC_UPMIX_STREAMS 4

// weight row of row r of a tile whose first value is i0
HC_UPMIX_FN int64_t hc_upmix_weight_row(const int r, const int64_t i0, const int64_t n_embd) {
    const int warp_rows = 16*HC_UPMIX_STREAMS;
    const int wm = r / warp_rows;        // row of warps in the tile
    const int h  = (r % warp_rows) / 16; // stream
    return h*n_embd + i0 + 16*wm + r % 16;
}

// thread `lane` of a warp holds of each 16 x 8 product the values g and g + 8 of the tokens 2*t and 2*t + 1: slot 0 = (g, 2t), 1 = (g, 2t + 1), 2 = (g + 8, 2t), 3 = (g + 8, 2t + 1)
HC_UPMIX_FN int hc_upmix_slot_value(const int lane, const int slot) {
    return (lane >> 2) + 8*(slot >> 1);
}
HC_UPMIX_FN int hc_upmix_slot_token(const int lane, const int slot) {
    return 2*(lane & 3) + (slot & 1);
}
