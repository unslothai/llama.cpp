// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

#include "common.cuh"

#include <algorithm>

struct ggml_cuda_mm_id_tile_spec {
    int32_t expert;
    int32_t col_low;
    int32_t col_high;

    int32_t padding;
};
static_assert(sizeof(ggml_cuda_mm_id_tile_spec) == 16, "bad ggml_cuda_mm_id_tile_spec size");

// whether the cuBLAS fallback of mul_mat_id should sort the ids on the device instead of on the host
bool ggml_cuda_mm_ids_device_sort_supported(int n_experts, int n_tokens, int n_expert_used);

// The min picks the one-tile-per-column layout when it uses no more tiles than seam + expert tiles, see mm_ids_helper.
static inline int64_t ggml_cuda_mm_ids_n_tiles(const int64_t n_experts, const int64_t ne_get_rows, const int64_t tile_width) {
    return std::min(ne_get_rows, (ne_get_rows + tile_width - 1) / tile_width + n_experts);
}

static inline bool ggml_cuda_mm_ids_tiles_by_col(const int64_t n_experts, const int64_t ne_get_rows, const int64_t tile_width) {
    return ggml_cuda_mm_ids_n_tiles(n_experts, ne_get_rows, tile_width) == ne_get_rows;
}

// dst has the type type_dst, the dst strides are in units of its values
void ggml_cuda_launch_mm_ids_helper(
        ggml_cuda_pool & pool,
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        void * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, const ggml_type type_dst,
        cudaStream_t stream);

// the most experts of ggml_cuda_launch_mm_ids_place, its table is a kernel parameter (at most 4 KiB)
#define GGML_CUDA_MM_IDS_PLACE_MAX 512

// replaces expert e of every tile by place[e]: the MMQ kernels read the weights at x + expert*stride, so with the address of x moved
// accordingly the same kernels read each expert where it is. Not for kernels that use the expert for anything else (NVFP4 scales)
void ggml_cuda_launch_mm_ids_place(ggml_cuda_mm_id_tile_spec * tile_spec, int n_tiles, const int32_t * place, int n_experts, cudaStream_t stream);

// Several MUL_MAT_ID with the same experts as one product (ggml_cuda_mul_mat_q_join): token t of part m is token first[m] + t of the whole.
// The rows of the parts lie in different tensors, so the sorted lists hold addresses in units of GGML_CUDA_MM_IDS_JOIN_UNIT values instead of row numbers
#define GGML_CUDA_MM_IDS_JOIN_MAX  16
#define GGML_CUDA_MM_IDS_JOIN_UNIT 32

struct ggml_cuda_mm_ids_join_parts {
    int32_t n;
    int32_t first[GGML_CUDA_MM_IDS_JOIN_MAX + 1];
    int32_t dst  [GGML_CUDA_MM_IDS_JOIN_MAX]; // start of the dst of each part, in units
    int32_t src1 [GGML_CUDA_MM_IDS_JOIN_MAX]; // start of the src1 of each part, in units
    int32_t dst_channel, dst_col;             // nb1 and nb2 of dst, in units
    int32_t src1_channel, src1_col;           // nb1 and nb2 of src1, in units
    int32_t nchannels_y;
};

// ids: the ids of all parts one after the other. Rewrites the sorted ids_dst, and ids_src1 unless it holds the inverse map
void ggml_cuda_launch_mm_ids_join(
        const ggml_cuda_mm_ids_join_parts & parts, int32_t * ids_dst, int32_t * ids_src1, int n_expert_used, bool inverse, cudaStream_t stream);

// zeros the dst rows of the skipped slots (id -1) of all parts, F32
void ggml_cuda_launch_mm_ids_join_zero(
        const ggml_cuda_mm_ids_join_parts & parts, const int32_t * ids, float * dst, int nrows, int n_expert_used, cudaStream_t stream);

// cuBLAS fallback: the counting sort, whatever the shape; the bounds of expert i are expert_bounds[i:i+1],
// the skipped slots (id -1) come first: [0, expert_bounds[0])
void ggml_cuda_launch_mm_ids_sort(
        ggml_cuda_pool & pool,
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, bool write_inverse, cudaStream_t stream);

// inverts ids_dst of the sort (compact row -> token slot) into token slot -> compact row,
// the compact rows start after the n_skipped skipped slots, which all take the zero row after them
void ggml_cuda_launch_mm_ids_invert(
        const int32_t * ids_dst, int32_t * ids_inverse, int n, int n_skipped, cudaStream_t stream);
