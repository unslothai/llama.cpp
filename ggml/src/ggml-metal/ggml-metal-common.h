// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
// helper functions for ggml-metal that are too difficult to implement in Objective-C

#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;
struct ggml_cgraph;

enum ggml_mem_range_type {
    MEM_RANGE_TYPE_SRC = 0,
    MEM_RANGE_TYPE_DST = 1,
};

// a helper object that can be used for reordering operations to improve concurrency
//
// the fundamental idea is that a set of tasks (either ggml ops, or something else) can run concurrently if they
//   don't write to a memory that is being read by another task or written to by another task in the set
//
// with this structure, we can add tasks to the set, setting memory constraints. we can also check if a new task
//   can be added to the set without violating the constraints (i.e. if it can be executed concurrently with the
//   tasks already in the set)
//
typedef struct ggml_mem_ranges * ggml_mem_ranges_t;

ggml_mem_ranges_t ggml_mem_ranges_init(int debug);
void ggml_mem_ranges_free(ggml_mem_ranges_t mrs);

// remove all ranges from the set
void ggml_mem_ranges_reset(ggml_mem_ranges_t mrs);

// add src or dst ranges to track
bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, const struct ggml_tensor * tensor);

// return false if:
// - new src range overlaps with any existing dst range
// - new dst range overlaps with any existing range (src or dst)
bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, const struct ggml_tensor * tensor);

// reorder the nodes in the graph to improve concurrency, while respecting the fusions of a device with props
//
// note: this implementation is generic and not specific to metal
//       if it proves to work well, we can start using it for other backends in the future
void ggml_graph_optimize(struct ggml_cgraph * gf);

// mat-mat vs mat-vec dispatch; used by both supports_op and ggml_metal_op_mul_mat*
bool ggml_metal_op_mul_mat_use_fwht (const struct ggml_tensor * op, size_t max_tg_mem);
bool ggml_metal_op_mul_mat_use_mm   (const struct ggml_tensor * op, bool has_simdgroup_mm);
bool ggml_metal_op_mul_mat_id_use_mm(const struct ggml_tensor * op, bool has_simdgroup_mm);

// GGML_METAL_GDN_BLOCKS=N (default off): a GATED_DELTA_NET of a prompt runs in blocks of 16 tokens on the matrix units (M5, A19 and
// OS 26.2). From N tokens on, 1 = from 128, -1 = from 16
// returns the number of tokens, 0 = off
int64_t ggml_metal_gdn_blocks_min(void);

// GGML_METAL_CONV_ROWS=N (default off): the short convolution of the recurrent layers of a prompt reads the token rows as they are,
// without the CONCAT or CONT that transposes them first. From N tokens on, 1 = from 128, -1 = from 32, the least the kernel takes
// returns the number of tokens, 0 = off
int64_t ggml_metal_conv_rows_min(void);

// f16 activations for the tensor mul_mm kernels (GGML_METAL_MM_F16_ACT, read once per process):
//   unset/0 = off (stock), 1 = convert from 128 src1 rows and 4 GFLOP per product, 2 = convert every eligible product
// port of LXD-8/llama.cpp metal-m5 c48088c32 + d4019837b (MIT)
int  ggml_metal_mm_f16_act_mode(void);
// whether a MUL_MAT converts its f32 activations to f16 before the tensor mul_mm (shape only: the buffer reserve uses it,
// the dispatch additionally needs 16-byte aligned src1 data)
bool ggml_metal_op_mul_mat_f16_act_shape(const struct ggml_tensor * op, int mode);

// register-resident NAX mat-mat for large batches (GGML_METAL_MM_NAX, read once per process; needs tensor units and the
// OS 26.2 cooperative tensor layout): unset/0 = off (stock), 1 = from 1024 src1 rows, N >= 16 = from N src1 rows
// port of LXD-8/llama.cpp metal-m5 54c5f594e (MIT); the weights are dequantized to f16 into the MUL_MAT extra buffer
int64_t ggml_metal_mm_nax_min_rows(void);

// GGML_METAL_HC_BRANCH=1: a hyper-connection branch between two blocks runs as one group with 16-bit data between its kernels
// (N >= 16: from N rows). 0 when off or without the NAX kernels
void    ggml_metal_hc_branch_set_nax(bool has_nax);
int64_t ggml_metal_hc_branch_min_rows(void);
bool    ggml_metal_op_mul_mat_nax_shape(const struct ggml_tensor * op, int64_t min_rows);

// n_expert_used values with an instantiated kernel_mul_mm_id_map0 (kernels/mul_mm.metal)
bool ggml_metal_mul_mm_id_map0_supported_ne20(int64_t ne20);

// true if the grouped tensor kernel for mat-mul-id op unpacks whole sub-blocks once for tiles of 64 entries
bool ggml_metal_op_mul_mat_id_tensor_sub(const struct ggml_tensor * op);
int  ggml_metal_op_mul_mat_id_nax(const struct ggml_tensor * op); // entries per tile, 0: not used

// GGML_METAL_QSA_SCORES=1: LIGHTNING_INDEXER of 4 heads on the matrix units (M5, OS 26.2)
bool ggml_metal_qsa_scores_enabled(void);

// chunks of tokens that the id map of a grouped mat-mul-id op is built in, 1 = one threadgroup does it all
int ggml_metal_op_mul_mat_id_map_chunks(const struct ggml_tensor * op);

bool ggml_metal_op_mul_mat_use_mma    (const struct ggml_tensor * op);
bool ggml_metal_op_mul_mat_may_use_mma(const struct ggml_tensor * op); // graph structure only

// src1 rows per tile of the tensor kernels that unpack whole sub-blocks for mat-mul op, 0 = the generic kernels
int ggml_metal_op_mul_mat_tensor_sub_nrb(const struct ggml_tensor * op);

// src1 rows per tile of the small-batch tensor kernels for mat-mul op, 0 = the usual tile
int ggml_metal_op_mul_mat_tensor_nrb(const struct ggml_tensor * op);

// the few-row MMA kernel for a src0 type and rt src1 tiles: per 32-weight block (q4_0, q8_0 with one tile), q5_K, or the generic 64-weight chunk kernel
enum ggml_metal_mma_kind { GGML_METAL_MMA_KIND_BLK, GGML_METAL_MMA_KIND_Q5_K, GGML_METAL_MMA_KIND_GEN };
enum ggml_metal_mma_kind ggml_metal_mul_mv_mma_kind(enum ggml_type type, int rt);

// the src1 tiles of the few-row MMA kernels for mat-mul op: one 8-row tile, or two above 8 rows
int ggml_metal_mul_mv_mma_rt(const struct ggml_tensor * op);

// the weights of K per simdgroup step of the few-row MMA kernel for a src0 type and rt src1 tiles, 0 if none takes the type
int64_t ggml_metal_mul_mv_mma_k_step(enum ggml_type type, int rt);

// true if the kernels that attend to a list of cells take this FLASH_ATTN_EXT with a mask of one bit per cell (ggml_top_k_mask_bits)
bool ggml_metal_op_flash_attn_ext_mask_bits_ok(const struct ggml_tensor * op);

#ifdef __cplusplus
}
#endif
