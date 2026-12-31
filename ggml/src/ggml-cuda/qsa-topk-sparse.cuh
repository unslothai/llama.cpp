// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-context.cuh"
#include "ggml-backend-impl.h"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <unordered_map>

using ggml_cuda_qsa_plans = std::unordered_map<const ggml_tensor *, ggml_tensor *>;
void ggml_cuda_qsa_checkpoint(ggml_cuda_qsa_plans & saved, bool restore);
#endif

// FLASH_ATTN_EXT masked by a TOP_K_MASK: a one-query sparse gather lists the picked cells directly, other kernels get the dense
// mask at the attention node. GGML_CUDA_QSA_TOPK_SPARSE=0 turns it off.

// keeps the sources of a planned TOP_K_MASK alive until its attention node
void ggml_cuda_qsa_topk_sparse_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// at a TOP_K_MASK node: true if the node is left to its attention node
bool ggml_cuda_qsa_topk_sparse_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// in ggml_cuda_op_top_k_mask: true if the node is planned and must not run now
bool ggml_cuda_qsa_topk_sparse_skip(const ggml_tensor * dst);

// at the start of launch_fattn: builds the dense mask now unless the launch is a one-query sparse gather
void ggml_cuda_qsa_topk_sparse_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, bool gather);

// in place of the mask compaction: true if the lists were built from the picks
bool ggml_cuda_qsa_topk_sparse_compact(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max,
        cudaStream_t stream);

void ggml_cuda_top_k_mask_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
