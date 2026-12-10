#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// number of nodes the fused MoE tail (expert reduction + sigmoid-gated shared expert) takes at node i, 0 if it does not apply
int ggml_cuda_moe_tail_nodes(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i);

// whether the fusion that starts at node i also takes join_node (then the streams must join before it)
bool ggml_cuda_fusion_spans_join(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i, const ggml_tensor * join_node);

// alloc deps of the fused MoE tail, after the shared-expert stream plan has put its nodes in order (called from graph_optimize)
void ggml_cuda_moe_tail_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
