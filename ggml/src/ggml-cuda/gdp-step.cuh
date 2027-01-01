// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-context.cuh"
#include "ggml-backend-impl.h"

// The small kernels around the delta net of NemoChonk (gated delta product), same bits as the separate ones, CUDA and HIP. Only in graphs of
// up to 256 updates (tokens times updates per token, no limit for the first two with GGML_CUDA_JOIN_PROMPTS=1): a prompt batch keeps the separate kernels and its smaller compute buffer
//
// GGML_CUDA_GDP_INPUTS=1 (default off): the five inputs of the delta net in one kernel instead of nine:
//   q: RMS_NORM + SCALE + PAD, k: RMS_NORM + SCALE, v: PAD, gate: ADD + SOFTPLUS + MUL + PAD, beta: SIGMOID
// GGML_CUDA_GDP_OUTPUT=1 (default off): what follows the delta net in one kernel instead of four or five:
//   CONT + SILU(gate) + MUL + RMS_NORM + MUL, and the q8_1 rows for the product that reads the result
// GGML_CUDA_GDP_CONCAT=1 (default off): the convolution in front of them reads q, k and v where their products left them, instead of two CONCAT
//   (ssm-conv.cuh; the fused convolution with its history only)

// graph_optimize: put the nodes of each group next to each other and keep their inputs allocated until the last one
void ggml_cuda_gdp_reorder(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// the same for the two CONCAT, after the nodes of the convolution have been put together
void ggml_cuda_gdp_reorder_concat(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

struct ggml_cuda_gdp_concat {
    ggml_tensor * first, * second, * x; // x: the reshape that the convolution reads
};

// idx: first, second, x and the GET_ROWS that the fused convolution starts with
bool ggml_cuda_gdp_match_concat(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i, ggml_cuda_gdp_concat & m, int * idx);

// the number of nodes to skip after node i, 0 if nothing was done
int ggml_cuda_try_fuse_gdp(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i);

// the last node of the output group that starts at node i and will run in one kernel, -1 if there is none
int ggml_cuda_gdp_output_end(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i);

// one log line with the counts, when the context ends
void ggml_cuda_gdp_report(const ggml_backend_cuda_context & ctx);
