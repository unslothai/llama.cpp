// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-context.cuh"
#include "ggml-backend-impl.h"

// GGML_CUDA_HC_STREAMS=1 (default off, CUDA and HIP): the residual streams of NemoChonk in one kernel per write, same bits as the separate ones:
//   streams' = mix*streams + w*update, then up to two reads r*streams' that follow. An update that is a sum of two is summed here too
// Only while the streams take up to 4 MiB (no limit with GGML_CUDA_JOIN_PROMPTS=1): a prompt batch keeps the separate kernels and its smaller compute buffer
// GGML_CUDA_HC_STREAMS=2: steps of up to 8 tokens also take the RMS_NORM and MUL behind each read, and their q8_1 rows, in the same kernel
// instead of MUL_MAT(mix), MUL_MAT(w), ADD and one MUL_MAT per read. Any number of tokens.

// graph_optimize: put the nodes of each write next to each other and keep their inputs allocated until the last one
void ggml_cuda_hc_streams_reorder(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// the number of nodes to skip after node i, 0 if nothing was done
int ggml_cuda_try_fuse_hc_streams(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i);

// one log line with the counts, when the context ends
void ggml_cuda_hc_streams_report(const ggml_backend_cuda_context & ctx);
