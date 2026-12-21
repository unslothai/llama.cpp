// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-context.cuh"
#include "ggml-backend-impl.h"

// CONCAT(state, x^T) -> CPY of its last d_conv - 1 columns (the conv state store) -> SSM_CONV -> SILU -> up to two
// [VIEW -> RMS_NORM -> SCALE] (the q / k L2 norms of a delta net layer) in one kernel at decode.
// Returns the number of nodes to skip after node i, 0 when the pattern does not match.
int ggml_cuda_try_fuse_gdn_conv(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// the kernel reads the conv inputs while writing its outputs: keep them allocated until its last node
void ggml_cuda_gdn_conv_add_alloc_deps(const ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
