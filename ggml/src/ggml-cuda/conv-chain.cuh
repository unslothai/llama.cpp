// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-context.cuh"

// Fuses the short conv with residual at node i (CONCAT, state store, SSM_CONV, optional dynamic taps, ADD, SCALE) into one kernel, same rounding as the separate ops.
// Returns the number of nodes after node i taken by the fused chain, 0 if the nodes at i do not form one.
int ggml_cuda_try_fuse_conv_chain(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
