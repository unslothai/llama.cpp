// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-context.cuh"

// ADD(a, MUL(x, UNARY(g))) with one gate value per row of x (a shared expert gate added to the routed experts) in one kernel.
// Returns the number of nodes to skip after node i, 0 when the pattern does not match.
int ggml_cuda_try_fuse_gate_mul_add(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
