// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-context.cuh"

// MUL(MUL(RMS_NORM(x), w), UNARY(z)) with a SIGMOID or SILU gate (the gated output norm of a delta net layer) in one kernel.
// Returns the number of nodes to skip after node i, 0 when the pattern does not match.
int ggml_cuda_try_fuse_rms_norm_mul_gate(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
