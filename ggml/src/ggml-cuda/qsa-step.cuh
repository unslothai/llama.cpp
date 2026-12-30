// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-context.cuh"

// Qwen4 sparse attention (QSA) in a small step: fewer kernels between the block input and the attention.
// Both look at the graph from node i on and return how many of the following nodes ran with it, 0: nothing ran.

// GGML_CUDA_QSA_INDEX_STEP=1: store the raw index keys of the step, pool the blocks that it completes (mean of the four members,
// norm, rope) and store the pooled keys, in one kernel instead of 12
int ggml_cuda_try_fuse_qsa_index(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);

// GGML_CUDA_QSA_STEP_SELECT=1: top-k of the block scores, the cell list and its mask in one kernel instead of 3 to 7 (up to 8192
// blocks), above that the cell list and its mask in one kernel. =2: only the latter, at any length
int ggml_cuda_try_fuse_qsa_select(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
