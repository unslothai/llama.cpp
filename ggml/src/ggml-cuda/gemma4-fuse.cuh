// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-context.cuh"

// Gemma 4 one-token (decode) attention tail fusion: the attention post-norm + residual, the router input and both FFN
// input norms in one launch. The fused launch runs the same code as the launches it replaces, so the outputs are
// bit-identical to them.
//   GGML_CUDA_FUSE_GEMMA4_TAIL unset: RDNA3/RDNA3.5/RDNA4 only, 1: every device, 0: off (also turns off the node
//   reorder that sets up the fusion).

// graph_optimize: move the nodes the fused launch takes next to each other (same values, same kernels when unfused)
void ggml_cuda_gemma4_fuse_reorder(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph);

// ggml_cuda_try_fuse: number of nodes to skip after node i, 0 if nothing was fused
int ggml_cuda_try_fuse_gemma4(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);
