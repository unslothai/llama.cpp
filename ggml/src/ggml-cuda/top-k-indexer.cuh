// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common.cuh"
#include "common-context.cuh"

// the top-k of long lightning indexer rows (the QSA / DSA selection) in a multi-block radix select; false: not taken
bool ggml_cuda_top_k_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
