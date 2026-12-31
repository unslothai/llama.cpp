// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common.cuh"
#include "common-context.cuh"

// copies several small host buffers into device tensors with one host-to-device copy and one scatter kernel: the data is
// packed into a pinned staging buffer during the call, so the host buffers may be overwritten as soon as it returns.
// Returns false (and copies nothing) when the batch does not qualify; GGML_CUDA_INPUT_BATCH=0 disables it (HIP / MUSA: off
// unless GGML_CUDA_INPUT_BATCH=1).
bool ggml_cuda_input_batch_set(ggml_backend_cuda_context & ctx, int n, ggml_tensor ** tensors, const void ** data, const size_t * sizes);

// frees the staging buffers of a backend context
void ggml_cuda_input_batch_free(const ggml_backend_cuda_context * ctx);
