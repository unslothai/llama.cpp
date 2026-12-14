// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_moe_cache_lookup(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_moe_cache_lookup_supported(const ggml_tensor * op);

// with a CPU share, see moe-cache.cu
bool ggml_cuda_internal_moe_cache_lookup_cpu_supported(const ggml_tensor * op);
void ggml_cuda_internal_moe_cache_lookup_cpu(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// copy the missed experts of a lookup result lk (I32 [ne0, ...], n_ids slots) from the host into the banks
void ggml_cuda_moe_cache_fetch_launch(cudaStream_t stream, const int32_t * lk, int n_ids, int ne0, const ggml_tensor * const * banks,
        const void * const * host, int n_banks);
