// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-context.cuh"
#include "ggml-impl.h"

#ifdef GGML_USE_HIP
// GGML_HIP_MM_F32_WMMA=1: fp32 / fp16 matrix (experts' router) times a prompt batch; false: nothing launched
bool ggml_cuda_mm_f32_wmma_try(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b, ggml_tensor * dst);
// GGML_HIP_LI_WMMA=1: LIGHTNING_INDEXER with 4 heads for a prompt batch; false: nothing launched
bool ggml_cuda_li_wmma_try(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
#endif // GGML_USE_HIP
