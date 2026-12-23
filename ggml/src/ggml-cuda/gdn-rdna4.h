// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-context.cuh"
#include "ggml-impl.h"
#include "gated-delta-net-mma.cuh"

#ifdef GGML_USE_HIP
bool ggml_cuda_gdn_rdna4_supported(int device, const ggml_cuda_gdn_mma_args<float> & args);
// false: nothing launched
bool ggml_cuda_gdn_rdna4_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_mma_args<float> & args);
#endif // GGML_USE_HIP
