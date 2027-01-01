// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "mmq-config.cuh"

// Dense product of Q4_K / Q5_K weights with the activations src1 of a prompt (mmq-i8.cuh). dst_d, dst_type, stride_dst (floats): the result.
// false: not done, MMQ has to do it.
bool ggml_cuda_mmq_i8_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, void * dst_d, ggml_type type_dst,
    int64_t stride_dst, const ggml_cuda_mm_fusion_args_device & fusion, ggml_prec prec_src1, cudaStream_t stream);
