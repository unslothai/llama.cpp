// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

#include "common-context.cuh"

#include "mm.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// fusion: only the scalar weight scale of an NVFP4 or F8_E4M3 src0 (x_scale) and the requested src1 precision of the MUL_MAT, applied in the write-back.
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

#define MMQ_FEW_MULTI_MAX 4 // max. matrices in one multi-matrix few-row MMQ launch

bool ggml_cuda_mmq_few_multi_enabled();
bool ggml_cuda_mul_mat_q_few_multi_supported(int cc);
bool ggml_cuda_mmq_few_multi_same_config(const ggml_tensor * src0_a, const ggml_tensor * dst_a,
        const ggml_tensor * src0_b, const ggml_tensor * dst_b, int64_t ncols, int cc);

// n matrices of one type and K over the same 2D src1 in one launch, each dst bitwise its own ggml_cuda_mul_mat_q_few
void ggml_cuda_mul_mat_q_few_multi(ggml_backend_cuda_context & ctx, int n, const ggml_tensor * const * src0,
        const ggml_tensor * src1, ggml_tensor * const * dst, const ggml_tensor * const * x_scale);
