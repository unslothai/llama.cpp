// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ggml.h"

#include <cstdint>

// GGML_HIP_MMVQ_WIDE (default off): mat-vec with 32 values per lane on RDNA3 and RDNA4, see mmvq-wide.cuh

// whether the wide kernel takes a dense mat-vec of this shape
bool ggml_cuda_mmvq_wide_supported(ggml_type type, int cc, int64_t ncols_x, int64_t nrows, int64_t ncols_dst);

// whether ggml_cuda_mul_mat runs this node with the wide kernel (one F32 result)
bool ggml_cuda_mmvq_wide_applies(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

// n matrices of one type and row length over the same src1 in one launch, y: q8_1 blocks of src1
// strides: x in bytes, y in blocks, dst in values. false: not handled
bool ggml_cuda_mmvq_wide_launch(ggml_type type, int n, const void * const * x, float * const * dst, const uint32_t * nrows, const uint32_t * stride_col_dst,
    const void * y, int ncols_x, int ncols_dst, int64_t stride_row_x, int stride_col_y, int cc, void * stream);
