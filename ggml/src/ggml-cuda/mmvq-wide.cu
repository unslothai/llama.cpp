// SPDX-License-Identifier: AGPL-3.0-only
#include "mmvq-wide.h"

#if defined(GGML_USE_HIP)

#include "common-arch.cuh"
#include "common-launch.cuh"
#include "mmvq-wide.cuh"

#include <atomic>
#include <cstdlib>

// 0: off, 1: the tuned shapes, 2 to 8: every shape up to this many columns (measurements)
static int mmvq_wide_env() {
    static const int v = [] {
        const char * e = getenv("GGML_HIP_MMVQ_WIDE");
        return e != nullptr ? atoi(e) : 0;
    }();
    return v;
}

bool ggml_cuda_mmvq_wide_supported(const ggml_type type, const int cc, const int64_t ncols_x, const int64_t nrows, const int64_t ncols_dst) {
    const int env = mmvq_wide_env();
    // RDNA3 and RDNA3.5 have the same wave32, int8 dot products and unaligned 16 byte loads
    if (env <= 0 || env > 8 || !(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) || !mmvq_wide_type(type) || ncols_x % QK_K != 0 || ncols_x < 4*QK_K) {
        return false;
    }
    if (ncols_dst == 1) {
        // mul_mat_vec_q is as fast, except for few rows of Q8_0 where its 8 warps per row are too many
        return type == GGML_TYPE_Q8_0 && nrows <= 2048;
    }
    if (env > 1) {
        return ncols_dst <= env;
    }
    // tuned on the Radeon AI PRO R9700 (gfx1201) against mul_mat_vec_q_dense with an unroll of 8 and the few-column MMQ kernel
    if (ncols_dst == 2 && (nrows < 1024 || ncols_x < 2816)) {
        return false;
    }
    if (ncols_dst <= 3) { // short rows: the launch and the reduction of a warp per few rows cost more than the wide loop saves
        if (type == GGML_TYPE_Q6_K && ncols_x < 4096) {
            return false;
        }
        if (type == GGML_TYPE_Q8_0 && ncols_x < 2816 && nrows > 2048) {
            return false;
        }
    }
    if (ncols_dst >= 5 && type == GGML_TYPE_Q8_0 && nrows > 64 && (nrows < 4096 || ncols_x < 2816)) { // the MMQ kernel takes over
        return false;
    }
    return ncols_dst <= 7; // Q4_K and IQ4_NL lose at 8
}

bool ggml_cuda_mmvq_wide_applies(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    return ggml_cuda_mmvq_wide_supported(src0->type, cc, src0->ne[0], src0->ne[1], src1->ne[1]) && dst->type == GGML_TYPE_F32 &&
        ggml_is_matrix(src0) && ggml_is_matrix(src1) && src0->nb[0] == ggml_type_size(src0->type);
}

template <ggml_type type, int rows_per_block>
static bool mmvq_wide_launch_switch_ncols(mmvq_wide_args args, const int n, const void * y, const int ncols_x, const int ncols_dst,
        const int64_t stride_row_x, const int stride_col_y, cudaStream_t stream) {
    int nblocks = 0;
    for (int m = 0; m < MMVQ_WIDE_MULTI_MAX; ++m) {
        args.block0[m] = m < n ? nblocks : INT32_MAX;
        nblocks += m < n ? (args.nrows[m] + rows_per_block - 1)/rows_per_block : 0;
    }
    const ggml_cuda_kernel_launch_params params(dim3(nblocks, 1, 1), dim3(32, 1, 1), 0, stream);
    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, params, args, (const block_q8_1 *) y, ncols_x, stride_row_x, stride_col_y);
        return true;
    };
    if constexpr (type == GGML_TYPE_Q8_0) {
        if (ncols_dst == 1) {
            return launch(mul_mat_vec_q_wide<type, 1, rows_per_block>);
        }
    }
    switch (ncols_dst) {
        case 2:  return launch(mul_mat_vec_q_wide<type, 2, rows_per_block>);
        case 3:  return launch(mul_mat_vec_q_wide<type, 3, rows_per_block>);
        case 4:  return launch(mul_mat_vec_q_wide<type, 4, rows_per_block>);
        case 5:  return launch(mul_mat_vec_q_wide<type, 5, rows_per_block>);
        case 6:  return launch(mul_mat_vec_q_wide<type, 6, rows_per_block>);
        case 7:  return launch(mul_mat_vec_q_wide<type, 7, rows_per_block>);
        case 8:  return launch(mul_mat_vec_q_wide<type, 8, rows_per_block>);
        default: return false;
    }
}

template <ggml_type type>
static bool mmvq_wide_launch_type(const mmvq_wide_args & args, const int n, const void * y, const int ncols_x, const int ncols_dst,
        const int64_t stride_row_x, const int stride_col_y, const int cc, cudaStream_t stream) {
    int nrows = 0;
    for (int m = 0; m < n; ++m) {
        nrows += args.nrows[m];
    }
    // too few rows to fill the GPU, or RDNA3 / RDNA3.5: measured on the Radeon 8060S (gfx1151) with 3 and 4 columns
    if (nrows <= 256 || !GGML_CUDA_CC_IS_RDNA4(cc)) {
        return mmvq_wide_launch_switch_ncols<type, 1>(args, n, y, ncols_x, ncols_dst, stride_row_x, stride_col_y, stream);
    }
    // tuned on the Radeon AI PRO R9700 (gfx1201) with 3 columns
    constexpr int rows_per_block = type == GGML_TYPE_Q6_K ? 2 : type == GGML_TYPE_Q4_K || type == GGML_TYPE_IQ4_NL ? 3 : 4;
    return mmvq_wide_launch_switch_ncols<type, rows_per_block>(args, n, y, ncols_x, ncols_dst, stride_row_x, stride_col_y, stream);
}

bool ggml_cuda_mmvq_wide_launch(const ggml_type type, const int n, const void * const * x, float * const * dst, const uint32_t * nrows,
        const uint32_t * stride_col_dst, const void * y, const int ncols_x, const int ncols_dst, const int64_t stride_row_x, const int stride_col_y,
        const int cc, void * stream_v) {
    if (n < 1 || n > MMVQ_WIDE_MULTI_MAX) {
        return false;
    }
    for (int m = 0; m < n; ++m) {
        if (!ggml_cuda_mmvq_wide_supported(type, cc, ncols_x, nrows[m], ncols_dst)) {
            return false;
        }
    }
    static std::atomic<bool> logged{ false };
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("%s: GGML_HIP_MMVQ_WIDE engaged (%s, K %d, %d columns)\n", __func__, ggml_type_name(type), ncols_x, ncols_dst);
    }
    cudaStream_t stream = (cudaStream_t) stream_v;

    mmvq_wide_args args = {};
    for (int m = 0; m < n; ++m) {
        args.x[m]              = (const char *) x[m];
        args.dst[m]            = dst[m];
        args.nrows[m]          = nrows[m];
        args.stride_col_dst[m] = stride_col_dst[m];
    }
#define MMVQ_WIDE_CASE(T) \
    case T: return mmvq_wide_launch_type<T>(args, n, y, ncols_x, ncols_dst, stride_row_x, stride_col_y, cc, stream)
    switch (type) {
        MMVQ_WIDE_CASE(GGML_TYPE_Q4_K);
        MMVQ_WIDE_CASE(GGML_TYPE_Q5_K);
        MMVQ_WIDE_CASE(GGML_TYPE_Q6_K);
        MMVQ_WIDE_CASE(GGML_TYPE_Q8_0);
        MMVQ_WIDE_CASE(GGML_TYPE_IQ4_NL);
        MMVQ_WIDE_CASE(GGML_TYPE_IQ4_XS);
        default: return false;
    }
#undef MMVQ_WIDE_CASE
}

#else

bool ggml_cuda_mmvq_wide_supported(ggml_type, int, int64_t, int64_t, int64_t) {
    return false;
}

bool ggml_cuda_mmvq_wide_applies(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) {
    return false;
}

bool ggml_cuda_mmvq_wide_launch(ggml_type, int, const void * const *, float * const *, const uint32_t *, const uint32_t *, const void *, int, int, int64_t, int,
        int, void *) {
    return false;
}

#endif // defined(GGML_USE_HIP)
