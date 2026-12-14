// SPDX-License-Identifier: AGPL-3.0-only
#include "mmv-bf16-f32.cuh"

#include <cstdlib>
#include <cstring>

#define MMV_BF16_NTHREADS  128
#define MMV_BF16_MAX_ITERS 8
// 8 BF16 values (one 16-byte load) per thread and step
#define MMV_BF16_MAX_NCOLS (MMV_BF16_MAX_ITERS*MMV_BF16_NTHREADS*8)

static __device__ __forceinline__ float mmv_bf16_lo(const uint32_t w) {
    return __uint_as_float(w << 16);
}

static __device__ __forceinline__ float mmv_bf16_hi(const uint32_t w) {
    return __uint_as_float(w & 0xFFFF0000u);
}

// tpr threads per row, MMV_BF16_NTHREADS/tpr rows per block; thread t of a row takes the 8-value chunks t, t + tpr, ...
// prefetch: src0 is a weight (no earlier kernel writes it), so its loads are issued before the PDL wait on src1
template <int tpr, bool prefetch>
__launch_bounds__(MMV_BF16_NTHREADS, 1)
static __global__ void mul_mat_vec_bf16_f32(
        const char * vx, const float * y, float * dst, const int nchunks, const int64_t stride_row, const int nrows) {
    constexpr int rows_per_block = MMV_BF16_NTHREADS/tpr;
    const int tid = threadIdx.x;
    const int lr  = tid / tpr;
    const int t   = tid % tpr;
    const int row = blockIdx.x*rows_per_block + lr;

    const uint4 * x = (const uint4 *) (vx + (int64_t) min(row, nrows - 1)*stride_row);

    uint4 q[MMV_BF16_MAX_ITERS];

#define MMV_BF16_LOAD() \
    _Pragma("unroll") \
    for (int it = 0; it < MMV_BF16_MAX_ITERS; ++it) { \
        const int k = t + it*tpr; \
        if (k < nchunks) { \
            q[it] = x[k]; \
        } \
    }

    if constexpr (prefetch) {
        MMV_BF16_LOAD();
    }
    ggml_cuda_pdl_sync();
    if constexpr (!prefetch) {
        MMV_BF16_LOAD();
    }
#undef MMV_BF16_LOAD

    const float4 * y4 = (const float4 *) y;

    // a BF16 x F32 product is exact in F64 (8 + 24 significant bits), so with F64 sums the result is the dot product
    // rounded once to F32, whatever the split over threads (up to the F64 rounding of the sums, ~2^-53 relative).
    // One chain per step (the steps are independent, so their FMA latencies overlap), summed pairwise after.
    double acc[MMV_BF16_MAX_ITERS];
#pragma unroll
    for (int it = 0; it < MMV_BF16_MAX_ITERS; ++it) {
        acc[it] = 0.0;
        const int k = t + it*tpr;
        if (k < nchunks) {
            const float4 a = y4[2*k + 0];
            const float4 b = y4[2*k + 1];
            double p0 = (double) mmv_bf16_lo(q[it].x) * (double) a.x;
            double p1 = (double) mmv_bf16_hi(q[it].x) * (double) a.y;
            p0 = fma((double) mmv_bf16_lo(q[it].y), (double) a.z, p0);
            p1 = fma((double) mmv_bf16_hi(q[it].y), (double) a.w, p1);
            p0 = fma((double) mmv_bf16_lo(q[it].z), (double) b.x, p0);
            p1 = fma((double) mmv_bf16_hi(q[it].z), (double) b.y, p1);
            p0 = fma((double) mmv_bf16_lo(q[it].w), (double) b.z, p0);
            p1 = fma((double) mmv_bf16_hi(q[it].w), (double) b.w, p1);
            acc[it] = p0 + p1;
        }
    }
#pragma unroll
    for (int w = 1; w < MMV_BF16_MAX_ITERS; w *= 2) {
#pragma unroll
        for (int it = 0; it + w < MMV_BF16_MAX_ITERS; it += 2*w) {
            acc[it] += acc[it + w];
        }
    }
    double sum = acc[0];
    ggml_cuda_pdl_lc();

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, offset, WARP_SIZE);
    }

    if constexpr (tpr > WARP_SIZE) {
        constexpr int warps_per_row = tpr/WARP_SIZE;
        __shared__ double partial[MMV_BF16_NTHREADS/WARP_SIZE];
        const int warp = tid / WARP_SIZE;
        if (tid % WARP_SIZE == 0) {
            partial[warp] = sum;
        }
        __syncthreads();
        if (t == 0) {
#pragma unroll
            for (int w = 1; w < warps_per_row; ++w) {
                sum += partial[warp + w];
            }
        }
    }

    if (t == 0 && row < nrows) {
        dst[row] = (float) sum;
    }
}

bool ggml_cuda_should_use_mmv_bf16_f32(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    static const bool disabled = [] {
        const char * v = getenv("GGML_CUDA_DISABLE_MMV_BF16_F32");
        return v != nullptr && strcmp(v, "0") != 0;
    }();
    // sm_100 (B200 / GB200) only: the F64 sums need its FP64 rate, which sm_103 and consumer GPUs do not have
    if (disabled || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc != 1000) {
        return false;
    }
    return src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 && src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src0->ne[0] % 8 == 0 && src0->ne[0] <= MMV_BF16_MAX_NCOLS && src0->ne[0] == src1->ne[0] &&
        src0->nb[0] == ggml_type_size(GGML_TYPE_BF16) && src0->nb[1] % 16 == 0 && (uintptr_t) src0->data % 16 == 0 &&
        ggml_is_contiguous(src1) && (uintptr_t) src1->data % 16 == 0 && ggml_is_contiguous(dst);
}

void ggml_cuda_mul_mat_vec_bf16_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int nrows   = src0->ne[1];
    const int nchunks = src0->ne[0] / 8;
    const int nsm     = ggml_cuda_info().devices[ctx.device].nsm;
    // same test as mmq_few_is_constant: a trainable parameter in a weights buffer is written by the optimizer step
    const ggml_tensor * x_root = src0->view_src ? src0->view_src : src0;
    const bool prefetch = x_root->buffer && ggml_backend_buffer_get_usage(x_root->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        !(x_root->flags & GGML_TENSOR_FLAG_PARAM);

    const char  * x = (const char *) src0->data;
    const float * y = (const float *) src1->data;
    float       * d = (float *) dst->data;
    cudaStream_t  stream = ctx.stream();

    // fewest threads per row that keep each thread within MMV_BF16_MAX_ITERS loads and still give a block per SM
    int tpr = MMV_BF16_NTHREADS;
    for (const int c : {WARP_SIZE, 2*WARP_SIZE}) {
        const int64_t nblocks = (int64_t) nrows*c / MMV_BF16_NTHREADS;
        if (nchunks <= c*MMV_BF16_MAX_ITERS && nblocks >= nsm) {
            tpr = c;
            break;
        }
    }

#define MMV_BF16_LAUNCH(TPR) do { \
        constexpr int rpb = MMV_BF16_NTHREADS/(TPR); \
        const ggml_cuda_kernel_launch_params lp(dim3((nrows + rpb - 1)/rpb, 1, 1), dim3(MMV_BF16_NTHREADS, 1, 1), 0, stream); \
        if (prefetch) { ggml_cuda_kernel_launch(mul_mat_vec_bf16_f32<(TPR), true>,  lp, x, y, d, nchunks, (int64_t) src0->nb[1], nrows); } \
        else          { ggml_cuda_kernel_launch(mul_mat_vec_bf16_f32<(TPR), false>, lp, x, y, d, nchunks, (int64_t) src0->nb[1], nrows); } \
    } while (0)
    switch (tpr) {
        case WARP_SIZE:   MMV_BF16_LAUNCH(WARP_SIZE);   break;
        case 2*WARP_SIZE: MMV_BF16_LAUNCH(2*WARP_SIZE); break;
        default:          MMV_BF16_LAUNCH(MMV_BF16_NTHREADS); break;
    }
#undef MMV_BF16_LAUNCH
}
