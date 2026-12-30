// SPDX-License-Identifier: AGPL-3.0-only
#include "dsv4-hc.cuh"

#include <cstdlib>
#include <cstring>
#include <mutex>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define HC_MIX2_AVAILABLE
#include "unary.cuh"
#include "vecdotq.cuh"
#include "common-launch.cuh"
#include "common-arch.cuh"

#include <cooperative_groups.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// HIP (RDNA3, RDNA3.5, RDNA4, wave32): no thread block clusters, so the down kernel takes all streams of a row group in one block.
// The up kernel is the same as on NVIDIA. Weights are dequantized to f32 and multiplied and summed in f32.
#if defined(GGML_USE_HIP)
#define HC_MIX2_HIP
#include "unary.cuh"
#include "vecdotq.cuh"
#include "hip-step.h"
#include "common-reduce.cuh"
#include "common-launch.cuh"
#include "common-arch.cuh"
#endif // defined(GGML_USE_HIP)

static constexpr int HC_MIX2_HC         = 4;
static constexpr int HC_MIX2_NWARPS     = 8;
static constexpr int HC_MIX2_N_EMBD     = 2048;
static constexpr int HC_MIX2_N_LO       = 256;
static constexpr int HC_MIX2_UP_E       = 8;
static constexpr int HC_MIX2_DOWN_ROWS  = 8;
static constexpr int HC_MIX2_LO_COPIES  = 16;
static constexpr int HC_MIX2_MAX_TOKENS = 8;
#if defined(HC_MIX2_HIP)
// up to 5 tokens the two kernels beat the unfused chain on every RDNA GPU measured (RX 9060 XT, Radeon 8060S);
// at 6 to 8 tokens the RX 9060 XT and the 8060S on Windows are 17-20% slower with them
static constexpr int HC_MIX2_HIP_MAX_TOKENS = 5;
#endif // defined(HC_MIX2_HIP)

#if defined(HC_MIX2_AVAILABLE) || defined(HC_MIX2_HIP)
// exact int8 -> f32 without I2F: byte b+128 in the mantissa of 2^23, minus 2^23+128
static __device__ __forceinline__ float hc_mix2_dot4(const int q, const float4 v) {
#if defined(HC_MIX2_HIP)
    // byte b+128 to f32 (v_cvt_f32_ubyteN), minus 128: exact
    const unsigned int u = (unsigned int) q ^ 0x80808080u;
    const float w0 = (float) ( u        & 0xFF) - 128.0f;
    const float w1 = (float) ((u >>  8) & 0xFF) - 128.0f;
    const float w2 = (float) ((u >> 16) & 0xFF) - 128.0f;
    const float w3 = (float) ( u >> 24        ) - 128.0f;
#else
    const int   u  = q ^ 0x80808080;
    const float w0 = __int_as_float(__byte_perm(u, 0x4B000000, 0x7650)) - 8388736.0f;
    const float w1 = __int_as_float(__byte_perm(u, 0x4B000000, 0x7651)) - 8388736.0f;
    const float w2 = __int_as_float(__byte_perm(u, 0x4B000000, 0x7652)) - 8388736.0f;
    const float w3 = __int_as_float(__byte_perm(u, 0x4B000000, 0x7653)) - 8388736.0f;
#endif // defined(HC_MIX2_HIP)
    return w0*v.x + w1*v.y + w2*v.z + w3*v.w;
}

#if defined(HC_MIX2_HIP)
// one step of hc_mix2_reduce_scatter with a compile-time offset: clang does not fully unroll the nested loop
// of the generic version and then indexes v at run time, through compare and select chains
template <int off>
static __device__ __forceinline__ void hc_mix2_reduce_scatter_step(float (&v)[WARP_SIZE], const int lane) {
    const bool upper = lane & off;
#pragma unroll
    for (int i = 0; i < off; ++i) {
        const float send = upper ? v[i] : v[i + off];
        const float keep = upper ? v[i + off] : v[i];
        v[i] = keep + __shfl_xor(send, off, WARP_SIZE);
    }
}
#endif // defined(HC_MIX2_HIP)

// sums v over the lanes of the warp, lane l returns the sum of v[l]
static __device__ __forceinline__ float hc_mix2_reduce_scatter(float (&v)[WARP_SIZE]) {
    const int lane = threadIdx.x % WARP_SIZE;
#if defined(HC_MIX2_HIP)
    static_assert(WARP_SIZE == 32, "wave32");
    hc_mix2_reduce_scatter_step<16>(v, lane);
    hc_mix2_reduce_scatter_step< 8>(v, lane);
    hc_mix2_reduce_scatter_step< 4>(v, lane);
    hc_mix2_reduce_scatter_step< 2>(v, lane);
    hc_mix2_reduce_scatter_step< 1>(v, lane);
#else
#pragma unroll
    for (int off = WARP_SIZE/2; off >= 1; off >>= 1) {
        const bool upper = lane & off;
#pragma unroll
        for (int i = 0; i < off; ++i) {
            const float send = upper ? v[i] : v[i + off];
            const float keep = upper ? v[i + off] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffff, send, off, WARP_SIZE);
        }
    }
#endif // defined(HC_MIX2_HIP)
    return v[0];
}
#endif // defined(HC_MIX2_AVAILABLE) || defined(HC_MIX2_HIP)

#if defined(HC_MIX2_AVAILABLE)

// A cluster of HC_MIX2_HC blocks per HC_MIX2_DOWN_ROWS rows of w_down, block s takes the K range of stream s and each warp a slice of it.
// The dot products use x*w_norm, the norm of the stream scales them after the reduction.
template <int nt>
static __global__ void __launch_bounds__(HC_MIX2_NWARPS*WARP_SIZE, 1) hc_mix2_down_f32(
        const float * x, const float * w_norm, const char * w_down, float * rstd_out, float * lo_inject, float * lo_act,
        const int64_t sx1, const int64_t sx2, const int64_t sw1, const int n_rows, const int n_lo, const int64_t nb_down,
        const int64_t sl1, const float eps, const float scale, const float bias) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    constexpr int n_embd = HC_MIX2_N_EMBD;
    constexpr int R      = HC_MIX2_DOWN_ROWS;
    constexpr int kw     = n_embd/HC_MIX2_NWARPS;
    constexpr int niter  = kw/(4*WARP_SIZE);
    constexpr int nv     = R*nt + nt;
    constexpr int nchunk = (nv + WARP_SIZE - 1)/WARP_SIZE;

    __shared__ float red[HC_MIX2_NWARPS][nchunk*WARP_SIZE];
    __shared__ float part[HC_MIX2_HC][R*nt];

    const cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();

    const int s    = cluster.block_rank();
    const int rg   = blockIdx.x / HC_MIX2_HC;
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int r0   = rg*R;
    const int e0   = warp*kw + 4*lane;

    int   q[R][niter];
    float d[R][niter];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(r0 + r, n_rows - 1);
        const block_q8_0 * wr = (const block_q8_0 *) (w_down + row*nb_down) + (s*n_embd + warp*kw)/QK8_0 + lane/8;
#pragma unroll
        for (int k = 0; k < niter; ++k) {
            q[r][k] = get_int_b2(wr[4*k].qs, lane % 8);
            d[r][k] = __half2float(wr[4*k].d);
        }
    }
    float4 wn[niter];
#pragma unroll
    for (int k = 0; k < niter; ++k) {
        wn[k] = *(const float4 *) (w_norm + s*sw1 + e0 + k*4*WARP_SIZE);
    }

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    float4 xw[nt][niter];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
#pragma unroll
        for (int k = 0; k < niter; ++k) {
            xw[t][k] = *(const float4 *) (x + s*sx1 + t*sx2 + e0 + k*4*WARP_SIZE);
        }
    }

    float v[nchunk][WARP_SIZE];
#pragma unroll
    for (int c = 0; c < nchunk; ++c) {
#pragma unroll
        for (int i = 0; i < WARP_SIZE; ++i) {
            v[c][i] = 0.0f;
        }
    }
#pragma unroll
    for (int t = 0; t < nt; ++t) {
#pragma unroll
        for (int k = 0; k < niter; ++k) {
            float4 & a = xw[t][k];
            v[(R*nt + t)/WARP_SIZE][(R*nt + t)%WARP_SIZE] += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
            a.x *= wn[k].x;
            a.y *= wn[k].y;
            a.z *= wn[k].z;
            a.w *= wn[k].w;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                v[(r*nt + t)/WARP_SIZE][(r*nt + t)%WARP_SIZE] += d[r][k]*hc_mix2_dot4(q[r][k], a);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < nchunk; ++c) {
        red[warp][c*WARP_SIZE + lane] = hc_mix2_reduce_scatter(v[c]);
    }
    __syncthreads();

    const int j = threadIdx.x;
    if (j < R*nt) {
        const int t = j % nt;
        float sum = 0.0f;
        float ss  = 0.0f;
#pragma unroll
        for (int w = 0; w < HC_MIX2_NWARPS; ++w) {
            sum += red[w][j];
            ss  += red[w][R*nt + t];
        }
        const float rstd = rsqrtf(ss/n_embd + eps);
        cluster.map_shared_rank(&part[0][0], 0)[s*R*nt + j] = sum*rstd;
        if (rg == 0 && j < nt) {
            rstd_out[s*nt + j] = rstd;
        }
    }

    cluster.sync();

    if (s == 0 && j < R*nt) {
        const int r   = j / nt;
        const int t   = j % nt;
        const int row = r0 + r;
        if (row < n_rows) {
            float val = 0.0f;
#pragma unroll
            for (int ss = 0; ss < HC_MIX2_HC; ++ss) {
                val += part[ss][j];
            }
            val = val*scale + bias;
            lo_inject[row + t*sl1] = val;
            if (row < n_lo) {
                const float act = ggml_cuda_op_silu_single(val);
#pragma unroll
                for (int c = 0; c < HC_MIX2_LO_COPIES; ++c) {
                    lo_act[c*nt*n_lo + row + t*n_lo] = act;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, w_norm, w_down, rstd_out, lo_inject, lo_act, sx1, sx2, sw1, n_rows, n_lo, nb_down, sl1, eps, scale, bias);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}
#endif // defined(HC_MIX2_AVAILABLE)

#if defined(HC_MIX2_HIP)
// One block per R rows of w_down for all HC_MIX2_HC streams: warps 2s and 2s+1 take the K range of stream s, so the
// streams combine in shared memory instead of across a cluster. As on NVIDIA the dot products use x*w_norm and the
// norm of the stream scales them after the reduction. R*nt <= WARP_SIZE keeps the dot products in one reduce-scatter.
// has_post: x is the residual, x + block_out*post is computed here with the expressions of dsv4_hc_post and written to x_out by the first blocks.
struct hc_mix2_post_args {
    const float * block_out; // rows of so1 values, one per token
    const float * post;      // 4 values per token, sp0 and sp1 apart
    float *       x_out;     // strides of x
    int64_t       so1;
    int64_t       sp0;
    int64_t       sp1;
    int           gated;
    float         gate_in;
    float         gate_out;
};

static __device__ __forceinline__ float hc_mix2_post_value(const float x, const float p, const float residual) {
    float sum = x * p;
    sum += residual;
    return sum;
}

template <int nt, int R, bool has_post = false>
static __global__ void __launch_bounds__(HC_MIX2_NWARPS*WARP_SIZE, 1) hc_mix2_down_hip_f32(
        const float * x, const float * w_norm, const char * w_down, float * rstd_out, float * lo_inject, float * lo_act,
        const int64_t sx1, const int64_t sx2, const int64_t sw1, const int n_rows, const int n_lo, const int64_t nb_down,
        const int64_t sl1, const float eps, const float scale, const float bias, const hc_mix2_post_args pa) {
#if defined(RDNA3) || defined(RDNA4)
    constexpr int n_embd = HC_MIX2_N_EMBD;
    constexpr int wps    = HC_MIX2_NWARPS/HC_MIX2_HC;
    constexpr int kw     = n_embd/wps;
    constexpr int niter  = kw/(4*WARP_SIZE);
    static_assert(HC_MIX2_NWARPS % HC_MIX2_HC == 0 && kw % (4*WARP_SIZE) == 0, "whole warps per stream");
    static_assert(R*nt <= WARP_SIZE, "one reduced value per lane");

    __shared__ float red[HC_MIX2_NWARPS][WARP_SIZE];
    __shared__ float red_sq[HC_MIX2_NWARPS][nt];

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int s    = warp / wps;
    const int r0   = blockIdx.x*R;
    const int e0   = (warp % wps)*kw + 4*lane;

    const block_q8_0 * wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(r0 + r, n_rows - 1);
        wr[r] = (const block_q8_0 *) (w_down + row*nb_down) + (s*n_embd + (warp % wps)*kw)/QK8_0 + lane/8;
    }

    float v[WARP_SIZE];
#pragma unroll
    for (int i = 0; i < WARP_SIZE; ++i) {
        v[i] = 0.0f;
    }
    float sq[nt];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        sq[t] = 0.0f;
    }
    float p[nt];
    if constexpr (has_post) {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            p[t] = pa.post[s*pa.sp0 + t*pa.sp1];
            if (pa.gated) {
                p[t] = pa.gate_out * (1.0f / (1.0f + expf(-(pa.gate_in * p[t]))));
            }
        }
    }
    // two K steps at a time: fully unrolled, the hoisted loads of all steps spill at many tokens
#pragma unroll 2
    for (int k = 0; k < niter; ++k) {
        int   q[R];
        float d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            q[r] = get_int_b2(wr[r][4*k].qs, lane % 8);
            d[r] = __half2float(wr[r][4*k].d);
        }
        const float4 wn = *(const float4 *) (w_norm + s*sw1 + e0 + k*4*WARP_SIZE);
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            float4 a = *(const float4 *) (x + s*sx1 + t*sx2 + e0 + k*4*WARP_SIZE);
            if constexpr (has_post) {
                const float4 o = *(const float4 *) (pa.block_out + t*pa.so1 + e0 + k*4*WARP_SIZE);
                a.x = hc_mix2_post_value(o.x, p[t], a.x);
                a.y = hc_mix2_post_value(o.y, p[t], a.y);
                a.z = hc_mix2_post_value(o.z, p[t], a.z);
                a.w = hc_mix2_post_value(o.w, p[t], a.w);
                if ((int) blockIdx.x == k) {
                    *(float4 *) (pa.x_out + s*sx1 + t*sx2 + e0 + k*4*WARP_SIZE) = a;
                }
            }
            sq[t] += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
            a.x *= wn.x;
            a.y *= wn.y;
            a.z *= wn.z;
            a.w *= wn.w;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                v[r*nt + t] += d[r]*hc_mix2_dot4(q[r], a);
            }
        }
    }
    red[warp][lane] = hc_mix2_reduce_scatter(v);
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        sq[t] = warp_reduce_sum(sq[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            red_sq[warp][t] = sq[t];
        }
    }
    __syncthreads();

    const int j = threadIdx.x;
    if (j < R*nt) {
        const int r   = j / nt;
        const int t   = j % nt;
        const int row = r0 + r;
        if (row < n_rows) {
            float val = 0.0f;
#pragma unroll
            for (int ss = 0; ss < HC_MIX2_HC; ++ss) {
                float sum = 0.0f;
                float sqs = 0.0f;
#pragma unroll
                for (int w = 0; w < wps; ++w) {
                    sum += red[ss*wps + w][j];
                    sqs += red_sq[ss*wps + w][t];
                }
                val += sum*rsqrtf(sqs/n_embd + eps);
            }
            val = val*scale + bias;
            lo_inject[row + t*sl1] = val;
            if (row < n_lo) {
                const float act = ggml_cuda_op_silu_single(val);
#pragma unroll
                for (int c = 0; c < HC_MIX2_LO_COPIES; ++c) {
                    lo_act[c*nt*n_lo + row + t*n_lo] = act;
                }
            }
        }
    }
    if (blockIdx.x == 0 && j < HC_MIX2_HC*nt) {
        const int ss = j / nt;
        const int t  = j % nt;
        float sqs = 0.0f;
#pragma unroll
        for (int w = 0; w < wps; ++w) {
            sqs += red_sq[ss*wps + w][t];
        }
        rstd_out[ss*nt + t] = rsqrtf(sqs/n_embd + eps);
    }
#else
    GGML_UNUSED_VARS(x, w_norm, w_down, rstd_out, lo_inject, lo_act, sx1, sx2, sw1, n_rows, n_lo, nb_down, sl1, eps, scale, bias, pa);
    NO_DEVICE_CODE;
#endif // defined(RDNA3) || defined(RDNA4)
}
#endif // defined(HC_MIX2_HIP)

#if defined(HC_MIX2_AVAILABLE) || defined(HC_MIX2_HIP)
// One block per HC_MIX2_UP_E positions: the gate rows of those positions in every stream, then the gated mean over the streams.
// Warp w takes rows w, w + HC_MIX2_NWARPS, ... so the values of lo_act that a lane reads serve all of its rows.
// The normed stream is x*w_norm*rstd, with rstd from the down kernel.
static __device__ __forceinline__ void hc_mix2_prefetch_l2(const hc_mix2_prefetch & pf) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    int64_t total = 0;
#pragma unroll
    for (int r = 0; r < HC_MIX2_PREFETCH_MAX; ++r) {
        total += pf.size[r];
    }
    const int64_t chunk = ((total + gridDim.x - 1)/gridDim.x + 15) & ~(int64_t) 15;
    const int64_t lo    = blockIdx.x*chunk;
    const int64_t hi    = min(lo + chunk, total);
    int64_t base = 0;
#pragma unroll
    for (int r = 0; r < HC_MIX2_PREFETCH_MAX; ++r) {
        const int64_t s0 = max(lo, base);
        const int64_t s1 = min(hi, base + pf.size[r]);
        if (s1 > s0) {
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(pf.ptr[r] + (s0 - base)), "r"((unsigned) (s1 - s0)) : "memory");
        }
        base += pf.size[r];
    }
#else
    GGML_UNUSED(pf);
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

// the 4 weights p .. p+3 of a 256-wide up row (p a multiple of 4, one 16 or 32 wide sub-block):
// weight j = d*(byte j of the return value) + m, the formulas of dequantize.cuh / convert.cu (Q8_0 is read inline in the kernel)
template <ggml_type type>
static __device__ __forceinline__ int hc_mix2_up_load(const char * row, const int p, float & d, float & m);

// 16 scales of 16, q = (ql nibble | 2 bits of qh << 4) - 32
template <>
__device__ __forceinline__ int hc_mix2_up_load<GGML_TYPE_Q6_K>(const char * row, const int p, float & d, float & m) {
    const block_q6_K * b = (const block_q6_K *) row;
    const int ip = p/128;
    const int j  = (p % 128)/32;
    const int il = p % 32;
    const int ql = get_int_b2(b->ql, (64*ip + 32*(j & 1) + il)/4);
    const int qh = get_int_b2(b->qh, (32*ip + il)/4);
    d = __half2float(b->d) * b->scales[p/16];
    m = 0.0f;
    return __vsubss4(((ql >> (4*(j >> 1))) & 0x0F0F0F0F) | (((qh >> (2*j)) & 0x03030303) << 4), 0x20202020);
}

static __device__ __forceinline__ void hc_mix2_scale_min_k4(const int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

// 8 scales and mins of 32, q = qs nibble (0..15), weight = dall*sc*q - dmin*mn
template <>
__device__ __forceinline__ int hc_mix2_up_load<GGML_TYPE_Q4_K>(const char * row, const int p, float & d, float & m) {
    const block_q4_K * b = (const block_q4_K *) row;
    const int sb = p/32;
    const int qs = get_int_b4(b->qs, (32*(p/64) + p % 32)/4);
    uint8_t sc, mn;
    hc_mix2_scale_min_k4(sb, b->scales, sc, mn);
    const float2 dm = __half22float2(b->dm);
    d =  dm.x*sc;
    m = -dm.y*mn;
    return (qs >> (4*(sb & 1))) & 0x0F0F0F0F;
}

// as Q4_K with bit sb of qh as the fifth bit, q in 0..31
template <>
__device__ __forceinline__ int hc_mix2_up_load<GGML_TYPE_Q5_K>(const char * row, const int p, float & d, float & m) {
    const block_q5_K * b = (const block_q5_K *) row;
    const int sb = p/32;
    const int qs = get_int_b4(b->qs, (32*(p/64) + p % 32)/4);
    const int qh = get_int_b4(b->qh, (p % 32)/4);
    uint8_t sc, mn;
    hc_mix2_scale_min_k4(sb, b->scales, sc, mn);
    const float2 dm = __half22float2(b->dm);
    d =  dm.x*sc;
    m = -dm.y*mn;
    return ((qs >> (4*(sb & 1))) & 0x0F0F0F0F) | (((qh >> sb) & 0x01010101) << 4);
}

// 8 scales of 32, q = kvalues_iq4nl[nibble], weight = d*(ls - 32)*q
template <>
__device__ __forceinline__ int hc_mix2_up_load<GGML_TYPE_IQ4_XS>(const char * row, const int p, float & d, float & m) {
    const block_iq4_xs * b = (const block_iq4_xs *) row;
    const int ib = p/32;
    const int r  = p % 32;
    const int2 v = get_int_from_table_16(get_int_b2(b->qs, (16*ib + r % 16)/4), kvalues_iq4nl);
    const int ls = ((b->scales_l[ib/2] >> (4*(ib % 2))) & 0x0F) | (((b->scales_h >> (2*ib)) & 0x03) << 4);
    d = __half2float(b->d) * (ls - 32);
    m = 0.0f;
    return r < 16 ? v.x : v.y;
}

template <int nt, ggml_type type>
static __global__ void __launch_bounds__(HC_MIX2_NWARPS*WARP_SIZE, 1) hc_mix2_up_f32(
        const float * x, const float * w_norm, const float * rstd, const float * lo_act, const char * w_up, float * dst,
        const int64_t sx1, const int64_t sx2, const int64_t sw1, const int64_t nb_up, const int64_t sd1, const float scale,
        const hc_mix2_prefetch pf) {
#if defined(GGML_USE_HIP) && !defined(RDNA3) && !defined(RDNA4)
    GGML_UNUSED_VARS(x, w_norm, rstd, lo_act, w_up, dst, sx1, sx2, sw1, nb_up, sd1, scale, pf);
    NO_DEVICE_CODE;
#else
    constexpr int n_embd = HC_MIX2_N_EMBD;
    constexpr int n_lo   = HC_MIX2_N_LO;
    constexpr int E      = HC_MIX2_UP_E;
    constexpr int nrows  = HC_MIX2_HC*E;
    constexpr int rpw    = nrows/HC_MIX2_NWARPS;
    constexpr int niter  = n_lo/(4*WARP_SIZE);
    constexpr int nthr   = HC_MIX2_NWARPS*WARP_SIZE;
    constexpr int nl4    = nt*n_lo/4;
    constexpr int nlv    = (nl4 + nthr - 1)/nthr;
    static_assert(rpw*nt <= WARP_SIZE, "one reduced value per lane");
    static_assert(E*nt <= nthr, "one thread per output");
    // a min term: + m*(a.x + a.y + a.z + a.w)
    constexpr bool has_m = type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K;

    __shared__ float4 ls[nl4];
    __shared__ float gs[nrows*nt];

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int e0   = blockIdx.x*E;
    const int el   = threadIdx.x % E;
    const int to   = threadIdx.x / E;

    ggml_cuda_pdl_lc();

    int   q[rpw][niter];
    float d[rpw][niter];
    float m[rpw][niter];
#pragma unroll
    for (int i = 0; i < rpw; ++i) {
        const int lr  = warp + i*HC_MIX2_NWARPS;
        const int row = (lr / E)*n_embd + e0 + lr % E;
        if constexpr (type == GGML_TYPE_Q8_0) {
            const block_q8_0 * wr = (const block_q8_0 *) (w_up + row*nb_up) + lane/8;
#pragma unroll
            for (int k = 0; k < niter; ++k) {
                q[i][k] = get_int_b2(wr[4*k].qs, lane % 8);
                d[i][k] = __half2float(wr[4*k].d);
            }
        } else {
            const char * wr = w_up + row*nb_up;
#pragma unroll
            for (int k = 0; k < niter; ++k) {
                q[i][k] = hc_mix2_up_load<type>(wr, k*4*WARP_SIZE + 4*lane, d[i][k], m[i][k]);
            }
        }
    }
    float wn[HC_MIX2_HC];
    if (to < nt) {
#pragma unroll
        for (int s = 0; s < HC_MIX2_HC; ++s) {
            wn[s] = w_norm[s*sw1 + e0 + el];
        }
    }

    ggml_cuda_pdl_sync();

    float4 lv[nlv];
#pragma unroll
    for (int j = 0; j < nlv; ++j) {
        const int idx = threadIdx.x + j*nthr;
        if (idx < nl4) {
            lv[j] = ((const float4 *) (lo_act + (blockIdx.x % HC_MIX2_LO_COPIES)*nl4*4))[idx];
        }
    }
    float xr[HC_MIX2_HC];
    if (to < nt) {
#pragma unroll
        for (int s = 0; s < HC_MIX2_HC; ++s) {
            xr[s] = x[s*sx1 + to*sx2 + e0 + el]*wn[s]*rstd[s*nt + to];
        }
    }
#pragma unroll
    for (int j = 0; j < nlv; ++j) {
        const int idx = threadIdx.x + j*nthr;
        if (idx < nl4) {
            ls[idx] = lv[j];
        }
    }
    __syncthreads();

    float v[WARP_SIZE];
#pragma unroll
    for (int i = 0; i < WARP_SIZE; ++i) {
        v[i] = 0.0f;
    }
#pragma unroll
    for (int k = 0; k < niter; ++k) {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const float4 a = ls[(t*n_lo + k*4*WARP_SIZE)/4 + lane];
            if constexpr (has_m) {
                const float as = a.x + a.y + a.z + a.w;
#pragma unroll
                for (int i = 0; i < rpw; ++i) {
                    v[i*nt + t] += d[i][k]*hc_mix2_dot4(q[i][k], a) + m[i][k]*as;
                }
            } else {
#pragma unroll
                for (int i = 0; i < rpw; ++i) {
                    v[i*nt + t] += d[i][k]*hc_mix2_dot4(q[i][k], a);
                }
            }
        }
    }
    const float g = hc_mix2_reduce_scatter(v);
    if (lane < rpw*nt) {
        gs[(warp + (lane / nt)*HC_MIX2_NWARPS)*nt + lane % nt] = g;
    }
    __syncthreads();

    if (to < nt) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < HC_MIX2_HC; ++s) {
            sum += xr[s] * (1.0f / (1.0f + expf(-gs[(s*E + el)*nt + to])));
        }
        dst[e0 + el + to*sd1] = scale*sum;
    }
    if (threadIdx.x == 0) {
        hc_mix2_prefetch_l2(pf);
    }
#endif // defined(GGML_USE_HIP) && !defined(RDNA3) && !defined(RDNA4)
}

#if defined(HC_MIX2_HIP)
// hc_mix2_up_f32 with 32 positions per block and the same operations per value, so the same bits (the sums over the lanes differ in the lane that
// keeps them only). The lanes of a warp then hold one whole q8_1 block of dst.
//   vy      (or nullptr): dst also as the q8_1 rows of quantize_q8_1, for the mat-vecs that read it
//   lo_from (or nullptr): the first blocks copy n_lo_all values from there to lo_to
template <int nt, ggml_type type>
static __global__ void __launch_bounds__(2*HC_MIX2_NWARPS*WARP_SIZE, 1) hc_mix2_up_q8_1_hip_f32(
        const float * x, const float * w_norm, const float * rstd, const float * lo_act, const char * w_up, float * dst,
        const int64_t sx1, const int64_t sx2, const int64_t sw1, const int64_t nb_up, const int64_t sd1, const float scale,
        void * vy, const float * lo_from, float * lo_to, const int n_lo_all) {
#if defined(RDNA3) || defined(RDNA4)
    constexpr int n_embd = HC_MIX2_N_EMBD;
    constexpr int n_lo   = HC_MIX2_N_LO;
    constexpr int E      = QK8_1;
    constexpr int nwarps = 2*HC_MIX2_NWARPS;
    constexpr int nrows  = HC_MIX2_HC*E;
    constexpr int rpw    = nrows/nwarps;
    constexpr int niter  = n_lo/(4*WARP_SIZE);
    constexpr int nthr   = nwarps*WARP_SIZE;
    constexpr int nl4    = nt*n_lo/4;
    constexpr int nchunk = (rpw*nt + WARP_SIZE - 1)/WARP_SIZE;
    static_assert(E == WARP_SIZE && nt <= nwarps && nl4 <= nthr, "one lane per output, one warp per token");
    constexpr bool has_m = type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K;

    __shared__ float4 ls[nl4];
    __shared__ float gs[nrows*nt];

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int e0   = blockIdx.x*E;

    int   q[rpw][niter];
    float d[rpw][niter];
    float m[rpw][niter];
#pragma unroll
    for (int i = 0; i < rpw; ++i) {
        const int lr  = warp + i*nwarps;
        const int row = (lr / E)*n_embd + e0 + lr % E;
        if constexpr (type == GGML_TYPE_Q8_0) {
            const block_q8_0 * wr = (const block_q8_0 *) (w_up + row*nb_up) + lane/8;
#pragma unroll
            for (int k = 0; k < niter; ++k) {
                q[i][k] = get_int_b2(wr[4*k].qs, lane % 8);
                d[i][k] = __half2float(wr[4*k].d);
            }
        } else {
            const char * wr = w_up + row*nb_up;
#pragma unroll
            for (int k = 0; k < niter; ++k) {
                q[i][k] = hc_mix2_up_load<type>(wr, k*4*WARP_SIZE + 4*lane, d[i][k], m[i][k]);
            }
        }
    }
    const int il = blockIdx.x*nthr + threadIdx.x;
    float lo_v = 0.0f;
    if (lo_from != nullptr && il < n_lo_all) {
        lo_v = lo_from[il];
    }
    float4 lv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (threadIdx.x < nl4) {
        lv = ((const float4 *) (lo_act + (blockIdx.x % HC_MIX2_LO_COPIES)*nl4*4))[threadIdx.x];
    }
    float xr[HC_MIX2_HC];
    if (warp < nt) {
        float wn[HC_MIX2_HC];
#pragma unroll
        for (int s = 0; s < HC_MIX2_HC; ++s) {
            wn[s] = w_norm[s*sw1 + e0 + lane];
        }
#pragma unroll
        for (int s = 0; s < HC_MIX2_HC; ++s) {
            xr[s] = x[s*sx1 + warp*sx2 + e0 + lane]*wn[s]*rstd[s*nt + warp];
        }
    }
    if (threadIdx.x < nl4) {
        ls[threadIdx.x] = lv;
    }
    if (lo_from != nullptr && il < n_lo_all) {
        lo_to[il] = lo_v;
    }
    __syncthreads();

    float v[nchunk][WARP_SIZE];
#pragma unroll
    for (int c = 0; c < nchunk; ++c) {
#pragma unroll
        for (int i = 0; i < WARP_SIZE; ++i) {
            v[c][i] = 0.0f;
        }
    }
#pragma unroll
    for (int k = 0; k < niter; ++k) {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const float4 a = ls[(t*n_lo + k*4*WARP_SIZE)/4 + lane];
            if constexpr (has_m) {
                const float as = a.x + a.y + a.z + a.w;
#pragma unroll
                for (int i = 0; i < rpw; ++i) {
                    v[(i*nt + t)/WARP_SIZE][(i*nt + t)%WARP_SIZE] += d[i][k]*hc_mix2_dot4(q[i][k], a) + m[i][k]*as;
                }
            } else {
#pragma unroll
                for (int i = 0; i < rpw; ++i) {
                    v[(i*nt + t)/WARP_SIZE][(i*nt + t)%WARP_SIZE] += d[i][k]*hc_mix2_dot4(q[i][k], a);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < nchunk; ++c) {
        const float g = hc_mix2_reduce_scatter(v[c]);
        const int   j = c*WARP_SIZE + lane;
        if (j < rpw*nt) {
            gs[(warp + (j / nt)*nwarps)*nt + j % nt] = g;
        }
    }
    __syncthreads();

    if (warp < nt) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < HC_MIX2_HC; ++s) {
            sum += xr[s] * (1.0f / (1.0f + expf(-gs[(s*E + lane)*nt + warp])));
        }
        const float val = scale*sum;
        dst[e0 + lane + warp*sd1] = val;

        if (vy != nullptr) {
            block_q8_1 * y = (block_q8_1 *) vy + warp*(n_embd/QK8_1) + blockIdx.x;

            const float  amax = warp_reduce_max<QK8_1>(fabsf(val));
            const float  dq   = amax / 127.0f;
            const int8_t qv   = amax == 0.0f ? 0 : roundf(val / dq);
            const int    qsum = warp_reduce_sum<QK8_1, true>((int) qv);

            y->qs[lane] = qv;
            if (lane == 0) {
                y->ds = make_half2(dq, dq * qsum);
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, w_norm, rstd, lo_act, w_up, dst, sx1, sx2, sw1, nb_up, sd1, scale, vy, lo_from, lo_to, n_lo_all);
    NO_DEVICE_CODE;
#endif // defined(RDNA3) || defined(RDNA4)
}
#endif // defined(HC_MIX2_HIP)

#endif // defined(HC_MIX2_AVAILABLE) || defined(HC_MIX2_HIP)

bool ggml_cuda_hc_mix2_supported(const int device, const int64_t n_embd, const int64_t hc, const int64_t n_lo, const int64_t n_tokens) {
#if defined(HC_MIX2_HIP)
    // GGML_HIP_HC_MIX2=0 (or GGML_CUDA_DISABLE_HC_MIX_FUSION=1) turns it off
    static const bool enabled = [] {
        const char * e = getenv("GGML_HIP_HC_MIX2");
        const char * d = getenv("GGML_CUDA_DISABLE_HC_MIX_FUSION");
        return (e == nullptr || *e == '\0' || atoi(e) != 0) && (d == nullptr || atoi(d) == 0);
    }();
    // single GPU only, as on NVIDIA
    static const bool multi_ok = ggml_cuda_info().device_count == 1 ||
        (getenv("GGML_CUDA_HC_MIX_MULTI_GPU") != nullptr && atoi(getenv("GGML_CUDA_HC_MIX_MULTI_GPU")) != 0);
    // RDNA3, RDNA3.5 and RDNA4 (wave32): gfx11xx without gfx117x, gfx1150-gfx1153, gfx12xx
    const int cc = ggml_cuda_info().devices[device].cc;
    const bool arch_ok = GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
    return enabled && multi_ok && arch_ok &&
        n_embd == HC_MIX2_N_EMBD && hc == HC_MIX2_HC && n_lo == HC_MIX2_N_LO && n_tokens >= 1 && n_tokens <= HC_MIX2_HIP_MAX_TOKENS;
#elif !defined(HC_MIX2_AVAILABLE)
    GGML_UNUSED_VARS(device, n_embd, hc, n_lo, n_tokens);
    return false;
#else
    static const bool disabled = getenv("GGML_CUDA_DISABLE_HC_MIX_FUSION") != nullptr && atoi(getenv("GGML_CUDA_DISABLE_HC_MIX_FUSION")) != 0;
    // single GPU only: with more than one device the output depends on the split, GGML_CUDA_HC_MIX_MULTI_GPU=1 allows it
    static const bool multi_ok = ggml_cuda_info().device_count == 1 ||
        (getenv("GGML_CUDA_HC_MIX_MULTI_GPU") != nullptr && atoi(getenv("GGML_CUDA_HC_MIX_MULTI_GPU")) != 0);
    // default on where it was measured (compute capability 12.0: RTX 50xx, RTX PRO Blackwell),
    // GGML_CUDA_HC_MIX_ARCHS=all also allows sm_90, sm_100 and sm_121 (DGX Spark)
    static const bool all_archs = getenv("GGML_CUDA_HC_MIX_ARCHS") != nullptr && strcmp(getenv("GGML_CUDA_HC_MIX_ARCHS"), "all") == 0;
    const int cc = ggml_cuda_info().devices[device].cc;
    const bool arch_ok = all_archs || cc == GGML_CUDA_CC_BLACKWELL;
    return !disabled && multi_ok && arch_ok && GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_HOPPER &&
        n_embd == HC_MIX2_N_EMBD && hc == HC_MIX2_HC && n_lo == HC_MIX2_N_LO && n_tokens >= 1 && n_tokens <= HC_MIX2_MAX_TOKENS;
#endif // defined(HC_MIX2_HIP)
}

bool ggml_cuda_hc_mix2_up_type_ok(const ggml_type type) {
    // GGML_CUDA_HC_MIX_UP_TYPES=0: only a Q8_0 up weight is fused
    static const bool up_types = [] {
        const char * e = getenv("GGML_CUDA_HC_MIX_UP_TYPES");
        return e == nullptr || *e == '\0' || atoi(e) != 0;
    }();
    return type == GGML_TYPE_Q8_0 || (up_types && (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q4_K ||
        type == GGML_TYPE_IQ4_XS));
}

#if defined(HC_MIX2_AVAILABLE)
template <int nt>
static void hc_mix2_launch(ggml_backend_cuda_context & ctx, const float * x, const float * w_norm, const char * w_down, const char * w_up,
        const ggml_type type_up,
        float * rstd, float * lo_inject, float * lo_act, float * dst,
        const int64_t sx1, const int64_t sx2, const int64_t sw1, const int n_rows, const int n_lo, const int64_t nb_down, const int64_t nb_up,
        const int64_t sl1, const int64_t sd1, const float eps, const float scale, const float bias, const float pre_scale,
        const hc_mix2_prefetch & pf) {
    const cudaStream_t stream = ctx.stream();

    auto kdown = hc_mix2_down_f32<nt>;
    const size_t smem = 0;

    cudaLaunchAttribute attrs[2] = {};
    attrs[0].id               = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = HC_MIX2_HC;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    unsigned int nattrs = 1;
#if defined(GGML_CUDA_USE_PDL)
    if (ggml_cuda_kernel_can_use_pdl(reinterpret_cast<const void *>(kdown))) {
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        nattrs = 2;
    }
#endif // defined(GGML_CUDA_USE_PDL)

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim          = dim3(HC_MIX2_HC*((n_rows + HC_MIX2_DOWN_ROWS - 1)/HC_MIX2_DOWN_ROWS), 1, 1);
    cfg.blockDim         = dim3(HC_MIX2_NWARPS*WARP_SIZE, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream           = stream;
    cfg.attrs            = attrs;
    cfg.numAttrs         = nattrs;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kdown, x, w_norm, w_down, rstd, lo_inject, lo_act,
            sx1, sx2, sw1, n_rows, n_lo, nb_down, sl1, eps, scale, bias));

    const ggml_cuda_kernel_launch_params params(dim3(HC_MIX2_N_EMBD/HC_MIX2_UP_E, 1, 1), dim3(HC_MIX2_NWARPS*WARP_SIZE, 1, 1), 0, stream);
    auto kup = hc_mix2_up_f32<nt, GGML_TYPE_Q8_0>;
    switch (type_up) {
        case GGML_TYPE_Q8_0:   break;
        case GGML_TYPE_Q6_K:   kup = hc_mix2_up_f32<nt, GGML_TYPE_Q6_K>;   break;
        case GGML_TYPE_Q5_K:   kup = hc_mix2_up_f32<nt, GGML_TYPE_Q5_K>;   break;
        case GGML_TYPE_Q4_K:   kup = hc_mix2_up_f32<nt, GGML_TYPE_Q4_K>;   break;
        case GGML_TYPE_IQ4_XS: kup = hc_mix2_up_f32<nt, GGML_TYPE_IQ4_XS>; break;
        default: GGML_ABORT("unsupported hc mix up type");
    }
    ggml_cuda_kernel_launch(kup, params, x, w_norm, (const float *) rstd, (const float *) lo_act, w_up, dst,
            sx1, sx2, sw1, nb_up, sd1, pre_scale, pf);
}
#endif // defined(HC_MIX2_AVAILABLE)

#if defined(HC_MIX2_HIP)
// same signature as the NVIDIA launcher, so ggml_cuda_op_hc_mix2 is shared
// pa: nullptr or the DSV4_HC_POST in front (x is its residual). vy: nullptr or the place for the q8_1 rows of dst.
template <int nt>
static void hc_mix2_launch(ggml_backend_cuda_context & ctx, const float * x, const float * w_norm, const char * w_down, const char * w_up,
        const ggml_type type_up,
        float * rstd, float * lo_inject, float * lo_act, float * dst,
        const int64_t sx1, const int64_t sx2, const int64_t sw1, const int n_rows, const int n_lo, const int64_t nb_down, const int64_t nb_up,
        const int64_t sl1, const int64_t sd1, const float eps, const float scale, const float bias, const float pre_scale,
        const hc_mix2_prefetch & pf, const hc_mix2_post_args * pa = nullptr, float * lo_tmp = nullptr, void * vy = nullptr) {
    const cudaStream_t stream = ctx.stream();

    // two rows of w_down per block: as fast as 4 or 8 rows at 1 and 2 tokens, faster from 3 tokens on (more blocks in flight)
    constexpr int R = 2;
    const ggml_cuda_kernel_launch_params params_down(dim3((n_rows + R - 1)/R, 1, 1), dim3(HC_MIX2_NWARPS*WARP_SIZE, 1, 1), 0, stream);
    GGML_ASSERT(nt <= HC_MIX2_HIP_MAX_TOKENS || (pa == nullptr && vy == nullptr));
    if (pa != nullptr) {
        ggml_cuda_kernel_launch(hc_mix2_down_hip_f32<nt, R, true>, params_down, x, w_norm, w_down, rstd, lo_tmp, lo_act,
                sx1, sx2, sw1, n_rows, n_lo, nb_down, sl1, eps, scale, bias, *pa);
        x = pa->x_out;
    } else {
        ggml_cuda_kernel_launch(hc_mix2_down_hip_f32<nt, R>, params_down, x, w_norm, w_down, rstd, lo_inject, lo_act,
                sx1, sx2, sw1, n_rows, n_lo, nb_down, sl1, eps, scale, bias, hc_mix2_post_args{});
    }

    if constexpr (nt <= HC_MIX2_HIP_MAX_TOKENS) if (pa != nullptr || vy != nullptr) {
        const ggml_cuda_kernel_launch_params params(dim3(HC_MIX2_N_EMBD/QK8_1, 1, 1), dim3(2*HC_MIX2_NWARPS*WARP_SIZE, 1, 1), 0, stream);
        auto kup = hc_mix2_up_q8_1_hip_f32<nt, GGML_TYPE_Q8_0>;
        switch (type_up) {
            case GGML_TYPE_Q8_0:   break;
            case GGML_TYPE_Q6_K:   kup = hc_mix2_up_q8_1_hip_f32<nt, GGML_TYPE_Q6_K>;   break;
            case GGML_TYPE_Q5_K:   kup = hc_mix2_up_q8_1_hip_f32<nt, GGML_TYPE_Q5_K>;   break;
            case GGML_TYPE_Q4_K:   kup = hc_mix2_up_q8_1_hip_f32<nt, GGML_TYPE_Q4_K>;   break;
            case GGML_TYPE_IQ4_XS: kup = hc_mix2_up_q8_1_hip_f32<nt, GGML_TYPE_IQ4_XS>; break;
            default: GGML_ABORT("unsupported hc mix up type");
        }
        ggml_cuda_kernel_launch(kup, params, x, w_norm, (const float *) rstd, (const float *) lo_act, w_up, dst,
                sx1, sx2, sw1, nb_up, sd1, pre_scale, vy, (const float *) (pa != nullptr ? lo_tmp : nullptr), lo_inject, n_rows*nt);
        return;
    }

    const ggml_cuda_kernel_launch_params params(dim3(HC_MIX2_N_EMBD/HC_MIX2_UP_E, 1, 1), dim3(HC_MIX2_NWARPS*WARP_SIZE, 1, 1), 0, stream);
    auto kup = hc_mix2_up_f32<nt, GGML_TYPE_Q8_0>;
    switch (type_up) {
        case GGML_TYPE_Q8_0:   break;
        case GGML_TYPE_Q6_K:   kup = hc_mix2_up_f32<nt, GGML_TYPE_Q6_K>;   break;
        case GGML_TYPE_Q5_K:   kup = hc_mix2_up_f32<nt, GGML_TYPE_Q5_K>;   break;
        case GGML_TYPE_Q4_K:   kup = hc_mix2_up_f32<nt, GGML_TYPE_Q4_K>;   break;
        case GGML_TYPE_IQ4_XS: kup = hc_mix2_up_f32<nt, GGML_TYPE_IQ4_XS>; break;
        default: GGML_ABORT("unsupported hc mix up type");
    }
    ggml_cuda_kernel_launch(kup, params, x, w_norm, (const float *) rstd, (const float *) lo_act, w_up, dst,
            sx1, sx2, sw1, nb_up, sd1, pre_scale, pf);
}
#endif // defined(HC_MIX2_HIP)

void ggml_cuda_op_hc_mix2(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * mul,
        const ggml_tensor * mm_down, ggml_tensor * scale, const ggml_tensor * mm_up, ggml_tensor * pre, const hc_mix2_prefetch & pf) {
#if !defined(HC_MIX2_AVAILABLE) && !defined(HC_MIX2_HIP)
    GGML_UNUSED_VARS(ctx, rms, mul, mm_down, scale, mm_up, pre, pf);
    GGML_ABORT("hc mix fusion needs clusters");
#else
    const ggml_tensor * x      = rms->src[0];
    const ggml_tensor * w_norm = mul->src[1];
    const ggml_tensor * w_down = mm_down->src[0];
    const ggml_tensor * w_up   = mm_up->src[0];

    const int64_t nt     = x->ne[2];
    const int     n_rows = w_down->ne[1];
    const int     n_lo   = w_up->ne[0];

    const float eps       = ggml_get_op_params_f32(rms, 0);
    const float sc        = ggml_get_op_params_f32(scale, 0);
    const float bias      = ggml_get_op_params_f32(scale, 1);
    const float pre_scale = ggml_get_op_params_f32(pre, 0);

    const int64_t sx1 = x->nb[1] / sizeof(float);
    const int64_t sx2 = x->nb[2] / sizeof(float);
    const int64_t sw1 = w_norm->ne[1] == 1 ? 0 : w_norm->nb[1] / sizeof(float);
    const int64_t sl1 = scale->nb[1] / sizeof(float);
    const int64_t sd1 = pre->nb[1] / sizeof(float);

    ggml_cuda_pool_alloc<float> rstd(ctx.pool(), HC_MIX2_HC*nt);
    ggml_cuda_pool_alloc<float> lo(ctx.pool(), HC_MIX2_LO_COPIES*n_lo*nt);

#if defined(HC_MIX2_HIP)
    // GGML_HIP_STEP_FUSE: the second kernel also writes the q8_1 rows of pre for the mat-vecs that read it
    void * vy = pre->nb[1] == pre->ne[0]*sizeof(float) ? ggml_cuda_q8_1_once_put(ctx, pre) : nullptr;
#define HC_MIX2_EXTRA , nullptr, nullptr, vy
#else
#define HC_MIX2_EXTRA
#endif // defined(HC_MIX2_HIP)
#define HC_MIX2_CASE(n) \
    case n: hc_mix2_launch<n>(ctx, (const float *) x->data, (const float *) w_norm->data, (const char *) w_down->data, (const char *) w_up->data, \
            w_up->type, rstd.get(), (float *) scale->data, lo.get(), (float *) pre->data, sx1, sx2, sw1, n_rows, n_lo, w_down->nb[1], w_up->nb[1], \
            sl1, sd1, eps, sc, bias, pre_scale, pf HC_MIX2_EXTRA); break;

    switch (nt) {
        HC_MIX2_CASE(1)
        HC_MIX2_CASE(2)
        HC_MIX2_CASE(3)
        HC_MIX2_CASE(4)
        HC_MIX2_CASE(5)
        HC_MIX2_CASE(6)
        HC_MIX2_CASE(7)
        HC_MIX2_CASE(8)
        default: GGML_ABORT("unsupported hc mix batch");
    }
#undef HC_MIX2_CASE
#undef HC_MIX2_EXTRA

    static std::once_flag once;
    std::call_once(once, [] {
#if defined(HC_MIX2_HIP)
        GGML_LOG_INFO("hc mix: hyper-connection mixer in two kernels, HIP (GGML_HIP_HC_MIX2=0 off)\n");
#else
        GGML_LOG_INFO("hc mix: hyper-connection mixer in two cluster kernels (GGML_CUDA_DISABLE_HC_MIX_FUSION=1 off)\n");
#endif // defined(HC_MIX2_HIP)
    });
#endif // !defined(HC_MIX2_AVAILABLE) && !defined(HC_MIX2_HIP)
}

#if defined(HC_MIX2_HIP)
void ggml_hip_op_hc_post_mix2(ggml_backend_cuda_context & ctx, ggml_tensor * hc_post, const ggml_tensor * gate_scale_in,
        const ggml_tensor * gate_scale_out, const ggml_tensor * post, const ggml_tensor * rms, const ggml_tensor * w_norm,
        const ggml_tensor * mm_down, ggml_tensor * scale, const ggml_tensor * mm_up, ggml_tensor * pre) {
    const ggml_tensor * block_out = hc_post->src[0];
    const ggml_tensor * residual  = hc_post->src[1];
    const ggml_tensor * w_down    = mm_down->src[0];
    const ggml_tensor * w_up      = mm_up->src[0];

    const int64_t nt     = hc_post->ne[2];
    const int     n_rows = w_down->ne[1];
    const int     n_lo   = w_up->ne[0];

    // the matcher has checked that all of them are contiguous
    const int64_t sx1 = hc_post->nb[1] / sizeof(float);
    const int64_t sx2 = hc_post->nb[2] / sizeof(float);
    const int64_t sw1 = w_norm->ne[1] == 1 ? 0 : w_norm->nb[1] / sizeof(float);
    const int64_t sl1 = scale->nb[1] / sizeof(float);
    const int64_t sd1 = pre->nb[1] / sizeof(float);
    GGML_ASSERT(sl1 == n_rows && n_rows >= 16); // the first 8 of the n_rows/2 blocks write hc_post

    hc_mix2_post_args pa = {};
    pa.block_out = (const float *) block_out->data;
    pa.post      = (const float *) post->data;
    pa.x_out     = (float *) hc_post->data;
    pa.so1       = block_out->nb[1] / sizeof(float);
    pa.sp0       = post->nb[0] / sizeof(float);
    pa.sp1       = post->nb[1] / sizeof(float);
    pa.gated     = gate_scale_out != nullptr;
    pa.gate_in   = gate_scale_out != nullptr && gate_scale_in != nullptr ? ggml_get_op_params_f32(gate_scale_in, 0) : 1.0f;
    pa.gate_out  = gate_scale_out != nullptr ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    ggml_cuda_pool_alloc<float> rstd(ctx.pool(), HC_MIX2_HC*nt);
    ggml_cuda_pool_alloc<float> lo(ctx.pool(), HC_MIX2_LO_COPIES*n_lo*nt);
    ggml_cuda_pool_alloc<float> lo_tmp(ctx.pool(), n_rows*nt);

    void * vy = ggml_cuda_q8_1_once_put(ctx, pre);

#define HC_MIX2_CASE(n) \
    case n: hc_mix2_launch<n>(ctx, (const float *) residual->data, (const float *) w_norm->data, (const char *) w_down->data, \
            (const char *) w_up->data, w_up->type, rstd.get(), (float *) scale->data, lo.get(), (float *) pre->data, sx1, sx2, sw1, n_rows, n_lo, \
            w_down->nb[1], w_up->nb[1], sl1, sd1, ggml_get_op_params_f32(rms, 0), ggml_get_op_params_f32(scale, 0), ggml_get_op_params_f32(scale, 1), \
            ggml_get_op_params_f32(pre, 0), hc_mix2_prefetch{}, &pa, lo_tmp.get(), vy); break;

    switch (nt) {
        HC_MIX2_CASE(1)
        HC_MIX2_CASE(2)
        HC_MIX2_CASE(3)
        HC_MIX2_CASE(4)
        HC_MIX2_CASE(5)
        default: GGML_ABORT("unsupported hc mix batch");
    }
#undef HC_MIX2_CASE

    static std::once_flag once;
    std::call_once(once, [] { GGML_LOG_INFO("hc mix: the post step runs inside the mixer (GGML_HIP_STEP_FUSE=1)\n"); });
}
#endif // defined(HC_MIX2_HIP)
