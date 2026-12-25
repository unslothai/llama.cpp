// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "fattn-common.cuh"
#include "mma.cuh"

namespace fattn_split_d {

using namespace ggml_cuda_mma;

// 16 keys, 8 query heads. Warp w owns features [64*w, 64*w + 64) for both
// products. Stage compressed rows only. One extra 16 B per row skews shared banks.
constexpr int row_bytes = 16*sizeof(block_q8_0);
constexpr int pitch = row_bytes + 16;
static_assert(row_bytes == 544, "unexpected q8_0 layout");

#ifdef AMPERE_MMA_AVAILABLE
static __device__ __forceinline__ void stage(char * buf, const char * src) {
    constexpr int stride = 2*row_bytes;
    // Every warp copies 512 bytes of two rows. Warp zero takes all 16 tails.
    const int lane = threadIdx.x, w = threadIdx.y;
    const unsigned base = ggml_cuda_cvta_generic_to_shared(buf);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = w + 8*i;
        cp_async_cg_16<0>(base + r*pitch + lane*16, src + r*stride + lane*16);
    }
    if (w == 0) {
        const int r = lane/2, b = 512 + 16*(lane%2);
        cp_async_cg_16<0>(base + r*pitch + b, src + r*stride + b);
    }
}

// Each lane takes a pair from a q8_0 block. Make two exact half integers
// in [1024,1279], remove the encoding and signed-byte offsets, then scale.
static __device__ __forceinline__ half2 unpack(const char * row, int d) {
    const block_q8_0 & b = ((const block_q8_0 *) row)[d/32];
    uint16_t x;
    ggml_cuda_memcpy_1<2, 2>(&x, b.qs + d%32);
    const uint32_t bits = __byte_perm(x ^ 0x8080, 0x64646464, 0x5140);
    half2 h;
    memcpy(&h, &bits, 4);
    return __hmul2(__hsub2(h, make_half2(1152, 1152)), __half2half2(b.d));
}

template<bool transpose>
static __device__ __forceinline__ tile<16, 8, half2> fragment(const char * buf, int d0) {
    tile<16, 8, half2> a;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = threadIdx.x/4 + 8*(i%2);
        const int d = d0 + 2*(threadIdx.x%4) + 8*(i/2);
        const half2 x = unpack(buf + r*pitch, d);
        if constexpr (transpose) {
            a.x[2*(i%2) + i/2] = ggml_cuda_movmatrix(x);
        } else {
            a.x[i] = x;
        }
    }
    return a;
}
#endif

template<int N>
__launch_bounds__(256, 2)
static __global__ void flash_attn_q8_split_d(
        const float * Q, const char * K, const char * V, const half * mask, float * parts, float2 * meta,
        int nk, int sq, int hq, float scale) {
#ifdef AMPERE_MMA_AVAILABLE
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    __shared__ __align__(16) char keys[16*pitch], vals[16*pitch];
    // Padding rotates successive warps' partial scores by one shared bank.
    __shared__ float partial[N][8][129];
    __shared__ half2 prob[N][8][8];
    __shared__ float alpha[N][8];

    const int lane = threadIdx.x, w = threadIdx.y;
    const int r = lane/4, c = 2*(lane%4);
    const int group = blockIdx.y, split = blockIdx.x, ns = gridDim.x;
    constexpr int stride = 2*row_bytes;
    const int first = split*16;
    K += group*row_bytes;
    V += group*row_bytes;
    stage(keys, K + first*stride);

    // At width three put two queries in shared memory to bound register pressure.
    constexpr int shared_q = N == 3 ? 2 : 0;
    __shared__ half2 qs[shared_q ? shared_q : 1][8][8][32];
    tile<8, 8, half2> query[N - shared_q][4];
    tile<16, 8, float> out[N][4] = {};
    __shared__ float2 stats[N][8];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        if (lane == 0) {
            stats[j][w] = make_float2(-FLT_MAX/2, 0);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float * q = Q + j*sq + (8*group + r)*hq + 64*w + 8*i + c;
            const half2 x = make_half2(q[0]*scale, q[1]*scale);
            if (j < shared_q) {
                qs[j][w][i][lane] = x;
            } else {
                query[j - shared_q][i/2].x[i%2] = x;
            }
        }
    }
    for (int pos = first; pos < nk; pos += 16*ns) {
        cp_async_wait_all();
        __syncthreads();
        stage(vals, V + pos*stride);
        tile<16, 8, float> dot[N] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto k = fragment<false>(keys, 64*w + 16*i);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                if (j < shared_q) {
                    tile<8, 8, half2> q;
                    q.x[0] = qs[j][w][2*i][lane];
                    q.x[1] = qs[j][w][2*i + 1][lane];
                    mma(dot[j], k, q);
                } else {
                    mma(dot[j], k, query[j - shared_q][i]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < N; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                partial[j][w][32*i + lane] = dot[j].x[i];
            }
        }
        cp_async_wait_all();
        __syncthreads();
        if (pos + 16*ns < nk) {
            stage(keys, K + (pos + 16*ns)*stride);
        }

        // During softmax warp w owns head w. Four groups of eight lanes
        // sum the eight feature slices, then reduce over the 16 key rows.
        const int row = lane%8, g = lane/8;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float z[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = 32*(2*i + w%2) + 4*row + w/2;
                float t = partial[j][g][idx] + partial[j][g + 4][idx];
                t += __shfl_xor_sync(0xffffffff, t, 8);
                t += __shfl_xor_sync(0xffffffff, t, 16);
                z[i] = t + __half2float(mask[j*nk + pos + row + 8*i]);
            }
            const float2 prev = stats[j][w];
            float m = fmaxf(prev.x, fmaxf(z[0], z[1]));
#pragma unroll
            for (int d = 4; d; d /= 2) {
                m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
            }
            const float a = expf(prev.x - m);
            const float p0 = expf(z[0] - m), p1 = expf(z[1] - m);
            float s = p0 + p1;
#pragma unroll
            for (int d = 4; d; d /= 2) {
                s += __shfl_xor_sync(0xffffffff, s, d);
            }
            const float b0 = __shfl_xor_sync(0xffffffff, p0, 1);
            const float b1 = __shfl_xor_sync(0xffffffff, p1, 1);
            __syncwarp(); // Finish reading the previous stats before lane zero replaces them.
            if (lane == 0) {
                alpha[j][w] = a;
                stats[j][w] = make_float2(m, a*prev.y + s);
            }
            if (lane < 8 && lane%2 == 0) {
                prob[j][w][lane/2]     = make_half2(p0, b0);
                prob[j][w][lane/2 + 4] = make_half2(p1, b1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto v = fragment<true>(vals, 64*w + 16*i);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                tile<8, 8, half2> p;
                p.x[0] = prob[j][r][lane%4];
                p.x[1] = prob[j][r][lane%4 + 4];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    out[j][i].x[t] *= alpha[j][c + t%2];
                }
                mma(out[j][i], v, p);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int base = (16*j + 8*group)*ns + split;
        if (lane == 0) {
            meta[base + w*ns] = stats[j][w];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int h = c + t%2;
                const int d = 64*w + 16*i + r + 8*(t/2);
                parts[(base + h*ns)*512 + d] = out[j][i].x[t];
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, parts, meta, nk, sq, hq, scale);
    NO_DEVICE_CODE;
#endif
}

// Called only from the MMA_F16 branch. Keep its existing allocation contract
// so graph reserve, placement and fallback do not depend on the switch.
static bool try_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * s = getenv("GGML_CUDA_FA_Q8_SPLIT_D");
        return s && strcmp(s, "1") == 0;
    }();
    if (!enabled || dst->op != GGML_OP_FLASH_ATTN_EXT || dst->src[0]->ne[0] != 512) {
        return false;
    }
    const auto & info = ggml_cuda_info();
    const auto & dev = info.devices[ctx.device];
    if (info.device_count != 1 || info.physical_device_count != 1 || !ampere_mma_available(dev.cc)) {
        return false;
    }
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    float params[3];
    memcpy(params, dst->op_params, sizeof(params));
    if (params[1] != 0 || params[2] != 0 || ggml_get_op_params_i32(dst, 4) != 0 ||
            q->type != GGML_TYPE_F32 || q->ne[1] < 1 || q->ne[1] > 3 || q->ne[2] != 16 || q->ne[3] != 1 ||
            q->nb[0] != 4 || q->nb[1] % 4 || q->nb[2] % 4 || q->nb[1] > (1u<<26) || q->nb[2] > (1u<<26) ||
            k->ne[1] < 16384 || k->ne[1] > 262144 || k->ne[1] % 256 ||
            !mask || mask->op != GGML_OP_NONE || mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) ||
            mask->ne[0] != k->ne[1] || mask->ne[1] < q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i]) {
            return false;
        }
    }
    for (const auto * t : {k, v}) {
        if (t->type != GGML_TYPE_Q8_0 || t->ne[0] != 512 || t->ne[1] != k->ne[1] || t->ne[2] != 2 ||
                t->ne[3] != 1 || t->nb[0] != sizeof(block_q8_0) || t->nb[2] != row_bytes ||
                t->nb[1] != 2*row_bytes || (uintptr_t) t->data % 16) {
            return false;
        }
    }

    const int n = q->ne[1], nk = k->ne[1];
    const int ns = std::min(256, std::min(2*dev.nsm, nk/128));
    const auto extra = ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, true, true);
    const int count = n*16*ns;
    if (ns < 1 || size_t(count)*(512*sizeof(float) + sizeof(float2)) > extra.end - extra.K) {
        return false;
    }
    float * parts = (float *) extra.K;
    float2 * meta = (float2 *) (parts + count*512);
    const auto kernel = n == 1 ? flash_attn_q8_split_d<1> :
                        n == 2 ? flash_attn_q8_split_d<2> : flash_attn_q8_split_d<3>;
    const ggml_cuda_kernel_launch_params main(dim3(ns, 2), dim3(32, 8), 0, ctx.stream());
    ggml_cuda_kernel_launch(kernel, main, (const float *) q->data, (const char *) k->data, (const char *) v->data,
            (const half *) mask->data, parts, meta, nk, int(q->nb[1]/4), int(q->nb[2]/4), params[0]);
    CUDA_CHECK(cudaGetLastError());
    const ggml_cuda_kernel_launch_params combine(dim3(n, 16), dim3(512), ns*sizeof(float2), ctx.stream());
    ggml_cuda_kernel_launch(flash_attn_combine_results<512>, combine, parts, meta, (float *) dst->data, ns);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace fattn_split_d
