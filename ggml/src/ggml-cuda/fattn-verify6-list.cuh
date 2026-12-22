// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "fattn-common.cuh"
#include "mma.cuh"

// Adapted from Unsloth #648 (fattn-verify6.cuh, AGPL-3.0-only).
// Preserve the original split assignment and the order within every split.
namespace fattn_verify6_list {

using namespace ggml_cuda_mma;

// Three queries x six heads per KV head. Keep K and V compressed until
// fragment load. Each warp owns one block_q8_0 along the feature axis.
constexpr int row_bytes = 8*sizeof(block_q8_0);
constexpr int stride = 4*row_bytes;
static_assert(row_bytes == 272, "unexpected q8_0 layout");

#ifdef AMPERE_MMA_AVAILABLE
static __device__ __forceinline__ void stage(char * buf, const char * src) {
    // One half warp copies 256 B of a row. A final half warp copies the
    // sixteen tails. The 17-vector pitch skews successive rows in shared memory.
    const int lane = threadIdx.x, w = threadIdx.y;
    const int row = 2*w + lane/16, col = 16*(lane%16);
    const unsigned base = ggml_cuda_cvta_generic_to_shared(buf);
    cp_async_cg_16<0>(base + row*row_bytes + col, src + row*stride + col);
    if (w == 0 && lane < 16) {
        cp_async_cg_16<0>(base + lane*row_bytes + 256, src + lane*stride + 256);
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
        const half2 x = unpack(buf + r*row_bytes, d);
        if constexpr (transpose) {
            a.x[2*(i%2) + i/2] = ggml_cuda_movmatrix(x);
        } else {
            a.x[i] = x;
        }
    }
    return a;
}
#endif

// Each block owns one of #648's original splits. Two lanes inspect one
// 16-key tile. Only the literal half -infinity may hide a whole tile.
static __device__ __forceinline__ bool visible8(const half * mask, int nk, int start) {
    unsigned any = 0;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        int4 v;
        ggml_cuda_memcpy_1<16>(&v, mask + j*nk + start);
        any |= (v.x ^ 0xfc00fc00u) | (v.y ^ 0xfc00fc00u) | (v.z ^ 0xfc00fc00u) | (v.w ^ 0xfc00fc00u);
    }
    return any != 0;
}

static __device__ __forceinline__ unsigned pair_bits(unsigned lanes) {
    return (lanes | (lanes >> 1)) & 0x55555555u;
}

static __device__ __forceinline__ int rank_before(const int * counts, int warp, unsigned pairs, int lane) {
    int rank = __popc(pairs & ((1u << lane) - 1u));
    for (int i = 0; i < warp; ++i) {
        rank += counts[i];
    }
    return rank;
}

// The four KV heads reuse this ordered list. Entry zero is a count, all
// other entries are physical row offsets. Never carry a list across replays.
static __global__ void index_verify6(const half * mask, int nk, int * lists, int pitch, bool dense) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    __shared__ int counts[16];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int pos = 16*(int(blockIdx.x) + (tid/2)*int(gridDim.x));
    const bool take = pos < nk && (dense || visible8(mask, nk, pos + (lane%2)*8));
    const unsigned pairs = pair_bits(__ballot_sync(0xffffffffu, take));
    if (lane == 0) {
        counts[warp] = __popc(pairs);
    }
    __syncthreads();
    int * list = lists + blockIdx.x*pitch;
    if (pairs & (1u << lane)) {
        list[1 + rank_before(counts, warp, pairs, lane)] = pos;
    }
    if (tid == 0) {
        list[0] = rank_before(counts, blockDim.x/32, 0u, 0);
    }
}

__launch_bounds__(256, 2)
static __global__ void flash_attn_q8_verify6_list(
        const float * Q, const char * K, const char * V, const half * mask, float * parts, float2 * meta,
        int nk, int sq, int hq, float scale, const int * lists, int pitch) {
#ifdef AMPERE_MMA_AVAILABLE
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    constexpr int N = 3;
    __shared__ __align__(16) char keys[16*row_bytes], vals[16*row_bytes];
    __shared__ float partial[N][8][129];
    __shared__ half2 prob[N][6][8];
    __shared__ float alpha[N][6];

    const int lane = threadIdx.x, w = threadIdx.y;
    const int r = lane/4, c = 2*(lane%4);
    const int group = blockIdx.y, split = blockIdx.x, ns = gridDim.x;
    const int * list = lists + split*pitch;
    const int length = list[0];
    int pos = length ? list[1] : 0;
    K += group*row_bytes;
    V += group*row_bytes;
    if (length) {
        stage(keys, K + pos*stride);
    }

    // m16n8k16 has two spare columns. Alias them to head zero for
    // register loads only, and never write them to the six-head result.
    const int qr = r < 6 ? r : 0;
    tile<8, 8, half2> query[N][2];
    tile<16, 8, float> out[N][2] = {};
    float2 stats[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        stats[j] = make_float2(-FLT_MAX/2, 0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float * q = Q + j*sq + (6*group + qr)*hq + 32*w + 8*i + c;
            query[j][i/2].x[i%2] = make_half2(q[0]*scale, q[1]*scale);
        }
    }
    for (int step = 0; step < length; ++step) {
        const int next = step + 1 < length ? list[step + 2] : -1;
        cp_async_wait_all();
        __syncthreads();
        stage(vals, V + pos*stride);
        tile<16, 8, float> dot[N] = {};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const auto k = fragment<false>(keys, 32*w + 16*i);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                mma(dot[j], k, query[j][i]);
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
        if (next >= 0) {
            stage(keys, K + next*stride);
        }

        // Six warps each reduce one head. Four groups of eight lanes sum
        // feature slices. All lanes retain the same running max and sum.
        if (w < 6) {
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
                const float2 prev = stats[j];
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
                stats[j] = make_float2(m, a*prev.y + s);
                const float b0 = __shfl_xor_sync(0xffffffff, p0, 1);
                const float b1 = __shfl_xor_sync(0xffffffff, p1, 1);
                if (lane == 0) {
                    alpha[j][w] = a;
                }
                if (lane < 8 && lane%2 == 0) {
                    prob[j][w][lane/2]     = make_half2(p0, b0);
                    prob[j][w][lane/2 + 4] = make_half2(p1, b1);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const auto v = fragment<true>(vals, 32*w + 16*i);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                tile<8, 8, half2> p;
                p.x[0] = prob[j][qr][lane%4];
                p.x[1] = prob[j][qr][lane%4 + 4];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    out[j][i].x[t] *= alpha[j][c < 6 ? c + t%2 : 0];
                }
                mma(out[j][i], v, p);
            }
        }
        pos = next;
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int base = (24*j + 6*group)*ns + split;
        if (w < 6 && lane == 0) {
            meta[base + w*ns] = stats[j];
        }
        if (c < 6) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int h = c + t%2;
                    const int d = 32*w + 16*i + r + 8*(t/2);
                    parts[(base + h*ns)*256 + d] = out[j][i].x[t];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, parts, meta, nk, sq, hq, scale, lists, pitch);
    NO_DEVICE_CODE;
#endif
}

// Mode 2 drives the same list consumer with all tiles for differential tests.
static bool try_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const int mode = [] {
        const char * base = getenv("GGML_CUDA_FA_Q8_VERIFY6");
        const char * s = getenv("GGML_CUDA_FA_Q8_VERIFY6_LIST");
        if (!base || strcmp(base, "1") || !s) {
            return 0;
        }
        return !strcmp(s, "1") ? 1 : !strcmp(s, "2") ? 2 : 0;
    }();
    if (!mode || dst->op != GGML_OP_FLASH_ATTN_EXT || dst->src[0]->ne[0] != 256) {
        return false;
    }
    const auto & info = ggml_cuda_info();
    const auto & dev = info.devices[ctx.device];
    if (info.device_count != 1 || info.physical_device_count != 1 || !ampere_mma_available(dev.cc) ||
            (dev.cc != GGML_CUDA_CC_AMPERE_GA10X && dev.cc != GGML_CUDA_CC_ADA_LOVELACE &&
             dev.cc != GGML_CUDA_CC_BLACKWELL)) {
        return false;
    }
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    float params[3];
    memcpy(params, dst->op_params, sizeof(params));
    if (params[1] != 0 || params[2] != 0 || ggml_get_op_params_i32(dst, 4) != 0 ||
            q->type != GGML_TYPE_F32 || q->ne[1] != 3 || q->ne[2] != 24 || q->ne[3] != 1 ||
            q->nb[0] != 4 || q->nb[1] % 4 || q->nb[2] % 4 || q->nb[1] > (1u<<26) || q->nb[2] > (1u<<26) ||
            k->ne[1] < 16384 || k->ne[1] > 262144 || k->ne[1] % 256 ||
            !mask || (uintptr_t) mask->data % 16 || mask->op != GGML_OP_NONE || mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) ||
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
        if (t->type != GGML_TYPE_Q8_0 || t->ne[0] != 256 || t->ne[1] != k->ne[1] || t->ne[2] != 4 ||
                t->ne[3] != 1 || t->nb[0] != sizeof(block_q8_0) || t->nb[2] != row_bytes ||
                t->nb[1] != stride || (uintptr_t) t->data % 16) {
            return false;
        }
    }

    ggml_cuda_set_device(ctx.device);
    if (ggml_cuda_get_best_fattn_kernel(ctx.device, dst) != BEST_FATTN_KERNEL_MMA_F16) {
        return false;
    }
    const int n = q->ne[1], nk = k->ne[1];
    const int ns = std::min(192, std::min(dev.nsm, nk/128));
    if (ns < 1 || nk > 256*16*ns) {
        return false;
    }
    const int tiles = (nk/16 + ns - 1)/ns;
    const int pitch = tiles + 1;
    const auto extra = ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, true, true);
    const int count = n*24*ns;
    const size_t bytes = size_t(count)*(256*sizeof(float) + sizeof(float2)) + ns*pitch*sizeof(int);
    const size_t allocated = ggml_cuda_flash_attn_ext_get_alloc_size(ctx.device, dst);
    if (extra.K < (uintptr_t) dst->data || extra.K - (uintptr_t) dst->data + bytes > allocated) {
        return false;
    }
    static const bool logged = [=] {
        GGML_LOG_INFO("CUDA FA verify6 list mode=%d, nk=%d, splits=%d\n", mode, nk, ns);
        return true;
    }();
    GGML_UNUSED(logged);
    float * parts = (float *) extra.K;
    float2 * meta = (float2 *) (parts + count*256);
    int * lists = (int *) (meta + count);
    const int threads = 32*((tiles + 15)/16);
    const ggml_cuda_kernel_launch_params scan(dim3(ns), dim3(threads), 0, ctx.stream());
    ggml_cuda_kernel_launch(index_verify6, scan, (const half *) mask->data, nk, lists, pitch, mode == 2);
    CUDA_CHECK(cudaGetLastError());
    const ggml_cuda_kernel_launch_params main(dim3(ns, 4), dim3(32, 8), 0, ctx.stream());
    ggml_cuda_kernel_launch(flash_attn_q8_verify6_list, main, (const float *) q->data, (const char *) k->data, (const char *) v->data,
            (const half *) mask->data, parts, meta, nk, int(q->nb[1]/4), int(q->nb[2]/4), params[0], lists, pitch);
    CUDA_CHECK(cudaGetLastError());
    const ggml_cuda_kernel_launch_params combine(dim3(n, 24), dim3(256), ns*sizeof(float2), ctx.stream());
    ggml_cuda_kernel_launch(flash_attn_combine_results<256>, combine, parts, meta, (float *) dst->data, ns);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace fattn_verify6_list
