// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// Decode kernel for a q8_0 or q4_0 K/V cache: up to 4 query tokens, one per block, NH Q heads per block that share one K/V head.
// Same block layout and partial results as flash_attn_ext_vec. GGML_CUDA_FA_VEC_Q=0 turns it off.
//  - Q has 16 bits as two bytes, so that its rounding is far below the one of K and V
//  - a lane reads a whole block of 32 values of K: integer sums only, one conversion and one scale per block of 32
//  - the sums of a row are combined with halving exchanges, a lane ends up with the score of its own row
//  - the running maximum is only combined when some score of the warp exceeds it
//  - the mask of the next tile is loaded one tile ahead, the reads of K do not wait for it

#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "fattn.cuh"
#include "fattn-common.cuh"
#include "fattn-vec-quant.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// 32 values of a q4_0 / q8_0 row as aligned words. A block has 2 bytes of scale and rows start at multiples of 4 bytes,
// so blocks with an even index start at a multiple of 4 and the odd ones 2 bytes after one.
template <int nwords>
static __device__ __forceinline__ float fattn_vec_q_block(const char * row, const int ib, unsigned * w) {
    const int        odd = ib & 1;
    const unsigned * p   = (const unsigned *) (row + ib*(2 + 4*nwords) - 2*odd);
    const unsigned   sh  = odd ? 32 : 16;

    unsigned prev = p[0];
    const unsigned d = odd ? prev >> 16 : prev & 0xFFFF;
#pragma unroll
    for (int i = 0; i < nwords; ++i) {
        const unsigned next = p[i + 1];
        w[i] = __funnelshift_rc(prev, next, sh);
        prev = next;
    }
    half h;
    *(unsigned short *) &h = (unsigned short) d;
    return __half2float(h);
}

// 1 + u/2^bits for the unsigned field of v that starts at bit pos
template <int pos, int bits>
static __device__ __forceinline__ float fattn_vec_q_unit(const unsigned v) {
    constexpr int      shift = 23 - bits - pos;
    constexpr unsigned mask  = ((1u << bits) - 1) << (23 - bits);
    if constexpr (shift >= 0) {
        return __uint_as_float(((v <<  shift) & mask) | 0x3F800000);
    } else {
        return __uint_as_float(((v >> -shift) & mask) | 0x3F800000);
    }
}

// two rows: bit h of the lane selects the one it keeps, the other one goes to its partner
static __device__ __forceinline__ float fattn_vec_q_exchange(const float a, const float b, const int lane, const int h) {
    const bool up = lane & h;
    return (up ? b : a) + ggml_cuda_shfl_xor(up ? a : b, h, WARP_SIZE);
}

// 4 values of Q as 16 bit integers 256*hi + lo, a lane per word, one scale per block of 32 values = 8 lanes
static __device__ __forceinline__ float fattn_vec_q_quant_q(const float * q, const float scale, unsigned & hi, unsigned & lo) {
    float x[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = scale*q[i];
        amax = fmaxf(amax, fabsf(x[i]));
    }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, h, WARP_SIZE));
    }
    const float id = amax > 0.0f ? 32512.0f/amax : 0.0f; // 32512 = 127*256
    hi = 0;
    lo = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v = __float2int_rn(x[i]*id);
        const int h = (v + 128) >> 8;
        hi |= unsigned( h         & 0xFF) << (8*i);
        lo |= unsigned((v - 256*h) & 0xFF) << (8*i);
    }
    return amax/32512.0f;
}

template <int D, int NH, ggml_type type_KV, bool use_rows>
__launch_bounds__(128, 1)
static __global__ void flash_attn_ext_vec_q(
        const float2 * Q_ptr, const char * K_ptr, const char * V_ptr, const half * mask_ptr, const float * sinks_ptr,
        const int * KV_max_ptr, const int * KV_rows_ptr, float * dst_ptr, float2 * dst_meta_ptr,
        const float scale, const float max_bias, const float m0, const float m1, const uint32_t n_head_log2, const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_bias_indexed bias) {
    ggml_cuda_pdl_lc();
    constexpr int nthreads = 128;
    constexpr int nwarps   = nthreads/WARP_SIZE;
    constexpr int nK       = D/32; // lanes per row of K, a lane has 32 values
    constexpr int nV       = D/8 < WARP_SIZE ? D/8 : WARP_SIZE; // lanes per row of V
    constexpr int nW       = D/(8*nV); // q4_0 words per lane and row of V, a word has 4 values in the low nibbles and 4 in the high ones
    constexpr int nE       = 8*nW;     // values of V per lane
    constexpr int nC       = nK < 4 ? nK : 4; // rows of K that are loaded together
    constexpr bool is_q8   = type_KV == GGML_TYPE_Q8_0;
    constexpr int nw       = is_q8 ? 8 : 4;   // words per block of 32 values
    constexpr int nVr      = WARP_SIZE/nV;
    static_assert(D == 64 || D == 128 || D == 256 || D == 512, "bad D");
    static_assert(NH <= 8, "bad NH");
    static_assert(type_KV == GGML_TYPE_Q8_0 || type_KV == GGML_TYPE_Q4_0, "bad type_KV");

    const int tid  = WARP_SIZE*threadIdx.y + threadIdx.x;
    const int lK   = threadIdx.x % nK;
    const int lV   = threadIdx.x % nV;

    // blockIdx.z = (sequence, K/V head, group of NH Q heads), the last group of a K/V head may be partial
    const int gqa_ratio  = ne02/ne12;
    const int iter_z_gqa = (gqa_ratio + NH - 1)/NH;
    const int sequence   = blockIdx.z/(iter_z_gqa*ne12);
    const int head_KV    = blockIdx.z/iter_z_gqa - sequence*ne12;
    const int zt_gqa     = blockIdx.z - (sequence*ne12 + head_KV)*iter_z_gqa;
    const int head       = head_KV*gqa_ratio + zt_gqa*NH;
    const int nh         = min(NH, gqa_ratio - zt_gqa*NH);

    const float2  * GGML_CUDA_RESTRICT Q     = Q_ptr + s03*sequence + s02*head + s01*blockIdx.x;
    const char    * GGML_CUDA_RESTRICT K     = K_ptr + s13*sequence + int64_t(s12)*head_KV;
    const char    * GGML_CUDA_RESTRICT V     = V_ptr + s23*sequence + int64_t(s22)*head_KV;
    const half    * GGML_CUDA_RESTRICT mask  = mask_ptr ? mask_ptr + s33*(sequence % ne33) + s32*(head % ne32) + s31*blockIdx.x : nullptr;

    // bias of the first Q head and the bin of every cell, for this query
    const int64_t   query = int64_t(sequence)*int(ne01.z) + blockIdx.x;
    const float   * GGML_CUDA_RESTRICT bins     = bias.bias ? bias.bias + query*bias.query_stride + head*bias.n_bins : nullptr;
    const int32_t * GGML_CUDA_RESTRICT bin_idxs = bias.bias ? bias.bias_idxs + query*bias.n_keys : nullptr;

    constexpr int nq = 2*(D/4) + D/32; // words per Q head: high and low bytes, one scale per 32 values
    __shared__ __align__(16) float shared[nE*nthreads > NH*nq ? nE*nthreads : NH*nq];

    int   Qi[2][NH][8]; // the 32 values of Q this lane needs, high and low bytes
    float Qd[NH];       // their scale
    int   Q8[NH];       // -8 * their sum, for the offset of q4_0

    ggml_cuda_pdl_sync();
    {
#pragma unroll
        for (int j0 = 0; j0 < NH; j0 += nwarps) {
            const int j = j0 + threadIdx.y;
            if (j >= NH) {
                break;
            }
            int * qi = (int *) shared + j*nq;
            // a head that does not exist repeats head 0, its result is not written
            const float * Q_f = (const float *) (Q + (j < nh ? j : 0)*s02);
            constexpr int ni = D/4 < WARP_SIZE ? D/4 : WARP_SIZE;
#pragma unroll
            for (int i0 = 0; i0 < D/4; i0 += ni) {
                const int i = i0 + threadIdx.x % ni;
                unsigned  hi;
                unsigned  lo;
                const float d = fattn_vec_q_quant_q(Q_f + 4*i, scale, hi, lo);
                if (int(threadIdx.x) < ni) {
                    qi[i]       = int(hi);
                    qi[D/4 + i] = int(lo);
                    if (i % 8 == 0) {
                        ((float *) qi)[2*(D/4) + i/8] = d;
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NH; ++j) {
            const int * qi = (const int *) shared + j*nq;
            int sum = 0;
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                sum *= 256;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    Qi[b][j][i] = qi[b*(D/4) + lK*8 + i];
                    sum = ggml_cuda_dp4a(0x01010101, Qi[b][j][i], sum);
                }
            }
            Qd[j] = ((const float *) qi)[2*(D/4) + lK];
            Q8[j] = is_q8 ? 0 : -8*sum;
        }
        __syncthreads();
    }

    float VKQ[NH][nE];
    float KQ_max[NH];
    float KQ_sum[NH];
#pragma unroll
    for (int j = 0; j < NH; ++j) {
        KQ_max[j] = -FLT_MAX/2.0f;
        KQ_sum[j] = 0.0f;
#pragma unroll
        for (int e = 0; e < nE; ++e) {
            VKQ[j][e] = 0.0f;
        }
    }

    // 128 cells, 32 per warp; use_rows: K_tile and V_tile are the first row of the cache, list has the rows of the cells
    const auto tile = [&](const char * K_tile, const char * V_tile, const int32_t * list, const float m, const int bin) {

        float KQ[NH];
        {
            const char * row = K_tile + int64_t(tid - lK)*s11;
            float part[nK/nC][NH];
#pragma unroll
            for (int c = 0; c < nK/nC; ++c) {
                unsigned w[nC][nw];
                float    d[nC];
#pragma unroll
                for (int r = 0; r < nC; ++r) {
                    if constexpr (use_rows) {
                        const int32_t i = list[tid - lK + c*nC + r];
                        d[r] = fattn_vec_q_block<nw>(K_tile + int64_t(max(i, 0))*s11, lK, w[r]);
                        if (i < 0) {
                            d[r] = 0.0f; // padding: with this scale the row adds zeros, a pointer to a zero row would make all loads generic
                        }
                    } else {
                        d[r] = fattn_vec_q_block<nw>(row + int64_t(c*nC + r)*s11, lK, w[r]);
                    }
                }
#pragma unroll
                for (int j = 0; j < NH; ++j) {
                    float s[nC];
#pragma unroll
                    for (int r = 0; r < nC; ++r) {
                        int acc = 0;
#pragma unroll
                        for (int b = 0; b < 2; ++b) {
                            acc *= 256;
#pragma unroll
                            for (int i = 0; i < nw; ++i) {
                                if constexpr (is_q8) {
                                    acc = ggml_cuda_dp4a(int(w[r][i]), Qi[b][j][i], acc);
                                } else {
                                    acc = ggml_cuda_dp4a(int( w[r][i]       & 0x0F0F0F0F), Qi[b][j][i],     acc);
                                    acc = ggml_cuda_dp4a(int((w[r][i] >> 4) & 0x0F0F0F0F), Qi[b][j][i + 4], acc);
                                }
                            }
                        }
                        if constexpr (!is_q8) {
                            acc += Q8[j];
                        }
                        s[r] = float(acc)*(d[r]*Qd[j]);
                    }
#pragma unroll
                    for (int h = 1; h < nC; h <<= 1) {
#pragma unroll
                        for (int i = 0; i < nC/(2*h); ++i) {
                            s[i] = fattn_vec_q_exchange(s[2*i], s[2*i + 1], lK, h);
                        }
                    }
                    part[c][j] = s[0];
                }
            }
#pragma unroll
            for (int j = 0; j < NH; ++j) {
#pragma unroll
                for (int h = nC; h < nK; h <<= 1) {
#pragma unroll
                    for (int i = 0; i < nK/(2*h); ++i) {
                        part[i][j] = fattn_vec_q_exchange(part[2*i][j], part[2*i + 1][j], lK, h);
                    }
                }
                KQ[j] = part[0][j] + m;
                if (bins && bin >= 0 && bin < bias.n_bins) {
                    KQ[j] += bins[j*bias.n_bins + bin];
                }
            }
        }

        bool above = false;
#pragma unroll
        for (int j = 0; j < NH; ++j) {
            above = above || KQ[j] + FATTN_KQ_MAX_OFFSET > KQ_max[j];
        }
        if (warp_reduce_any(above)) {
#pragma unroll
            for (int j = 0; j < NH; ++j) {
                const float new_max = warp_reduce_max(fmaxf(KQ_max[j], KQ[j] + FATTN_KQ_MAX_OFFSET));
                const float f = expf(KQ_max[j] - new_max);
                KQ_max[j]  = new_max;
                KQ_sum[j] *= f;
#pragma unroll
                for (int e = 0; e < nE; ++e) {
                    VKQ[j][e] *= f;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NH; ++j) {
            const float p = expf(KQ[j] - KQ_max[j]);
            KQ_sum[j] += p;
            shared[tid*NH + j] = p;
        }
        ggml_cuda_syncwarp();

        const int ib = (lV*nW) >> 2;
        const int iw = (lV*nW) &  3;
#pragma unroll
        for (int k0 = 0; k0 < nV; ++k0) {
            const int k = WARP_SIZE*threadIdx.y + k0*nVr + threadIdx.x/nV;
            const char * blk = V_tile + int64_t(k)*s21;
            bool is_padding = false;
            if constexpr (use_rows) {
                const int32_t i = list[k];
                blk = V_tile + int64_t(max(i, 0))*s21;
                is_padding = i < 0;
            }
            blk += ib*(2 + 4*nw);
            const float  d   = is_padding ? 0.0f : __half2float(*(const half *) blk);
            float x[nE];
#pragma unroll
            for (int iE = 0; iE < nW; ++iE) {
                unsigned lo;
                ggml_cuda_memcpy_1<4, 2>(&lo, blk + 2 + 4*(iw + iE));

                if constexpr (is_q8) {
                    unsigned hi;
                    ggml_cuda_memcpy_1<4, 2>(&hi, blk + 18 + 4*(iw + iE));
                    lo ^= 0x80808080;
                    hi ^= 0x80808080;
                    const float a = 256.0f*d;
                    const float b = -384.0f*d;
                    x[8*iE + 0] = a*fattn_vec_q_unit< 0, 8>(lo) + b;
                    x[8*iE + 1] = a*fattn_vec_q_unit< 8, 8>(lo) + b;
                    x[8*iE + 2] = a*fattn_vec_q_unit<16, 8>(lo) + b;
                    x[8*iE + 3] = a*fattn_vec_q_unit<24, 8>(lo) + b;
                    x[8*iE + 4] = a*fattn_vec_q_unit< 0, 8>(hi) + b;
                    x[8*iE + 5] = a*fattn_vec_q_unit< 8, 8>(hi) + b;
                    x[8*iE + 6] = a*fattn_vec_q_unit<16, 8>(hi) + b;
                    x[8*iE + 7] = a*fattn_vec_q_unit<24, 8>(hi) + b;
                } else {
                    const float a = 16.0f*d;
                    const float b = -24.0f*d;
                    x[8*iE + 0] = a*fattn_vec_q_unit< 0, 4>(lo) + b;
                    x[8*iE + 1] = a*fattn_vec_q_unit< 8, 4>(lo) + b;
                    x[8*iE + 2] = a*fattn_vec_q_unit<16, 4>(lo) + b;
                    x[8*iE + 3] = a*fattn_vec_q_unit<24, 4>(lo) + b;
                    x[8*iE + 4] = a*fattn_vec_q_unit< 4, 4>(lo) + b;
                    x[8*iE + 5] = a*fattn_vec_q_unit<12, 4>(lo) + b;
                    x[8*iE + 6] = a*fattn_vec_q_unit<20, 4>(lo) + b;
                    x[8*iE + 7] = a*fattn_vec_q_unit<28, 4>(lo) + b;
                }
            }

            float p[NH];
            if constexpr (NH % 4 == 0) {
#pragma unroll
                for (int j = 0; j < NH; j += 4) {
                    const float4 t = *(const float4 *) &shared[k*NH + j];
                    p[j] = t.x; p[j + 1] = t.y; p[j + 2] = t.z; p[j + 3] = t.w;
                }
            } else if constexpr (NH % 2 == 0) {
#pragma unroll
                for (int j = 0; j < NH; j += 2) {
                    const float2 t = *(const float2 *) &shared[k*NH + j];
                    p[j] = t.x; p[j + 1] = t.y;
                }
            } else {
#pragma unroll
                for (int j = 0; j < NH; ++j) {
                    p[j] = shared[k*NH + j];
                }
            }
#pragma unroll
            for (int j = 0; j < NH; ++j) {
#pragma unroll
                for (int e = 0; e < nE; ++e) {
                    VKQ[j][e] += p[j]*x[e];
                }
            }
        }
        ggml_cuda_syncwarp();
    };

    const int k_max = KV_max_ptr ? KV_max_ptr[sequence*gridDim.x + blockIdx.x] : ne11;
    const int step  = gridDim.y*nthreads;

    const int32_t * list = use_rows ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;

    int   k   = blockIdx.y*nthreads;
    float m   = k < k_max && mask     ? __half2float(mask[k + tid]) : 0.0f;
    int   bin = k < k_max && bin_idxs ? bin_idxs[k + tid] : -1;
    while (k < k_max) {
        const int k_next   = k + step;
        float     m_next   = 0.0f;
        int       bin_next = -1;
        if (k_next < k_max) {
            if (mask) {
                m_next = __half2float(mask[k_next + tid]);
            }
            if (bin_idxs) {
                bin_next = bin_idxs[k_next + tid];
            }
        }
        if (warp_reduce_any(m != -INFINITY)) {
            if constexpr (use_rows) {
                tile(K, V, list + k, m, bin);
            } else {
                tile(K + int64_t(k)*s11, V + int64_t(k)*s21, nullptr, m, bin);
            }
        }
        k   = k_next;
        m   = m_next;
        bin = bin_next;
    }

    if (sinks_ptr && blockIdx.y == 0) {
#pragma unroll
        for (int j = 0; j < NH; ++j) {
            if (j % nwarps != int(threadIdx.y) || j >= nh) {
                continue;
            }
            const float sink    = sinks_ptr[head + j];
            const float new_max = fmaxf(sink, KQ_max[j]);
            const float f       = expf(KQ_max[j] - new_max);
            KQ_max[j] = new_max;
            KQ_sum[j] = KQ_sum[j]*f + (threadIdx.x == 0 ? expf(sink - new_max) : 0.0f);
#pragma unroll
            for (int e = 0; e < nE; ++e) {
                VKQ[j][e] *= f;
            }
        }
    }

    // combine the warps
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int j = 0; j < NH; ++j) {
            shared[threadIdx.y*NH + j] = KQ_max[j];
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NH; ++j) {
        float new_max = shared[j];
#pragma unroll
        for (int w = 1; w < nwarps; ++w) {
            new_max = fmaxf(new_max, shared[w*NH + j]);
        }
        const float f = expf(KQ_max[j] - new_max);
        KQ_max[j] = new_max;
        KQ_sum[j] = warp_reduce_sum(KQ_sum[j]*f);
#pragma unroll
        for (int e = 0; e < nE; ++e) {
            VKQ[j][e] *= f;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int j = 0; j < NH; ++j) {
            shared[threadIdx.y*NH + j] = KQ_sum[j];
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NH; ++j) {
        KQ_sum[j] = 0.0f;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            KQ_sum[j] += shared[w*NH + j];
        }
    }

#pragma unroll
    for (int j = 0; j < NH; ++j) {
        if (j >= nh) {
            break;
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < nE; ++e) {
            shared[tid*nE + e] = VKQ[j][e];
        }
        __syncthreads();
#pragma unroll
        for (int i0 = 0; i0 < D; i0 += nthreads) {
            const int i = i0 + tid;
            if (i >= D) {
                break;
            }
            // value i = byte b of word iw of half hi of block ib
            const int word = (i/32)*4 + (i%16)/4;
            const int lane = word/nW;
            const int slot = (word%nW)*8 + ((i%32)/16)*4 + i%4;
            float val = 0.0f;
#pragma unroll
            for (int g = 0; g < nwarps*nVr; ++g) {
                val += shared[(g*nV + lane)*nE + slot];
            }
            if (gridDim.y == 1) {
                val = fattn_normalize(val, KQ_sum[j]);
            }
            dst_ptr[(((sequence*int(ne01.z) + blockIdx.x)*ne02 + head + j)*gridDim.y + blockIdx.y)*D + i] = val;
        }
        if (gridDim.y != 1 && tid == 0) {
            dst_meta_ptr[((sequence*int(ne01.z) + blockIdx.x)*ne02 + head + j)*gridDim.y + blockIdx.y] = make_float2(KQ_max[j], KQ_sum[j]);
        }
    }
    GGML_UNUSED_VARS(KV_rows_ptr, list, max_bias, m0, m1, n_head_log2, logit_softcap, ne00, ne03, ne10, ne13, ne31);
}

template <int D, int NH, ggml_type type_KV>
static void fattn_vec_q_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    launch_fattn<D, 1, NH, char, char>(ctx, dst, dst->src[5] ? flash_attn_ext_vec_q<D, NH, type_KV, true> : flash_attn_ext_vec_q<D, NH, type_KV, false>, 4, 0, 128, false, false, false, false);
}

template <int D, ggml_type type_KV>
void ggml_cuda_fattn_vec_q_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int ratio = dst->src[0]->ne[2]/dst->src[1]->ne[2];
    // D == 512: 8 heads need too many registers
    const int nh = D == 512 && ratio > 4 ? (ratio % 4 == 0 || ratio % 6 != 0 ? 4 : 6) :
        ratio <= 4 ? ratio : ratio <= 6 ? 6 : ratio <= 8 || ratio % 8 == 0 ? 8 : ratio % 6 == 0 ? 6 : ratio % 4 == 0 ? 4 : 8;
    switch (nh) {
        case 1:  fattn_vec_q_launch<D, 1, type_KV>(ctx, dst); break;
        case 2:  fattn_vec_q_launch<D, 2, type_KV>(ctx, dst); break;
        case 3:  fattn_vec_q_launch<D, 3, type_KV>(ctx, dst); break;
        case 4:  fattn_vec_q_launch<D, 4, type_KV>(ctx, dst); break;
        case 6:  fattn_vec_q_launch<D, 6, type_KV>(ctx, dst); break;
        default: fattn_vec_q_launch<D, 8, type_KV>(ctx, dst); break;
    }
}
#endif // !GGML_USE_HIP && !GGML_USE_MUSA
