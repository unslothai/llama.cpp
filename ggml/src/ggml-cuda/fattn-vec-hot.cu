// SPDX-License-Identifier: AGPL-3.0-only
// Decode kernel for a K/V cache with blocks of cells in two types (ggml-fa-hot.h): q4_0 in the cache, q8_0 in the pool.
// cold_k8: the cache holds K in q8_0 too, only V in q4_0.
// Up to 4 query tokens, one per block, NH Q heads per block that share one K/V head. Same block layout and partial results as flash_attn_ext_vec.
//  - Q has 16 bits as two bytes, so that its rounding is far below the one of K and V
//  - a lane reads a whole block of 32 values of K: integer sums only, one conversion and one scale per block of 32
//  - the sums of a row are combined with halving exchanges, a lane ends up with the score of its own row
//  - the running maximum is only combined when some score of the warp exceeds it
//  - the cold tiles are read first, then the hot ones: two loops without a branch on the type inside
//  - map and mask of the next tile are loaded one tile ahead, the reads of K do not wait for them
//  - a list of rows consists of whole blocks (ggml_flash_attn_ext_set_hot_block_rows): only its first entry per tile is read

#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "fattn.cuh"
#include "fattn-common.cuh"
#include "fattn-vec-quant.cuh"

#if !defined(GGML_USE_MUSA)

#ifdef GGML_USE_HIP
#include "fattn-vec-hot-hip.cuh"
#else
#define fattn_vec_hot_shfl_xor(x, h) ggml_cuda_shfl_xor(x, h, WARP_SIZE)
#define fattn_vec_hot_warp_max(x)    warp_reduce_max(x)
#define fattn_vec_hot_warp_sum(x)    warp_reduce_sum(x)
#endif // GGML_USE_HIP

template<bool b> struct fattn_vec_hot_bool { static constexpr bool value = b; };

// 32 values of a q4_0 / q8_0 row as aligned words. A block has 2 bytes of scale and rows start at multiples of 4 bytes,
// so blocks with an even index start at a multiple of 4 and the odd ones 2 bytes after one.
template <int nwords>
static __device__ __forceinline__ float fattn_vec_hot_block(const char * row, const int ib, unsigned * w) {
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
static __device__ __forceinline__ float fattn_vec_hot_unit(const unsigned v) {
    constexpr int      shift = 23 - bits - pos;
    constexpr unsigned mask  = ((1u << bits) - 1) << (23 - bits);
    if constexpr (shift >= 0) {
        return __uint_as_float(((v <<  shift) & mask) | 0x3F800000);
    } else {
        return __uint_as_float(((v >> -shift) & mask) | 0x3F800000);
    }
}

// 4 values of Q as 16 bit integers 256*hi + lo, a lane per word, one scale per block of 32 values = 8 lanes
static __device__ __forceinline__ float fattn_vec_hot_quant_q(const float * q, const float scale, unsigned & hi, unsigned & lo) {
    float x[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = scale*q[i];
        amax = fmaxf(amax, fabsf(x[i]));
    }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
        amax = fmaxf(amax, fattn_vec_hot_shfl_xor(amax, h));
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

// extras: indexed bias, ALiBi and softcap
template <int D, int NH, bool extras, bool cold_k8>
__launch_bounds__(128, 1)
static __global__ void flash_attn_ext_vec_hot(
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
        const fattn_bias_hot bias) {
#if defined(GGML_USE_HIP) && !defined(FATTN_VEC_HOT_HIP_ARCH)
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03, s01, s02, s03, ne10, ne11, ne12, ne13, s11, s12, s13, s21, s22, s23, ne31, ne32, ne33, s31, s32, s33, bias);
    NO_DEVICE_CODE;
}
#else
    ggml_cuda_pdl_lc();
    constexpr int nthreads = 128;
    constexpr int nwarps   = nthreads/WARP_SIZE;
    constexpr int nK       = D/32; // lanes per row of K, a lane has 32 values
    constexpr int nV       = D/8 < WARP_SIZE ? D/8 : WARP_SIZE; // lanes per row of V
    constexpr int nW       = D/(8*nV); // q4_0 words per lane and row of V, a word has 4 values in the low nibbles and 4 in the high ones
    constexpr int nE       = 8*nW;     // values of V per lane
    constexpr int nVr      = WARP_SIZE/nV;
    static_assert(D == 64 || D == 128 || D == 256 || D == 512, "bad D");
    static_assert(NH <= 8, "bad NH");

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
    const char    * GGML_CUDA_RESTRICT hot_K = bias.hot.K + int64_t(head_KV)*bias.hot.s12;
    const char    * GGML_CUDA_RESTRICT hot_V = bias.hot.V + int64_t(head_KV)*bias.hot.s22;
    const int32_t * GGML_CUDA_RESTRICT map   = bias.hot.map + (KV_rows_ptr ? 0 : int64_t(sequence)*bias.hot.n_map);
    const int32_t * GGML_CUDA_RESTRICT rows  = KV_rows_ptr ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;
    const half    * GGML_CUDA_RESTRICT mask  = mask_ptr ? mask_ptr + s33*(sequence % ne33) + s32*(head % ne32) + s31*blockIdx.x : nullptr;

    // bias of the first Q head and the bin of every cell, for this query
    const int64_t   query = int64_t(sequence)*int(ne01.z) + blockIdx.x;
    const float   * GGML_CUDA_RESTRICT bins     = extras && bias.bias ? bias.bias + query*bias.query_stride + head*bias.n_bins : nullptr;
    const int32_t * GGML_CUDA_RESTRICT bin_idxs = extras && bias.bias ? bias.bias_idxs + query*bias.n_keys : nullptr;

    float slope[NH];
#pragma unroll
    for (int j = 0; j < NH; ++j) {
        slope[j] = extras ? get_alibi_slope(max_bias, head + j, n_head_log2, m0, m1) : 1.0f;
    }

    constexpr int nq = 2*(D/4) + D/32; // words per Q head: high and low bytes, one scale per 32 values
    __shared__ __align__(16) float shared[nE*nthreads > NH*nq ? nE*nthreads : NH*nq];

    int   Qi[2][NH][8]; // the 32 values of Q this lane needs, high and low bytes
    float Qd[NH];       // their scale
    int   Q8[NH];       // -8 * their sum, for the offset of q4_0

#ifdef GGML_USE_HIP
    // 256 registers per lane: Q stays in shared memory if every read of it serves several rows of K
    constexpr bool q_shared = D > 64 || NH > 4;
    __shared__ __align__(16) int Q_shared[q_shared ? NH*nq : 4];
#endif // GGML_USE_HIP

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
                const float d = fattn_vec_hot_quant_q(Q_f + 4*i, scale, hi, lo);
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
            Q8[j] = -8*sum;
        }
#ifdef GGML_USE_HIP
        for (int i = tid; i < (q_shared ? NH*nq : 0); i += nthreads) {
            Q_shared[i] = ((const int *) shared)[i];
        }
#endif // GGML_USE_HIP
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

    // 128 cells, 32 per warp
    const auto tile = [&](const auto hot_tag, const char * K_tile, const char * V_tile, const int64_t sK, const int64_t sV, const float m, const int bin) {
        constexpr bool is_hot = decltype(hot_tag)::value;
        constexpr bool k8     = is_hot || cold_k8;
        constexpr int  nw     = k8 ? 8 : 4;     // words per block of K
        constexpr int  nwv    = is_hot ? 8 : 4; // of V

        float KQ[NH];
        {
            const char * row = K_tile + (tid - lK)*sK;
#ifdef GGML_USE_HIP
            float s_hip[NH];
            fattn_vec_hot_scores_hip<k8, D, NH, q_shared>(row, sK, lK, Qi, Q_shared, Qd, Q8, s_hip);
#else
            unsigned w[nK][nw];
            float    d[nK];
#pragma unroll
            for (int r = 0; r < nK; ++r) {
                d[r] = fattn_vec_hot_block<nw>(row + r*sK, lK, w[r]);
            }
#endif // GGML_USE_HIP
#pragma unroll
            for (int j = 0; j < NH; ++j) {
                float s[nK];
#ifdef GGML_USE_HIP
                s[0] = s_hip[j];
#else
#pragma unroll
                for (int r = 0; r < nK; ++r) {
                    int acc = 0;
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        acc *= 256;
#pragma unroll
                        for (int i = 0; i < nw; ++i) {
                            if constexpr (k8) {
                                acc = ggml_cuda_dp4a(int(w[r][i]), Qi[b][j][i], acc);
                            } else {
                                acc = ggml_cuda_dp4a(int( w[r][i]       & 0x0F0F0F0F), Qi[b][j][i],     acc);
                                acc = ggml_cuda_dp4a(int((w[r][i] >> 4) & 0x0F0F0F0F), Qi[b][j][i + 4], acc);
                            }
                        }
                    }
                    if constexpr (!k8) {
                        acc += Q8[j];
                    }
                    s[r] = float(acc)*(d[r]*Qd[j]);
                }
                // bit h of the lane selects the half of the rows it keeps
#pragma unroll
                for (int h = nK/2; h > 0; h >>= 1) {
                    const bool up = lK & h;
#pragma unroll
                    for (int r = 0; r < h; ++r) {
                        const float keep = up ? s[r + h] : s[r];
                        const float send = up ? s[r]     : s[r + h];
                        s[r] = keep + ggml_cuda_shfl_xor(send, h, WARP_SIZE);
                    }
                }
#endif // GGML_USE_HIP
                if constexpr (!extras) {
                    KQ[j] = s[0] + m;
                } else {
                    KQ[j] = (logit_softcap != 0.0f ? logit_softcap*tanhf(s[0]) : s[0]) + slope[j]*m;
                    if (bin >= 0 && bin < bias.n_bins) {
                        KQ[j] += bins[j*bias.n_bins + bin];
                    }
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
                const float new_max = fattn_vec_hot_warp_max(fmaxf(KQ_max[j], KQ[j] + FATTN_KQ_MAX_OFFSET));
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
#ifdef GGML_USE_HIP
#pragma unroll FATTN_VEC_HOT_HIP_V_UNROLL
#else
#pragma unroll
#endif // GGML_USE_HIP
        for (int k0 = 0; k0 < nV; ++k0) {
            const int k = WARP_SIZE*threadIdx.y + k0*nVr + threadIdx.x/nV;
            const char * blk = V_tile + k*sV + ib*(2 + 4*nwv);
            const float  d   = __half2float(*(const half *) blk);
            float x[nE];
#pragma unroll
            for (int iE = 0; iE < nW; ++iE) {
#ifdef GGML_USE_HIP
                fattn_vec_hot_values_hip<is_hot>(blk + 2 + 4*(iw + iE), d, x + 8*iE);
#else
                unsigned lo;
                ggml_cuda_memcpy_1<4, 2>(&lo, blk + 2 + 4*(iw + iE));

                if constexpr (is_hot) {
                    unsigned hi;
                    ggml_cuda_memcpy_1<4, 2>(&hi, blk + 18 + 4*(iw + iE));
                    lo ^= 0x80808080;
                    hi ^= 0x80808080;
                    const float a = 256.0f*d;
                    const float b = -384.0f*d;
                    x[8*iE + 0] = a*fattn_vec_hot_unit< 0, 8>(lo) + b;
                    x[8*iE + 1] = a*fattn_vec_hot_unit< 8, 8>(lo) + b;
                    x[8*iE + 2] = a*fattn_vec_hot_unit<16, 8>(lo) + b;
                    x[8*iE + 3] = a*fattn_vec_hot_unit<24, 8>(lo) + b;
                    x[8*iE + 4] = a*fattn_vec_hot_unit< 0, 8>(hi) + b;
                    x[8*iE + 5] = a*fattn_vec_hot_unit< 8, 8>(hi) + b;
                    x[8*iE + 6] = a*fattn_vec_hot_unit<16, 8>(hi) + b;
                    x[8*iE + 7] = a*fattn_vec_hot_unit<24, 8>(hi) + b;
                } else {
                    const float a = 16.0f*d;
                    const float b = -24.0f*d;
                    x[8*iE + 0] = a*fattn_vec_hot_unit< 0, 4>(lo) + b;
                    x[8*iE + 1] = a*fattn_vec_hot_unit< 8, 4>(lo) + b;
                    x[8*iE + 2] = a*fattn_vec_hot_unit<16, 4>(lo) + b;
                    x[8*iE + 3] = a*fattn_vec_hot_unit<24, 4>(lo) + b;
                    x[8*iE + 4] = a*fattn_vec_hot_unit< 4, 4>(lo) + b;
                    x[8*iE + 5] = a*fattn_vec_hot_unit<12, 4>(lo) + b;
                    x[8*iE + 6] = a*fattn_vec_hot_unit<20, 4>(lo) + b;
                    x[8*iE + 7] = a*fattn_vec_hot_unit<28, 4>(lo) + b;
                }
#endif // GGML_USE_HIP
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

    const auto tiles = [&](const auto hot_tag) {
        constexpr bool is_hot = decltype(hot_tag)::value;
        int k = blockIdx.y*nthreads;
        if (k >= k_max) {
            return;
        }
        int   cell = rows ? rows[k] : k; // -1: padding, all of it is masked
        int   slot = cell >= 0 ? map[cell/GGML_FA_HOT_BLOCK] : -1;
        float m    = mask ? __half2float(mask[k + tid]) : 0.0f;
        int   bin  = extras && bin_idxs ? bin_idxs[k + tid] : -1;
        while (true) {
            const int k_next    = k + step;
            int       cell_next = -1;
            int       slot_next = -1;
            float     m_next    = 0.0f;
            int       bin_next  = -1;
            if (k_next < k_max) {
                cell_next = rows ? rows[k_next] : k_next;
                slot_next = cell_next >= 0 ? map[cell_next/GGML_FA_HOT_BLOCK] : -1;
                if (mask) {
                    m_next = __half2float(mask[k_next + tid]);
                }
                if (extras && bin_idxs) {
                    bin_next = bin_idxs[k_next + tid];
                }
            }
            if (cell >= 0 && (slot >= 0) == is_hot && warp_reduce_any(m != -INFINITY)) {
                if constexpr (is_hot) {
                    const int64_t row = int64_t(slot)*GGML_FA_HOT_BLOCK + k % GGML_FA_HOT_BLOCK;
                    tile(hot_tag, hot_K + row*bias.hot.s11, hot_V + row*bias.hot.s21, bias.hot.s11, bias.hot.s21, m, bin);
                } else {
                    tile(hot_tag, K + int64_t(cell)*s11, V + int64_t(cell)*s21, s11, s21, m, bin);
                }
            }
            if (k_next >= k_max) {
                break;
            }
            k    = k_next;
            cell = cell_next;
            slot = slot_next;
            m    = m_next;
            bin  = bin_next;
        }
    };
    tiles(fattn_vec_hot_bool<false>{});
    tiles(fattn_vec_hot_bool<true>{});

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
        KQ_sum[j] = fattn_vec_hot_warp_sum(KQ_sum[j]*f);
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
    GGML_UNUSED_VARS(max_bias, m0, m1, n_head_log2, logit_softcap, slope, ne00, ne03, ne10, ne13, ne31);
}
#endif // GGML_USE_HIP && !FATTN_VEC_HOT_HIP_ARCH

static bool fattn_vec_hot_extras(const ggml_tensor * dst) {
    float max_bias;
    float logit_softcap;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    return ggml_flash_attn_ext_has_bias(dst) || max_bias != 0.0f || logit_softcap != 0.0f;
}

template <int D, int NH>
static void fattn_vec_hot_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool k8 = dst->src[1]->type == GGML_TYPE_Q8_0;
    auto kernel = k8 ? flash_attn_ext_vec_hot<D, NH, false, true> : flash_attn_ext_vec_hot<D, NH, false, false>;
    if constexpr (D <= 256) { // as the other kernels
        if (fattn_vec_hot_extras(dst)) {
            kernel = k8 ? flash_attn_ext_vec_hot<D, NH, true, true> : flash_attn_ext_vec_hot<D, NH, true, false>;
        }
    }
    launch_fattn<D, 1, NH, char, char, fattn_bias_hot>(ctx, dst, kernel, 4, 0, 128, false, false, false, false);
}

template <int D>
static void fattn_vec_hot_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int ratio = dst->src[0]->ne[2]/dst->src[1]->ne[2];
    static const int force = [] {
        const char * e = getenv("GGML_CUDA_FA_HOT_HEADS");
        return e != nullptr ? atoi(e) : 0;
    }();
    // D == 512: 8 heads need too many registers
    const int nh = force ? force : D == 512 && ratio > 4 ? (ratio % 4 == 0 || ratio % 6 != 0 ? 4 : 6) :
        ratio <= 3 ? ratio : ratio == 4 ? 4 : ratio <= 6 ? 6 : ratio <= 8 || ratio % 8 == 0 ? 8 : ratio % 6 == 0 ? 6 : ratio % 4 == 0 ? 4 : 8;
    switch (nh) {
        case 1:  fattn_vec_hot_launch<D, 1>(ctx, dst); break;
        case 2:  fattn_vec_hot_launch<D, 2>(ctx, dst); break;
        case 3:  fattn_vec_hot_launch<D, 3>(ctx, dst); break;
        case 4:  fattn_vec_hot_launch<D, 4>(ctx, dst); break;
        case 6:  fattn_vec_hot_launch<D, 6>(ctx, dst); break;
        default: fattn_vec_hot_launch<D, 8>(ctx, dst); break;
    }
}
#endif // !GGML_USE_MUSA

bool ggml_cuda_fattn_vec_hot_supported(const ggml_tensor * dst) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(dst);
    return false;
#else
#ifdef GGML_USE_HIP
    if (!fattn_vec_hot_hip_devices()) {
        return false;
    }
#endif // GGML_USE_HIP
    // GGML_CUDA_FA_HOT_KERNEL=0: off, GGML_CUDA_FA_HOT_ROWS: most query tokens per call
    static const int max_rows = [] {
        const char * e = getenv("GGML_CUDA_FA_HOT_KERNEL");
        const char * n = getenv("GGML_CUDA_FA_HOT_ROWS");
        return e != nullptr && *e != '\0' && atoi(e) == 0 ? 0 : n != nullptr ? atoi(n) : 4;
    }();
    if (dst->op != GGML_OP_FLASH_ATTN_EXT || !dst->src[8]) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];
    if (rows && (!ggml_flash_attn_ext_get_hot(dst).block_rows || K->ne[3] != 1 || !mask)) {
        return false;
    }
    const int64_t n_kv = rows ? rows->ne[0] : K->ne[1];
    const int64_t D = Q->ne[0];
    if ((ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) || (D == 512 && fattn_vec_hot_extras(dst))) {
        return false;
    }
    if (D == 64 && Q->ne[1] > 1 && n_kv < 16384) {
        return false; // the copy to f16 is faster
    }
    return Q->ne[1] <= max_rows && (D == 64 || D == 128 || D == 256 || D == 512) && V->ne[0] == D && n_kv % FATTN_KQ_STRIDE == 0 &&
        (K->type == GGML_TYPE_Q4_0 || K->type == GGML_TYPE_Q8_0) && V->type == GGML_TYPE_Q4_0 && dst->src[8]->type == GGML_TYPE_Q8_0 &&
        (!mask || (mask->type == GGML_TYPE_F16 && mask->ne[2] == 1));
#endif // GGML_USE_MUSA
}

void ggml_cuda_fattn_vec_hot(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if !defined(GGML_USE_MUSA)
    switch (dst->src[0]->ne[0]) {
        case  64: fattn_vec_hot_launch< 64>(ctx, dst); break;
        case 128: fattn_vec_hot_launch<128>(ctx, dst); break;
        case 256: fattn_vec_hot_launch<256>(ctx, dst); break;
        case 512: fattn_vec_hot_launch<512>(ctx, dst); break;
        default: GGML_ABORT("fatal error");
    }
#else
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("fatal error");
#endif // !GGML_USE_MUSA
}
