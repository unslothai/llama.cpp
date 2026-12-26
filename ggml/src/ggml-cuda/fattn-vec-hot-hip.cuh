// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// AMD parts of fattn-vec-hot.cu, for RDNA2 and newer (32 lanes per wave, 4x8 bit dot products)

#include "common.cuh"

#include <cstdint>

#if defined(RDNA2) || defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4)
#define FATTN_VEC_HOT_HIP_ARCH
#endif

#ifndef FATTN_VEC_HOT_HIP_V_UNROLL
#define FATTN_VEC_HOT_HIP_V_UNROLL 4
#endif // FATTN_VEC_HOT_HIP_V_UNROLL

// the kernel is not compiled for the older ones, a mixed set of cards does without it
static bool fattn_vec_hot_hip_devices() {
    static const bool res = [] {
        const ggml_cuda_device_info & info = ggml_cuda_info();
        for (int i = 0; i < info.device_count; ++i) {
            if (info.devices[i].cc < GGML_CUDA_CC_RDNA2) {
                return false;
            }
        }
        return info.device_count > 0;
    }();
    return res;
}

// value of lane (lane ^ h), h = 1, 2, 4, 8 or 16. The generic shuffle goes through the LDS unit, these stay in the vector unit.
static __device__ __forceinline__ float fattn_vec_hot_shfl_xor(const float x, const int h) {
#ifdef FATTN_VEC_HOT_HIP_ARCH
    switch (h) {
        case 1:  return __builtin_amdgcn_update_dpp(x, x, 0xB1,  0xF, 0xF, true); // quad_perm:[1,0,3,2]
        case 2:  return __builtin_amdgcn_update_dpp(x, x, 0x4E,  0xF, 0xF, true); // quad_perm:[2,3,0,1]
        case 4:  return __builtin_amdgcn_update_dpp(x, x, 0x164, 0xF, 0xF, true); // row_xmask:4
        case 8:  return __builtin_amdgcn_update_dpp(x, x, 0x168, 0xF, 0xF, true); // row_xmask:8
        default: {
            const unsigned u = __float_as_uint(x);
            return __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xFEDCBA98u, true, true));
        }
    }
#else
    return ggml_cuda_shfl_xor(x, h, WARP_SIZE);
#endif // FATTN_VEC_HOT_HIP_ARCH
}

static __device__ __forceinline__ float fattn_vec_hot_warp_max(float x) {
#pragma unroll
    for (int h = 16; h > 0; h >>= 1) {
        x = fmaxf(x, fattn_vec_hot_shfl_xor(x, h));
    }
    return x;
}

static __device__ __forceinline__ float fattn_vec_hot_warp_sum(float x) {
#pragma unroll
    for (int h = 16; h > 0; h >>= 1) {
        x += fattn_vec_hot_shfl_xor(x, h);
    }
    return x;
}

template <int n>
struct __attribute__((packed, aligned(2))) fattn_vec_hot_words {
    unsigned w[n];
};

// the hardware reads words at any address: the 32 values of a block in loads of 16 bytes, no shifts
template <int nwords>
static __device__ __forceinline__ float fattn_vec_hot_block_hip(const char * blk, unsigned * w) {
#pragma unroll
    for (int i = 0; i < nwords; i += 4) {
        const fattn_vec_hot_words<4> t = *(const fattn_vec_hot_words<4> *) (blk + 2 + 4*i);
        w[i + 0] = t.w[0];
        w[i + 1] = t.w[1];
        w[i + 2] = t.w[2];
        w[i + 3] = t.w[3];
    }
    return __half2float(*(const half *) blk);
}

// 8 values of V (4 and the 4 that lie 16 further on), there is an instruction for byte -> fp32
template <bool is_hot>
static __device__ __forceinline__ void fattn_vec_hot_values_hip(const char * qs, const float d, float * x) {
    unsigned lo = ((const fattn_vec_hot_words<1> *) qs)->w[0];
    unsigned hi;
    float    offset;
    if constexpr (is_hot) {
        hi     = ((const fattn_vec_hot_words<1> *) (qs + 16))->w[0] ^ 0x80808080;
        lo    ^= 0x80808080;
        offset = -128.0f*d;
    } else {
        hi     = (lo >> 4) & 0x0F0F0F0F;
        lo    &= 0x0F0F0F0F;
        offset = -8.0f*d;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i]     = d*float((lo >> (8*i)) & 0xFF) + offset;
        x[i + 4] = d*float((hi >> (8*i)) & 0xFF) + offset;
    }
}

// scores of the row of this lane for NH heads. The nK rows that a lane reads come in groups of nR, one group at a time in registers.
template <bool is_hot, int D, int NH, bool q_shared>
static __device__ __forceinline__ void fattn_vec_hot_scores_hip(
        const char * rows, const int64_t sK, const int lK, const int (& Qi)[2][NH][8], const int * Q_shared, const float * Qd, const int * Q8, float * res) {
    constexpr int nK = D/32;
    constexpr int nR = q_shared && nK > 8 ? 8 : nK;
    constexpr int nG = nK/nR;
    constexpr int nw = is_hot ? 8 : 4;
    constexpr int nq = 2*(D/4) + D/32;

    float s[NH][nG];
#pragma unroll
    for (int g = 0; g < nG; ++g) {
        unsigned w[nR][nw];
        float    d[nR];
#pragma unroll
        for (int r = 0; r < nR; ++r) {
            d[r] = fattn_vec_hot_block_hip<nw>(rows + (g*nR + r)*sK + lK*(2 + 4*nw), w[r]);
        }
#pragma unroll
        for (int j = 0; j < NH; ++j) {
            int q[2][8];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                if constexpr (q_shared) {
                    const int * qi = Q_shared + j*nq + b*(D/4) + lK*8;
                    ggml_cuda_memcpy_1<16>(q[b],     qi);
                    ggml_cuda_memcpy_1<16>(q[b] + 4, qi + 4);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        q[b][i] = Qi[b][j][i];
                    }
                }
            }
            float t[nR];
#pragma unroll
            for (int r = 0; r < nR; ++r) {
                int acc = 0;
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    acc *= 256;
#pragma unroll
                    for (int i = 0; i < nw; ++i) {
                        if constexpr (is_hot) {
                            acc = ggml_cuda_dp4a(int(w[r][i]), q[b][i], acc);
                        } else {
                            acc = ggml_cuda_dp4a(int( w[r][i]       & 0x0F0F0F0F), q[b][i],     acc);
                            acc = ggml_cuda_dp4a(int((w[r][i] >> 4) & 0x0F0F0F0F), q[b][i + 4], acc);
                        }
                    }
                }
                if constexpr (!is_hot) {
                    acc += Q8[j];
                }
                t[r] = float(acc)*(d[r]*Qd[j]);
            }
            // bit h of the lane selects the half of the rows it keeps
#pragma unroll
            for (int h = nR/2; h > 0; h >>= 1) {
                const bool up = lK & h;
#pragma unroll
                for (int r = 0; r < h; ++r) {
                    const float keep = up ? t[r + h] : t[r];
                    const float send = up ? t[r]     : t[r + h];
                    t[r] = keep + fattn_vec_hot_shfl_xor(send, h);
                }
            }
            s[j][g] = t[0];
        }
    }
#pragma unroll
    for (int j = 0; j < NH; ++j) {
#pragma unroll
        for (int h = nG/2; h > 0; h >>= 1) {
            const bool up = lK & (h*nR);
#pragma unroll
            for (int g = 0; g < h; ++g) {
                const float keep = up ? s[j][g + h] : s[j][g];
                const float send = up ? s[j][g]     : s[j][g + h];
                s[j][g] = keep + fattn_vec_hot_shfl_xor(send, h*nR);
            }
        }
        res[j] = s[j][0];
    }
}
