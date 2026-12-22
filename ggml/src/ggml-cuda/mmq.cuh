#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-launch.cuh"

#include "convert.cuh"
#include "mmq-config.cuh"
#include "unary.cuh"

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

typedef void (*ggml_cuda_mmq_load_tiles_t)(const char * __restrict__ x, const char * __restrict__ x_gate, int * x_tile,
    const int kbx0, const int i_max, const int stride);
typedef void (*ggml_cuda_mmq_vec_dot_t)(const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00);

#include "mmq-load-tiles.cuh"
#include "mmq-vec-dot.cuh"

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, ggml_type type_dst> static __device__ __forceinline__ void ggml_cuda_mmq_write_back_dp4a(
        const float * __restrict__ sum, const int32_t * __restrict__ ids_dst, ggml_cuda_float_type_t<type_dst> * __restrict__ dst,
        const float * __restrict__ y_scale, const int stride, const int i_max, const int j_sup,
        const ggml_glu_op glu_op, const float glu_limit, const float * __restrict__ x_scale, const float * __restrict__ gate_scale) {
    GGML_UNUSED_VARS(glu_op, glu_limit, gate_scale);
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    // NVFP4 weight scale (per tensor, or of the expert of this tile), 1 without.
    const float scale = type == GGML_TYPE_NVFP4 && x_scale ? *x_scale : 1.0f;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    static_assert(I % warp_size == 0, "DP4A MMQ tile height must be a multiple of the physical warp size");

    const bool y_scale_used = type == GGML_TYPE_NVFP4 && y_scale != nullptr;

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps) {
        const int j = j0 + threadIdx.y;

        if (j >= j_sup) {
            return;
        }

#pragma unroll
        for (int i0 = 0; i0 < I; i0 += warp_size) {
            const int i = i0 + threadIdx.x;

            if (fallback && i > i_max) {
                continue;
            }

            float value = sum[(j0/nwarps) * (I/warp_size) + i0/warp_size];
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (y_scale_used) {
                    value *= y_scale[j];
                }
            } else {
                GGML_UNUSED(y_scale_used);
            }
            dst[(int64_t) ids_dst[j]*stride + i] = ggml_cuda_cast<dst_t>(value * scale);
        }
    }
}

// has_fusion: accumulators l and l + ne/2 hold the up and gate values of one output element, the GLU of the two is written.
// x_scale/gate_scale: optional NVFP4 scales of the up and gate weights (per tensor, or of the expert of this tile).
template<ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion, ggml_type type_dst>
static __device__ __forceinline__ void ggml_cuda_mmq_write_back_mma(
            const float * __restrict__ sum, const int * __restrict__ ids_dst, ggml_cuda_float_type_t<type_dst> * __restrict__ dst,
            const float * __restrict__ y_scale, const int stride, const int i_max, const int j_sup,
            const ggml_glu_op glu_op, const float glu_limit, const float * __restrict__ x_scale, const float * __restrict__ gate_scale) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;
#else
    typedef tile<16,  8, int> tile_C;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    static_assert(!has_fusion || tile_C::I == 2*GGML_CUDA_MMQ_FUSION_ROWS, "each C tile must hold one chunk of up rows and one of gate rows");

    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, prec_src1);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    const int i0 = (threadIdx.y / ntx) * (ntx*tile_C::I);

    const bool y_scale_used = type == GGML_TYPE_NVFP4 && y_scale != nullptr;

    // NVFP4: load the weight scales once, 1 without scales. Without fusion x_scale is the weight scale attached to the MUL_MAT.
    constexpr bool fused_nvfp4 = has_fusion && type == GGML_TYPE_NVFP4;
    const float scale_up   = type == GGML_TYPE_NVFP4 && x_scale ? *x_scale : 1.0f;
    const float scale_gate = fused_nvfp4 && gate_scale ? *gate_scale : 1.0f;

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < (has_fusion ? tile_C::ne/2 : tile_C::ne); ++l) {
                const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);

                if (j >= j_sup) {
                    continue;
                }

                const int i = (i0 + n*tile_C::I)/(has_fusion ? 2 : 1) + tile_C::get_i(l);

                if (fallback && i > i_max) {
                    continue;
                }

                if (has_fusion) {
                    const int sum_index = (j0/tile_C::J + n)*tile_C::ne + l;
                    float up   = sum[sum_index];
                    float gate = sum[sum_index + tile_C::ne/2];
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        if (y_scale_used) {
                            up   *= y_scale[j];
                            gate *= y_scale[j];
                        }
                        up   *= scale_up;
                        gate *= scale_gate;
                    }
                    dst[ids_dst[j]*stride + i] = ggml_cuda_cast<dst_t>(ggml_cuda_op_glu_single(glu_op, gate, up, glu_limit));
                } else {
                    float value = sum[(j0/tile_C::J + n)*tile_C::ne + l];
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        if (y_scale_used) {
                            value *= y_scale[j];
                        }
                    } else {
                        GGML_UNUSED(y_scale_used);
                    }
                    dst[(int64_t) ids_dst[j]*stride + i] = ggml_cuda_cast<dst_t>(value * scale_up);
                }
            }
        }
    }

    GGML_UNUSED_VARS(y_scale_used, glu_op, glu_limit, x_scale, gate_scale, scale_up, scale_gate);
}

// -------------------------------------------------------------------------------------------------------------------------------------

// TODO remove this struct and use ggml_cuda_mmq_sram_layout instead.
struct ggml_cuda_mmq_util_funcs {
    int              vdr;
    ggml_cuda_mmq_load_tiles_t load_tiles;
    ggml_cuda_mmq_vec_dot_t    vec_dot;
    ggml_cuda_mmq_vec_dot_t    vec_dot_cvt; // vec_dot with I2F (GGML_CUDA_MMQ_EXACT_CVT=0); = vec_dot if none

    constexpr __host__ __device__ ggml_cuda_mmq_util_funcs(
            int vdr, ggml_cuda_mmq_load_tiles_t load_tiles, ggml_cuda_mmq_vec_dot_t vec_dot,
            ggml_cuda_mmq_vec_dot_t vec_dot_cvt = nullptr) :
        vdr(vdr), load_tiles(load_tiles), vec_dot(vec_dot), vec_dot_cvt(vec_dot_cvt ? vec_dot_cvt : vec_dot) {}
};

// device code for sm 80 only: elsewhere the second vec_dot would only cost registers and code size
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ == GGML_CUDA_CC_AMPERE)
static constexpr bool ggml_cuda_mmq_exact_cvt_build = true;
#else
static constexpr bool ggml_cuda_mmq_exact_cvt_build = false;
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ == GGML_CUDA_CC_AMPERE)

// a helper rather than "cond ? f<...> : nullptr": nvcc with an MSVC host rejects that in constant evaluation
template <ggml_type type, int J, bool fallback, mmq_q8_1_ds_layout ds_layout>
static constexpr __device__ ggml_cuda_mmq_vec_dot_t ggml_cuda_mmq_vec_dot_q8_0_cvt() {
    if constexpr (ggml_cuda_mmq_exact_cvt_build) {
        return ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, ds_layout, false>;
    } else {
        return nullptr;
    }
}

// x scales of these types are an fp16 d times a small integer or power of two, so ggml_cuda_mmq_cvt_mul is exact
static constexpr __host__ __device__ bool ggml_cuda_mmq_exact_cvt_type(const ggml_type type) {
    return type == GGML_TYPE_Q1_0 || type == GGML_TYPE_Q2_0 || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q5_0 ||
        type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S ||
        type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL;
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion>
static constexpr __device__ ggml_cuda_mmq_util_funcs ggml_cuda_mmq_get_util_funcs() {
    static_assert(!has_fusion || ggml_cuda_mmq_fusion_supported(type), "no fused loader for this type");
    if (!ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).use_mma_data_layout()) {
        switch (type) {
            case GGML_TYPE_Q1_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q1_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q1_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q2_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q2_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q2_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q4_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q4_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q4_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q4_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q4_1:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q4_1_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q4_1<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q4_1_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q5_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q5_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q5_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q5_1:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q5_1_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q5_1<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_1_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q8_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q8_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q8_0<type, J, fallback, false>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_TQ1_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_TQ1_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_tq1_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_TQ2_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_TQ2_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_tq2_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
// ---------------------------------------------------------------------------------------------
            case GGML_TYPE_Q2_K:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q2_K_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q2_K<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q2_K_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q3_K:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q3_K_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q3_K<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q3_K_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q4_K:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q4_K_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q4_K<type, J, fallback, false>,
                    ggml_cuda_mmq_vec_dot_q4_K_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q5_K:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q5_K_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q5_K<type, J, fallback, false>,
                    ggml_cuda_mmq_vec_dot_q5_K_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q6_K:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q6_K_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q6_K<type, J, fallback, false>,
                    ggml_cuda_mmq_vec_dot_q6_K_q8_1_dp4a<type, J, fallback>);
// ---------------------------------------------------------------------------------------------
            case GGML_TYPE_IQ1_S:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ1_S_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq1_s<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_1_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ1_XS:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ1_XS_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq1_xs<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_1_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ1_XXS:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ1_XXS_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq1_xxs<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_1_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ1_XXXS:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ1_XXXS_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq1_xxxs<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_1_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ2_XXS:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ2_XXS_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq2_xxs<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ2_XS:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ2_XS_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq2_xs<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ2_S:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ2_S_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq2_s<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ1_M:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ1_M_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq1_m<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ3_XXS:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ3_XXS_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq3_xxs<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ3_S:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ3_S_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq3_s<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ4_XS:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ4_XS_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq4_xs<type, J, fallback, false>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ4_NL:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ4_NL_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq4_nl<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
// ---------------------------------------------------------------------------------------------
            case GGML_TYPE_MXFP4:
                return ggml_cuda_mmq_util_funcs(
                    VDR_MXFP4_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_mxfp4<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_NVFP4:
                return ggml_cuda_mmq_util_funcs(
                    VDR_NVFP4_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_nvfp4<type, J, fallback, prec_src1, false>,
                    ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_dp4a<type, J, fallback>);
            default:
                return ggml_cuda_mmq_util_funcs(1, nullptr, nullptr);
        }
    }

// ---------------------------------------------------------------------------------------------

#ifdef BLACKWELL_MMA_AVAILABLE
    switch (type) {
        case GGML_TYPE_MXFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                return ggml_cuda_mmq_util_funcs(
                    -1,
                    ggml_cuda_mmq_load_tiles_mxfp4_fp4<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_fp4_fp4_mma<type, J, fallback>);
            }
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                return ggml_cuda_mmq_util_funcs(
                    -1,
                    ggml_cuda_mmq_load_tiles_nvfp4_nvfp4<type, J, fallback, has_fusion>,
                    ggml_cuda_mmq_vec_dot_fp4_fp4_mma<type, J, fallback>);
            }
            break;
        default:
            break;
    }
#endif // BLACKWELL_MMA_AVAILABLE

// ---------------------------------------------------------------------------------------------

    switch (type) {
        case GGML_TYPE_Q1_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q1_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4, ggml_cuda_mmq_exact_cvt_build>,
                ggml_cuda_mmq_vec_dot_q8_0_cvt<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>());
        case GGML_TYPE_Q2_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q2_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4, ggml_cuda_mmq_exact_cvt_build>,
                ggml_cuda_mmq_vec_dot_q8_0_cvt<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>());
        case GGML_TYPE_Q4_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q4_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_DS4, ggml_cuda_mmq_exact_cvt_build>,
                ggml_cuda_mmq_vec_dot_q8_0_cvt<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_DS4>());
        case GGML_TYPE_Q4_1:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q4_1<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>);
        case GGML_TYPE_Q5_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q5_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4, ggml_cuda_mmq_exact_cvt_build>,
                ggml_cuda_mmq_vec_dot_q8_0_cvt<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>());
        case GGML_TYPE_Q5_1:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q5_1<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>);
        case GGML_TYPE_Q8_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q8_0<type, J, fallback, has_fusion>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4, ggml_cuda_mmq_exact_cvt_build>,
                ggml_cuda_mmq_vec_dot_q8_0_cvt<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>());
        case GGML_TYPE_TQ1_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_tq1_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_TQ2_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_tq2_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
// ---------------------------------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q2_K<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_Q3_K:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q3_K<type, J, fallback>,
#if defined(AMD_WMMA_AVAILABLE)
                ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback, prec_src1>);
#else
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
#endif // defined(AMD_WMMA_AVAILABLE)
        case GGML_TYPE_Q4_K:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q4_K<type, J, fallback, has_fusion>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>);
        case GGML_TYPE_Q5_K:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q5_K<type, J, fallback, has_fusion>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>);
        case GGML_TYPE_Q6_K:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q6_K<type, J, fallback, has_fusion>,
                ggml_cuda_mmq_vec_dot_q6_K_q8_1_mma<type, J, fallback>);
// ---------------------------------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq1_s<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>);
        case GGML_TYPE_IQ1_XS:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq1_xs<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>);
        case GGML_TYPE_IQ1_XXS:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq1_xxs<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>);
        case GGML_TYPE_IQ1_XXXS:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq1_xxxs<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>);
        case GGML_TYPE_IQ2_XXS:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq2_xxs<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4, ggml_cuda_mmq_exact_cvt_build>,
                ggml_cuda_mmq_vec_dot_q8_0_cvt<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>());
        case GGML_TYPE_IQ2_XS:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq2_xs<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_IQ2_S:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq2_s<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_IQ1_M:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq1_m<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback, prec_src1>);
        case GGML_TYPE_IQ3_XXS:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq3_xxs<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4, ggml_cuda_mmq_exact_cvt_build>,
                ggml_cuda_mmq_vec_dot_q8_0_cvt<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>());
        case GGML_TYPE_IQ3_S:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq3_s<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4, ggml_cuda_mmq_exact_cvt_build>,
                ggml_cuda_mmq_vec_dot_q8_0_cvt<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>());
        case GGML_TYPE_IQ4_XS:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq4_xs<type, J, fallback, has_fusion>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4, ggml_cuda_mmq_exact_cvt_build>,
                ggml_cuda_mmq_vec_dot_q8_0_cvt<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>());
        case GGML_TYPE_IQ4_NL:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq4_nl<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4, ggml_cuda_mmq_exact_cvt_build>,
                ggml_cuda_mmq_vec_dot_q8_0_cvt<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>());
// ---------------------------------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_mxfp4<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_NVFP4:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_nvfp4<type, J, fallback, prec_src1, has_fusion>,
                ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback, prec_src1>);
        default:
            return ggml_cuda_mmq_util_funcs(1, nullptr, nullptr);
    }
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1>
static constexpr __device__ int ggml_cuda_mmq_get_vdr() {
    return ggml_cuda_mmq_get_util_funcs<type, J, fallback, prec_src1, false>().vdr;
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion>
static constexpr __device__ ggml_cuda_mmq_load_tiles_t ggml_cuda_mmq_get_load_tiles() {
    return ggml_cuda_mmq_get_util_funcs<type, J, fallback, prec_src1, has_fusion>().load_tiles;
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1>
static constexpr __device__ ggml_cuda_mmq_vec_dot_t ggml_cuda_mmq_get_vec_dot() {
    return ggml_cuda_mmq_get_util_funcs<type, J, fallback, prec_src1, false>().vec_dot;
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1>
static constexpr __device__ ggml_cuda_mmq_vec_dot_t ggml_cuda_mmq_get_vec_dot_cvt() {
    return ggml_cuda_mmq_get_util_funcs<type, J, fallback, prec_src1, false>().vec_dot_cvt;
}

// Writes the sums of a tile to dst, a tensor of type type_dst, with the write-back of the data layout of the config.
template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion, ggml_type type_dst>
static __device__ __forceinline__ void ggml_cuda_mmq_write_back(
        const float * __restrict__ sum, const int32_t * __restrict__ ids_dst, ggml_cuda_float_type_t<type_dst> * __restrict__ dst,
        const float * __restrict__ y_scale, const int stride, const int i_max, const int j_sup,
        const ggml_glu_op glu_op, const float glu_limit, const float * __restrict__ x_scale, const float * __restrict__ gate_scale) {
    if constexpr (ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).use_mma_data_layout()) {
        ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, has_fusion, type_dst>(
            sum, ids_dst, dst, y_scale, stride, i_max, j_sup, glu_op, glu_limit, x_scale, gate_scale);
    } else {
        ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1, type_dst>(
            sum, ids_dst, dst, y_scale, stride, i_max, j_sup, glu_op, glu_limit, x_scale, gate_scale);
    }
}

// ---------------------------------------------------------------------------------------------

// cvt (GGML_CUDA_MMQ_EXACT_CVT=0): the vec_dot with I2F; same values either way, a uniform branch per call
#define MMQ_VEC_DOT(k00_)                                       \
    do {                                                        \
        if constexpr (vec_dot_cvt != vec_dot) {                 \
            if (cvt) {                                          \
                vec_dot_cvt(tile_x, tile_y, sum, (k00_));       \
            } else {                                            \
                vec_dot(tile_x, tile_y, sum, (k00_));           \
            }                                                   \
        } else {                                                \
            GGML_UNUSED(cvt);                                   \
            vec_dot(tile_x, tile_y, sum, (k00_));               \
        }                                                       \
    } while (0)

// has_fusion: x and x_gate are the up and gate weights.
// dst is a tensor of type type_dst, offset_dst is the offset of the tile in its values.
template <ggml_type type, int J, bool fallback, bool fixup, ggml_prec prec_src1, bool has_fusion>
static __device__ __forceinline__ void mul_mat_q_process_tile(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int offset_x, const int * __restrict__ y,
        const int * __restrict__ ids_dst, void * __restrict__ dst, const int64_t offset_dst, float * __restrict__ tmp_fixup,
        const float * __restrict__ y_scale, const ggml_glu_op glu_op, const float glu_limit,
        const float * __restrict__ x_scale, const float * __restrict__ gate_scale,
        const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const int tile_x_i_max, const int tile_y_j_sup, const int kb0_start, const int kb0_stop, const ggml_type type_dst, const bool cvt) {
    static_assert(!(fixup && has_fusion), "the fused gate/up path does not split K");
    static_assert(!(fallback && has_fusion), "the fused gate/up path needs nrows_x % 128 == 0");

    constexpr int              warp_size  = ggml_cuda_get_physical_warp_size();
    constexpr int              nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int              qk         = ggml_cuda_type_traits<type>::qk;
    constexpr int              I          = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr ggml_cuda_mmq_load_tiles_t load_tiles = ggml_cuda_mmq_get_load_tiles<type, J, fallback, prec_src1, has_fusion>();
    constexpr ggml_cuda_mmq_vec_dot_t    vec_dot    = ggml_cuda_mmq_get_vec_dot<type, J, fallback, prec_src1>();
    constexpr ggml_cuda_mmq_vec_dot_t    vec_dot_cvt = ggml_cuda_mmq_get_vec_dot_cvt<type, J, fallback, prec_src1>();

    extern __shared__ int data_mul_mat_q[];
    int * tile_y = data_mul_mat_q + J;
    int * tile_x = tile_y + GGML_PAD(J*MMQ_TILE_Y_K, nwarps*warp_size);

#if defined(BLACKWELL_MMA_AVAILABLE)
    // FP4 tile stores 8 blocks. src1 above Q4 uses the generic
    // Q8_1 tile layout instead of the packed FP4 tile.
    constexpr int ne_block = ((type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4) && prec_src1 == GGML_PREC_Q4) ?
        QK_FP4_MMQ : QK8_1_MMQ;
#else
    constexpr int ne_block = QK8_1_MMQ;
#endif  // defined(BLACKWELL_MMA_AVAILABLE)

    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, fallback, prec_src1);
    constexpr int blocks_per_iter = ITER_K / qk;

    float sum[J*I / (nwarps*warp_size)] = {0.0f};

    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);

    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        load_tiles(x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);
        {
            const int * by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                tile_y[l] = by0[l];
            }
        }

        __syncthreads();

        MMQ_VEC_DOT(0);

        __syncthreads();

        {
            const int * by0 = y + ncols_y * ((kb0 * qk / ne_block) * sz + sz);
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                tile_y[l] = by0[l];
            }
        }

        __syncthreads();

        MMQ_VEC_DOT(MMQ_TILE_NE_K);

        __syncthreads();
    }

    if (fixup) {
        ggml_cuda_mmq_write_back<type, J, fallback, prec_src1, has_fusion, GGML_TYPE_F32>(
            sum, ids_dst, tmp_fixup + blockIdx.x*(J*I), y_scale, I, I, J, glu_op, glu_limit, x_scale, gate_scale);
        return;
    }

    // The type of dst is a runtime value: as a template parameter it would double the number of compiled MMQ kernels.
    switch (type_dst) {
        case GGML_TYPE_F32:
            ggml_cuda_mmq_write_back<type, J, fallback, prec_src1, has_fusion, GGML_TYPE_F32>(
                sum, ids_dst, (float *) dst + offset_dst, y_scale, stride_col_dst, tile_x_i_max, tile_y_j_sup,
                glu_op, glu_limit, x_scale, gate_scale);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mmq_write_back<type, J, fallback, prec_src1, has_fusion, GGML_TYPE_BF16>(
                sum, ids_dst, (nv_bfloat16 *) dst + offset_dst, y_scale, stride_col_dst, tile_x_i_max, tile_y_j_sup,
                glu_op, glu_limit, x_scale, gate_scale);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }
}


// Output tile index t -> tile indices it, wt, zt, jt.
enum mmq_iter_order {
    MMQ_ITER_ORDER_IWZJ = 0,
    MMQ_ITER_ORDER_JIWZ = 1,
};

template <mmq_iter_order iter_order>
static __device__ __forceinline__ void mmq_get_tile_indices(
        const int t, const uint3 ntj, const uint3 nchannels_y, const uint3 nsamples_y, const uint3 ntizw, int & it, int & wt, int & zt, int & jt) {
    uint2 tmp2;
    if constexpr (iter_order == MMQ_ITER_ORDER_JIWZ) {
        tmp2 = fast_div_modulo(t, ntizw);
        jt   = tmp2.x;
        tmp2 = fast_div_modulo(tmp2.y, nchannels_y);
    } else {
        static_assert(iter_order == MMQ_ITER_ORDER_IWZJ, "unsupported iteration order");
        tmp2 = fast_div_modulo(t, ntj);
        jt   = tmp2.y;
        tmp2 = fast_div_modulo(tmp2.x, nchannels_y);
    }
    zt   = tmp2.y;
    tmp2 = fast_div_modulo(tmp2.x, nsamples_y);
    wt   = tmp2.y;
    it   = tmp2.x;
}

// The mul_mat_q kernel implements "stream-k" work partitioning as described in https://arxiv.org/abs/2301.03598
// force_tiling lets the host use the native tiled path for configs that normally use Stream-K.

// occ_mult > 1: the same kernel with a register budget for occ_mult times the configured occupancy, see ggml_cuda_mmq_moe_occ_on.
template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion, bool force_tiling = false, mmq_iter_order iter_order = MMQ_ITER_ORDER_IWZJ,
    int occ_mult = 1>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1), occ_mult*ggml_cuda_mmq_get_occupancy(type, J, fallback, prec_src1))
static __global__ void mul_mat_q(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, void * __restrict__ dst, float * __restrict__ tmp_fixup,
        const float * __restrict__ y_scale, const ggml_glu_op glu_op, const float glu_limit,
        const float * __restrict__ x_scale, const float * __restrict__ gate_scale,
        const bool cvt,
        const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst, const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const uint3 channel_ratio, const uint3 nchannels_y, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const uint3 nsamples_y, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const uint3 ntj, const uint3 ntizw, const ggml_type type_dst) {

#ifdef TURING_MMA_AVAILABLE
    constexpr bool fusion_available = true;
#else
    constexpr bool fusion_available = false;
#endif // TURING_MMA_AVAILABLE
#ifdef BLACKWELL_MMA_AVAILABLE
    constexpr bool native_fp4_available = true;
#else
    constexpr bool native_fp4_available = false;
#endif // BLACKWELL_MMA_AVAILABLE

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    constexpr bool jiwz_available = true;
#else
    constexpr bool jiwz_available = false;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_GB10
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr bool occ_mult_available = true;
#else
    constexpr bool occ_mult_available = false;
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

    // Skip unused template specializations for faster compilation (the host only uses 4-bit src1 with native FP4
    // and the JIWZ order on GB10):
    if (ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).type == GGML_TYPE_COUNT ||
            (has_fusion && (!fusion_available || (prec_src1 == GGML_PREC_Q4 && !native_fp4_available))) ||
            (iter_order == MMQ_ITER_ORDER_JIWZ && !jiwz_available) ||
            (occ_mult > 1 && !occ_mult_available)) {
        NO_DEVICE_CODE;
        return;
    }

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int qk        = ggml_cuda_type_traits<type>::qk;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);

    const uint32_t nti = (nrows_x + I - 1) / I; // Number of tiles in I direction

    // Initialize the ids for writing back data with just the index.
    // For regular matrix multiplications this is never changed.
    // For MoE the correct indices are loaded from ids_dst.
    extern __shared__ int ids_dst_shared[]; // Stored at beginning of shared memory.
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
        const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

        if (j0 + nwarps*warp_size > J && j >= J) {
            break;
        }

        ids_dst_shared[j] = j;
    }
    __syncthreads();

    // The fused kernel needs the whole K range of a tile in one block, so it always uses tiling.
    if constexpr (has_fusion || force_tiling || !ggml_cuda_mmq_get_stream_k(type, J, fallback, prec_src1)) {
        // The fused kernel writes the GLU of I/2 up rows and I/2 gate rows per tile.
        constexpr int I_dst = has_fusion ? I/2 : I;

        const uint2 tmp2 = fast_div_modulo(blockIdx.z, nchannels_y);
        const int wt = tmp2.x;
        int       zt = tmp2.y;
#if defined(GGML_USE_HIP)
        // Row tiles innermost for MoE, see launch_mul_mat_q.
        const int jt = ids_dst ? blockIdx.y : blockIdx.x;
        const int it = ids_dst ? blockIdx.x : blockIdx.y;
#else
        const int jt = blockIdx.x;
        const int it = blockIdx.y;
#endif // defined(GGML_USE_HIP)

        // Defaults for regular matrix multiplication:
        int col_low        = jt*J;
        int col_high       = min(col_low + J, ncols_dst);
        int offset_y       = wt*stride_sample_y   + zt*stride_channel_y;
        int offset_y_scale = wt*nchannels_y.z*ncols_y + zt*ncols_y;
        int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst;

        if (ids_dst) {
            const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
            zt       = tsj.expert;
            col_low  = tsj.col_low;
            col_high = tsj.col_high;

            offset_y       = 0;
            offset_y_scale = 0;
            offset_dst     = 0;

            if (col_low == col_high) {
                return;
            }

            // __syncthreads(); // There is no previous tile that could cause a race condition.
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
                const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

                if (j0 + nwarps*warp_size > J && j >= J) {
                    break;
                }

                ids_dst_shared[j] = ids_dst[col_low + j];
            }
            __syncthreads();
        }

        offset_y       += col_low * (sizeof(block_q8_1_mmq)/sizeof(int));
        offset_y_scale += col_low;
        offset_dst     += it*I_dst;

        const float * y_scale_tile = type == GGML_TYPE_NVFP4 && y_scale ? y_scale + offset_y_scale : nullptr;

        const int tile_x_i_max = nrows_x - it*I_dst - 1;

        const int offset_x = fastdiv(wt, sample_ratio)*stride_sample_x + fastdiv(zt, channel_ratio)*stride_channel_x + it*I_dst*stride_row_x;

        // With ids the NVFP4 weight scales are per expert.
        const float * x_scale_tile    = x_scale    && ids_dst ? x_scale    + zt : x_scale;
        const float * gate_scale_tile = gate_scale && ids_dst ? gate_scale + zt : gate_scale;

        constexpr bool fixup = false;
        mul_mat_q_process_tile<type, J, fallback, fixup, prec_src1, has_fusion>
            (x, x_gate, offset_x, y + offset_y, ids_dst_shared, dst, offset_dst, tmp_fixup, y_scale_tile,
             glu_op, glu_limit, x_scale_tile, gate_scale_tile, stride_row_x, ncols_y, stride_col_dst,
             tile_x_i_max, col_high - col_low, 0, blocks_per_ne00.z, type_dst, cvt);
        return;
    }

    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, fallback, prec_src1);
    constexpr int blocks_per_iter = ITER_K / qk;

    // kbc == k block continuous, current index in continuous ijk space.
    int kbc      = int64_t(blockIdx.x)    *(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;
    int kbc_stop = int64_t(blockIdx.x + 1)*(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;

    kbc      -= fastmodulo(kbc,      blocks_per_ne00) % blocks_per_iter;
    kbc_stop -= fastmodulo(kbc_stop, blocks_per_ne00) % blocks_per_iter;

    // kb0 == k index when doing the matrix multiplication for an output tile.
    int kb0_start = fastmodulo(kbc, blocks_per_ne00);
    int kb0_stop  = min(blocks_per_ne00.z, uint32_t(kb0_start + kbc_stop - kbc));
    while (kbc < kbc_stop && kb0_stop == int(blocks_per_ne00.z)) {
        int it, wt, zt, jt;
        mmq_get_tile_indices<iter_order>(fastdiv(kbc, blocks_per_ne00), ntj, nchannels_y, nsamples_y, ntizw, it, wt, zt, jt);

        // Defaults for regular matrix multiplication:
        int col_low        = jt*J;
        int col_high       = min(col_low + J, ncols_dst);
        int offset_y       = wt*stride_sample_y   + zt*stride_channel_y;
        int offset_y_scale = wt*nchannels_y.z*ncols_y + zt*ncols_y;
        int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst;

        if (ids_dst) {
            const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
            zt       = tsj.expert;
            col_low  = tsj.col_low;
            col_high = tsj.col_high;

            offset_y       = 0;
            offset_y_scale = 0;
            offset_dst     = 0;

            if (col_low == col_high) {
                kbc += blocks_per_ne00.z;
                kbc -= fastmodulo(kbc, blocks_per_ne00);

                kb0_start = 0;
                kb0_stop  = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));

                continue;
            }

            __syncthreads();
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
                const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

                if (j0 + nwarps*warp_size > J && j >= J) {
                    break;
                }

                ids_dst_shared[j] = ids_dst[col_low + j];
            }
            __syncthreads();
        }

        offset_y       += col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
        offset_y_scale += col_low;
        offset_dst     += it*I;

        const float * y_scale_tile = type == GGML_TYPE_NVFP4 && y_scale ? y_scale + offset_y_scale : nullptr;

        const int tile_x_i_max = nrows_x - it*I - 1;

        const int offset_x = fastdiv(wt, sample_ratio)*stride_sample_x + fastdiv(zt, channel_ratio)*stride_channel_x + it*I*stride_row_x;

        const float * x_scale_tile = x_scale && ids_dst ? x_scale + zt : x_scale;

        constexpr bool fixup = false; // All but (potentially) the last iterations write their data to dst rather than the fixup buffer.
        mul_mat_q_process_tile<type, J, fallback, fixup, prec_src1, false>
            (x, x_gate, offset_x, y + offset_y, ids_dst_shared, dst, offset_dst, tmp_fixup, y_scale_tile,
             glu_op, glu_limit, x_scale_tile, gate_scale, stride_row_x, ncols_y, stride_col_dst,
             tile_x_i_max, col_high - col_low, kb0_start, kb0_stop, type_dst, cvt);

        kbc += blocks_per_ne00.z;
        kbc -= fastmodulo(kbc, blocks_per_ne00);

        kb0_start = 0;
        kb0_stop  = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));
    }

    if (kbc >= kbc_stop) {
        return;
    }

    int it, wt, zt, jt;
    mmq_get_tile_indices<iter_order>(fastdiv(kbc, blocks_per_ne00), ntj, nchannels_y, nsamples_y, ntizw, it, wt, zt, jt);

    // Defaults for regular matrix multiplication:
    int col_low        = jt*J;
    int col_high       = min(col_low + J, ncols_dst);
    int offset_y       = wt*stride_sample_y   + zt*stride_channel_y;
    int offset_y_scale = wt*nchannels_y.z*ncols_y + zt*ncols_y;
    int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst;

    if (ids_dst) {
        const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
        zt       = tsj.expert;
        col_low  = tsj.col_low;
        col_high = tsj.col_high;

        offset_y       = 0;
        offset_y_scale = 0;
        offset_dst     = 0;

        if (col_low == col_high) {
            return;
        }

        // The memory layout for the fixup buffer is always contiguous, therefore reset ids:
        __syncthreads();
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
            const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

            if (j0 + nwarps*warp_size > J && j >= J) {
                break;
            }

            ids_dst_shared[j] = j;
        }
        __syncthreads();
    }

    offset_y       += col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
    offset_y_scale += col_low;
    offset_dst     += it*I;

    const float * y_scale_tile = type == GGML_TYPE_NVFP4 && y_scale ? y_scale + offset_y_scale : nullptr;

    const int tile_x_i_max = nrows_x - it*I - 1;

    const int offset_x = fastdiv(wt, sample_ratio)*stride_sample_x + fastdiv(zt, channel_ratio)*stride_channel_x + it*I*stride_row_x;

    const float * x_scale_tile = x_scale && ids_dst ? x_scale + zt : x_scale;

    constexpr bool fixup = true; // Last index writes its data to fixup buffer to avoid data races with other blocks.
    mul_mat_q_process_tile<type, J, fallback, fixup, prec_src1, false>
        (x, x_gate, offset_x, y + offset_y, ids_dst_shared, dst, offset_dst, tmp_fixup, y_scale_tile,
         glu_op, glu_limit, x_scale_tile, gate_scale, stride_row_x, ncols_y, stride_col_dst,
         tile_x_i_max, col_high - col_low, kb0_start, kb0_stop, type_dst, cvt);
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1>
static constexpr __device__ int mul_mat_q_stream_k_fixup_nthreads() {
#ifdef GCN
    // With NVIDIA warp32, the half-sized fixup launch has nthreads/64 warps.
    // GCN wave64 needs the full MMQ thread count to keep the same nthreads/64 wavefronts.
    return ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1);
#else
    return ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / 2;
#endif // GCN
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, ggml_type type_dst>
__launch_bounds__((mul_mat_q_stream_k_fixup_nthreads<type, J, fallback, prec_src1>()), 1)
static __global__ void mul_mat_q_stream_k_fixup(
        const int32_t * __restrict__ ids_dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, ggml_cuda_float_type_t<type_dst> * __restrict__ dst,
        float * __restrict__ tmp_last_tile, const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst,
        const int stride_col_dst, const uint3 nchannels_y, const int stride_channel_dst, const uint3 nsamples_y,
        const int stride_sample_dst, const uint3 ntj, const uint3 ntizw) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps          = mul_mat_q_stream_k_fixup_nthreads<type, J, fallback, prec_src1>() / warp_size;
    constexpr int I               = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr int qk              = ggml_cuda_type_traits<type>::qk;
    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, fallback, prec_src1);
    constexpr int blocks_per_iter = ITER_K / qk;

    float sum[J / nwarps] = {0.0f};
    const int i = blockIdx.y*warp_size + threadIdx.x;

    const int nti = (nrows_x + I - 1) / I;

    const int bidx0 = blockIdx.x;

    // kbc == k block continuous, current index in continuous ijk space.
    int kbc0      = int64_t(blockIdx.x)    *(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;
    int kbc0_stop = int64_t(blockIdx.x + 1)*(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;

    kbc0      -= fastmodulo(kbc0,      blocks_per_ne00) % blocks_per_iter;
    kbc0_stop -= fastmodulo(kbc0_stop, blocks_per_ne00) % blocks_per_iter;

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = fastmodulo(kbc0, blocks_per_ne00) == 0;
    const bool did_not_write_last      = fastdiv(kbc0, blocks_per_ne00) == fastdiv(kbc0_stop, blocks_per_ne00) && fastmodulo(kbc0_stop, blocks_per_ne00) != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    bool any_fixup = false;

    // Iterate over previous blocks and sum up partial sums written to fixup buffer.
    // All CUDA blocks that get here must have a previous block that needs a fixup.
    int bidx = bidx0 - 1;
    int kbc_stop = kbc0;
    while(true) {
        int kbc = int64_t(bidx)*(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;
        kbc -= fastmodulo(kbc, blocks_per_ne00) % blocks_per_iter;

        if (kbc == kbc_stop) { // Did not have any data.
            bidx--;
            kbc_stop = kbc;
            continue;
        }

        any_fixup = true;


#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            sum[j0/nwarps] += tmp_last_tile[bidx*(J*I) + j*I + i];
        }

        // If this block started in a previous tile we are done and don't need to combine additional partial results.
        if (fastmodulo(kbc, blocks_per_ne00) == 0 || fastdiv(kbc, blocks_per_ne00) < fastdiv(kbc0, blocks_per_ne00)) {
            break;
        }
        bidx--;
        kbc_stop = kbc;
    }

    if (!any_fixup) {
        return;
    }

    // Only GB10 with J == 128 selects the tile order at runtime.
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    constexpr bool jiwz_available = J == 128;
#else
    constexpr bool jiwz_available = false;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_GB10

    int it, wt, zt, jt;
    if (jiwz_available && ntizw.z != 0) {
        mmq_get_tile_indices<MMQ_ITER_ORDER_JIWZ>(fastdiv(kbc0, blocks_per_ne00), ntj, nchannels_y, nsamples_y, ntizw, it, wt, zt, jt);
    } else {
        mmq_get_tile_indices<MMQ_ITER_ORDER_IWZJ>(fastdiv(kbc0, blocks_per_ne00), ntj, nchannels_y, nsamples_y, ntizw, it, wt, zt, jt);
    }

    if (!ids_dst) {
        const int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst + it*I;
        dst += offset_dst;

        const int i_max = nrows_x   - it*I - 1;
        const int j_sup = ncols_dst - jt*J;
        if (fallback && i > i_max) {
            return;
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            if (j >= j_sup) {
                return;
            }

            // dst holds the partial sum of this block in the type of dst: a BF16 dst rounds it before the other partial sums are added.
            dst[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[j*stride_col_dst + i]) + sum[j0/nwarps]);
        }
        return;
    }

    __shared__ int ids_dst_shared[J];
    const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
    zt                 = tsj.expert;
    const int col_low  = tsj.col_low;
    const int col_high = tsj.col_high;
    const int j_sup    = col_high - col_low;

    if (j_sup <= 0) {
        return;
    }

    for (int j = threadIdx.y*warp_size + threadIdx.x; j < J; j += nwarps*warp_size) {
        ids_dst_shared[j] = ids_dst[col_low + j];
    }
    __syncthreads();

    const int offset_dst = it*I;
    dst += offset_dst;

    const int i_max = nrows_x  - it*I - 1;
    if (fallback && i > i_max) {
        return;
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps) {
        const int j = j0 + threadIdx.y;

        if (j >= j_sup) {
            return;
        }

        dst[ids_dst_shared[j]*stride_col_dst + i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[ids_dst_shared[j]*stride_col_dst + i]) + sum[j0/nwarps]);
    }
}

// GGML_CUDA_MMQ_FIXUP_FAST=1: opt-in stream-K fixup with the same FP32 summation order as mul_mat_q_stream_k_fixup.
// Differences: out-of-range rows/columns exit before tmp_last_tile is read, one block per tile when there are fewer
// tiles than stream-K blocks, J split into chunks over blockIdx.z (fewer registers, more blocks), PDL launch.
inline bool ggml_cuda_mmq_fixup_fast_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("GGML_CUDA_MMQ_FIXUP_FAST");
        const bool on = v != nullptr && std::strcmp(v, "1") == 0;
        if (on) {
            GGML_LOG_INFO("%s: GGML_CUDA_MMQ_FIXUP_FAST=1, per-tile J-chunked stream-K MMQ fixup enabled\n", __func__);
        }
        return on;
    }();
    return enabled;
}

static constexpr __host__ __device__ int mul_mat_q_stream_k_fixup_j_chunk(const int J, const int nwarps_fixup, const bool is_gcn) {
    if (is_gcn) {
        return J;
    }
    if (J >= 32 && J % 16 == 0 && 16 % nwarps_fixup == 0) {
        return 16;
    }
    if (J >= 16 && J % 8 == 0 && 8 % nwarps_fixup == 0) {
        return 8;
    }
    return J;
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1>
__launch_bounds__((mul_mat_q_stream_k_fixup_nthreads<type, J, fallback, prec_src1>()), 2)
static __global__ void mul_mat_q_stream_k_fixup_fast(
        const int32_t * ids_dst_ptr, const ggml_cuda_mm_id_tile_spec * tile_spec_ptr, float * dst_ptr,
        const float * tmp_last_tile_ptr, const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst,
        const int stride_col_dst, const uint3 nchannels_y, const int stride_channel_dst, const uint3 nsamples_y,
        const int stride_sample_dst, const uint3 ntj, const uint3 ntizw, const int nblocks_sk) {
    const int32_t * GGML_CUDA_RESTRICT                   ids_dst       = ids_dst_ptr;
    const ggml_cuda_mm_id_tile_spec * GGML_CUDA_RESTRICT tile_spec     = tile_spec_ptr;
    float * GGML_CUDA_RESTRICT                           dst           = dst_ptr;
    const float * GGML_CUDA_RESTRICT                     tmp_last_tile = tmp_last_tile_ptr;

    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps          = mul_mat_q_stream_k_fixup_nthreads<type, J, fallback, prec_src1>() / warp_size;
    constexpr int I               = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr int qk              = ggml_cuda_type_traits<type>::qk;
    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, fallback, prec_src1);
    constexpr int blocks_per_iter = ITER_K / qk;
#ifdef GCN
    constexpr bool is_gcn_device = true;
#else
    constexpr bool is_gcn_device = false;
#endif // GCN
    constexpr int J_CHUNK = mul_mat_q_stream_k_fixup_j_chunk(J, nwarps, is_gcn_device);

    const int i           = blockIdx.y*warp_size + threadIdx.x;
    const int j_chunk_beg = blockIdx.z*J_CHUNK;
    const int nti         = (nrows_x + I - 1) / I;
    const int64_t total_kbc = int64_t(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z);

    const bool per_tile = gridDim.x < (unsigned) nblocks_sk;
    int bidx0;
    int kbc0;
    int tile_idx;

    if (per_tile) {
        // gridDim.x == number of tiles < nblocks_sk: block bidx0 is the last stream-K block that worked on the tile.
        // The tile needs a fixup if and only if that block did not start at the beginning of the tile.
        tile_idx = blockIdx.x;
        bidx0    = (int) ((int64_t(tile_idx + 1)*nblocks_sk - 1) / gridDim.x);
        kbc0     = (int) (int64_t(bidx0)*total_kbc / nblocks_sk);
        kbc0    -= fastmodulo(kbc0, blocks_per_ne00) % blocks_per_iter;
        if (kbc0 <= tile_idx*(int) blocks_per_ne00.z) {
            return;
        }
    } else {
        bidx0 = blockIdx.x;
        kbc0  = (int) (int64_t(bidx0)*total_kbc / nblocks_sk);
        int kbc0_stop = (int) (int64_t(bidx0 + 1)*total_kbc / nblocks_sk);

        kbc0      -= fastmodulo(kbc0,      blocks_per_ne00) % blocks_per_iter;
        kbc0_stop -= fastmodulo(kbc0_stop, blocks_per_ne00) % blocks_per_iter;

        const bool did_not_have_any_data   = kbc0 == kbc0_stop;
        const bool wrote_beginning_of_tile = fastmodulo(kbc0, blocks_per_ne00) == 0;
        const bool did_not_write_last      = fastdiv(kbc0, blocks_per_ne00) == fastdiv(kbc0_stop, blocks_per_ne00) && fastmodulo(kbc0_stop, blocks_per_ne00) != 0;
        if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
            return;
        }
        tile_idx = fastdiv(kbc0, blocks_per_ne00);
    }

    // Only GB10 with J == 128 selects the tile order at runtime.
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    constexpr bool jiwz_available = J == 128;
#else
    constexpr bool jiwz_available = false;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_GB10

    int it, wt, zt, jt;
    if (jiwz_available && ntizw.z != 0) {
        mmq_get_tile_indices<MMQ_ITER_ORDER_JIWZ>(tile_idx, ntj, nchannels_y, nsamples_y, ntizw, it, wt, zt, jt);
    } else {
        mmq_get_tile_indices<MMQ_ITER_ORDER_IWZJ>(tile_idx, ntj, nchannels_y, nsamples_y, ntizw, it, wt, zt, jt);
    }

    // Out-of-range rows and columns exit before tmp_last_tile is read.
    // With ids_dst only block-uniform exits may come before the __syncthreads() below.
    const int i_max = nrows_x - it*I - 1;
    if (fallback && (ids_dst ? (int) (blockIdx.y*warp_size) > i_max : i > i_max)) {
        return;
    }

    int j_sup = 0;
    if (!ids_dst) {
        j_sup = ncols_dst - jt*J;
        if (j_chunk_beg >= j_sup) {
            return;
        }
    }

    __shared__ int ids_dst_shared[J_CHUNK];

    ggml_cuda_pdl_sync();

    if (ids_dst) {
        const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
        zt                 = tsj.expert;
        const int col_low  = tsj.col_low;
        const int col_high = tsj.col_high;
        j_sup              = col_high - col_low;
        if (j_chunk_beg >= j_sup) {
            return;
        }
        for (int jj = threadIdx.y*warp_size + threadIdx.x; jj < J_CHUNK; jj += nwarps*warp_size) {
            ids_dst_shared[jj] = ids_dst[col_low + j_chunk_beg + jj];
        }
        __syncthreads();
        if (fallback && i > i_max) {
            return;
        }
    }

    float sum[J_CHUNK / nwarps] = {0.0f};
    bool any_fixup = false;

    // Same downward block order as mul_mat_q_stream_k_fixup, so the FP32 sums are bit-identical.
    int bidx     = bidx0 - 1;
    int kbc_stop = kbc0;
    while (true) {
        int kbc = (int) (int64_t(bidx)*total_kbc / nblocks_sk);
        kbc -= fastmodulo(kbc, blocks_per_ne00) % blocks_per_iter;

        if (kbc == kbc_stop) { // Did not have any data.
            bidx--;
            kbc_stop = kbc;
            continue;
        }

        any_fixup = true;

#pragma unroll
        for (int jj0 = 0; jj0 < J_CHUNK; jj0 += nwarps) {
            const int j = j_chunk_beg + jj0 + threadIdx.y;

            sum[jj0/nwarps] += tmp_last_tile[bidx*(J*I) + j*I + i];
        }

        // If this block started in a previous tile we are done and don't need to combine additional partial results.
        if (fastmodulo(kbc, blocks_per_ne00) == 0 || fastdiv(kbc, blocks_per_ne00) < (uint32_t) tile_idx) {
            break;
        }
        bidx--;
        kbc_stop = kbc;
    }

    if (!any_fixup) {
        return;
    }

    if (!ids_dst) {
        const int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst + it*I;
        dst += offset_dst;

#pragma unroll
        for (int jj0 = 0; jj0 < J_CHUNK; jj0 += nwarps) {
            const int j = j_chunk_beg + jj0 + threadIdx.y;

            if (j >= j_sup) {
                return;
            }

            dst[j*stride_col_dst + i] += sum[jj0/nwarps];
        }
        return;
    }

    dst += it*I;

#pragma unroll
    for (int jj0 = 0; jj0 < J_CHUNK; jj0 += nwarps) {
        const int jj = jj0 + threadIdx.y;

        if (j_chunk_beg + jj >= j_sup) {
            return;
        }

        dst[ids_dst_shared[jj]*stride_col_dst + i] += sum[jj0/nwarps];
    }
}

// GGML_CUDA_MMQ_EXACT_CVT=0 disables it. Only cc 8.0: on sm 12.x the integer adds share the FP32 lanes and it measured 1-5% slower.
static bool ggml_cuda_mmq_exact_cvt_on(const int cc) {
    static const bool env_on = [] {
        const char * e = getenv("GGML_CUDA_MMQ_EXACT_CVT");
        return e == nullptr || *e == '\0' || atoi(e) != 0;
    }();
    const bool on = env_on && GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_AMPERE;
    if (on) {
        static const bool logged = [] {
            GGML_LOG_INFO("ggml_cuda: MMQ exact int-to-float product on (GGML_CUDA_MMQ_EXACT_CVT=0 disables)\n");
            return true;
        }();
        GGML_UNUSED(logged);
    }
    return on;
}

// MoE (MUL_MAT_ID) prefill: with the usual 8-48 tokens per expert the tiles are narrow (J <= 48), so each tile does
// little MMA work per weight byte it loads. One 256-thread block per SM leaves the SM idle while a tile loads.
// The kernel with twice the occupancy (register budget halved) overlaps the loads of one block with the MMA of another.
// NVIDIA cc >= 8.0 only, if two blocks fit the shared memory of an SM. GGML_CUDA_MMQ_MOE_OCC=0 disables it.
static bool ggml_cuda_mmq_moe_occ_on(const int cc, const ggml_cuda_mmq_config & config, const size_t nbytes_shared, const size_t smpbo) {
    static const bool env_on = [] {
        const char * e = getenv("GGML_CUDA_MMQ_MOE_OCC");
        return e == nullptr || *e == '\0' || atoi(e) != 0;
    }();
    // smpbo + 1 KiB is the shared memory of an SM on cc 8.6/8.9/12.x, each block also reserves 1 KiB.
    const bool on = env_on && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE &&
        ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE && config.occupancy == 1 &&
        2*(nbytes_shared + 1024) <= smpbo + 1024;
    if (on) {
        static const bool logged = [] {
            GGML_LOG_INFO("ggml_cuda: MMQ MoE tiles at 2 blocks per SM (GGML_CUDA_MMQ_MOE_OCC=0 disables)\n");
            return true;
        }();
        GGML_UNUSED(logged);
    }
    return on;
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion>
static void launch_mul_mat_q_impl(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const int warp_size = ggml_cuda_info().devices[id].warp_size;

    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
    GGML_ASSERT(config.nthreads % warp_size == 0);
    const int nwarps = config.nthreads / warp_size;
    const int nbytes_shared = mmq_get_nbytes_shared(config, cc);

    const dim3 block_dims(warp_size, nwarps, 1);

    const bool cvt = ggml_cuda_mmq_exact_cvt_build && ggml_cuda_mmq_exact_cvt_type(type) && config.use_mma_data_layout(cc) &&
        !ggml_cuda_mmq_exact_cvt_on(cc);

    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback, prec_src1, has_fusion>), nbytes_shared);

    const int I_dst = has_fusion ? config.I/2 : config.I; // Rows of dst per tile, see mul_mat_q.
    const int nti   = (args.nrows_x + I_dst - 1) / I_dst;
    const int ntzw  = args.nchannels_y * args.nsamples_y;
#if defined(GGML_USE_HIP)
    // For MoE the column tiles are tied to experts, so the column-innermost order does not improve the reuse of x in L2.
    // It also groups blocks with very different runtimes which schedules poorly on AMD GPUs, see #31599.
    // Therefore the row tiles are innermost for MoE. The column-innermost order is kept for dense multiplication.
    const bool rows_innermost = args.ids_dst != nullptr;
#else
    constexpr bool rows_innermost = false;
#endif // defined(GGML_USE_HIP)
    const dim3 block_nums_xy_tiling = rows_innermost ? dim3(nti, args.ntj, ntzw) : dim3(args.ntj, nti, ntzw);

    GGML_ASSERT(args.ids_dst || args.nchannels_y % args.nchannels_x == 0);
    GGML_ASSERT(                args.nsamples_y  % args.nsamples_x  == 0);
    const int channel_ratio = args.ids_dst ? 1 : args.nchannels_y / args.nchannels_x;
    const int sample_ratio  =                    args.nsamples_y  / args.nsamples_x;

    const uint3 blocks_per_ne00_fd = init_fastdiv_values(args.ncols_x / ggml_cuda_type_traits<type>::qk);
    const uint3 ntj_fd             = init_fastdiv_values(args.ntj);
    const uint3 nchannels_y_fd     = init_fastdiv_values(args.nchannels_y);
    const uint3 nsamples_y_fd      = init_fastdiv_values(args.nsamples_y);
    const uint3 channel_ratio_fd   = init_fastdiv_values(channel_ratio);
    const uint3 sample_ratio_fd    = init_fastdiv_values(sample_ratio);

    if (has_fusion || !config.stream_k) {
        GGML_ASSERT((rows_innermost ? args.ntj : nti) <= 65535); // gridDim.y limit
        mul_mat_q<type, J, fallback, prec_src1, has_fusion><<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>
            (args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec, args.dst, nullptr,
             args.y_scale, args.fusion.glu_op, args.fusion.glu_limit, (const float *) args.fusion.x_scale, (const float *) args.fusion.gate_scale,
             cvt,
             blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst,
             channel_ratio_fd, nchannels_y_fd, args.stride_channel_x, args.stride_channel_y, args.stride_channel_dst,
             sample_ratio_fd, nsamples_y_fd, args.stride_sample_x, args.stride_sample_y, args.stride_sample_dst,
             ntj_fd, make_uint3(0, 0, 0), args.type_dst);
        return;
    }

    // Stream-K adds scheduling and fixup overhead when regular tiling already provides enough parallel work.
    const int ntiles_dst = args.ntj * nti * ntzw;
    const int64_t tiles_nwaves = (ntiles_dst + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = int64_t(100) * ntiles_dst / (nsm*tiles_nwaves);
    // GCN and CDNA configs run several blocks per CU, so stream-k uses one block per occupancy slot.
    const bool multi_block_cu = GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    const int stream_k_blocks = multi_block_cu ? nsm * config.occupancy : nsm;
    // Empty tiles in the per-column layout can cause poor load balancing with Stream-K.
    const bool tiles_by_col = args.ids_dst && ggml_cuda_mm_ids_tiles_by_col(args.nchannels_x, args.ncols_dst, J);

    const int k_chunks = (args.ncols_x + config.K_vram - 1) / config.K_vram;
#ifdef GGML_USE_HIP
    // Use tiling when Stream-K is unlikely to improve performance:
    // Prefer tiling after one full wave for per-column tiles and two waves for other layouts.
    // With few K chunks per tile, the extra parallelism of Stream-K is not needed.
    const bool force_tiling = multi_block_cu &&
        ((tiles_by_col && ntiles_dst >= stream_k_blocks) ||
         tiles_efficiency_percent >= 90 || ntiles_dst >= 2*stream_k_blocks ||
         k_chunks <= config.occupancy * tiles_nwaves);

    if (force_tiling && block_nums_xy_tiling.y <= 65535) {
        CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback, prec_src1, has_fusion, true>), nbytes_shared);
        mul_mat_q<type, J, fallback, prec_src1, has_fusion, true><<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>
            (args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec, args.dst, nullptr,
             args.y_scale, args.fusion.glu_op, args.fusion.glu_limit, (const float *) args.fusion.x_scale, (const float *) args.fusion.gate_scale,
             cvt,
             blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst,
             channel_ratio_fd, nchannels_y_fd, args.stride_channel_x, args.stride_channel_y, args.stride_channel_dst,
             sample_ratio_fd, nsamples_y_fd, args.stride_sample_x, args.stride_sample_y, args.stride_sample_dst,
             ntj_fd, make_uint3(0, 0, 0), args.type_dst);
        return;
    }
#endif // GGML_USE_HIP

    GGML_ASSERT(ntiles_dst * blocks_per_ne00_fd.z < (1 << 30)); // Assert that variable kbc will not overflow.

    // MoE tiles at twice the occupancy, see ggml_cuda_mmq_moe_occ_on. The tiles and the work split are unchanged, only the block count per SM.
    constexpr bool moe_occ_compiled = !has_fusion && !fallback && J >= 16 && J <= 48;
    const bool moe_occ = moe_occ_compiled && args.ids_dst &&
        ggml_cuda_mmq_moe_occ_on(cc, config, nbytes_shared, ggml_cuda_info().devices[id].smpbo);
    const int nsm_k = moe_occ ? 2*nsm : nsm;
    const int64_t tiles_nwaves_k = (ntiles_dst + nsm_k - 1) / nsm_k;
    const int64_t tiles_efficiency_percent_k = moe_occ ? int64_t(100) * ntiles_dst / (nsm_k*tiles_nwaves_k) : tiles_efficiency_percent;

    const int nwork = ntiles_dst * k_chunks; // Maximum number of CUDA blocks that can do useful work.
    int nblocks_stream_k = GGML_CUDA_CC_IS_NVIDIA(cc) && (tiles_by_col || tiles_efficiency_percent_k >= 90) ? ntiles_dst :
        std::min(moe_occ ? nsm_k : stream_k_blocks, nwork);
    if (multi_block_cu && ntiles_dst < nsm) {
        // Use a 512-thread budget per CU when the tiles do not fill the device.
        nblocks_stream_k = std::min(nwork, nsm * std::max(1, 512 / config.nthreads));
    }
    const dim3 block_nums_stream_k(nblocks_stream_k, 1, 1);

    // If a block works on several tiles, the column tiles go outermost.
    // Then the blocks that work on the same rows of x run at the same time and share x in L2.
    // This only helped on GB10. Only the widest tiles get this kernel variant, to limit the compile time.
    const bool use_jiwz = J == 128 && cc == GGML_CUDA_CC_GB10 && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10 &&
        args.ids_dst == nullptr && ntiles_dst > nblocks_stream_k;
    const mmq_iter_order iter_order = use_jiwz ? MMQ_ITER_ORDER_JIWZ : MMQ_ITER_ORDER_IWZJ;
    const uint3 ntizw_fd = (iter_order == MMQ_ITER_ORDER_JIWZ) ? init_fastdiv_values(nti*ntzw) : make_uint3(0, 0, 0);

    const bool fixup_needed = ntiles_dst % block_nums_stream_k.x != 0;

    ggml_cuda_pool & pool = ctx.pool(id);
    ggml_cuda_pool_alloc<float> tmp_fixup(pool);
    if (fixup_needed) {
        tmp_fixup.alloc(block_nums_stream_k.x * config.J*config.I);
    }

    const dim3 block_nums_fixup(block_nums_stream_k.x, config.I/warp_size, 1);

    // GCN wave64 already halves the warp count relative to NVIDIA warp32, so halving nwarps again would halve fixup parallelism.
    const int nwarps_fixup = GGML_CUDA_CC_IS_GCN(cc) ? nwarps : nwarps/2;
    const dim3 block_dims_fixup(block_dims.x, nwarps_fixup, block_dims.z);

    auto kernel = mul_mat_q<type, J, fallback, prec_src1, has_fusion>;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (moe_occ_compiled) {
        if (moe_occ) {
            CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback, prec_src1, false, false, MMQ_ITER_ORDER_IWZJ, 2>), nbytes_shared);
            kernel = mul_mat_q<type, J, fallback, prec_src1, false, false, MMQ_ITER_ORDER_IWZJ, 2>;
        }
    }
#ifdef __CUDA_ARCH_LIST__
    constexpr bool has_gb10 = ggml_cuda_has_arch(GGML_CUDA_CC_GB10);
#else
    constexpr bool has_gb10 = true;
#endif
    if constexpr (has_gb10 && !has_fusion && J == 128) {
        if (iter_order == MMQ_ITER_ORDER_JIWZ) {
            CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback, prec_src1, false, false, MMQ_ITER_ORDER_JIWZ>), nbytes_shared);
            kernel = mul_mat_q<type, J, fallback, prec_src1, false, false, MMQ_ITER_ORDER_JIWZ>;
        }
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    kernel<<<block_nums_stream_k, block_dims, nbytes_shared, stream>>>
        (args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec, args.dst, tmp_fixup.ptr,
         args.y_scale, args.fusion.glu_op, args.fusion.glu_limit, (const float *) args.fusion.x_scale, (const float *) args.fusion.gate_scale,
         cvt,
         blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst,
         channel_ratio_fd, nchannels_y_fd, args.stride_channel_x, args.stride_channel_y, args.stride_channel_dst,
         sample_ratio_fd, nsamples_y_fd, args.stride_sample_x, args.stride_sample_y, args.stride_sample_dst,
         ntj_fd, ntizw_fd, args.type_dst);

    if (!fixup_needed) {
        return;
    }

    CUDA_CHECK(cudaGetLastError());
    // the fast fixup writes an F32 dst, a BF16 dst keeps the fixup below
    if (args.type_dst == GGML_TYPE_F32 && ggml_cuda_mmq_fixup_fast_enabled()) {
        const int j_chunk    = mul_mat_q_stream_k_fixup_j_chunk(J, nwarps_fixup, GGML_CUDA_CC_IS_GCN(cc));
        const int n_i_strips = nti == 1 ? (int) ((args.nrows_x + warp_size - 1) / warp_size) : config.I / warp_size;
        const int grid_x     = std::min(ntiles_dst, (int) block_nums_stream_k.x);
        const ggml_cuda_kernel_launch_params fixup_launch(dim3(grid_x, n_i_strips, J / j_chunk), block_dims_fixup, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_q_stream_k_fixup_fast<type, J, fallback, prec_src1>, fixup_launch,
            args.ids_dst, args.tile_spec, (float *) args.dst, (const float *) tmp_fixup.ptr, blocks_per_ne00_fd, (int) args.nrows_x,
            (int) args.ncols_dst, (int) args.nrows_dst, nchannels_y_fd, (int) args.stride_channel_dst, nsamples_y_fd,
            (int) args.stride_sample_dst, ntj_fd, ntizw_fd, (int) block_nums_stream_k.x);
        return;
    }
    switch (args.type_dst) {
        case GGML_TYPE_F32:
            mul_mat_q_stream_k_fixup<type, J, fallback, prec_src1, GGML_TYPE_F32><<<block_nums_fixup, block_dims_fixup, 0, stream>>>
                (args.ids_dst, args.tile_spec, (float *) args.dst, tmp_fixup.ptr, blocks_per_ne00_fd, args.nrows_x, args.ncols_dst,
                 args.nrows_dst, nchannels_y_fd, args.stride_channel_dst, nsamples_y_fd, args.stride_sample_dst, ntj_fd, ntizw_fd);
            break;
        case GGML_TYPE_BF16:
            mul_mat_q_stream_k_fixup<type, J, fallback, prec_src1, GGML_TYPE_BF16><<<block_nums_fixup, block_dims_fixup, 0, stream>>>
                (args.ids_dst, args.tile_spec, (nv_bfloat16 *) args.dst, tmp_fixup.ptr, blocks_per_ne00_fd, args.nrows_x, args.ncols_dst,
                 args.nrows_dst, nchannels_y_fd, args.stride_channel_dst, nsamples_y_fd, args.stride_sample_dst, ntj_fd, ntizw_fd);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// Keep a launch if any target can select this configuration in ggml_cuda_mmq_get_J_best.
static constexpr bool mmq_has_config(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
#if defined(__CUDA_ARCH_LIST__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    constexpr int archs[] = { __CUDA_ARCH_LIST__ };
    for (int cc : archs) {
        if (ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1).type != GGML_TYPE_COUNT) {
            return true;
        }
    }
    return false;
#else
    GGML_UNUSED_VARS(type, J, fallback, prec_src1);
    return true;
#endif
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion>
static void launch_mul_mat_q(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    if constexpr (mmq_has_config(type, J, fallback, prec_src1)) {
        launch_mul_mat_q_impl<type, J, fallback, prec_src1, has_fusion>(ctx, args, stream);
    } else {
        GGML_ABORT("unsupported MMQ tile width: %d", J);
    }
}

template <ggml_type type, bool fallback, ggml_prec prec_src1, bool has_fusion>
void mul_mat_q_switch_J(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.J_best) {
        case   8:
            launch_mul_mat_q<type,   8, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  16:
            launch_mul_mat_q<type,  16, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  24:
            launch_mul_mat_q<type,  24, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  32:
            launch_mul_mat_q<type,  32, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  40:
            launch_mul_mat_q<type,  40, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  48:
            launch_mul_mat_q<type,  48, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  56:
            launch_mul_mat_q<type,  56, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  64:
            launch_mul_mat_q<type,  64, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  72:
            launch_mul_mat_q<type,  72, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  80:
            launch_mul_mat_q<type,  80, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  88:
            launch_mul_mat_q<type,  88, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  96:
            launch_mul_mat_q<type,  96, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case 104:
            launch_mul_mat_q<type, 104, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case 112:
            launch_mul_mat_q<type, 112, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case 120:
            launch_mul_mat_q<type, 120, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case 128:
            launch_mul_mat_q<type, 128, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        default:
            fprintf(stderr, "J_best=%d\n", args.J_best);
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type, bool fallback, ggml_prec prec_src1>
static void mul_mat_q_switch_fusion(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    if constexpr (!fallback && ggml_cuda_mmq_fusion_supported(type)) {
        if (args.fusion.gate) {
            mul_mat_q_switch_J<type, fallback, prec_src1, true>(ctx, args, stream);
            return;
        }
    }
    GGML_ASSERT(!args.fusion.gate);
    mul_mat_q_switch_J<type, fallback, prec_src1, false>(ctx, args, stream);
}

template <ggml_type type, ggml_prec prec_src1>
void mul_mat_q_case(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    if (ggml_cuda_mmq_needs_fallback(args.nrows_x)) {
        constexpr bool fallback = true;
        mul_mat_q_switch_fusion<type, fallback, prec_src1>(ctx, args, stream);
    } else {
        constexpr bool fallback = false;
        mul_mat_q_switch_fusion<type, fallback, prec_src1>(ctx, args, stream);
    }
}
