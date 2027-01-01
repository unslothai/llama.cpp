// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "mmvq-wide.h"
#include "hip-step.h"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "gdp-step.cuh"
#include "mmq-few.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

// bytes per quant block, 0 for a type whose traits do not give it (such types skip the PDL weight prefetch)
template <ggml_type type, typename = void>
struct mmvq_block_bytes { static constexpr int value = 0; };
template <ggml_type type>
struct mmvq_block_bytes<type, std::void_t<decltype(ggml_cuda_type_traits<type>::bs)>> {
    static constexpr int value = ggml_cuda_type_traits<type>::bs;
};

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_TQ1_0:   return vec_dot_tq1_0_q8_1;
        case GGML_TYPE_TQ2_0:   return vec_dot_tq2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_XS:  return vec_dot_iq1_xs_q8_1;
        case GGML_TYPE_IQ1_XXS: return vec_dot_iq1_xxs_q8_1;
        case GGML_TYPE_IQ1_XXXS: return vec_dot_iq1_xxxs_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ1_0:   return VDR_TQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ2_0:   return VDR_TQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA3_5, // RDNA3.5 and RDNA4_M: default parameters
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_XS:  return 6;
        case GGML_TYPE_IQ1_XXS: return 6;
        case GGML_TYPE_IQ1_XXXS: return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_XS:  return 5;
        case GGML_TYPE_IQ1_XXS: return 5;
        case GGML_TYPE_IQ1_XXXS: return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_XS:  return 6;
        case GGML_TYPE_IQ1_XXS: return 6;
        case GGML_TYPE_IQ1_XXXS: return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_XS:  return 7;
        case GGML_TYPE_IQ1_XXS: return 7;
        case GGML_TYPE_IQ1_XXXS: return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

// The src1 of the quantized MUL_MAT that reads the output of node i whole through mul_mat_vec_q, when node i is an F32 UNARY: its
// kernel then writes the q8_1 copy of its output into the src1 cache, so the reader skips its quantize_q8_1. nullptr: no such
// reader, or a node in between would overwrite the output or replace the cache entry. GGML_CUDA_DISABLE_PRODUCER_Q8_1=1 turns this off.
const ggml_tensor * ggml_cuda_q8_1_producer_reader(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool disabled = [] { const char * env = getenv("GGML_CUDA_DISABLE_PRODUCER_Q8_1"); return env != nullptr && atoi(env) != 0; }();
    const ggml_tensor * out = cgraph->nodes[i];
    // the chain of GGML_CUDA_SOFTCAP_RELU_SQR ends four nodes later and packs its result for a MUL_MAT_ID too
    // and so does the group of GGML_CUDA_GDP_OUTPUT
    const int  gdp   = out->op == GGML_OP_CONT ? ggml_cuda_gdp_output_end(cuda_ctx, cgraph, i) : -1;
    const bool chain = gdp >= 0 || (out->op == GGML_OP_SCALE && ggml_cuda_match_softcap_relu_sqr(cuda_ctx, cgraph, i));
    const int  i_out = gdp >= 0 ? gdp : chain ? i + 4 : i;
    if (chain) {
        out = cgraph->nodes[i_out];
    } else if (out->op != GGML_OP_UNARY) {
        return nullptr;
    }
    if (disabled || out == nullptr || out->type != GGML_TYPE_F32 || out->data == nullptr || !ggml_is_contiguous(out)) {
        return nullptr;
    }
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 != nullptr && b0 != nullptr && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    for (int j = i_out + 1; j < cgraph->n_nodes && j <= i_out + 32; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t) || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            continue;
        }
        if (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID) {
            if (overlaps(t, out)) {
                return nullptr;
            }
            continue;
        }
        const ggml_tensor * src0  = t->src[0];
        const ggml_tensor * src1  = t->src[1];
        const bool          quant = ggml_is_quantized(src0->type);
        const bool          reads = src1->data == out->data && src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) &&
            ggml_nbytes(src1) == ggml_nbytes(out) && t->type == GGML_TYPE_F32;
        if (t->op == GGML_OP_MUL_MAT_ID) {
            if (reads) {
                // a MUL_MAT_ID quantizes its own src1, only the chain packs it before
                return chain && quant && src0->type != GGML_TYPE_Q4_U && t->ne[3] == 1 && src1->ne[3] == 1 && t->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc) &&
                    !ggml_cuda_should_use_mmq_few(src0, src1, t->src[2], t, cc) ? src1 : nullptr;
            }
        } else if (reads) {
            if (chain && ggml_cuda_should_use_mmq_few(src0, src1, nullptr, t, cc)) {
                return nullptr; // packs in another layout
            }
            return quant && (ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) ||
                ggml_cuda_mmvq_wide_applies(src0, src1, t, cc)) ? src1 : nullptr;
        } else if (quant) {
            return nullptr; // its quantization replaces the entry
        }
        if (overlaps(t, out)) {
            return nullptr;
        }
    }
    return nullptr;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type) || type == GGML_TYPE_Q4_U) { // Q4_U: see u4.cu
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                case GGML_TYPE_IQ1_XS:
                case GGML_TYPE_IQ1_XXS:
                case GGML_TYPE_IQ1_XXXS:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_TQ1_0:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        switch (ncols_dst) { // tuned on Radeon RX 6600M (gfx1032)
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                if (table_id == MMVQ_PARAMETERS_TURING && (type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0)) {
                    return 4;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// The weights and outputs of MUL_MATs on one src1; matrix m owns the row blocks [m > 0 ? block_end[m - 1] : 0, block_end[m]).
struct mmvq_group_args {
    const void * x[MMVQ_MAX_GROUP_SIZE];
    float      * dst[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_row_x[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_col_dst[MMVQ_MAX_GROUP_SIZE]; // The row count dst->ne[0], also the column stride as dst is contiguous.
    uint32_t     block_end[MMVQ_MAX_GROUP_SIZE];
    int          n;
};

// The group args from the parameter pack of a group mul_mat_vec_q.
static __device__ __forceinline__ const mmvq_group_args & mmvq_group(const mmvq_group_args & group) {
    return group;
}

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
// c_nwarps / c_rpb > 0 override the table. c_wpr > 0: each warp works alone on its own c_rpb rows, no shared memory reduction.
// c_lanes > 0: each group of c_lanes lanes of a warp owns one row (warp_size / c_lanes rows per warp), reduced with shuffles only.
// The c_lanes kernel is mul_mat_vec_q_lanes, which passes c_rpb = nwarps * (warp_size / c_lanes).
// For a group launch, group holds the mmvq_group_args (one weight type, 2D src1, F32 dst, no fusion, ids, channels or samples), otherwise it is empty.
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k, bool halve_iters, int c_nwarps, int c_rpb, int c_wpr, int c_lanes,
          typename... group_t>
static __device__ __forceinline__ void mul_mat_vec_q_impl(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const group_t &... group) {
    constexpr bool is_group = sizeof...(group_t) > 0;
    static_assert(sizeof...(group_t) <= 1 && !(is_group && has_fusion), "MMVQ groups take one mmvq_group_args and no fusion");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ == GGML_CUDA_CC_GB10)
    // groups only run with Volta+ device code other than cc 12.1 (ggml_cuda_mul_mat_vec_q_group_supported), so the other archs get a stub
    if constexpr (is_group) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ == GGML_CUDA_CC_GB10)

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst = dst_ptr; // of type type_dst

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = c_nwarps > 0 ? c_nwarps : calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = c_rpb > 0 ? c_rpb : calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr bool wpr = c_wpr > 0;
    static_assert(c_lanes == 0 || (ncols_dst == 1 && !wpr && c_rpb == nwarps * (warp_size / (c_lanes > 0 ? c_lanes : 1)) && !halve_iters),
                  "c_lanes: single column table launch only");
    static_assert(!wpr || (ncols_dst == 1 && c_nwarps == c_wpr), "c_wpr: single column, c_nwarps == c_wpr");
    constexpr int nwarps_red = wpr ? 1 : nwarps;

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    // in a group, find this block's matrix m, its first block and its row stride
    uint32_t block0 = 0;
    [[maybe_unused]] uint32_t group_stride_row_x = 0;
    if constexpr (is_group) {
        const mmvq_group_args & args = mmvq_group(group...);
        int m = 0;
        while (m < args.n - 1 && blockIdx.x >= args.block_end[m]) {
            ++m;
        }
        block0             = m > 0 ? args.block_end[m - 1] : 0;
        vx                 = args.x[m];
        dst                = args.dst[m];
        stride_col_dst     = args.stride_col_dst[m];
        nrows_dst          = args.stride_col_dst[m];
        group_stride_row_x = args.stride_row_x[m];
        ids                = nullptr; // groups have no ids, so the ids branch below compiles out
    }

    const     int tid = wpr ? (int) threadIdx.x : warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = wpr ? rows_per_cuda_block*(c_wpr*blockIdx.x + threadIdx.y) : rows_per_cuda_block*(blockIdx.x - block0);
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps_red*warp_size / qi;

    // rows past the end of a group matrix read its last row, their results are not written
    int row_offset[rows_per_cuda_block];
    if constexpr (is_group) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            row_offset[i] = min(row0 + i, int(stride_col_dst) - 1) * int(group_stride_row_x);
        }
    }

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    } else if (ncols_dst == 1 && ids) {
        // Column index is always zero. Bound every row guard, including the
        // skipped-ID zero fill, by one expert slot instead of the token pitch.
        stride_col_dst = stride_channel_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

#if defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    // PDL: the next kernel may start launching now, it reads this kernel's result only after its own ggml_cuda_pdl_sync().
    // While the previous kernel finishes, pull the first weight blocks of this block's rows into L2.
    // L2 is coherent, so this only warms the cache. With ids the rows depend on the previous kernel's output.
    // Single-column launches only: for several columns (MTP verify batches) it cost ~1% on H100.
    ggml_cuda_pdl_lc();
    constexpr int bs = ncols_dst == 1 ? mmvq_block_bytes<type>::value : 0;
    if (bs > 0 && (!ids || shared_expert)) {
        constexpr int nthreads_row = blocks_per_iter*(qi/vdr); // threads that work on the same rows
        const uint32_t channel_pf  = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        const int64_t  kbx_pf      = int64_t(fastdiv(blockIdx.z, sample_ratio))*stride_sample_x
            + int64_t(channel_pf)*stride_channel_x + int64_t(row0)*stride_row_x;
        const int nbytes_pf = min(blocks_per_row_x, 2*blocks_per_iter) * bs; // what the first two iterations read
        [[maybe_unused]] const void * vgate_pf = nullptr;
        if constexpr (has_fusion) {
            vgate_pf = shared_expert ? fusion.shared_gate : fusion.gate;
        }
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            // a group passes no stride_row_x (it is 0), its rows are in row_offset
            const size_t row_off = (size_t) (is_group ? row_offset[i] : kbx_pf + i*stride_row_x) * bs;
            for (int off = 128*tid; off < nbytes_pf; off += 128*nthreads_row) {
                ggml_cuda_prefetch_l2((const char *) vx + row_off + off);
                if constexpr (has_fusion) {
                    if (vgate_pf) {
                        ggml_cuda_prefetch_l2((const char *) vgate_pf + row_off + off);
                    }
                }
            }
        }
    }
#endif // defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero (with wpr each warp zeroes its own rows)
            if ((wpr || threadIdx.y == 0) && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
                const int64_t i_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[i_dst] = 0.0f;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[i_dst] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                        break;
                    default:
                        __trap(); // the host code allows F32 and BF16 results only
                }
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }
    // zero in a group, so the compiler drops the src1 channel term and the sample terms
    if constexpr (is_group) {
        channel_y  = 0;
        sample_dst = 0;
    }

    // rows of a partial last block past the matrix re-read its last row (their sums are not stored)
    const int i_last = rows_per_cuda_block == 1 ? 0 : max(0, min(rows_per_cuda_block, (int) nrows_dst - row0) - 1);

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }

    if constexpr (c_lanes > 0) {
        // Lane-packed rows: every lane loads, each row is summed with shuffles inside its lane group, no shared memory.
        // The table launch for these shapes leaves the lanes past the row's blocks idle and adds their zero partials,
        // so with c_lanes equal to the busy lane count the per-row sum order is unchanged.
        static_assert(warp_size % c_lanes == 0 && c_lanes % (qi/vdr) == 0, "bad c_lanes");
        constexpr int rows_per_warp   = warp_size / c_lanes;
        constexpr int blocks_per_trip = vdr * c_lanes / qi;

        const int lane_in_row = threadIdx.x % c_lanes;
        const int row         = row0 + threadIdx.y*rows_per_warp + threadIdx.x / c_lanes;

        [[maybe_unused]] float x_bias_row    = 0.0f;
        [[maybe_unused]] float gate_bias_row = 0.0f;
        [[maybe_unused]] float x_scale_row   = 1.0f;
        [[maybe_unused]] float gate_scale_row = 1.0f;
        if constexpr (has_fusion) {
            const uint32_t channel_bias = ids ? channel_x : channel_dst;
            if (lane_in_row == 0) {
                if (use_bias) {
                    x_bias_row = x_bias[sample_dst*stride_sample_dst + channel_bias*stride_channel_dst + row];
                }
                if (use_gate_bias) {
                    gate_bias_row = gate_bias[sample_dst*stride_sample_dst + channel_bias*stride_channel_dst + row];
                }
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (use_scale) {
                        x_scale_row = x_scale[ids ? channel_x : 0];
                    }
                    if (use_gate_scale) {
                        gate_scale_row = gate_scale[ids ? channel_x : 0];
                    }
                }
            }
        }

        float sum      = 0.0f;
        float sum_gate = 0.0f;

        const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
        const int64_t kbx_offset = int64_t(sample_x)*stride_sample_x + int64_t(channel_x)*stride_channel_x + int64_t(row)*stride_row_x;
        const int kqs = vdr * (lane_in_row % (qi/vdr));

        for (int kbx = lane_in_row / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_trip) {
            const int kby = kbx * (qk/QK8_1);
            sum += vec_dot_q_cuda(vx, &y[kby], kbx_offset + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    sum_gate += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + kbx, kqs);
                }
            }
        }

        sum = warp_reduce_sum<c_lanes>(sum);
        if constexpr (has_fusion) {
            if (use_gate) {
                sum_gate = warp_reduce_sum<c_lanes>(sum_gate);
            }
        }

        if (lane_in_row == 0) {
            float result = sum;
            if constexpr (has_fusion) {
                if constexpr (type == GGML_TYPE_NVFP4) {
                    result *= x_scale_row;
                }
                result += x_bias_row;
                if (use_gate) {
                    float gate_value = sum_gate;
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        gate_value *= gate_scale_row;
                    }
                    gate_value += gate_bias_row;
                    switch (active_glu) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                            break;
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
            ((float *) dst)[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row] = result; // F32 result only, see mul_mat_vec_q_nvfp4_pack_launch
        }

        if constexpr (!has_fusion) {
            GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit,
                             gate_bias, x_bias, x_scale, gate_scale, sum_gate, x_bias_row, gate_bias_row, x_scale_row, gate_scale_row);
        }
        if constexpr (type != GGML_TYPE_NVFP4) {
            GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scale_row, gate_scale_row);
        }
        return;
    }

    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && (wpr || threadIdx.y == 0) &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (use_bias) {
                // an F32 bias, or a BF16 one of a BF16 result
                if (fusion.x_bias_type == GGML_TYPE_BF16) {
                    const nv_bfloat16 * x_bias_bf16 = (const nv_bfloat16 *) fusion.x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = ggml_cuda_cast<float>(x_bias_bf16[j * stride_col_dst + threadIdx.x]);
                    }
                } else {
                    x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                    }
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int64_t kbx_offset = int64_t(sample_x)*stride_sample_x + int64_t(channel_x)*stride_channel_x + int64_t(row0)*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + min(i, i_last)*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], (is_group ? row_offset[i] : kbx_offset + min(i, i_last)*stride_row_x) + kbx, kqs);
                if constexpr (has_fusion && !small_k) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + min(i, i_last)*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    // With several rows per block (small_k), it is faster to read the gate weights in a separate loop
    if constexpr (has_fusion && small_k) {
        if (use_gate) {
            for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + min(i, i_last)*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps_red-1 > 0 ? nwarps_red-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps_red-1 > 0)) ? nwarps_red-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if constexpr (!wpr) {
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
    }

    const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result, dst_row0 is of the type of dst
    const auto write_back = [&](auto * dst_row0) {
        typedef std::remove_pointer_t<decltype(dst_row0)> dst_t;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps_red-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }

                tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }

                if (threadIdx.x == uint32_t(i) && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                    float result = tmp[j][i];
                    if constexpr (has_fusion) {
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            result *= x_scales;
                        }
                        result += x_biases[j];
                        if (use_gate) {
                            float gate_value = tmp_gate[j][i];
                            if constexpr (type == GGML_TYPE_NVFP4) {
                                gate_value *= gate_scales;
                            }
                            gate_value += gate_biases[j];
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_GEGLU:
                                    result *= ggml_cuda_op_gelu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_SWIGLU_OAI:
                                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                    break;
                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                    dst_row0[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
    };
    switch (type_dst) {
        case GGML_TYPE_F32:
            write_back((float *) dst + offset_dst);
            break;
        case GGML_TYPE_BF16:
            write_back((nv_bfloat16 *) dst + offset_dst);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, int c_nwarps = 0, int c_rpb = 0, int c_wpr = 0,
          typename... group_t>
__launch_bounds__((c_nwarps > 0 ? c_nwarps : calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters))*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, group_t... group) {
    mul_mat_vec_q_impl<type, ncols_dst, has_fusion, small_k, halve_iters, c_nwarps, c_rpb, c_wpr, 0>(
        vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, group...);
}

// Lane-packed rows: the small_k table launch with each group of c_lanes lanes owning one row.
template <ggml_type type, bool has_fusion, int c_lanes>
__launch_bounds__(calc_nwarps(type, 1, get_device_table_id(), true)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_lanes(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    constexpr int nwarps = calc_nwarps(type, 1, get_device_table_id(), true);
    constexpr int rpb    = nwarps * (ggml_cuda_get_physical_warp_size() / c_lanes);
    mul_mat_vec_q_impl<type, 1, has_fusion, true, false, 0, rpb, 0, c_lanes>(
        vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// This kernel has few compiled configurations, so the type of dst is a template parameter.
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int64_t kbx_offset  = int64_t(channel_x)*stride_channel_x + int64_t(row0)*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};
    // rows of a partial last block past the expert re-read its last row (their sums are not stored)
    const int i_last = c_rows_per_block == 1 ? 0 : max(0, min(c_rows_per_block, (int) nrows_x - row0) - 1);

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + min(i, i_last)*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + min(i, i_last)*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

// GGML_HIP_MMVQ_MULTI=1 (HIP builds only, off by default): products over one activation share one launch, as on CUDA
bool ggml_hip_mmvq_multi_enabled() {
#if defined(GGML_USE_HIP)
    static const bool enabled = [] {
        const char * e = getenv("GGML_HIP_MMVQ_MULTI");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return enabled;
#else
    return false;
#endif // defined(GGML_USE_HIP)
}
#if defined(GGML_USE_HIP)
// The dense mat-vec below for AMD, with a fourth matrix per launch, Q4_0 / IQ4_NL and the K unroll of GGML_HIP_MMVQ_DENSE_UNROLL.
static constexpr bool mmvq_dense_stock_type(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_XXS:
            return true;
        default:
            return false;
    }
}

static constexpr bool mmvq_dense_type(const ggml_type type) {
    return mmvq_dense_stock_type(type) || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q4_0;
}

struct mmvq_dense_args {
    const void * x[MMVQ_MULTI_MAX];
    float      * dst[MMVQ_MULTI_MAX];
    uint32_t     nrows[MMVQ_MULTI_MAX];
    uint32_t     stride_col_dst[MMVQ_MULTI_MAX];
    uint32_t     block0[MMVQ_MULTI_MAX]; // first block of each matrix, UINT32_MAX if unused
};

template <ggml_type type, int ncols_dst, int rows_per_cuda_block>
static __device__ __forceinline__ void mmvq_dense_k_step(
        float (&tmp)[ncols_dst][rows_per_cuda_block], const void * GGML_CUDA_RESTRICT vx, const block_q8_1 * GGML_CUDA_RESTRICT y,
        const int kbx, const int tid, const int kbx_offset, const int i_last, const uint32_t stride_row_x, const uint32_t stride_col_y) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const int kby = kbx * (qk/QK8_1);
    const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            tmp[j][i] += vec_dot_q_cuda(vx, &y[j*stride_col_y + kby], kbx_offset + min(i, i_last)*stride_row_x + kbx, kqs);
        }
    }
}

// the warps, K split and reduction of mul_mat_vec_q per row, so every row keeps its bytes
template <ggml_type type, int ncols_dst, int c_rpb, int c_unroll>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id())*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_dense(
        const mmvq_dense_args args, const void * vy_ptr, const uint32_t ncols_x, const uint32_t stride_row_x, const uint32_t stride_col_y) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id);
    constexpr int rows_per_cuda_block = c_rpb > 0 ? c_rpb : calc_rows_per_block(type, ncols_dst, table_id, false, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    // constant indices only: a runtime index into the parameter arrays copies them to local memory
    static_assert(MMVQ_MULTI_MAX == 4, "matrix select below");
    const bool m1 = blockIdx.x >= args.block0[1];
    const bool m2 = blockIdx.x >= args.block0[2];
    const bool m3 = blockIdx.x >= args.block0[3];
    const void * GGML_CUDA_RESTRICT vx  = m3 ? args.x[3]   : m2 ? args.x[2]   : m1 ? args.x[1]   : args.x[0];
    const void * GGML_CUDA_RESTRICT vy  = vy_ptr;
    float      * GGML_CUDA_RESTRICT dst = m3 ? args.dst[3] : m2 ? args.dst[2] : m1 ? args.dst[1] : args.dst[0];
    const int nrows          = m3 ? args.nrows[3]          : m2 ? args.nrows[2]          : m1 ? args.nrows[1]          : args.nrows[0];
    const int stride_col_dst = m3 ? args.stride_col_dst[3] : m2 ? args.stride_col_dst[2] : m1 ? args.stride_col_dst[1] : args.stride_col_dst[0];
    const int block0         = m3 ? args.block0[3]         : m2 ? args.block0[2]         : m1 ? args.block0[1]         : 0;

    const     int tid  = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*(blockIdx.x - block0);
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;
    // rows of a partial last block re-read the last row, their sums are not stored
    const     int i_last = min(rows_per_cuda_block, nrows - row0) - 1;

    ggml_cuda_pdl_sync();

    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = (const block_q8_1 *) vy;
    const int kbx_offset = row0*stride_row_x;

    // no pragma for c_unroll == 1: an explicit unroll 1 overrides the compiler's own unrolling
    if constexpr (c_unroll > 1) {
#pragma unroll c_unroll
        for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            mmvq_dense_k_step<type, ncols_dst, rows_per_cuda_block>(tmp, vx, y, kbx, tid, kbx_offset, i_last, stride_row_x, stride_col_y);
        }
    } else {
        for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            mmvq_dense_k_step<type, ncols_dst, rows_per_cuda_block>(tmp, vx, y, kbx, tid, kbx_offset, i_last, stride_row_x, stride_col_y);
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += row0;

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            }
            tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < nrows) {
                dst[j*stride_col_dst + i] = tmp[j][i];
            }
        }
    }
}

// few rows of a long K are latency bound: keep the loads of 8 K iterations in flight
template <ggml_type type>
static bool mmvq_dense_unroll(const int ncols_x, const int nrows, const int ncols_dst, const mmvq_parameter_table_id table_id, const int warp_size) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MMVQ_UNROLL"); return e == nullptr || atoi(e) != 0; }();
    if (!on || nrows > 512 || (table_id != MMVQ_PARAMETERS_GENERIC && table_id != MMVQ_PARAMETERS_TURING)) {
        return false;
    }
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    const int blocks_per_iter = vdr * calc_nwarps(type, ncols_dst, table_id) * warp_size / qi;
    return ncols_x / qk >= 4 * blocks_per_iter;
}

template <ggml_type type>
static int mmvq_dense_rpb(const int ncols_x, const int nrows, const int ncols_dst, const mmvq_parameter_table_id table_id, const int warp_size) {
    static const bool small_k_on = [] { const char * e = getenv("GGML_CUDA_MMVQ_BATCH_SMALL_K"); return e == nullptr || atoi(e) != 0; }();
    static const bool rows1_on   = [] { const char * e = getenv("GGML_CUDA_MMVQ_BATCH_ROWS1");  return e == nullptr || atoi(e) != 0; }();
    if (ncols_dst < 2 || (table_id != MMVQ_PARAMETERS_GENERIC && table_id != MMVQ_PARAMETERS_TURING)) {
        return 0;
    }
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    const int nwarps = calc_nwarps(type, ncols_dst, table_id);
    // a short K leaves most thread groups idle, so one row per warp as in the single-column small-K launch
    if (small_k_on && nwarps == 4 && ncols_x / qk < nwarps * (vdr * warp_size / qi) && nrows % 4 == 0) {
        return 4;
    }
    // few rows: one row per block so that the grid covers the SMs
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    if (rows1_on && (nrows + 1) / 2 < 2 * nsm && mmvq_dense_unroll<type>(ncols_x, nrows, ncols_dst, table_id, warp_size)) {
        return 1;
    }
    return 0;
}

// GGML_HIP_MMVQ_DENSE_UNROLL=4|8 (off by default), RDNA2 to RDNA4 (wave32), 2 to 8 columns: unroll the K loop of the dense mat-vec.
// RDNA takes one wave per row there and the K loop has a runtime trip count, so the compiler waits for the loads of each iteration
// before it issues the next. Unrolled, the loads of 4 or 8 iterations are in flight together. Rows, waves, K split, per-lane K order
// and reductions are those of the table launch, so the output is bitwise the same.
static int mmvq_hip_dense_unroll_env() {
    static const int u = [] {
        const char * e = getenv("GGML_HIP_MMVQ_DENSE_UNROLL");
        const int v = e != nullptr ? atoi(e) : 0;
        return v == 4 || v == 8 ? v : 0;
    }();
    return u;
}

// 0 (table launch) or the K unroll for a dense mat-vec that runs at least two K iterations
template <ggml_type type>
static int mmvq_hip_dense_unroll(const int ncols_x, const int ncols_dst, const int cc, const mmvq_parameter_table_id table_id, const int warp_size) {
    const int u = mmvq_hip_dense_unroll_env();
    if (u == 0 || ncols_dst < 2 || ncols_dst > 8 || !GGML_CUDA_CC_IS_RDNA(cc) || GGML_CUDA_CC_IS_RDNA1(cc) || warp_size != 32) {
        return 0;
    }
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    const int blocks_per_iter = vdr * calc_nwarps(type, ncols_dst, table_id) * warp_size / qi;
    return ncols_x / qk >= 2 * blocks_per_iter ? u : 0;
}

// AMD HIP one-column launch eligibility: matches stock single-matrix mul_mat_vec_q (c_rpb = 0, c_unroll = 1) bitwise
// while leaving RDNA4 short-row warp-per-row / 2-4 warp launches (#742) and GCN/CDNA small_k launches untouched.
template <ggml_type type>
static bool mmvq_hip_ncols1_ok(const int ncols_x, const int cc, const mmvq_parameter_table_id table_id, const int warp_size) {
    if (!ggml_hip_mmvq_multi_enabled() || !GGML_CUDA_CC_IS_AMD(cc)) {
        return false;
    }
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    const int nwarps                = calc_nwarps(type, 1, table_id);
    const int blocks_per_row_x      = ncols_x / qk;
    const int blocks_per_iter_1warp = vdr * warp_size / qi;
    if (!GGML_CUDA_CC_IS_RDNA(cc) && nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp) {
        return false;
    }
    if (GGML_CUDA_CC_IS_RDNA4(cc) && table_id == MMVQ_PARAMETERS_RDNA4 && warp_size == 32) {
        static const int rdna4_env = [] {
            const char * e = getenv("GGML_CUDA_MMVQ_RDNA4");
            return e != nullptr ? atoi(e) : 1;
        }();
        static const bool rdna4_dense2 = [] {
            const char * e = getenv("GGML_CUDA_MMVQ_RDNA4_DENSE2");
            return e != nullptr && atoi(e) != 0;
        }();
        const int needed = (blocks_per_row_x + blocks_per_iter_1warp - 1) / blocks_per_iter_1warp;
        if ((rdna4_env & 1) != 0 && nwarps >= 2 && needed < nwarps && needed <= (rdna4_dense2 ? 4 : 1)) {
            return false;
        }
    }
    return true;
}

template <ggml_type type, int ncols_dst, int c_rpb, int c_unroll>
static void mmvq_dense_launch(
        mmvq_dense_args args, const int n, const void * vy, const int ncols_x, const int stride_row_x, const int stride_col_y,
        const int warp_size, const mmvq_parameter_table_id table_id, cudaStream_t stream) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id);
    const int rpb    = c_rpb > 0 ? c_rpb : calc_rows_per_block(type, ncols_dst, table_id, false, nwarps);
    uint32_t nblocks = 0;
    for (int m = 0; m < MMVQ_MULTI_MAX; ++m) {
        args.block0[m] = m < n ? nblocks : UINT32_MAX;
        nblocks += m < n ? (args.nrows[m] + rpb - 1) / rpb : 0;
    }
    const ggml_cuda_kernel_launch_params launch_params(dim3(nblocks, 1, 1), dim3(warp_size, nwarps, 1), 0, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q_dense<type, ncols_dst, c_rpb, c_unroll>, launch_params,
        args, vy, (uint32_t) ncols_x, (uint32_t) stride_row_x, (uint32_t) stride_col_y);
}

// n == 1 launches only where the shape differs from mul_mat_vec_q's launch
template <ggml_type type>
static bool mmvq_dense(
        const mmvq_dense_args & args, const int n, const void * vy, const int ncols_x, const int ncols_dst, const int stride_row_x,
        const int stride_col_y, cudaStream_t stream) {
    if constexpr (!mmvq_dense_type(type)) {
        GGML_UNUSED_VARS(args, n, vy, ncols_x, ncols_dst, stride_row_x, stride_col_y, stream);
        return false;
    } else {
        const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
        const mmvq_parameter_table_id table_id = get_device_table_id(cc);

        if (ggml_cuda_mmvq_wide_launch(type, n, args.x, args.dst, args.nrows, args.stride_col_dst, vy, ncols_x, ncols_dst,
                int64_t(stride_row_x)*ggml_type_size(type), stride_col_y, cc, stream)) {
            return true;
        }

        int nrows = 0;
        for (int m = 0; m < n; ++m) {
            nrows += args.nrows[m];
        }
        int rpb = mmvq_dense_rpb<type>(ncols_x, nrows, ncols_dst, table_id, warp_size);
        for (int m = 0; m < n; ++m) {
            rpb = rpb == 4 && args.nrows[m] % 4 != 0 ? 0 : rpb;
        }
        rpb = rpb == 1 && n > 1 ? 0 : rpb;
        const bool unroll = mmvq_dense_unroll<type>(ncols_x, nrows, ncols_dst, table_id, warp_size);
        const int hip_unroll = mmvq_hip_dense_unroll<type>(ncols_x, ncols_dst, cc, table_id, warp_size);
        if (hip_unroll != 0) {
            static std::atomic<bool> logged{ false };
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                GGML_LOG_WARN("%s: GGML_HIP_MMVQ_DENSE_UNROLL=%d engaged (%s, K %d, %d columns)\n",
                    __func__, hip_unroll, ggml_type_name(type), ncols_x, ncols_dst);
            }
        }
        if (n == 1 && (hip_unroll == 0 || !mmvq_dense_stock_type(type))) {
            return false;
        }

#define MMVQ_DENSE_LAUNCH(NC, RPB, UNR) \
        mmvq_dense_launch<type, NC, RPB, UNR>(args, n, vy, ncols_x, stride_row_x, stride_col_y, warp_size, table_id, stream)
#define MMVQ_DENSE_CASE(NC) case NC: \
        if (hip_unroll == 8)      { MMVQ_DENSE_LAUNCH(NC, 0, 8); } \
        else if (hip_unroll == 4) { MMVQ_DENSE_LAUNCH(NC, 0, 4); } \
        else                      { MMVQ_DENSE_LAUNCH(NC, 0, 1); } \
        break;
        switch (ncols_dst) {
            case 1:
                // one column: only the unrolled shape (NVIDIA) or table shape (AMD HIP), matching what each matrix alone takes
                if (rpb == 0 && unroll) {
                    MMVQ_DENSE_LAUNCH(1, 0, 8);
                } else if (n > 1 && rpb == 0 && mmvq_hip_ncols1_ok<type>(ncols_x, cc, table_id, warp_size)) {
                    MMVQ_DENSE_LAUNCH(1, 0, 1);
                } else {
                    return false;
                }
                break;
            MMVQ_DENSE_CASE(2)
            MMVQ_DENSE_CASE(3)
            MMVQ_DENSE_CASE(4)
            MMVQ_DENSE_CASE(5)
            MMVQ_DENSE_CASE(6)
            MMVQ_DENSE_CASE(7)
            MMVQ_DENSE_CASE(8)
            default:
                return false;
        }
#undef MMVQ_DENSE_CASE
#undef MMVQ_DENSE_LAUNCH
        return true;
    }
}
#endif // defined(GGML_USE_HIP)

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static constexpr bool mmvq_dense_type(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_XXS:
            return true;
        default:
            return false;
    }
}

struct mmvq_dense_args {
    const void * x[MMVQ_MULTI_MAX];
    float      * dst[MMVQ_MULTI_MAX];
    uint32_t     nrows[MMVQ_MULTI_MAX];
    uint32_t     stride_col_dst[MMVQ_MULTI_MAX];
    uint32_t     block0[MMVQ_MULTI_MAX]; // first block of each matrix, UINT32_MAX if unused
};

template <ggml_type type, int ncols_dst, int rows_per_cuda_block>
static __device__ __forceinline__ void mmvq_dense_k_step(
        float (&tmp)[ncols_dst][rows_per_cuda_block], const void * GGML_CUDA_RESTRICT vx, const block_q8_1 * GGML_CUDA_RESTRICT y,
        const int kbx, const int tid, const int kbx_offset, const int i_last, const uint32_t stride_row_x, const uint32_t stride_col_y) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const int kby = kbx * (qk/QK8_1);
    const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            tmp[j][i] += vec_dot_q_cuda(vx, &y[j*stride_col_y + kby], kbx_offset + min(i, i_last)*stride_row_x + kbx, kqs);
        }
    }
}

// the warps, K split and reduction of mul_mat_vec_q per row, so every row keeps its bytes
template <ggml_type type, int ncols_dst, int c_rpb, int c_unroll>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id())*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_dense(
        const mmvq_dense_args args, const void * vy_ptr, const uint32_t ncols_x, const uint32_t stride_row_x, const uint32_t stride_col_y) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id);
    constexpr int rows_per_cuda_block = c_rpb > 0 ? c_rpb : calc_rows_per_block(type, ncols_dst, table_id, false, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    // constant indices only: a runtime index into the parameter arrays copies them to local memory
    static_assert(MMVQ_MULTI_MAX == 3, "matrix select below");
    const bool m1 = blockIdx.x >= args.block0[1];
    const bool m2 = blockIdx.x >= args.block0[2];
    const void * GGML_CUDA_RESTRICT vx  = m2 ? args.x[2]   : m1 ? args.x[1]   : args.x[0];
    const void * GGML_CUDA_RESTRICT vy  = vy_ptr;
    float      * GGML_CUDA_RESTRICT dst = m2 ? args.dst[2] : m1 ? args.dst[1] : args.dst[0];
    const int nrows          = m2 ? args.nrows[2]          : m1 ? args.nrows[1]          : args.nrows[0];
    const int stride_col_dst = m2 ? args.stride_col_dst[2] : m1 ? args.stride_col_dst[1] : args.stride_col_dst[0];
    const int block0         = m2 ? args.block0[2]         : m1 ? args.block0[1]         : 0;

    const     int tid  = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*(blockIdx.x - block0);
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;
    // rows of a partial last block re-read the last row, their sums are not stored
    const     int i_last = min(rows_per_cuda_block, nrows - row0) - 1;

    ggml_cuda_pdl_sync();

    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = (const block_q8_1 *) vy;
    const int kbx_offset = row0*stride_row_x;

    // no pragma for c_unroll == 1: an explicit unroll 1 overrides the compiler's own unrolling
    if constexpr (c_unroll > 1) {
#pragma unroll c_unroll
        for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            mmvq_dense_k_step<type, ncols_dst, rows_per_cuda_block>(tmp, vx, y, kbx, tid, kbx_offset, i_last, stride_row_x, stride_col_y);
        }
    } else {
        for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            mmvq_dense_k_step<type, ncols_dst, rows_per_cuda_block>(tmp, vx, y, kbx, tid, kbx_offset, i_last, stride_row_x, stride_col_y);
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += row0;

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            }
            tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < nrows) {
                dst[j*stride_col_dst + i] = tmp[j][i];
            }
        }
    }
}

// few rows of a long K are latency bound: keep the loads of 8 K iterations in flight
template <ggml_type type>
static bool mmvq_dense_unroll(const int ncols_x, const int nrows, const int ncols_dst, const mmvq_parameter_table_id table_id, const int warp_size) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MMVQ_UNROLL"); return e == nullptr || atoi(e) != 0; }();
    if (!on || nrows > 512 || (table_id != MMVQ_PARAMETERS_GENERIC && table_id != MMVQ_PARAMETERS_TURING)) {
        return false;
    }
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    const int blocks_per_iter = vdr * calc_nwarps(type, ncols_dst, table_id) * warp_size / qi;
    return ncols_x / qk >= 4 * blocks_per_iter;
}

template <ggml_type type>
static int mmvq_dense_rpb(const int ncols_x, const int nrows, const int ncols_dst, const mmvq_parameter_table_id table_id, const int warp_size) {
    static const bool small_k_on = [] { const char * e = getenv("GGML_CUDA_MMVQ_BATCH_SMALL_K"); return e == nullptr || atoi(e) != 0; }();
    static const bool rows1_on   = [] { const char * e = getenv("GGML_CUDA_MMVQ_BATCH_ROWS1");  return e == nullptr || atoi(e) != 0; }();
    if (ncols_dst < 2 || (table_id != MMVQ_PARAMETERS_GENERIC && table_id != MMVQ_PARAMETERS_TURING)) {
        return 0;
    }
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    const int nwarps = calc_nwarps(type, ncols_dst, table_id);
    // a short K leaves most thread groups idle, so one row per warp as in the single-column small-K launch
    if (small_k_on && nwarps == 4 && ncols_x / qk < nwarps * (vdr * warp_size / qi) && nrows % 4 == 0) {
        return 4;
    }
    // few rows: one row per block so that the grid covers the SMs
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    if (rows1_on && (nrows + 1) / 2 < 2 * nsm && mmvq_dense_unroll<type>(ncols_x, nrows, ncols_dst, table_id, warp_size)) {
        return 1;
    }
    return 0;
}

template <ggml_type type, int ncols_dst, int c_rpb, int c_unroll>
static void mmvq_dense_launch(
        mmvq_dense_args args, const int n, const void * vy, const int ncols_x, const int stride_row_x, const int stride_col_y,
        const int warp_size, const mmvq_parameter_table_id table_id, cudaStream_t stream) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id);
    const int rpb    = c_rpb > 0 ? c_rpb : calc_rows_per_block(type, ncols_dst, table_id, false, nwarps);
    uint32_t nblocks = 0;
    for (int m = 0; m < MMVQ_MULTI_MAX; ++m) {
        args.block0[m] = m < n ? nblocks : UINT32_MAX;
        nblocks += m < n ? (args.nrows[m] + rpb - 1) / rpb : 0;
    }
    const ggml_cuda_kernel_launch_params launch_params(dim3(nblocks, 1, 1), dim3(warp_size, nwarps, 1), 0, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q_dense<type, ncols_dst, c_rpb, c_unroll>, launch_params,
        args, vy, (uint32_t) ncols_x, (uint32_t) stride_row_x, (uint32_t) stride_col_y);
}

// n == 1 launches only where the shape differs from mul_mat_vec_q's launch
template <ggml_type type>
static bool mmvq_dense(
        const mmvq_dense_args & args, const int n, const void * vy, const int ncols_x, const int ncols_dst, const int stride_row_x,
        const int stride_col_y, cudaStream_t stream) {
    if constexpr (!mmvq_dense_type(type)) {
        GGML_UNUSED_VARS(args, n, vy, ncols_x, ncols_dst, stride_row_x, stride_col_y, stream);
        return false;
    } else {
        const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
        const mmvq_parameter_table_id table_id = get_device_table_id(cc);

        int nrows = 0;
        for (int m = 0; m < n; ++m) {
            nrows += args.nrows[m];
        }
        int rpb = mmvq_dense_rpb<type>(ncols_x, nrows, ncols_dst, table_id, warp_size);
        for (int m = 0; m < n; ++m) {
            rpb = rpb == 4 && args.nrows[m] % 4 != 0 ? 0 : rpb;
        }
        rpb = rpb == 1 && n > 1 ? 0 : rpb;
        const bool unroll = mmvq_dense_unroll<type>(ncols_x, nrows, ncols_dst, table_id, warp_size);
        if (n == 1 && rpb == 0 && !unroll) {
            return false;
        }

#define MMVQ_DENSE_LAUNCH(NC, RPB, UNR) \
        mmvq_dense_launch<type, NC, RPB, UNR>(args, n, vy, ncols_x, stride_row_x, stride_col_y, warp_size, table_id, stream)
#define MMVQ_DENSE_CASE(NC) case NC: \
        if (rpb == 4)      { MMVQ_DENSE_LAUNCH(NC, 4, 1); } \
        else if (rpb == 1) { if (unroll) { MMVQ_DENSE_LAUNCH(NC, 1, 8); } else { MMVQ_DENSE_LAUNCH(NC, 1, 1); } } \
        else if (unroll)   { MMVQ_DENSE_LAUNCH(NC, 0, 8); } \
        else               { MMVQ_DENSE_LAUNCH(NC, 0, 1); } \
        break;
        switch (ncols_dst) {
            case 1:
                // one column: only the unrolled shape, which is also what each matrix alone takes, so every row keeps its bytes
                if (rpb != 0 || !unroll) {
                    return false;
                }
                MMVQ_DENSE_LAUNCH(1, 0, 8);
                break;
            MMVQ_DENSE_CASE(2)
            MMVQ_DENSE_CASE(3)
            MMVQ_DENSE_CASE(4)
            MMVQ_DENSE_CASE(5)
            MMVQ_DENSE_CASE(6)
            MMVQ_DENSE_CASE(7)
            MMVQ_DENSE_CASE(8)
            default:
                return false;
        }
#undef MMVQ_DENSE_CASE
#undef MMVQ_DENSE_LAUNCH
        return true;
    }
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static bool mmvq_has_fusion(const ggml_cuda_mm_fusion_args_device & fusion) {
    return fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
           fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
}

template <ggml_type type, int rows_per_block>
static void mul_mat_vec_q_moe_launch_rows(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = mmvq_has_fusion(fusion);

    const auto launch = [&](auto kernel, auto * dst_d) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    };

    switch (type_dst) {
        case GGML_TYPE_F32:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_F32>, (float *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_F32>, (float *) dst);
            }
            break;
        case GGML_TYPE_BF16:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, const int cc, cudaStream_t stream) {

    // 4 rows/block only on Turing-Ada and DC Blackwell (Hopper unmeasured, cc 12.x measured slower). Kernel reads whole row groups: nrows % 4 must be 0.
#define MMVQ_MOE_LAUNCH(R) mul_mat_vec_q_moe_launch_rows<type, R>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y, nrows_x, \
        stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, \
        ncols_dst, ids_stride, warp_size, nchannels_dst, stream)
    static const bool rows4_disabled = getenv("GGML_CUDA_DISABLE_MOE_VEC_ROWS4") != nullptr;
    const bool rows4_cc = GGML_CUDA_CC_IS_NVIDIA(cc) &&
        ((cc >= GGML_CUDA_CC_TURING && cc < GGML_CUDA_CC_HOPPER) || (cc >= 1000 && cc < 1100));
    if (!rows4_disabled && rows4_cc && nrows_x % 4 == 0) {
        MMVQ_MOE_LAUNCH(4);
    } else {
        MMVQ_MOE_LAUNCH(2);
    }
#undef MMVQ_MOE_LAUNCH
}

// The small_k and halve_iters flags of the ncols_dst == 1 kernel, halve_iters not yet masked by can_halve_iters.
template <ggml_type type>
static std::pair<bool, bool> mmvq_flags_ncols_dst_1(const int cc, const mmvq_parameter_table_id table_id, const int warp_size, const int ncols_x,
        const bool has_ids) {
    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&] {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration.
        const int  nwarps = calc_nwarps(type, 1, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 11> iq_slow_other = {
            GGML_TYPE_IQ1_S,   GGML_TYPE_IQ1_M,    GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S,   GGML_TYPE_IQ3_XXS,  GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
            GGML_TYPE_IQ1_XS,  GGML_TYPE_IQ1_XXS,  GGML_TYPE_IQ1_XXXS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if (std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end() ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    const bool small_k = should_use_small_k();
    return {small_k, !small_k && should_halve_iters()};
}

// The low-bit K-quants and i-quants: a block holds more weights per byte, so a short K (MoE down and gate / up rows) fits in one or
// two warps for them too. GGML_CUDA_MMVQ_WPR_LOW=0 keeps them on the table launch.
static constexpr bool mmvq_wpr_low_type(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return true;
        default:
            return false;
    }
}

// Rows that 1 or 2 warps cover in one pass: drop the idle warps of the table launch, which only add +0.0 partials, so output is bitwise unchanged.
// GGML_CUDA_MMVQ_WPR: unset = on for Turing, Ampere, Ada and sm_120, 0 = off, 2 = on for all NVIDIA GPUs on the GENERIC / TURING table.
static constexpr bool mmvq_wpr_type(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return mmvq_wpr_low_type(type);
    }
}

template <ggml_type type, int c_nwarps, int c_rpb, int c_wpr>
static void mul_mat_vec_q_wpr_kernel_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const uint32_t ids_stride, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
    };
    if (mmvq_has_fusion(fusion)) {
        launch(mul_mat_vec_q<type, 1, true, false, false, c_nwarps, c_rpb, c_wpr>);
    } else {
        launch(mul_mat_vec_q<type, 1, false, false, false, c_nwarps, c_rpb, c_wpr>);
    }
}

template <ggml_type type>
static bool mul_mat_vec_q_wpr_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const uint3 nchannels_y, const int nrows_x, const int nrows_dst,
        const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const int nchannels_dst, const int nsamples_dst, const uint32_t ids_stride,
        const int cc, const mmvq_parameter_table_id table_id, const int warp_size, cudaStream_t stream) {
    static const int env = [] {
        const char * e = getenv("GGML_CUDA_MMVQ_WPR");
        return e != nullptr ? atoi(e) : 1;
    }();

    static const bool low_disabled = [] {
        const char * e = getenv("GGML_CUDA_MMVQ_WPR_LOW");
        return e != nullptr && atoi(e) == 0;
    }();
    if (mmvq_wpr_low_type(type) && low_disabled) {
        return false;
    }

    if (env == 0 || warp_size != 32 || fusion.shared_up != nullptr || !GGML_CUDA_CC_IS_NVIDIA(cc) ||
            (table_id != MMVQ_PARAMETERS_GENERIC && table_id != MMVQ_PARAMETERS_TURING)) {
        return false;
    }

    const int  arch       = ggml_cuda_highest_compiled_arch(cc);
    const bool turing     = table_id == MMVQ_PARAMETERS_TURING && arch == GGML_CUDA_CC_TURING;
    const bool ampere_ada = table_id == MMVQ_PARAMETERS_GENERIC && arch >= GGML_CUDA_CC_AMPERE && arch < GGML_CUDA_CC_HOPPER;
    const bool sm120      = table_id == MMVQ_PARAMETERS_GENERIC && arch == GGML_CUDA_CC_BLACKWELL;
    if (env != 2 && !turing && !ampere_ada && !sm120) {
        return false;
    }

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);

    const int nwarps_old            = calc_nwarps(type, 1, table_id);
    const int blocks_per_iter_1warp = vdr * warp_size / qi;
    const int needed                = (ncols_x / qk + blocks_per_iter_1warp - 1) / blocks_per_iter_1warp;
    if (needed > 2 || needed >= nwarps_old) {
        return false;
    }

    // static, else MSVC lambda capture breaks the constexpr use below
    static constexpr int rows_per_warp = 2;

    if (needed == 2) {
        constexpr int c_nwarps = 2;
        constexpr int c_rpb    = rows_per_warp;
        if (nrows_x % c_rpb != 0) {
            return false;
        }
        const dim3 block_nums(nrows_x / c_rpb, nchannels_dst, nsamples_dst);
        const dim3 block_dims(warp_size, c_nwarps, 1);
        mul_mat_vec_q_wpr_kernel_launch<type, c_nwarps, c_rpb, 0>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio,
            stride_sample_x, stride_sample_y, stride_sample_dst, block_nums, block_dims, ids_stride, stream);
        return true;
    }

    const auto launch = [&](auto nwarps_tag) {
        constexpr int c_wpr = decltype(nwarps_tag)::value;
        if (nrows_x % (c_wpr*rows_per_warp) != 0) {
            return false;
        }
        const dim3 block_nums(nrows_x / (c_wpr*rows_per_warp), nchannels_dst, nsamples_dst);
        const dim3 block_dims(warp_size, c_wpr, 1);
        mul_mat_vec_q_wpr_kernel_launch<type, c_wpr, rows_per_warp, c_wpr>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio,
            stride_sample_x, stride_sample_y, stride_sample_dst, block_nums, block_dims, ids_stride, stream);
        return true;
    };

    return ampere_ada ? launch(std::integral_constant<int, 2>{}) : launch(std::integral_constant<int, 4>{});
}

// NVFP4 rows short enough to leave lanes of the table launch idle: pack 32 / 16 lanes per row so every lane loads.
// 16 lanes (K = 512..992, e.g. the MoE down projection at an expert width of 512) only drops idle lanes, the sums are bitwise unchanged.
// 32 lanes (K >= 1024 on the GENERIC table) gives each warp its own row, which changes the summation order.
// GGML_CUDA_MMVQ_NVFP4_PACK: unset or 16 = only the 16-lane rows (default), 1 = both, 0 = off, 32 = only the 32-lane rows.
// The 32-lane rows are opt-in: on an RTX 5090 (cc 12.0) they cost 4.5-4.9% decode on a dense 30B NVFP4 model
// (Muse Glimmer 1.5, K = 4096 / 6656 / 19968, every matmul on the 32-lane path) against the table launch.
template <ggml_type type, int c_lanes>
static void mul_mat_vec_q_lanes_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    if (has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_lanes<type, true, c_lanes>, launch_params,
        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
        return;
    }
    ggml_cuda_kernel_launch(mul_mat_vec_q_lanes<type, false, c_lanes>, launch_params,
        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type>
static bool mul_mat_vec_q_nvfp4_pack_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const uint3 nchannels_y, const int nrows_x, const int nrows_dst, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const int nchannels_dst, const int nsamples_dst, const uint32_t ids_stride,
        const int cc, const mmvq_parameter_table_id table_id, const int warp_size, const bool small_k, cudaStream_t stream) {
    static const int env = [] {
        const char * e = getenv("GGML_CUDA_MMVQ_NVFP4_PACK");
        return e != nullptr ? atoi(e) : 16;
    }();
    // the lane-packed kernel writes an F32 result with an F32 bias
    if (env == 0 || !GGML_CUDA_CC_IS_NVIDIA(cc) || warp_size != WARP_SIZE || type_dst != GGML_TYPE_F32 ||
            (fusion.x_bias != nullptr && fusion.x_bias_type != GGML_TYPE_F32)) {
        return false;
    }

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    const int lanes_used = (ncols_x / qk) * (qi/vdr);

    const auto launch = [&](auto lanes_tag) -> bool {
        constexpr int c_lanes = decltype(lanes_tag)::value;
        const int nwarps = calc_nwarps(type, 1, table_id, true);
        const int rpb    = nwarps * (WARP_SIZE / c_lanes);
        if (nrows_x % rpb != 0) {
            return false;
        }
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            GGML_LOG_INFO("%s: lane-packed NVFP4 MMVQ in use: %d lanes per row (first K = %d, rows = %d)\n", __func__, c_lanes, ncols_x, nrows_x);
        }
        const dim3 block_nums(nrows_x / rpb, nchannels_dst + (fusion.shared_up != nullptr), nsamples_dst);
        const dim3 block_dims(WARP_SIZE, nwarps, 1);
        mul_mat_vec_q_lanes_switch_fusion<type, c_lanes>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio,
            stride_sample_x, stride_sample_y, stride_sample_dst, block_nums, block_dims, 0, ids_stride, stream);
        return true;
    };

    if (lanes_used >= WARP_SIZE) {
        if ((env == 1 || env == 32) && table_id == MMVQ_PARAMETERS_GENERIC) {
            return launch(std::integral_constant<int, WARP_SIZE>{});
        }
    } else if (lanes_used >= 16 && small_k) {
        if (env == 1 || env == 16) {
            return launch(std::integral_constant<int, 16>{});
        }
    }
    return false;
}

#if defined(GGML_USE_HIP)
// RDNA4: rows of 1-4 warp passes run on 1 (warp per row), 2 or 4 warps instead of 8; only idle +0.0 partials are dropped, so output is bitwise unchanged.
template <ggml_type type, int c_nwarps, int c_wpr>
static void mul_mat_vec_q_rdna4_short_rows(
        const int c_rows, const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const uint3 nchannels_y, const int nrows_x, const int nrows_dst, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const int nchannels_dst, const int nsamples_dst, const uint32_t ids_stride, const int warp_size, cudaStream_t stream) {
    const dim3 block_nums(nrows_x / ((c_wpr > 0 ? c_wpr : 1) * c_rows), nchannels_dst, nsamples_dst);
    const dim3 block_dims(warp_size, c_nwarps, 1);
#define MMVQ_RDNA4_ROWS(RPB) mul_mat_vec_q_wpr_kernel_launch<type, c_nwarps, RPB, c_wpr>( \
        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst, \
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio, \
        stride_sample_x, stride_sample_y, stride_sample_dst, block_nums, block_dims, ids_stride, stream)
    switch (c_rows) {
        case 2:  MMVQ_RDNA4_ROWS(2); break;
        case 4:  MMVQ_RDNA4_ROWS(4); break;
        default: MMVQ_RDNA4_ROWS(1); break;
    }
#undef MMVQ_RDNA4_ROWS
}

template <ggml_type type>
static bool mul_mat_vec_q_rdna4_short_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const uint3 nchannels_y, const int nrows_x, const int nrows_dst, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const int nchannels_dst, const int nsamples_dst, const uint32_t ids_stride,
        const int cc, const mmvq_parameter_table_id table_id, const int warp_size, cudaStream_t stream) {
    static const int env = [] {
        const char * e = getenv("GGML_CUDA_MMVQ_RDNA4");
        return e != nullptr ? atoi(e) : 1;
    }();
    // 2 rows per block hit slow grid shapes on gfx1201
    static const int rows = [] {
        const char * e = getenv("GGML_CUDA_MMVQ_IDS_WPR_ROWS");
        const int v = e != nullptr ? atoi(e) : 1;
        return v == 2 || v == 4 ? v : 1;
    }();
    // dense rows of 2 to 4 passes are slower than the 8-warp launch on some gfx1201 models, unless forced
    static const bool dense2 = [] {
        const char * e = getenv("GGML_CUDA_MMVQ_RDNA4_DENSE2");
        return e != nullptr && atoi(e) != 0;
    }();

    if ((env & 1) == 0 || table_id != MMVQ_PARAMETERS_RDNA4 || !GGML_CUDA_CC_IS_RDNA4(cc) || warp_size != 32 ||
            fusion.shared_up != nullptr) {
        return false;
    }

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);

    const int nwarps_old            = calc_nwarps(type, 1, table_id);
    const int blocks_per_iter_1warp = vdr * warp_size / qi;
    const int needed                = (ncols_x / qk + blocks_per_iter_1warp - 1) / blocks_per_iter_1warp;
    if (nwarps_old < 2 || needed > 4 || needed >= nwarps_old) {
        return false;
    }

    const char * shape = nullptr;
    if (needed > 2) {
        if (nrows_x % rows != 0 || nwarps_old <= 4 || (ids == nullptr && !dense2)) {
            return false;
        }
        mul_mat_vec_q_rdna4_short_rows<type, 4, 0>(rows, vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y, nrows_x, nrows_dst, stride_row_x,
            stride_col_y, stride_col_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio,
            stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, ids_stride, warp_size, stream);
        shape = "4-warp";
    } else if (needed == 2) {
        if (nrows_x % rows != 0 || (ids == nullptr && !dense2)) {
            return false;
        }
        mul_mat_vec_q_rdna4_short_rows<type, 2, 0>(rows, vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y, nrows_x, nrows_dst, stride_row_x,
            stride_col_y, stride_col_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio,
            stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, ids_stride, warp_size, stream);
        shape = "2-warp";
    } else {
        if (nrows_x % (4*rows) != 0) {
            return false;
        }
        mul_mat_vec_q_rdna4_short_rows<type, 4, 4>(rows, vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y, nrows_x, nrows_dst, stride_row_x,
            stride_col_y, stride_col_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio,
            stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, ids_stride, warp_size, stream);
        shape = "warp per row";
    }

    // thread-safe static init: logs once per type
    [[maybe_unused]] static const bool logged = [&] {
        GGML_LOG_INFO("%s: RDNA4 short-row mat-vec engaged (%s %s, K %d, %s launch, %d rows, was %d warps; GGML_CUDA_MMVQ_RDNA4=0 off)\n",
            __func__, ggml_type_name(type), ids != nullptr ? "MUL_MAT_ID" : "dense", ncols_x, shape, rows, nwarps_old);
        return true;
    }();
    return true;
}
#endif // defined(GGML_USE_HIP)

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, cc, stream);
        return;
    }

#if defined(GGML_USE_HIP)
    const bool dense_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
        fusion.x_scale != nullptr || fusion.gate_scale != nullptr || fusion.shared_up != nullptr;
    const bool dense_on = mmvq_hip_dense_unroll_env() != 0 || ggml_cuda_mmvq_wide_supported(type, cc, ncols_x, nrows_x, ncols_dst);
    if (dense_on && !has_ids && !dense_fusion && type_dst == GGML_TYPE_F32 && nchannels_dst == 1 && nsamples_dst == 1) {
        mmvq_dense_args args = {};
        args.x[0]              = vx;
        args.dst[0]            = (float *) dst;
        args.nrows[0]          = nrows_x;
        args.stride_col_dst[0] = stride_col_dst;
        if (mmvq_dense<type>(args, 1, vy, ncols_x, ncols_dst, stride_row_x, stride_col_y, stream)) {
            return;
        }
    }
#endif // defined(GGML_USE_HIP)
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const bool dense_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
        fusion.x_scale != nullptr || fusion.gate_scale != nullptr || fusion.shared_up != nullptr;
    if (!has_ids && !dense_fusion && type_dst == GGML_TYPE_F32 && nchannels_dst == 1 && nsamples_dst == 1) {
        mmvq_dense_args args = {};
        args.x[0]              = vx;
        args.dst[0]            = (float *) dst;
        args.nrows[0]          = nrows_x;
        args.stride_col_dst[0] = stride_col_dst;
        if (mmvq_dense<type>(args, 1, vy, ncols_x, ncols_dst, stride_row_x, stride_col_y, stream)) {
            return;
        }
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    const bool has_fusion = mmvq_has_fusion(fusion);
    GGML_ASSERT((ncols_dst == 1 || !has_fusion) && "fusion only supported for ncols_dst=1");

    // Avoid compiling a second GB10 kernel for types whose block width does not change.
    static constexpr bool can_halve_iters =
        calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10, false, true) != calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10);
    const auto flags = ncols_dst == 1 ? mmvq_flags_ncols_dst_1<type>(cc, table_id, warp_size, ncols_x, has_ids) : std::pair<bool, bool>{};
    const bool small_k     = flags.first;
    const bool halve_iters = can_halve_iters && flags.second;

    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb    = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const bool shared_expert = ncols_dst == 1 && fusion.shared_up != nullptr;
    const dim3 block_nums((int64_t(nrows_x) + rpb - 1) / rpb, nchannels_dst + shared_expert, nsamples_dst);
    const dim3 block_dims(warp_size, nwarps);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);

    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
    };

    if constexpr (mmvq_wpr_type(type)) {
        if (ncols_dst == 1 && mul_mat_vec_q_wpr_launch<type>(
                vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, ids_stride,
                cc, table_id, warp_size, stream)) {
            return;
        }
    }

#if defined(GGML_USE_HIP)
    if constexpr (mmvq_wpr_type(type)) {
        if (ncols_dst == 1 && mul_mat_vec_q_rdna4_short_launch<type>(
                vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, ids_stride,
                cc, table_id, warp_size, stream)) {
            return;
        }
    }
#endif // defined(GGML_USE_HIP)

    if constexpr (type == GGML_TYPE_NVFP4) {
        if (ncols_dst == 1 && mul_mat_vec_q_nvfp4_pack_launch<type>(
                vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, ids_stride,
                cc, table_id, warp_size, small_k, stream)) {
            return;
        }
    }

    // sm_75: 2 rows per block share the q8_1 loads; a row's sum does not depend on the rows per block
    if constexpr (type != GGML_TYPE_Q3_K) {
        const bool two_rows = ncols_dst == 1 && !small_k && !halve_iters && !has_ids && fusion.shared_up == nullptr && nrows_x % 2 == 0 &&
            table_id == MMVQ_PARAMETERS_TURING && GGML_CUDA_CC_IS_NVIDIA(cc) &&
            ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING;
        if (two_rows) {
            const ggml_cuda_kernel_launch_params launch_params_rpb2(dim3(nrows_x / 2, nchannels_dst, nsamples_dst), block_dims, 0, stream);
            const auto launch_rpb2 = [&](auto kernel) {
                ggml_cuda_kernel_launch(kernel, launch_params_rpb2,
                    vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            };
            if (has_fusion) {
                launch_rpb2(mul_mat_vec_q<type, 1, true,  false, false, 0, 2>);
            } else {
                launch_rpb2(mul_mat_vec_q<type, 1, false, false, false, 0, 2>);
            }
            return;
        }
    }

    if (ncols_dst == 1) {
        const auto launch_single = [&](auto fusion_tag) {
            constexpr bool fused = decltype(fusion_tag)::value;
            if (small_k) {
                launch(mul_mat_vec_q<type, 1, fused, true>);
            } else if (halve_iters) {
                launch(mul_mat_vec_q<type, 1, fused, false, can_halve_iters>);
            } else {
                launch(mul_mat_vec_q<type, 1, fused>);
            }
        };
        if (has_fusion) {
            launch_single(std::true_type{});
        } else {
            launch_single(std::false_type{});
        }
        return;
    }

    switch (ncols_dst) {
        case 2: launch(mul_mat_vec_q<type, 2, false>); break;
        case 3: launch(mul_mat_vec_q<type, 3, false>); break;
        case 4: launch(mul_mat_vec_q<type, 4, false>); break;
        case 5: launch(mul_mat_vec_q<type, 5, false>); break;
        case 6: launch(mul_mat_vec_q<type, 6, false>); break;
        case 7: launch(mul_mat_vec_q<type, 7, false>); break;
        case 8: launch(mul_mat_vec_q<type, 8, false>); break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_XXXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_XXXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_q8_1_once_enabled() {
#if defined(GGML_USE_HIP)
    return ggml_hip_step_part(GGML_HIP_STEP_Q8_1);
#elif defined(GGML_USE_MUSA)
    return false;
#else
    static const bool enabled = [] { const char * env = getenv("GGML_CUDA_Q8_1_ONCE"); return env != nullptr && atoi(env) != 0; }();
    return enabled;
#endif
}

// the tensor whose values src1 has in the same order, when its q8_1 rows need no padding: src1 itself or the source of a reshape of all of it
static const ggml_tensor * mmvq_q8_1_once_producer(const ggml_tensor * src1) {
    if (src1->type != GGML_TYPE_F32 || src1->ne[0] % MATRIX_ROW_PADDING != 0 || !ggml_is_contiguous(src1)) {
        return nullptr;
    }
    const ggml_tensor * t = src1;
    while (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) {
        t = t->src[0];
        if (t == nullptr) {
            return nullptr;
        }
    }
    return t->type == GGML_TYPE_F32 && t->data == src1->data && ggml_nelements(t) == ggml_nelements(src1) && ggml_is_contiguous(t) &&
        t->ne[0] % QK8_1 == 0 ? t : nullptr;
}

void * ggml_cuda_q8_1_once_put(ggml_backend_cuda_context & ctx, const ggml_tensor * out) {
    ggml_cuda_q8_1_once & once = ctx.q8_1_once;
    if (once.cgraph == nullptr || once.failed) {
        return nullptr;
    }
    if (!once.scanned) {
        once.scanned = true;
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        for (int i = 0; i < once.cgraph->n_nodes; ++i) {
            const ggml_tensor * t = once.cgraph->nodes[i];
            if ((t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID) || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                continue;
            }
            const int64_t ncols = t->src[1]->ne[t->op == GGML_OP_MUL_MAT ? 1 : 2];
            if (ggml_cuda_should_use_mmvq(t->src[0]->type, cc, ncols)) {
                if (const ggml_tensor * p = mmvq_q8_1_once_producer(t->src[1])) {
                    once.rows.emplace(p, nullptr);
                }
            }
        }
    }
    const auto it = once.rows.find(out);
    if (it == once.rows.end()) {
        return nullptr;
    }
    if (it->second == nullptr) {
        const size_t size = GGML_PAD(ggml_nelements(out) / QK8_1 * sizeof(block_q8_1), 256);
        if (once.used + size > ggml_cuda_q8_1_once::SIZE) {
            return nullptr;
        }
        if (once.data == nullptr) {
            void * ptr = nullptr;
            if (cudaMalloc(&ptr, ggml_cuda_q8_1_once::SIZE) != cudaSuccess) {
                (void) cudaGetLastError();
                once.failed = true;
                return nullptr;
            }
            once.data = (char *) ptr;
        }
        it->second = once.data + once.used;
        once.used += size;
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
#if defined(GGML_USE_HIP)
            GGML_LOG_INFO("%s: the kernel of %s also writes its q8_1 rows (GGML_HIP_STEP_FUSE=1)\n", __func__, out->name);
#else
            GGML_LOG_INFO("%s: the kernel of %s also writes its q8_1 rows (GGML_CUDA_Q8_1_ONCE=1)\n", __func__, out->name);
#endif // defined(GGML_USE_HIP)
        }
    }
    return it->second;
}

const void * ggml_cuda_q8_1_once_get(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    const ggml_cuda_q8_1_once & once = ctx.q8_1_once;
    if (once.cgraph == nullptr || once.used == 0) {
        return nullptr;
    }
    const ggml_tensor * p = mmvq_q8_1_once_producer(src1);
    if (p == nullptr) {
        return nullptr;
    }
    const auto it = once.rows.find(p);
    return it == once.rows.end() ? nullptr : it->second;
}

// [TAG_CONVERT_SCRATCH] the q8_1 rows of src1 for MMVQ: the ones its producer wrote, else src1 quantized into src1_q8_1
static const void * mmvq_get_src1_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_cuda_pool_alloc<char> & src1_q8_1, cudaStream_t stream,
        const bool reuse = true) {
    if (const void * src1_q8_1_d = ggml_cuda_q8_1_once_get(ctx, src1)) {
        return src1_q8_1_d;
    }
    if (const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1)) {
        return src1_q8_1_d;
    }
    const size_t  ts_src1     = ggml_type_size(src1->type);
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    const size_t  nbytes_src1_q8_1 = src1->ne[3]*src1->ne[2] * src1->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
    if (!reuse && ggml_cuda_softcap_relu_sqr_enabled()) {
        if (const void * src1_q8_1_d = ggml_cuda_src1_cache_peek(ctx, src1)) {
            ctx.src1_cache.n_hit++;
            return src1_q8_1_d;
        }
    }
    // a previous MUL_MAT of the same graph may have quantized the same src1 already
    bool   src1_q8_1_cached = false;
    void * src1_q8_1_reuse  = reuse ? ggml_cuda_src1_cache_get(ctx, src1, /*layout =*/ 0, nbytes_src1_q8_1, &src1_q8_1_cached) : nullptr;
    if (src1_q8_1_cached) {
        return src1_q8_1_reuse;
    }
    char * src1_q8_1_ptr = src1_q8_1_reuse ? (char *) src1_q8_1_reuse : src1_q8_1.alloc(nbytes_src1_q8_1);
    quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1_ptr, src1->ne[0], src1->nb[1] / ts_src1, src1->nb[2] / ts_src1, src1->nb[3] / ts_src1,
        ne10_padded, src1->ne[1], src1->ne[2], src1->ne[3], stream);
    return src1_q8_1_ptr;
}

// Grouped MMVQ is only used on NVIDIA GPUs, see ggml_cuda_mul_mat_vec_q_group_supported.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <ggml_type type, int c_ncols_dst, bool small_k = false>
static void mul_mat_vec_q_group_launch(
        mmvq_group_args args, const void * vy, const int ncols_x, const int stride_col_y,
        const int warp_size, const mmvq_parameter_table_id table_id, cudaStream_t stream) {
    const int nwarps = calc_nwarps(type, c_ncols_dst, table_id, small_k);
    const int rpb    = calc_rows_per_block(type, c_ncols_dst, table_id, small_k, nwarps);
    uint32_t nblocks = 0;
    for (int m = 0; m < args.n; ++m) {
        nblocks += (args.stride_col_dst[m] + rpb - 1) / rpb;
        args.block_end[m] = nblocks;
    }

    const dim3 block_nums(nblocks, 1, 1);
    const dim3 block_dims(warp_size, nwarps);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    // x, dst and their strides come from args, a group has no ids, fusion, channels or samples
    const uint3 one = init_fastdiv_values(1);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, false, 0, 0, 0, mmvq_group_args>, launch_params,
        nullptr, vy, nullptr, ggml_cuda_mm_fusion_args_device{}, nullptr, GGML_TYPE_F32, (uint32_t) ncols_x, 0u, one, 0u, (uint32_t) stride_col_y, 0u,
        one, 0u, 0u, 0u, one, 0u, 0u, 0u, 0u, args);
}

template <ggml_type type>
static void mul_mat_vec_q_group_switch_ncols_dst(
        const mmvq_group_args & args, const void * vy, const int ncols_x, const int ncols_dst, const int stride_col_y,
        cudaStream_t stream) {
    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);

    const int                     device    = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int                     warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    static_assert(MMVQ_MAX_GROUP_BATCH_SIZE <= 4, "the switch below handles 1 to 4 src1 columns");
    switch (ncols_dst) {
        case 1:
            // small_k as each MUL_MAT alone gets it, so the outputs match the ungrouped launch; halve_iters needs the cc 12.1 table, which groups never get
            if (mmvq_flags_ncols_dst_1<type>(cc, table_id, warp_size, ncols_x, /*has_ids =*/ false).first) {
                mul_mat_vec_q_group_launch<type, 1, true>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream);
            } else {
                mul_mat_vec_q_group_launch<type, 1>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream);
            }
            break;
        case 2: mul_mat_vec_q_group_launch<type, 2>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        case 3: mul_mat_vec_q_group_launch<type, 3>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        case 4: mul_mat_vec_q_group_launch<type, 4>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

// Calls f with type as an std::integral_constant if MMVQ groups support it, returns whether they do.
template <typename F>
static bool mul_mat_vec_q_group_switch_type(const ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_Q4_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});    return true;
        case GGML_TYPE_Q8_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});    return true;
        case GGML_TYPE_MXFP4:   f(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});   return true;
        case GGML_TYPE_Q2_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});    return true;
        case GGML_TYPE_Q3_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});    return true;
        case GGML_TYPE_Q4_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});    return true;
        case GGML_TYPE_Q5_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});    return true;
        case GGML_TYPE_Q6_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});    return true;
        case GGML_TYPE_IQ2_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); return true;
        case GGML_TYPE_IQ2_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  return true;
        case GGML_TYPE_IQ3_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ4_NL:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{});  return true;
        case GGML_TYPE_IQ4_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});  return true;
        case GGML_TYPE_IQ3_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   return true;
        // a subset of weight types to limit compile time, the others run each MUL_MAT alone; not NVFP4: its MUL_MATs always carry a scale in src[2], which groups do not take
        default:                return false;
    }
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    return mul_mat_vec_q_group_switch_type(type, [](auto) {});
}

void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_ASSERT(n >= 1 && n <= MMVQ_MAX_GROUP_SIZE);

    const ggml_tensor * src1 = dsts[0]->src[1];
    const int64_t       ne10 = src1->ne[0];
    const int64_t       ne11 = src1->ne[1];
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1));
    GGML_ASSERT(ne11 <= MMVQ_MAX_GROUP_BATCH_SIZE && src1->ne[2] == 1 && src1->ne[3] == 1);

    for (int i = 0; i < n; ++i) {
        const ggml_tensor * src0 = dsts[i]->src[0];
        GGML_ASSERT(dsts[i]->src[1] == src1 && ggml_is_matrix(src0) && src0->nb[0] == ggml_type_size(src0->type));
        // the weight padding is not cleared here, see ggml_cuda_mul_mat_vec_q
        GGML_ASSERT(ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        GGML_ASSERT(dsts[i]->type == GGML_TYPE_F32 && ggml_is_contiguous(dsts[i]) && dsts[i]->ne[0] == src0->ne[1]);
    }

    cudaStream_t stream = ctx.stream();

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

    // one launch per weight type, in the order of first appearance
    bool done[MMVQ_MAX_GROUP_SIZE] = {};
    for (int i = 0; i < n; ++i) {
        if (done[i]) {
            continue;
        }
        const ggml_type type = dsts[i]->src[0]->type;

        mmvq_group_args args = {};
        for (int j = i; j < n; ++j) {
            const ggml_tensor * src0 = dsts[j]->src[0];
            if (done[j] || src0->type != type) {
                continue;
            }
            args.x[args.n]              = src0->data;
            args.dst[args.n]            = (float *) dsts[j]->data;
            args.stride_row_x[args.n]   = src0->nb[1] / ggml_type_size(type);
            args.stride_col_dst[args.n] = dsts[j]->ne[0];
            args.n++;
            done[j] = true;
        }

        const bool supported = mul_mat_vec_q_group_switch_type(type, [&](auto type_tag) {
            mul_mat_vec_q_group_switch_ncols_dst<decltype(type_tag)::value>(args, src1_q8_1_d, ne10, ne11, ne10_padded/QK8_1, stream);
        });
        GGML_ASSERT(supported);
    }
}

#else // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_UNUSED_VARS(ctx, dsts, n);
    GGML_ABORT("MMVQ groups are not supported on HIP and MUSA");
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    GGML_UNUSED(type);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const void * src1_q8_1_ext) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                           dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == dst->type && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = src1_q8_1_ext != nullptr ? src1_q8_1_ext :
        mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream, /*reuse =*/ ids == nullptr);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, GGML_TYPE_F32, ne00, row_diff, src1_ncols, row_diff, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

bool ggml_cuda_mul_mat_vec_q_multi_supported(const ggml_type type, const int64_t ne11, const int cc) {
#if defined(GGML_USE_HIP)
    if (ne11 < 1 || ne11 > MMVQ_MAX_BATCH_SIZE) {
        return false;
    }
    const bool hip_multi = ggml_hip_mmvq_multi_enabled();
    if (!(hip_multi ? mmvq_dense_type(type) : mmvq_dense_stock_type(type))) {
        return false;
    }
    return hip_multi && GGML_CUDA_CC_IS_AMD(cc);
#endif // defined(GGML_USE_HIP)
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const mmvq_parameter_table_id table_id = get_device_table_id(cc);
    return mmvq_dense_type(type) && ne11 >= 1 && ne11 <= MMVQ_MAX_BATCH_SIZE &&
        (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_TURING);
#else
    GGML_UNUSED_VARS(type, ne11, cc);
    return false;
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

// The src1 q8_1 cache of the CUDA context, where this build has one (a context without src1_cache: no reuse).
// The call depends on the context type, so it is only looked up where the member exists.
template <typename C, typename = void>
struct mmvq_has_src1_cache : std::false_type {};
template <typename C>
struct mmvq_has_src1_cache<C, std::void_t<decltype(std::declval<C &>().src1_cache)>> : std::true_type {};

template <typename C>
static void * mmvq_multi_src1_cache_get(C & ctx, const ggml_tensor * src1, const size_t nbytes, bool * hit) {
    *hit = false;
    if constexpr (mmvq_has_src1_cache<C>::value) {
        static const bool reuse_disabled = [] { const char * e = getenv("GGML_CUDA_DISABLE_Q8_1_REUSE"); return e != nullptr && atoi(e) != 0; }();
        if (reuse_disabled) {
            return nullptr;
        }
        const bool enabled = ctx.src1_cache.enabled;
        ctx.src1_cache.enabled = true;
        void * ptr = ggml_cuda_src1_cache_get(ctx, src1, /*layout =*/ 0, nbytes, hit);
        ctx.src1_cache.enabled = enabled;
        return ptr;
    } else {
        GGML_UNUSED_VARS(ctx, src1, nbytes);
        return nullptr;
    }
}

// One column: matrices that each take the unrolled few-row launch alone (at most 512 rows in all, a long K) share one launch.
bool ggml_cuda_mul_mat_vec_q_multi_ncols1_ok(const ggml_type type, const int64_t ne00, const int64_t nrows_total, const int cc) {
#if defined(GGML_USE_HIP)
    static const bool disabled = [] { const char * e = getenv("GGML_CUDA_MMVQ_MULTI_NCOLS1"); return e != nullptr && atoi(e) == 0; }();
    const bool hip_multi = ggml_hip_mmvq_multi_enabled();
    if (disabled || !(hip_multi ? mmvq_dense_type(type) : mmvq_dense_stock_type(type))) {
        return false;
    }
    const mmvq_parameter_table_id table_id = get_device_table_id(cc);
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
#define MMVQ_NCOLS1_CASE(T) \
    case T: return mmvq_dense_unroll<T>(ne00, nrows_total, 1, table_id, warp_size) || \
                   mmvq_hip_ncols1_ok<T>(ne00, cc, table_id, warp_size)
    switch (type) {
        MMVQ_NCOLS1_CASE(GGML_TYPE_Q8_0);
        MMVQ_NCOLS1_CASE(GGML_TYPE_Q4_K);
        MMVQ_NCOLS1_CASE(GGML_TYPE_Q5_K);
        MMVQ_NCOLS1_CASE(GGML_TYPE_Q6_K);
        MMVQ_NCOLS1_CASE(GGML_TYPE_IQ4_XS);
        MMVQ_NCOLS1_CASE(GGML_TYPE_IQ3_XXS);
        MMVQ_NCOLS1_CASE(GGML_TYPE_IQ4_NL);
        MMVQ_NCOLS1_CASE(GGML_TYPE_Q4_0);
        default: return false;
    }
#undef MMVQ_NCOLS1_CASE
#endif // defined(GGML_USE_HIP)
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool disabled = [] { const char * e = getenv("GGML_CUDA_MMVQ_MULTI_NCOLS1"); return e != nullptr && atoi(e) == 0; }();
    if (disabled || !mmvq_dense_type(type)) {
        return false;
    }
    const mmvq_parameter_table_id table_id = get_device_table_id(cc);
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    switch (type) {
        case GGML_TYPE_Q8_0:    return mmvq_dense_unroll<GGML_TYPE_Q8_0>   (ne00, nrows_total, 1, table_id, warp_size);
        case GGML_TYPE_Q4_K:    return mmvq_dense_unroll<GGML_TYPE_Q4_K>   (ne00, nrows_total, 1, table_id, warp_size);
        case GGML_TYPE_Q5_K:    return mmvq_dense_unroll<GGML_TYPE_Q5_K>   (ne00, nrows_total, 1, table_id, warp_size);
        case GGML_TYPE_Q6_K:    return mmvq_dense_unroll<GGML_TYPE_Q6_K>   (ne00, nrows_total, 1, table_id, warp_size);
        case GGML_TYPE_IQ4_XS:  return mmvq_dense_unroll<GGML_TYPE_IQ4_XS> (ne00, nrows_total, 1, table_id, warp_size);
        case GGML_TYPE_IQ3_XXS: return mmvq_dense_unroll<GGML_TYPE_IQ3_XXS>(ne00, nrows_total, 1, table_id, warp_size);
        default:                return false;
    }
#else
    GGML_UNUSED_VARS(type, ne00, nrows_total, cc);
    return false;
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

void ggml_cuda_mul_mat_vec_q_multi(ggml_backend_cuda_context & ctx, const int n, const ggml_tensor * const * src0, const ggml_tensor * src1,
        ggml_tensor * const * dst) {
#if defined(GGML_USE_HIP)
    GGML_ASSERT(n >= 2 && n <= MMVQ_MULTI_MAX);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) && src1->ne[2] == 1 && src1->ne[3] == 1);
    const ggml_type type = src0[0]->type;
    const int64_t   ne10 = src1->ne[0];
    const int64_t   ne11 = src1->ne[1];
    GGML_ASSERT(ggml_cuda_mul_mat_vec_q_multi_supported(type, ne11, ggml_cuda_info().devices[ctx.device].cc));

    mmvq_dense_args args = {};
    for (int m = 0; m < n; ++m) {
        GGML_ASSERT(src0[m]->type == type && src0[m]->ne[0] == ne10 && src0[m]->nb[1] == src0[0]->nb[1] && ggml_is_matrix(src0[m]));
        GGML_ASSERT(dst[m]->type == GGML_TYPE_F32 && ggml_is_contiguous(dst[m]) && dst[m]->ne[0] == src0[m]->ne[1] && dst[m]->ne[1] == ne11);
        args.x[m]              = src0[m]->data;
        args.dst[m]            = (float *) dst[m]->data;
        args.nrows[m]          = src0[m]->ne[1];
        args.stride_col_dst[m] = dst[m]->nb[1] / sizeof(float);
    }

    cudaStream_t stream = ctx.stream();

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;
    const bool    hip_multi   = ggml_hip_mmvq_multi_enabled();
    const void *  src1_q8_1_d = ggml_cuda_q8_1_once_get(ctx, src1);
    if (hip_multi && src1_q8_1_d == nullptr) {
        src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    }
    bool   src1_q8_1_cached = src1_q8_1_d != nullptr;
    void * src1_q8_1_reuse  = !src1_q8_1_d && (ne11 == 1 || hip_multi) ?
        mmvq_multi_src1_cache_get(ctx, src1, nbytes_q8_1, &src1_q8_1_cached) : nullptr;
    ggml_cuda_pool_alloc<char> src1_q8_1_own(ctx.pool());
    char * src1_q8_1 = nullptr;
    if (src1_q8_1_d == nullptr) {
        src1_q8_1   = src1_q8_1_reuse ? (char *) src1_q8_1_reuse : src1_q8_1_own.alloc(nbytes_q8_1);
        src1_q8_1_d = src1_q8_1;
    }
    const int64_t s11 = src1->nb[1] / sizeof(float);
    if (!src1_q8_1_cached) {
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1, ne10, s11, s11*ne11, s11*ne11, ne10_padded, ne11, 1, 1, stream);
    }

    const int stride_row_x = src0[0]->nb[1] / ggml_type_size(type);
    const int stride_col_y = ne10_padded / QK8_1;

    bool ok = false;
    switch (type) {
        case GGML_TYPE_Q8_0:    ok = mmvq_dense<GGML_TYPE_Q8_0>   (args, n, src1_q8_1_d, ne10, ne11, stride_row_x, stride_col_y, stream); break;
        case GGML_TYPE_Q4_K:    ok = mmvq_dense<GGML_TYPE_Q4_K>   (args, n, src1_q8_1_d, ne10, ne11, stride_row_x, stride_col_y, stream); break;
        case GGML_TYPE_Q5_K:    ok = mmvq_dense<GGML_TYPE_Q5_K>   (args, n, src1_q8_1_d, ne10, ne11, stride_row_x, stride_col_y, stream); break;
        case GGML_TYPE_Q6_K:    ok = mmvq_dense<GGML_TYPE_Q6_K>   (args, n, src1_q8_1_d, ne10, ne11, stride_row_x, stride_col_y, stream); break;
        case GGML_TYPE_IQ4_XS:  ok = mmvq_dense<GGML_TYPE_IQ4_XS> (args, n, src1_q8_1_d, ne10, ne11, stride_row_x, stride_col_y, stream); break;
        case GGML_TYPE_IQ3_XXS: ok = mmvq_dense<GGML_TYPE_IQ3_XXS>(args, n, src1_q8_1_d, ne10, ne11, stride_row_x, stride_col_y, stream); break;
        case GGML_TYPE_IQ4_NL:  ok = mmvq_dense<GGML_TYPE_IQ4_NL> (args, n, src1_q8_1_d, ne10, ne11, stride_row_x, stride_col_y, stream); break;
        case GGML_TYPE_Q4_0:    ok = mmvq_dense<GGML_TYPE_Q4_0>   (args, n, src1_q8_1_d, ne10, ne11, stride_row_x, stride_col_y, stream); break;
        default: break;
    }
    GGML_ASSERT(ok);
    return;
#endif // defined(GGML_USE_HIP)
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    GGML_ASSERT(n >= 2 && n <= MMVQ_MULTI_MAX);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) && src1->ne[2] == 1 && src1->ne[3] == 1);
    const ggml_type type = src0[0]->type;
    const int64_t   ne10 = src1->ne[0];
    const int64_t   ne11 = src1->ne[1];
    GGML_ASSERT(ggml_cuda_mul_mat_vec_q_multi_supported(type, ne11, ggml_cuda_info().devices[ctx.device].cc));

    mmvq_dense_args args = {};
    for (int m = 0; m < n; ++m) {
        GGML_ASSERT(src0[m]->type == type && src0[m]->ne[0] == ne10 && src0[m]->nb[1] == src0[0]->nb[1] && ggml_is_matrix(src0[m]));
        GGML_ASSERT(dst[m]->type == GGML_TYPE_F32 && ggml_is_contiguous(dst[m]) && dst[m]->ne[0] == src0[m]->ne[1] && dst[m]->ne[1] == ne11);
        args.x[m]              = src0[m]->data;
        args.dst[m]            = (float *) dst[m]->data;
        args.nrows[m]          = src0[m]->ne[1];
        args.stride_col_dst[m] = dst[m]->nb[1] / sizeof(float);
    }

    cudaStream_t stream = ctx.stream();

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;
    // one column: reuse the q8_1 copy of src1 that a mat-vec before made, as a single mul_mat_vec_q would, where the build has a src1 cache
    bool   src1_q8_1_cached = false;
    const void * src1_q8_1_once = ggml_cuda_q8_1_once_get(ctx, src1);
    void * src1_q8_1_reuse  = ne11 == 1 && !src1_q8_1_once ? mmvq_multi_src1_cache_get(ctx, src1, nbytes_q8_1, &src1_q8_1_cached) : nullptr;
    ggml_cuda_pool_alloc<char> src1_q8_1_own(ctx.pool());
    char * src1_q8_1 = nullptr;
    if (src1_q8_1_once) {
        src1_q8_1        = (char *) const_cast<void *>(src1_q8_1_once);
        src1_q8_1_cached = true;
    } else {
        src1_q8_1 = src1_q8_1_reuse ? (char *) src1_q8_1_reuse : src1_q8_1_own.alloc(nbytes_q8_1);
    }
    const int64_t s11 = src1->nb[1] / sizeof(float);
    if (!src1_q8_1_cached) {
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1, ne10, s11, s11*ne11, s11*ne11, ne10_padded, ne11, 1, 1, stream);
    }

    const int stride_row_x = src0[0]->nb[1] / ggml_type_size(type);
    const int stride_col_y = ne10_padded / QK8_1;

    bool ok = false;
    switch (type) {
        case GGML_TYPE_Q8_0:    ok = mmvq_dense<GGML_TYPE_Q8_0>   (args, n, src1_q8_1, ne10, ne11, stride_row_x, stride_col_y, stream); break;
        case GGML_TYPE_Q4_K:    ok = mmvq_dense<GGML_TYPE_Q4_K>   (args, n, src1_q8_1, ne10, ne11, stride_row_x, stride_col_y, stream); break;
        case GGML_TYPE_Q5_K:    ok = mmvq_dense<GGML_TYPE_Q5_K>   (args, n, src1_q8_1, ne10, ne11, stride_row_x, stride_col_y, stream); break;
        case GGML_TYPE_Q6_K:    ok = mmvq_dense<GGML_TYPE_Q6_K>   (args, n, src1_q8_1, ne10, ne11, stride_row_x, stride_col_y, stream); break;
        case GGML_TYPE_IQ4_XS:  ok = mmvq_dense<GGML_TYPE_IQ4_XS> (args, n, src1_q8_1, ne10, ne11, stride_row_x, stride_col_y, stream); break;
        case GGML_TYPE_IQ3_XXS: ok = mmvq_dense<GGML_TYPE_IQ3_XXS>(args, n, src1_q8_1, ne10, ne11, stride_row_x, stride_col_y, stream); break;
        default: break;
    }
    GGML_ASSERT(ok);
#else
    GGML_UNUSED_VARS(ctx, n, src0, src1, dst);
    GGML_ABORT("fatal error");
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}
