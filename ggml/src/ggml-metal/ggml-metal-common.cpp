// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "ggml-metal-common.h"
#include "ggml-metal-fusion.h"

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstdlib>
#include <atomic>
#include <vector>

// must stay in sync with the kernel_fwht_<type>_<N> templates in misc.metal. Widths up to
// 512 run on the simdgroup kernel and need no threadgroup memory. The wider ones allocate
// float[N] per threadgroup, so they are only available where that fits.
static bool ggml_metal_fwht_supported_size(int64_t n, size_t max_tg_mem) {
    if (n == 64 || n == 128 || n == 256 || n == 512) {
        return true;
    }

    if (n == 1024 || n == 2048 || n == 4096 || n == 8192) {
        return (size_t) n * sizeof(float) <= max_tg_mem;
    }

    return false;
}

// the FWHT kernels handle a Hadamard-hinted MUL_MAT only under these conditions. supports_op
// and the dispatch must ask the same question: an F16 src1 that is admitted but then falls
// through reaches the generic path, which has no F32 src0 by F16 src1 kernel.
bool ggml_metal_op_mul_mat_use_fwht(const struct ggml_tensor * op, size_t max_tg_mem) {
    return ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD && op->type == GGML_TYPE_F32 &&
           (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) && ggml_is_contiguous(op->src[1]) &&
           ggml_is_contiguous(op) && ggml_are_same_shape(op->src[1], op) &&
           ggml_metal_fwht_supported_size(op->src[1]->ne[0], max_tg_mem);
}

bool ggml_metal_op_mul_mat_use_mm(const struct ggml_tensor * op, bool has_simdgroup_mm) {
    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne11 = op->src[1]->ne[1];

    return !ggml_is_transposed(op->src[0]) &&
           !ggml_is_transposed(op->src[1]) &&
           has_simdgroup_mm && ne11 > 8 && ne00 >= 32;
}

int64_t ggml_metal_gdn_blocks_min(void) {
    static const int64_t n_min = [] {
        const char * env = getenv("GGML_METAL_GDN_BLOCKS");
        const int n = env ? atoi(env) : 0;
        return (int64_t) (n == 0 ? 0 : n == 1 ? 128 : std::max(n, 16));
    }();

    return n_min;
}

int64_t ggml_metal_conv_rows_min(void) {
    static const int64_t n_min = [] {
        const char * env = getenv("GGML_METAL_CONV_ROWS");
        const int n = env ? atoi(env) : 0;
        return (int64_t) (n == 0 ? 0 : n == 1 ? 128 : std::max(n, 32));
    }();

    return n_min;
}

int ggml_metal_mm_f16_act_mode(void) {
    static const int mode = [] {
        const char * env = getenv("GGML_METAL_MM_F16_ACT");
        const int val = env != nullptr ? atoi(env) : 0;
        return val == 1 || val == 2 ? val : 0;
    }();

    return mode;
}

bool ggml_metal_op_mul_mat_f16_act_shape(const struct ggml_tensor * op, int mode) {
    if (mode == 0 || op->op != GGML_OP_MUL_MAT) {
        return false;
    }

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    // an explicit F32 or BF16 src1 precision forbids rounding the activations to f16
    const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
    if (prec_src1 == GGML_PREC_F32 || prec_src1 == GGML_PREC_BF16) {
        return false;
    }

    // every other src0 type has a kernel_mul_mm_tensor_<type>_f16 instantiation
    if (src1->type != GGML_TYPE_F32 || src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16) {
        return false;
    }

    // the conversion reads float4 and writes half4 rows
    if (src1->ne[0] % 4 != 0 || src1->nb[0] != sizeof(float) ||
        src1->nb[1] % 16 != 0 || src1->nb[2] % 16 != 0 || src1->nb[3] % 16 != 0) {
        return false;
    }

    if (!ggml_metal_op_mul_mat_use_mm(op, true)) {
        return false;
    }

    if (mode == 2) {
        return true;
    }

    // the conversion is one more dispatch with a barrier on each side: below 128 rows or 4 GFLOP it costs more than it saves
    const double flop = 2.0*(double) src0->ne[0]*(double) src0->ne[1]*(double) ggml_nrows(src1);

    return src1->ne[1] >= 128 && flop >= 4e9;
}

static std::atomic<bool> g_hc_branch_nax { false };

void ggml_metal_hc_branch_set_nax(bool has_nax) {
    g_hc_branch_nax = has_nax;
}

int64_t ggml_metal_hc_branch_min_rows(void) {
    static const int64_t min_rows = [] {
        const char * env = getenv("GGML_METAL_HC_BRANCH");
        const long long val = env != nullptr ? atoll(env) : 0;
        return val == 1 ? (int64_t) 256 : val >= 16 ? (int64_t) val : (int64_t) 0;
    }();

    return g_hc_branch_nax ? min_rows : 0;
}

int64_t ggml_metal_mm_nax_min_rows(void) {
    static const int64_t min_rows = [] {
        const char * env = getenv("GGML_METAL_MM_NAX");
        const long long val = env != nullptr ? atoll(env) : 0;
        if (val == 1) {
            return (int64_t) 1024; // the f16 copy of the weights pays off from about 1000 src1 rows
        }
        return val >= 16 ? (int64_t) val : (int64_t) 0;
    }();

    return min_rows;
}

bool ggml_metal_op_mul_mat_nax_shape(const struct ggml_tensor * op, int64_t min_rows) {
    if (min_rows <= 0 || !ggml_metal_op_mul_mat_f16_act_shape(op, 2)) {
        return false;
    }

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    // the formats with a kernel_mul_mm_dq_<type>_f16 instantiation (kernels/mul_mm_tensor.metal NAX_QTYPES), and F16
    switch (src0->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_TQ2_0:
            break;
        default:
            return false;
    }

    return src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
           src0->ne[0] % 32 == 0 && src1->ne[1] >= min_rows &&
           (src0->type != GGML_TYPE_F16 || (src0->nb[0] == sizeof(ggml_fp16_t) && src0->nb[1] % 16 == 0)) &&
           op->nb[0] == sizeof(float) && op->nb[1] == op->ne[0]*sizeof(float) &&
           // bound the f16 copy of the weights (keeps e.g. a 248K-row output head off this path)
           (uint64_t) src0->ne[0]*(uint64_t) src0->ne[1]*sizeof(ggml_fp16_t) <= 512ull*1024*1024;
}

bool ggml_metal_mul_mm_id_map0_supported_ne20(int64_t ne20) {
    // keep in sync with the kernel_mul_mm_id_map0_ne20_* instantiations in kernels/mul_mm.metal
    return (ne20 >= 1 && ne20 <= 24) || ne20 == 32;
}

bool ggml_metal_op_mul_mat_id_use_mm(const struct ggml_tensor * op, bool has_simdgroup_mm) {
    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne02 = op->src[0]->ne[2];
    const int64_t ne21 = op->src[2]->ne[1];

    if (!(has_simdgroup_mm && ne00 >= 64 && ne02 <= 1024 && ne21 >= 32)) {
        return false;
    }

    // the grouped kernel needs an id map kernel for this n_expert_used, and the map keeps the per
    // expert counters and the ids of a threadgroup of tokens in threadgroup memory (32 KiB on every
    // Apple GPU); otherwise the mat-vec kernel handles the op
    const int64_t ne20 = op->src[2]->ne[0];
    const size_t  smem = GGML_PAD(2*(size_t) ne02*sizeof(uint32_t) + (size_t) ne02*ne20*sizeof(uint16_t), 16);

    return ggml_metal_mul_mm_id_map0_supported_ne20(ne20) && smem <= 32768;
}

// the most src1 rows of the few-row MMA kernels
static constexpr int64_t GGML_METAL_MMA_ROWS_MAX = 16;

// weight matrices with few rows give the matrix units few threadgroups, and each one walks the whole row length: from 17 src1 rows on that
// takes up to 15 times as long as the few-row MMA kernels, which split the row length too (M5 Max: q8_0 8192x260 15 us at 16 rows, 226 us at 17).
// GGML_METAL_MMA_ROWS_MORE=1: these matrices keep the few-row kernels up to 32 rows (at most 2048 weight rows) and 64 rows (at most 1024),
// 2: only up to 32 rows, 3: twice as many weight rows. not set or 0: off
static int64_t ggml_metal_op_mul_mat_mma_rows_max(const struct ggml_tensor * op) {
    static const int mode = [] { const char * env = getenv("GGML_METAL_MMA_ROWS_MORE"); return env ? atoi(env) : 0; }();

    const int64_t m = mode == 3 ? 2048 : 1024;

    if (mode <= 0 || op->src[0]->ne[1] > 2*m) {
        return GGML_METAL_MMA_ROWS_MAX;
    }

    return mode != 2 && op->src[0]->ne[1] <= m ? 64 : 32;
}

// src1 rows per 8x8 simdgroup matrix tile of the few-row MMA kernels
static constexpr int64_t GGML_METAL_MMA_TILE_ROWS = 8;

// weights per K step of the q5_K and generic few-row MMA kernels
static constexpr int64_t GGML_METAL_MMA_K_CHUNK = 64;

enum ggml_metal_mma_kind ggml_metal_mul_mv_mma_kind(enum ggml_type type, int rt) {
    if (type == GGML_TYPE_Q4_0 || (type == GGML_TYPE_Q8_0 && rt == 1) || type == GGML_TYPE_F8_E4M3) {
        return GGML_METAL_MMA_KIND_BLK;
    }
    return type == GGML_TYPE_Q5_K ? GGML_METAL_MMA_KIND_Q5_K : GGML_METAL_MMA_KIND_GEN;
}

int ggml_metal_mul_mv_mma_rt(const struct ggml_tensor * op) {
    return op->src[1]->ne[1] > GGML_METAL_MMA_TILE_ROWS ? 2 : 1;
}

static bool ggml_metal_mul_mv_mma_type_supported(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

int64_t ggml_metal_mul_mv_mma_k_step(enum ggml_type type, int rt) {
    if (!ggml_metal_mul_mv_mma_type_supported(type)) {
        return 0;
    }
    if (type == GGML_TYPE_F8_E4M3) {
        return 32;
    }
    return ggml_metal_mul_mv_mma_kind(type, rt) == GGML_METAL_MMA_KIND_BLK ? ggml_blck_size(type) : GGML_METAL_MMA_K_CHUNK;
}

static bool ggml_metal_op_mul_mat_mma_type_supported(const struct ggml_tensor * op) {
    return ggml_metal_mul_mv_mma_k_step(op->src[0]->type, ggml_metal_mul_mv_mma_rt(op)) > 0;
}

static bool ggml_metal_op_mul_mat_mma_type_ok(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const int64_t step = ggml_metal_mul_mv_mma_k_step(src0->type, ggml_metal_mul_mv_mma_rt(op));

    return step > 0 && src0->ne[0] % step == 0 && src0->nb[0] == ggml_type_size(src0->type);
}

// the fewest src1 rows at which the few-row MMA kernels beat the mat-vec kernels (measured on an M3 Ultra)
static int64_t ggml_metal_mul_mv_mma_rows_min(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return 6;
        case GGML_TYPE_TQ2_0:
            return 5;
        case GGML_TYPE_BF16:
            return 4;
        case GGML_TYPE_F16:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            return 3;
        default:
            return 2;
    }
}

// src1 rows per tile of the small-batch tensor kernels, 0 = the usual 128-row tile
// measured on M5 Max (apple10): faster from 17 to 64 rows, below 17 the few-row MMA kernels are faster
int ggml_metal_op_mul_mat_tensor_nrb(const struct ggml_tensor * op) {
    static const bool enabled = [] { const char * env = getenv("GGML_METAL_TENSOR_NARROW"); return !(env && atoi(env) == 0); }();

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    const enum ggml_prec prec = ggml_prec_get_src(op, 1);

    return enabled && ggml_is_quantized(src0->type) && src0->type != GGML_TYPE_F8_E4M3 && src1->type == GGML_TYPE_F32 &&
        prec != GGML_PREC_F32 && prec != GGML_PREC_BF16 && src1->ne[1] > 16 && src1->ne[1] <= 64 ? 32 : 0;
}

// kernels that unpack whole sub-blocks of 32 weights. GGML_METAL_TENSOR_SUB=0 turns them off
// k-quants only: measured on M5 Max, q8_0 is slower at 64 rows and gains nothing from 512 rows on
int ggml_metal_op_mul_mat_tensor_sub_nrb(const struct ggml_tensor * op) {
    static const bool enabled = [] { const char * env = getenv("GGML_METAL_TENSOR_SUB"); return !(env && atoi(env) == 0); }();

    const enum ggml_type type = op->src[0]->type;
    const enum ggml_prec prec = ggml_prec_get_src(op, 1);

    if (!enabled || op->src[1]->type != GGML_TYPE_F32 || prec == GGML_PREC_F32 || prec == GGML_PREC_BF16 ||
            (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q6_K)) {
        return 0;
    }

    return ggml_metal_op_mul_mat_tensor_nrb(op) == 0 ? 128 : op->src[1]->ne[1] <= 32 ? 32 : 64;
}

// same products in the same order as the generic grouped kernel. GGML_METAL_MM_ID_SUB=1 turns it on
bool ggml_metal_op_mul_mat_id_tensor_sub(const struct ggml_tensor * op) {
    static const bool enabled = [] { const char * env = getenv("GGML_METAL_MM_ID_SUB"); return env && atoi(env) != 0; }();

    const enum ggml_type type = op->src[0]->type;
    const enum ggml_prec prec = ggml_prec_get_src(op, 1);

    if (!enabled || op->src[1]->type != GGML_TYPE_F32 || prec == GGML_PREC_F32 || prec == GGML_PREC_BF16) {
        return false;
    }

    // q6_K needs experts with more entries than a tile of the generic kernel holds. measured on M5 Max with 256 experts, 8 used:
    // 512 tokens (16 entries per expert) take 1.09x to 1.15x the time, 1024 tokens 0.95x, 2048 tokens 0.91x
    const int64_t n_entries = op->src[2]->ne[0]*op->src[2]->ne[1];

    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || (type == GGML_TYPE_Q6_K && n_entries >= 32*op->src[0]->ne[2]);
}

// the grouped products with the operands in registers: entries of an expert per tile, 0: not used. It needs the matrix units and OS 26.2
// GGML_METAL_MM_ID_NAX=1: 64 entries, 2: 32 entries, not set or 0: off
// it is for batches of at least 16 entries per expert on average (512 tokens with 8 of 256 experts), below that the other kernels are faster.
// -1 and -2 (tests): the same for every batch
int ggml_metal_op_mul_mat_id_nax(const struct ggml_tensor * op) {
    static const int mode = [] { const char * env = getenv("GGML_METAL_MM_ID_NAX"); return env ? atoi(env) : 0; }();

    const enum ggml_type type = op->src[0]->type;
    const enum ggml_prec prec = ggml_prec_get_src(op, 1);

    const bool large = mode < 0 || op->src[2]->ne[0]*op->src[2]->ne[1] >= 16*op->src[0]->ne[2];

    // GGML_METAL_MM_ID_NAX_FP4=1: NVFP4 and MXFP4 too. their other grouped kernel rounds both operands to bfloat, this one to half
    static const bool fp4 = [] { const char * env = getenv("GGML_METAL_MM_ID_NAX_FP4"); return env && atoi(env) != 0; }();

    const bool type_k   = type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
    const bool type_fp4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && fp4;

    const bool ok = mode != 0 && large && op->src[1]->type == GGML_TYPE_F32 && prec != GGML_PREC_F32 && prec != GGML_PREC_BF16 && (type_k || type_fp4) &&
        op->src[0]->ne[1] % 32 == 0;

    return ok ? (abs(mode) == 2 ? 32 : 64) : 0;
}

bool ggml_metal_qsa_scores_enabled(void) {
    static const bool enabled = [] { const char * env = getenv("GGML_METAL_QSA_SCORES"); return env && atoi(env) > 0; }();

    return enabled;
}

// GGML_METAL_MM_ID_MAP_CHUNKS=1: a threadgroup of ne02 threads takes the ids of ne02 tokens at a time (default: one threadgroup for all)
int ggml_metal_op_mul_mat_id_map_chunks(const struct ggml_tensor * op) {
    static const bool enabled = [] { const char * env = getenv("GGML_METAL_MM_ID_MAP_CHUNKS"); return env && atoi(env) != 0; }();

    const int64_t ne02 = op->src[0]->ne[2];
    const int64_t ne21 = op->src[2]->ne[1];

    const int64_t nc = (ne21 + ne02 - 1)/ne02;

    return enabled && nc >= 3 && nc <= INT32_MAX ? (int) nc : 1;
}

bool ggml_metal_op_mul_mat_use_mma(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    // the batch shape goes into int16 function constants
    const bool batch_ok = src1->ne[2] <= INT16_MAX && src1->ne[2]/src0->ne[2] <= INT16_MAX && src1->ne[3]/src0->ne[3] <= INT16_MAX;

    return ggml_metal_op_mul_mat_may_use_mma(op) && ggml_metal_op_mul_mat_mma_type_ok(op) && batch_ok &&
        ((uintptr_t) src0->data) % 2 == 0 &&
        src1->ne[1] >= ggml_metal_mul_mv_mma_rows_min(src0->type) && src1->ne[1] <= ggml_metal_op_mul_mat_mma_rows_max(op) &&
        !ggml_is_transposed(src0) && !ggml_is_transposed(src1) &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 && src1->nb[3] % 16 == 0;
}

bool ggml_metal_op_mul_mat_may_use_mma(const struct ggml_tensor * op) {
    return ggml_metal_op_mul_mat_mma_type_supported(op) && op->src[1]->type == GGML_TYPE_F32;
}

// represents a memory range (i.e. an interval from a starting address p0 to an ending address p1 in a given buffer pb)
// the type indicates whether it is a source range (i.e. ops read data from it) or a destination range (i.e. ops write data to it)
struct ggml_mem_range {
    uint64_t pb; // buffer id

    uint64_t p0; // begin
    uint64_t p1; // end

    ggml_mem_range_type pt;
};

struct ggml_mem_ranges {
    std::vector<ggml_mem_range> ranges;

    int debug = 0;
};

ggml_mem_ranges_t ggml_mem_ranges_init(int debug) {
    auto * res = new ggml_mem_ranges;

    res->ranges.reserve(256);
    res->debug = debug;

    return res;
}

void ggml_mem_ranges_free(ggml_mem_ranges_t mrs) {
    delete mrs;
}

void ggml_mem_ranges_reset(ggml_mem_ranges_t mrs) {
    mrs->ranges.clear();
}

static bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, ggml_mem_range mr) {
    mrs->ranges.push_back(mr);

    return true;
}

static ggml_mem_range ggml_mem_range_from_tensor(const ggml_tensor * tensor, ggml_mem_range_type pt) {
    // always use the base tensor
    tensor = tensor->view_src ? tensor->view_src : tensor;

    GGML_ASSERT(!tensor->view_src);

    ggml_mem_range mr;

    if (tensor->buffer) {
        // when the tensor is allocated, use the actual memory address range in the buffer
        //
        // take the actual allocated size with ggml_backend_buft_get_alloc_size()
        // this can be larger than the tensor size if the buffer type allocates extra memory
        // ref: https://github.com/ggml-org/llama.cpp/pull/15966
        mr = {
            /*.pb =*/ (uint64_t) tensor->buffer,
            /*.p0 =*/ (uint64_t) tensor->data,
            /*.p1 =*/ (uint64_t) tensor->data + ggml_backend_buft_get_alloc_size(tensor->buffer->buft, tensor),
            /*.pt =*/ pt,
        };
    } else {
        // otherwise, the pointer address is used as an unique id of the memory ranges
        //   that the tensor will be using when it is allocated
        mr = {
            /*.pb =*/ (uint64_t) tensor,
            /*.p0 =*/ 0,    //
            /*.p1 =*/ 1024, // [0, 1024) is a dummy range, not used
            /*.pt =*/ pt,
        };
    };

    return mr;
}

static ggml_mem_range ggml_mem_range_from_tensor_src(const ggml_tensor * tensor) {
    return ggml_mem_range_from_tensor(tensor, MEM_RANGE_TYPE_SRC);
}

static ggml_mem_range ggml_mem_range_from_tensor_dst(const ggml_tensor * tensor) {
    return ggml_mem_range_from_tensor(tensor, MEM_RANGE_TYPE_DST);
}

static bool ggml_mem_ranges_add_src(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_src(tensor);

    if (mrs->debug > 2) {
        GGML_LOG_DEBUG("%s: add src range buf=%lld, [%lld, %lld)\n", __func__, mr.pb, mr.p0, mr.p1);
    }

    return ggml_mem_ranges_add(mrs, mr);
}

static bool ggml_mem_ranges_add_dst(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_dst(tensor);

    if (mrs->debug > 2) {
        GGML_LOG_DEBUG("%s: add dst range buf=%lld, [%lld, %lld)\n", __func__, mr.pb, mr.p0, mr.p1);
    }

    return ggml_mem_ranges_add(mrs, mr);
}

bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            ggml_mem_ranges_add_src(mrs, tensor->src[i]);
        }
    }

    return ggml_mem_ranges_add_dst(mrs, tensor);
}

static bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, ggml_mem_range mr) {
    for (size_t i = 0; i < mrs->ranges.size(); i++) {
        const auto & cmp = mrs->ranges[i];

        // two memory ranges cannot intersect if they are in different buffers
        if (mr.pb != cmp.pb) {
            continue;
        }

        // intersecting source ranges are allowed
        if (mr.pt == MEM_RANGE_TYPE_SRC && cmp.pt == MEM_RANGE_TYPE_SRC) {
            continue;
        }

        // the ranges are half-open: ranges that only touch do not intersect
        if (mr.p0 < cmp.p1 && mr.p1 > cmp.p0) {
            if (mrs->debug > 2) {
                GGML_LOG_DEBUG("%s: the %s range buf=%lld, [%lld, %lld) overlaps with a previous %s range buf=%lld, [%lld, %lld)\n",
                        __func__,
                        mr.pt == MEM_RANGE_TYPE_SRC ? "src" : "dst",
                        mr.pb, mr.p0, mr.p1,
                        cmp.pt == MEM_RANGE_TYPE_SRC ? "src" : "dst",
                        cmp.pb, cmp.p0, cmp.p1);
            }

            return false;
        }
    }

    return true;
}

static bool ggml_mem_ranges_check_src(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_src(tensor);

    const bool res = ggml_mem_ranges_check(mrs, mr);

    return res;
}

static bool ggml_mem_ranges_check_dst(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_dst(tensor);

    const bool res = ggml_mem_ranges_check(mrs, mr);

    return res;
}

bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            if (!ggml_mem_ranges_check_src(mrs, tensor->src[i])) {
                return false;
            }
        }
    }

    return ggml_mem_ranges_check_dst(mrs, tensor);
}

struct node_info {
    ggml_tensor * node;

    std::vector<ggml_tensor *> fused;

    ggml_op op() const {
        return node->op;
    }

    const ggml_tensor * dst() const {
        return fused.empty() ? node : fused.back();
    }

    bool is_empty() const {
        return ggml_op_is_empty(node->op);
    }

    void add_fused(ggml_tensor * t) {
        fused.push_back(t);
    }

    bool is_output(const ggml_tensor * t) const {
        if (t == node) {
            return true;
        }
        for (const auto * f : fused) {
            if (t == f) {
                return true;
            }
        }
        return false;
    }
};

static std::vector<int> ggml_metal_graph_optimize_reorder(const std::vector<node_info> & nodes) {
    // helper to add node src and dst ranges
    const auto & h_add = [](ggml_mem_ranges_t mrs, const node_info & node) {
        // only external sources matter: sources produced by the fused group are internal
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const ggml_tensor * src = node.node->src[i];
            if (src && !node.is_output(src)) {
                if (!ggml_mem_ranges_add_src(mrs, src)) {
                    return false;
                }
            }
        }

        for (const auto * fused : node.fused) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                const ggml_tensor * src = fused->src[i];
                if (src && !node.is_output(src)) {
                    if (!ggml_mem_ranges_add_src(mrs, src)) {
                        return false;
                    }
                }
            }
        }

        // all fused tensors are produced by the fused kernel
        if (!ggml_mem_ranges_add_dst(mrs, node.node)) {
            return false;
        }
        for (const auto * fused : node.fused) {
            if (!ggml_mem_ranges_add_dst(mrs, fused)) {
                return false;
            }
        }

        return true;
    };

    // helper to check if a node can run concurrently with the existing set of nodes
    const auto & h_check = [](ggml_mem_ranges_t mrs, const node_info & node) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const ggml_tensor * src = node.node->src[i];
            if (src && !node.is_output(src)) {
                if (!ggml_mem_ranges_check_src(mrs, src)) {
                    return false;
                }
            }
        }

        for (const auto * fused : node.fused) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                const ggml_tensor * src = fused->src[i];
                if (src && !node.is_output(src)) {
                    if (!ggml_mem_ranges_check_src(mrs, src)) {
                        return false;
                    }
                }
            }
        }

        if (!ggml_mem_ranges_check_dst(mrs, node.node)) {
            return false;
        }
        for (const auto * fused : node.fused) {
            if (!ggml_mem_ranges_check_dst(mrs, fused)) {
                return false;
            }
        }

        return true;
    };

    // perform reorders only across these types of ops
    // can be expanded when needed
    const auto & h_safe = [](ggml_op op) {
        switch (op) {
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID:
            case GGML_OP_ROPE:
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM:
            case GGML_OP_OUT_PROD:
            case GGML_OP_SUM_ROWS:
            case GGML_OP_SSM_CONV:
            case GGML_OP_SSM_SCAN:
            case GGML_OP_CLAMP:
            case GGML_OP_TRI:
            case GGML_OP_DIAG:
            case GGML_OP_MUL:
            case GGML_OP_ADD:
            case GGML_OP_SUB:
            case GGML_OP_DIV:
            case GGML_OP_GLU:
            case GGML_OP_SCALE:
            case GGML_OP_UNARY:
            case GGML_OP_GET_ROWS:
            case GGML_OP_SET_ROWS:
            case GGML_OP_SET:
            case GGML_OP_CPY:
            case GGML_OP_CONT:
            case GGML_OP_REPEAT:
                return true;
            default:
                return ggml_op_is_empty(op);
        }
    };

    const int n = nodes.size();

    std::vector<int> res;
    res.reserve(n);

    std::vector<bool> used(n, false);

    // the memory ranges for the set of currently concurrent nodes
    ggml_mem_ranges_t mrs0 = ggml_mem_ranges_init(0);

    // the memory ranges for the set of nodes that haven't been processed yet, when looking forward for a node to reorder
    ggml_mem_ranges_t mrs1 = ggml_mem_ranges_init(0);

    for (int i0 = 0; i0 < n; i0++) {
        if (used[i0]) {
            continue;
        }

        const auto & node0 = nodes[i0];

        // the node is not concurrent with the existing concurrent set, so we have to "put a barrier" (i.e reset mrs0)
        // but before we do that, look forward for some other nodes that can be added to the concurrent set mrs0
        //
        // note: we can always add empty nodes to the concurrent set as they don't read nor write anything
        if (!node0.is_empty() && !h_check(mrs0, node0)) {
            // this will hold the set of memory ranges from the nodes that haven't been processed yet
            // if a node is not concurrent with this set, we cannot reorder it
            ggml_mem_ranges_reset(mrs1);

            // initialize it with the current node
            h_add(mrs1, node0);

            // that many nodes forward to search for a concurrent node
            constexpr int N_FORWARD = 64;

            for (int i1 = i0 + 1; i1 < i0 + N_FORWARD && i1 < n; i1++) {
                if (used[i1]) {
                    continue;
                }

                const auto & node1 = nodes[i1];

                // disallow reordering of certain ops
                if (!h_safe(node1.op())) {
                    break;
                }

                const bool is_empty = node1.is_empty();

                // to reorder a node and add it to the concurrent set, it has to be:
                //   + empty or concurrent with all nodes in the existing concurrent set (mrs0)
                //   + concurrent with all nodes prior to it that haven't been processed yet (mrs1)
                if ((is_empty || h_check(mrs0, node1)) && h_check(mrs1, node1)) {
                    // add the node to the existing concurrent set (i.e. reorder it for early execution)
                    h_add(mrs0, node1);
                    res.push_back(i1);

                    // mark as used, so we skip re-processing it later
                    used[i1] = true;
                } else {
                    // expand the set of nodes that haven't been processed yet
                    h_add(mrs1, node1);
                }
            }

            // finalize the concurrent set and begin a new one
            ggml_mem_ranges_reset(mrs0);
        }

        // expand the concurrent set with the current node
        {
            h_add(mrs0, node0);
            res.push_back(i0);
        }
    }

    ggml_mem_ranges_free(mrs0);
    ggml_mem_ranges_free(mrs1);

    return res;
}

void ggml_graph_optimize(ggml_cgraph * gf) {
    const int n = gf->n_nodes;

    std::vector<node_info> nodes;
    nodes.reserve(gf->n_nodes);

    // fuse nodes:
    // we don't want to make reorders that break fusing, so we first pack all fusable tensors
    //   and perform the reorder over the fused nodes. after the reorder is done, we unfuse
    //
    // the fusable sequences are declared in the fusion table (ggml-metal-fuse.cpp), so the
    // packing here is driven by the same patterns that the op encoders will later use
    for (int i = 0; i < n; i++) {
        node_info node = {
            /*.node =*/ gf->nodes[i],
            /*.fused =*/ {},
        };

        const int f = ggml_metal_fusion_max(gf, i);

        // add the fused tensors into the node info so we can unfuse them later
        for (int k = 1; k < f; k++) {
            ++i;

            // the .dst() becomes the last fused tensor
            node.add_fused(gf->nodes[i]);
        }

        nodes.push_back(std::move(node));
    }

#if 1
    // reorder to improve concurrency
    const auto order = ggml_metal_graph_optimize_reorder(nodes);
#else
    std::vector<int> order(nodes.size());
    for (size_t i = 0; i < nodes.size(); i++) {
        order[i] = i;
    }
#endif

    // unfuse
    {
        int j = 0;
        for (const auto i : order) {
            const auto & node = nodes[i];

            gf->nodes[j++] = node.node;

            for (auto * fused : node.fused) {
                gf->nodes[j++] = fused;
            }
        }
    }
}
