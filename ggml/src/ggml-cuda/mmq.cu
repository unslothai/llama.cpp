// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-arch.cuh"
#include "common-context.cuh"
#include "mmq-config.cuh"
#include "dsv4-hc.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "mmq-fill.cuh"
#include "mmq-i8.h"

#include <atomic>
#include <climits>
#include <cstdint>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "mmq-pipe.cuh"
#include "mmq-pipe-id.cuh"

// Pipelined Q8_0 product for prompt-sized dense MUL_MATs (mmq-pipe.cuh). GGML_CUDA_MMQ_PIPE=0 disables it,
// GGML_CUDA_MMQ_PIPE_MIN_COLS=<n> sets the smallest token count it takes (default 128).
static int ggml_cuda_mmq_pipe_min_cols() {
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_MMQ_PIPE");
        if (e != nullptr && atoi(e) == 0) {
            return -1;
        }
        const char * m = getenv("GGML_CUDA_MMQ_PIPE_MIN_COLS");
        return m != nullptr ? std::max(1, atoi(m)) : 128;
    }();
    return v;
}

// Leave a product to MMQ when the whole tiles of the pipelined kernel would keep too much of the card
// idle: 2112 rows (Gemma-4) only fit the slow 64 x 64 tile, and 1,120 tokens make 2.25 waves of tiles on 128 SMs. Off by default: short prompts of Qwen4
// give other replies with it. GGML_CUDA_MMQ_PIPE_EST=1 turns it on. The margin (1.15) is about the error of the estimate: a close call keeps the pipelined kernel.
static bool ggml_cuda_mmq_pipe_estimate() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MMQ_PIPE_EST");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

template <typename C>
static void ggml_cuda_mmq_pipe_launch(const mmqp::args & p, const int id, cudaStream_t stream) {
    static bool attr_set[GGML_CUDA_MAX_DEVICES] = {false};
    if (!attr_set[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(mmqp::mul_mat_q8_0_pipe<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
        attr_set[id] = true;
    }
    const int ntiles = (p.nrows / C::BM) * ((p.ncols + C::BN - 1) / C::BN);
    mmqp::mul_mat_q8_0_pipe<C><<<ntiles, C::NT, C::SMEM, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// GGML_CUDA_MMQ_PIPE_TMA=1 (off by default): the 128 x 128 product loads its stages with the tensor memory accelerator, same bits
// (mmq-pipe.cuh). Only on sm_120 cards (RTX 50), where it was measured; the unit exists from sm_90 on, so an RTX 40 (sm_89) has none.
// 2: also counts the Q8_0 products by path, see ggml_cuda_mmq_pipe_tma_report
static int ggml_cuda_mmq_pipe_tma_env() {
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_MMQ_PIPE_TMA");
        return e != nullptr ? atoi(e) : 0;
    }();
    return v;
}

enum { MMQ_Q8_TMA, MMQ_Q8_PIPE, MMQ_Q8_PLAIN, MMQ_Q8_PATHS };

static std::atomic<int64_t> mmq_q8_products[MMQ_Q8_PATHS];
static std::atomic<int64_t> mmq_q8_work    [MMQ_Q8_PATHS]; // multiply-adds in units of 2^20

static void ggml_cuda_mmq_q8_count(const mmq_args & args, const int path) {
    if (ggml_cuda_mmq_pipe_tma_env() >= 2) {
        mmq_q8_products[path]++;
        mmq_q8_work    [path] += (args.nrows_x*args.ncols_dst*args.ncols_x) >> 20;
    }
}

// a replayed CUDA graph counts once, when it was captured: use GGML_CUDA_DISABLE_GRAPHS=1 for shares of the work
void ggml_cuda_mmq_pipe_tma_report() {
    if (ggml_cuda_mmq_pipe_tma_env() >= 2) {
        GGML_LOG_INFO("ggml_cuda: Q8_0 products (multiply-adds, 2^20): TMA %lld (%lld), pipelined %lld (%lld), plain %lld (%lld)\n",
            (long long) mmq_q8_products[MMQ_Q8_TMA],   (long long) mmq_q8_work[MMQ_Q8_TMA],
            (long long) mmq_q8_products[MMQ_Q8_PIPE],  (long long) mmq_q8_work[MMQ_Q8_PIPE],
            (long long) mmq_q8_products[MMQ_Q8_PLAIN], (long long) mmq_q8_work[MMQ_Q8_PLAIN]);
    }
}

static bool ggml_cuda_mmq_pipe_tma_try(const mmqp::args & p, const int id, cudaStream_t stream) {
#ifdef MMQP_TMA
    if (ggml_cuda_mmq_pipe_tma_env() < 1) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[id].cc;
    if (cc < GGML_CUDA_CC_BLACKWELL || cc >= GGML_CUDA_CC_RUBIN || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_BLACKWELL) {
        return false;
    }
    typedef mmqp::cfg_128x128 C;
    alignas(64) CUtensorMap map;
    if (!mmqp::tma_describe(p, map)) {
        return false;
    }
    static bool attr_set[GGML_CUDA_MAX_DEVICES] = {false};
    if (!attr_set[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(mmqp::mul_mat_q8_0_pipe_tma, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
        attr_set[id] = true;
    }
    static bool logged = false;
    if (!logged) {
        GGML_LOG_INFO("ggml_cuda: pipelined Q8_0 MMQ product loads by TMA (GGML_CUDA_MMQ_PIPE_TMA=1)\n");
        logged = true;
    }
    mmqp::mul_mat_q8_0_pipe_tma<<<(p.nrows / C::BM) * (p.ncols / C::BN), C::NT, C::SMEM, stream>>>(p, map);
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    (void) p; (void) id; (void) stream;
    return false;
#endif
}

// SPDX-SnippetEnd

static bool ggml_cuda_mmq_pipe_try(const mmq_args & args, cudaStream_t stream) {
    // the kernel writes FP32 only
    if (args.type_x != GGML_TYPE_Q8_0 || args.type_dst != GGML_TYPE_F32) {
        return false;
    }
    const int min_cols = ggml_cuda_mmq_pipe_min_cols();
    if (min_cols < 0 || args.ncols_dst < min_cols) {
        return false;
    }
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE ||
            ggml_cuda_info().devices[id].smpbo < (size_t) mmqp::cfg_128x64::SMEM) {
        return false;
    }
    const ggml_cuda_mm_fusion_args_device & f = args.fusion;
    if (args.ids_dst || args.tile_spec || f.gate || f.x_bias || f.gate_bias || f.x_scale || f.shared_up || f.shared_dst) {
        return false;
    }
    if (args.nchannels_x != 1 || args.nchannels_y != 1 || args.nsamples_x != 1 || args.nsamples_y != 1) {
        return false;
    }
    if (args.ncols_x % 256 != 0 || args.stride_row_x % 8 != 0 || args.nrows_x % 64 != 0 ||
            (uintptr_t) args.x % 16 != 0 || (uintptr_t) args.y % 16 != 0 ||
            args.nrows_x > INT_MAX/2 || args.ncols_dst > INT_MAX/2 || args.ncols_x > INT_MAX/2) {
        return false;
    }

    mmqp::args p;
    p.x              = args.x;
    p.y              = (const char *) args.y;
    p.dst            = (float *) args.dst;
    p.stride_row_x   = args.stride_row_x;
    p.stride_col_dst = args.nrows_dst;
    p.nrows          = (int) args.nrows_x;
    p.ncols          = (int) args.ncols_dst;
    p.ncols_y        = (int) args.ncols_y;
    p.K              = (int) args.ncols_x;

    // pick the tile by estimated time (waves x work / relative throughput)
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const float c128x128 = p.nrows % 128 == 0 ? mmqp::cost<mmqp::cfg_128x128>(p.nrows, p.ncols, p.K, nsm, 1.00f) : 1e30f;
    const float c128x64  = p.nrows % 128 == 0 ? mmqp::cost<mmqp::cfg_128x64> (p.nrows, p.ncols, p.K, nsm, 0.80f) : 1e30f;
    const float c64x64   =                      mmqp::cost<mmqp::cfg_64x64>  (p.nrows, p.ncols, p.K, nsm, 0.62f);

    if (ggml_cuda_mmq_pipe_estimate() && std::min(c128x128, std::min(c128x64, c64x64)) > 1.15f*mmqp::cost_mmq(p.nrows, p.ncols, p.K, nsm)) {
        static bool logged_mmq = false;
        if (!logged_mmq) {
            GGML_LOG_INFO("ggml_cuda: a Q8_0 product of %d rows x %d tokens (K %d) stays on MMQ on %d SMs (GGML_CUDA_MMQ_PIPE_EST)\n", p.nrows, p.ncols, p.K, nsm);
            logged_mmq = true;
        }
        return false;
    }

    static bool logged = false;
    if (!logged) {
        GGML_LOG_INFO("ggml_cuda: pipelined Q8_0 MMQ product on (GGML_CUDA_MMQ_PIPE=0 disables)\n");
        logged = true;
    }
    if (c128x128 <= c128x64 && c128x128 <= c64x64) {
        if (ggml_cuda_mmq_pipe_tma_try(p, id, stream)) {
            ggml_cuda_mmq_q8_count(args, MMQ_Q8_TMA);
            return true;
        }
        ggml_cuda_mmq_pipe_launch<mmqp::cfg_128x128>(p, id, stream);
    } else if (c128x64 <= c64x64) {
        ggml_cuda_mmq_pipe_launch<mmqp::cfg_128x64>(p, id, stream);
    } else {
        ggml_cuda_mmq_pipe_launch<mmqp::cfg_64x64>(p, id, stream);
    }
    ggml_cuda_mmq_q8_count(args, MMQ_Q8_PIPE);
    return true;
}

// Pipelined MUL_MAT_ID (MoE expert) product for Q4_K / Q5_K / Q6_K / IQ4_XS / IQ4_NL (mmq-pipe-id.cuh). GGML_CUDA_MMQ_PIPE_ID=0 disables it,
// GGML_CUDA_MMQ_PIPE_ID_MIN_ROWS=<n> sets the smallest number of routed rows (tokens x experts used) it takes (default 512).
// It takes products with K >= GGML_CUDA_MMQ_PIPE_ID_MIN_K (default 1024) and MMQ tiles of at most GGML_CUDA_MMQ_PIPE_ID_MAX_J
// columns (default 32): on an RTX 5090 the gate / up products (K 2048, 16-32 rows per expert) run 1.2-1.5x faster, while the
// down products (K 512) and 64-column tiles are 0.86-1.03x of MMQ.
static int ggml_cuda_mmq_pipe_id_env(const char * name, const int def) {
    const char * e = getenv(name);
    return e != nullptr ? atoi(e) : def;
}

static int ggml_cuda_mmq_pipe_id_min_rows() {
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_MMQ_PIPE_ID");
        if (e != nullptr && atoi(e) == 0) {
            return -1;
        }
        const char * m = getenv("GGML_CUDA_MMQ_PIPE_ID_MIN_ROWS");
        return m != nullptr ? std::max(1, atoi(m)) : 512;
    }();
    return v;
}

template <typename C, int MINB>
static void ggml_cuda_mmq_pipe_id_launch(const mmqp::id_args & p, const int id, cudaStream_t stream) {
    static bool attr_set[GGML_CUDA_MAX_DEVICES] = {false};
    if (!attr_set[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(mmqp::mul_mat_id_kq_pipe<C, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
        attr_set[id] = true;
    }
    const int64_t nblocks = (int64_t) p.ntj * (p.nrows / C::BM);
    GGML_ASSERT(nblocks <= INT_MAX);
    mmqp::mul_mat_id_kq_pipe<C, MINB><<<(int) nblocks, C::NT, C::SMEM, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

// 64-row tiles with 2 stages up to 32 columns per tile (several CTAs per SM keep the weight stream going),
// 128-row tiles for 64 columns
template <mmqp::kq T>
static bool ggml_cuda_mmq_pipe_id_dispatch(const mmqp::id_args & p, const int J, const int id, cudaStream_t stream) {
    if (J <= 32) {
        if (p.nrows % 64 != 0) {
            return false;
        }
        if (J <= 16) {
            ggml_cuda_mmq_pipe_id_launch<mmqp::idcfg<T, 64, 16, 4, 2>, 2>(p, id, stream);
        } else {
            ggml_cuda_mmq_pipe_id_launch<mmqp::idcfg<T, 64, 32, 4, 2>, 2>(p, id, stream);
        }
        return true;
    }
    if (J <= 64 && p.nrows % 128 == 0) {
        ggml_cuda_mmq_pipe_id_launch<mmqp::idcfg<T, 128, 64, 8, 0>, 1>(p, id, stream);
        return true;
    }
    return false;
}

// max_j_min: a caller that knows its product to be faster with wider tiles raises the limit
static bool ggml_cuda_mmq_pipe_id_try(const mmq_args & args, cudaStream_t stream, const int max_j_min = 0) {
    const bool iq3 = args.type_x == GGML_TYPE_IQ3_XXS || args.type_x == GGML_TYPE_IQ3_S;
    const bool iq2 = args.type_x == GGML_TYPE_IQ2_XXS || args.type_x == GGML_TYPE_IQ2_XS || args.type_x == GGML_TYPE_IQ2_S;
    if (args.type_x != GGML_TYPE_Q4_K && args.type_x != GGML_TYPE_Q5_K && args.type_x != GGML_TYPE_Q6_K &&
            args.type_x != GGML_TYPE_IQ4_XS && args.type_x != GGML_TYPE_IQ4_NL && !iq3 && !iq2) {
        return false;
    }
    // GGML_CUDA_MMQ_PIPE_ID_IQ3=1 (default off): also IQ3_XXS and IQ3_S; GGML_CUDA_MMQ_PIPE_ID_IQ2=1 (default off): also IQ2_XXS, IQ2_XS and IQ2_S
    static const bool iq3_on = ggml_cuda_mmq_pipe_id_env("GGML_CUDA_MMQ_PIPE_ID_IQ3", 0) == 1;
    static const bool iq2_on = ggml_cuda_mmq_pipe_id_env("GGML_CUDA_MMQ_PIPE_ID_IQ2", 0) == 1;
    if ((iq3 && !iq3_on) || (iq2 && !iq2_on)) {
        return false;
    }
    if (args.ids_dst == nullptr || args.tile_spec == nullptr || args.type_dst != GGML_TYPE_F32) { // the kernel writes FP32 only
        return false;
    }
    const int min_rows = ggml_cuda_mmq_pipe_id_min_rows();
    static const int min_k = ggml_cuda_mmq_pipe_id_env("GGML_CUDA_MMQ_PIPE_ID_MIN_K", 1024);
    static const int max_j = std::min(64, ggml_cuda_mmq_pipe_id_env("GGML_CUDA_MMQ_PIPE_ID_MAX_J", 32));
    if (min_rows < 0 || args.ncols_dst < min_rows || args.ncols_x < min_k || args.J_best > std::max(max_j, max_j_min)) {
        return false;
    }
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE ||
            ggml_cuda_info().devices[id].smpbo < (iq3 || iq2 ? 99*1024 : 96*1024)) {
        return false;
    }
    const ggml_cuda_mm_fusion_args_device & f = args.fusion;
    if (f.gate || f.x_bias || f.gate_bias || f.x_scale || f.shared_up || f.shared_dst) {
        return false;
    }
    // with more experts than routed rows the plan has one tile per column (decode-sized batches): MMQ
    if (ggml_cuda_mm_ids_tiles_by_col(args.nchannels_x, args.ncols_dst, args.J_best)) {
        return false;
    }
    if (args.nsamples_x != 1 || args.nsamples_y != 1 || args.nchannels_y != 1) {
        return false;
    }
    const size_t ts = ggml_type_size(args.type_x);
    if (args.ncols_x % 256 != 0 || (uintptr_t) args.x % 16 != 0 || (uintptr_t) args.y % 16 != 0 ||
            args.nrows_x > INT_MAX/2 || args.ncols_dst > INT_MAX/2 || args.ncols_x > INT_MAX/2 || args.ntj > INT_MAX/2) {
        return false;
    }
    static_assert(sizeof(mmqp::id_tile_spec) == sizeof(ggml_cuda_mm_id_tile_spec), "tile spec layout");

    mmqp::id_args p;
    p.x               = args.x;
    p.y               = (const char *) args.y;
    p.ids_dst         = args.ids_dst;
    p.tile_spec       = (const mmqp::id_tile_spec *) args.tile_spec;
    p.dst             = (float *) args.dst;
    p.stride_row_x    = args.stride_row_x*(int64_t) ts;
    p.stride_expert_x = args.stride_channel_x*(int64_t) ts;
    p.stride_col_dst  = args.nrows_dst;
    p.nrows           = (int) args.nrows_x;
    p.ncols_y         = (int) args.ncols_y;
    p.K               = (int) args.ncols_x;
    p.ntj             = (int) args.ntj;

    bool ok = false;
    switch (args.type_x) {
        case GGML_TYPE_Q4_K: ok = ggml_cuda_mmq_pipe_id_dispatch<mmqp::kq::q4_K>(p, args.J_best, id, stream); break;
        case GGML_TYPE_Q5_K: ok = ggml_cuda_mmq_pipe_id_dispatch<mmqp::kq::q5_K>(p, args.J_best, id, stream); break;
        case GGML_TYPE_Q6_K:   ok = ggml_cuda_mmq_pipe_id_dispatch<mmqp::kq::q6_K>  (p, args.J_best, id, stream); break;
        case GGML_TYPE_IQ4_XS: ok = ggml_cuda_mmq_pipe_id_dispatch<mmqp::kq::iq4_xs>(p, args.J_best, id, stream); break;
        case GGML_TYPE_IQ4_NL: ok = ggml_cuda_mmq_pipe_id_dispatch<mmqp::kq::iq4_nl>(p, args.J_best, id, stream); break;
        case GGML_TYPE_IQ3_XXS: ok = ggml_cuda_mmq_pipe_id_dispatch<mmqp::kq::iq3_xxs>(p, args.J_best, id, stream); break;
        case GGML_TYPE_IQ3_S: ok = ggml_cuda_mmq_pipe_id_dispatch<mmqp::kq::iq3_s>(p, args.J_best, id, stream); break;
        case GGML_TYPE_IQ2_XXS: ok = ggml_cuda_mmq_pipe_id_dispatch<mmqp::kq::iq2_xxs>(p, args.J_best, id, stream); break;
        case GGML_TYPE_IQ2_XS: ok = ggml_cuda_mmq_pipe_id_dispatch<mmqp::kq::iq2_xs>(p, args.J_best, id, stream); break;
        case GGML_TYPE_IQ2_S: ok = ggml_cuda_mmq_pipe_id_dispatch<mmqp::kq::iq2_s>(p, args.J_best, id, stream); break;
        default: break;
    }
    if (ok) {
        static bool logged = false;
        if (!logged) {
            GGML_LOG_INFO("ggml_cuda: pipelined MUL_MAT_ID expert product on (GGML_CUDA_MMQ_PIPE_ID=0 disables)\n");
            logged = true;
        }
    }
    return ok;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (prec_src1 == GGML_PREC_Q8 && ggml_cuda_mmq_pipe_try(args, stream)) {
        return;
    }
    if (args.type_x == GGML_TYPE_Q8_0) {
        ggml_cuda_mmq_q8_count(args, MMQ_Q8_PLAIN);
    }
    if (prec_src1 == GGML_PREC_Q8 && ggml_cuda_mmq_pipe_id_try(args, stream)) {
        return;
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_q_case<GGML_TYPE_TQ1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_q_case<GGML_TYPE_TQ2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_q_case<GGML_TYPE_IQ1_M, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_XS:
            mul_mat_q_case<GGML_TYPE_IQ1_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_XXS:
            mul_mat_q_case<GGML_TYPE_IQ1_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_XXXS:
            mul_mat_q_case<GGML_TYPE_IQ1_XXXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

bool ggml_cuda_src1_f16_enabled() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#else
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_SRC1_F16");
        return e == nullptr || *e == '\0' || atoi(e) != 0;
    }();
    return enabled;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

// GGML_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static ggml_prec ggml_cuda_mmq_get_prec(const ggml_prec prec_requested) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();
    if (prec_env != GGML_PREC_UNDEFINED) {
        return prec_env;
    }
    return prec_requested == GGML_PREC_F16 && !ggml_cuda_src1_f16_enabled() ? GGML_PREC_UNDEFINED : prec_requested;
}

bool ggml_cuda_mmq_prec_src1_supported(const ggml_prec prec_requested) {
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    GGML_ASSERT(ggml_cuda_mmq_prec_src1_supported(prec_requested));
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

size_t ggml_cuda_mul_mat_q_src1_q8_1_size(
        const int device, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    const int     cc          = ggml_cuda_info().devices[device].cc;
    const size_t  smpbo       = ggml_cuda_info().devices[device].smpbo;
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    const bool    fallback    = ggml_cuda_mmq_needs_fallback(src0->ne[1]);
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, ggml_prec_get_src(dst, 1), cc);
    GGML_ASSERT(prec_src1 == GGML_PREC_Q8);

    int nthreads_best = 0;
    const int J_best = ggml_cuda_mmq_get_J_best(src0->type, src1->ne[1], fallback, cc, smpbo, prec_src1, &nthreads_best);
    GGML_ASSERT(J_best > 0);

    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;
    return (size_t) src1->ne[3] * src1->ne[2] * src1->ne[1] * ne10_padded * sizeof(block_q8_1_mmq) / QK8_1_MMQ + src1_q8_1_padding;
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    ggml_cuda_mul_mat_q_ext(ctx, src0, src1, ids, dst, fusion, nullptr);
}

void ggml_cuda_mul_mat_q_ext(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const char * src1_q8_1_ext) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    void        *  dst_d =                  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
            if (cc == GGML_CUDA_CC_BLACKWELL && !fallback && ncols_opt <= 16 &&
                    (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K)) {
                ncols_opt = ncols_opt <= 8 ? 16 : 32;
            }
        }

        J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);

        // Tuning aid: GGML_CUDA_MMQ_MOE_J=<n> uses the narrowest tile width >= n for MUL_MAT_ID.
        static const int J_env = [] {
            const char * e = getenv("GGML_CUDA_MMQ_MOE_J");
            return e ? atoi(e) : 0;
        }();
        if (ids && J_env > 0) {
            int nthreads_env = 0;
            const int J_sel = ggml_cuda_mmq_get_J_best(src0->type, J_env, fallback, cc, smpbo, prec_src1, &nthreads_env);
            if (J_sel > 0) {
                J_best        = J_sel;
                nthreads_best = nthreads_env;
            }
        }
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    // src1 already quantized to q8_1 MMQ blocks by a fused producer (GGML_CUDA_HC_PROMPT_FUSE), see ggml_cuda_mul_mat_q_src1_q8_1_size
    if (src1_q8_1_ext != nullptr) {
        GGML_ASSERT(!ids && !use_native_fp4);
        const int64_t s12_q8 = ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1_ext, nullptr, nullptr, dst_d, dst->type, nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12_q8, s2,
            ne03, ne13, s03, ne12*s12_q8, s3,
            (int) ((ne1 + J_best - 1) / J_best), J_best, fusion_device};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    if (!ids && ggml_cuda_mmq_i8_try(ctx, src0, src1, dst_d, dst->type, s1, fusion_device, prec_src1, stream)) {
        return;
    }

    if (!ids) {
        // GGML_HIP_MMQ_FILL: the tile width of a dense launch, J_best unless the launch leaves CUs idle (see mmq-fill.h).
        // The src1 padding above stays sized for J_best; a narrower J is only taken if that padding covers it too.
        int J_dense = J_best;
        if (!fusion && !use_native_fp4) {
            J_dense = ggml_cuda_mmq_fill_J(src0->type, J_best, ne01, ne1, ne12*ne13, ne00, fallback, cc,
                ggml_cuda_info().devices[id].nsm, smpbo, prec_src1);
            if (J_dense != J_best) {
                const size_t chunk_dense = ggml_cuda_mmq_get_config(src0->type, J_dense, fallback, cc, prec_src1).nthreads * sizeof(int);
                const size_t pad_dense   = ((J_dense * sizeof(block_q8_1_mmq) + chunk_dense - 1) / chunk_dense) * chunk_dense;
                if (pad_dense > src1_q8_1_padding) {
                    J_dense = J_best;
                }
            }
        }

        const int ntj = (ne1 + J_dense - 1) / J_dense;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        bool src1_q8_1_cached = false;
        void * src1_q8_1_reuse = use_native_fp4 ? nullptr :
            ggml_cuda_src1_cache_get(ctx, src1, 1 + ggml_cuda_mmq_q8_1_ds_layout_id(src0->type), nbytes_src1_q8_1, &src1_q8_1_cached);
        ggml_cuda_pool_alloc<char> src1_q8_1_own(ctx.pool());
        char * src1_q8_1 = src1_q8_1_reuse ? (char *) src1_q8_1_reuse : src1_q8_1_own.alloc(nbytes_src1_q8_1);
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        if (!src1_q8_1_cached) {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, src1_q8_1, src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1, src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1, nullptr, nullptr, dst_d, dst->type,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_dense, fusion_device};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.

    const int ntj = ggml_cuda_mm_ids_n_tiles(ne02, ne_get_rows, J_best);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper(ctx.pool(), (const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, dst_d, ne0, s1, s2, dst->type, stream);
        CUDA_CHECK(cudaGetLastError());

        ggml_cuda_experts_at & at = ctx.experts_at;
        if (at.w == src0) {
            GGML_ASSERT(!fusion && at.n_left > 0 && (int64_t) at.place.size() == ne02);
            ggml_cuda_launch_mm_ids_place(tile_spec.get(), ntj, at.place.data(), ne02, stream);
            CUDA_CHECK(cudaGetLastError());
            src0_d = at.base;
            if (--at.n_left == 0) {
                at.w = nullptr;
            }
        }
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec.get(), dst_d, dst->type,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

// Whether the MUL_MAT_ID nodes dst[0 .. n-1] (the same experts, the tokens of n ubatches) can run as one product: it reads each expert once
// instead of n times and fills its tiles better.
bool ggml_cuda_mul_mat_q_join_supported(const ggml_tensor * const * dst, const int n, const int cc) {
    constexpr size_t unit = GGML_CUDA_MM_IDS_JOIN_UNIT*sizeof(float);
    const ggml_tensor * d0   = dst[0];
    const ggml_tensor * src0 = d0->src[0];
    if (n < 2 || n > GGML_CUDA_MM_IDS_JOIN_MAX || src0->type == GGML_TYPE_NVFP4 || src0->ne[3] != 1 || d0->nb[1] % unit != 0 || d0->nb[2] % d0->nb[1] != 0) {
        return false;
    }
    const ggml_prec prec = ggml_prec_get_src(d0, 1);
    if (!ggml_cuda_mmq_prec_src1_supported(prec) || ggml_cuda_mmq_get_prec_src1(src0->type, prec, cc) != GGML_PREC_Q8) {
        return false;
    }
    uintptr_t dst_min = UINTPTR_MAX, dst_max = 0, src1_min = UINTPTR_MAX, src1_max = 0;
    for (int m = 0; m < n; ++m) {
        const ggml_tensor * d    = dst[m];
        const ggml_tensor * src1 = d->src[1];
        const ggml_tensor * ids  = d->src[2];
        if (d->op != GGML_OP_MUL_MAT_ID || d->src[0] != src0 || d->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
                ggml_get_src_scale(d, 0) != nullptr || ggml_get_src_scale(d, 1) != nullptr || ggml_prec_get_src(d, 1) != prec ||
                ids->ne[0] != d0->src[2]->ne[0] || ids->nb[0] != sizeof(int32_t) || !ggml_is_contiguous(ids) || ids->ne[2] != 1 || ids->ne[3] != 1 ||
                d->ne[0] != d0->ne[0] || d->ne[1] != ids->ne[0] || d->nb[1] != d0->nb[1] || d->nb[2] != d0->nb[2] || d->ne[3] != 1 ||
                src1->ne[0] != src0->ne[0] || src1->ne[1] != d0->src[1]->ne[1] || src1->nb[1] != d0->src[1]->nb[1] || src1->nb[2] != d0->src[1]->nb[2] ||
                src1->ne[3] != 1 || (src1->ne[1] != 1 && src1->ne[1] != ids->ne[0]) || src1->nb[1] % unit != 0 || src1->nb[2] % src1->nb[1] != 0 ||
                !ggml_cuda_mul_mat_id_takes_mmq(d, cc)) {
            return false;
        }
        dst_min  = std::min(dst_min,  (uintptr_t) d->data);
        dst_max  = std::max(dst_max,  (uintptr_t) d->data + ggml_nbytes(d));
        src1_min = std::min(src1_min, (uintptr_t) src1->data);
        src1_max = std::max(src1_max, (uintptr_t) src1->data + ggml_nbytes(src1));
    }
    // the kernels compute the place of a value with int
    if ((dst_max - dst_min)/sizeof(float) > INT32_MAX || (src1_max - src1_min)/unit > INT32_MAX) {
        return false;
    }
    for (int m = 0; m < n; ++m) {
        if (((uintptr_t) dst[m]->data - dst_min) % unit != 0 || ((uintptr_t) dst[m]->src[1]->data - src1_min) % unit != 0) {
            return false;
        }
    }
    return true;
}

// As ggml_cuda_mul_mat_q_ext for one MUL_MAT_ID, with the rows of all nodes sorted together. The activations and the ids of every node are read
// before anything is written: the memory of a source may already belong to the dst of a later node.
// whether ctx.mm_id_packed was made from the same rows in the same order
bool ggml_cuda_mul_mat_q_join_packed(const ggml_backend_cuda_context & ctx, const ggml_tensor * const * dst, const int n) {
    const ggml_cuda_mm_id_packed & p = ctx.mm_id_packed;
    const ggml_tensor * src0 = dst[0]->src[0];
    if (p.ptr == nullptr || p.n != n || p.ne10 != src0->ne[0] || p.n_experts != src0->ne[2] || p.layout != ggml_cuda_mmq_q8_1_ds_layout_id(src0->type)) {
        return false;
    }
    for (int m = 0; m < n; ++m) {
        if (p.src1[m] != dst[m]->src[1]->data || p.ids[m] != dst[m]->src[2]->data || p.tokens[m] != dst[m]->src[2]->ne[1] || dst[m]->src[1]->ne[1] != 1) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_mul_mat_q_join(ggml_backend_cuda_context & ctx, ggml_tensor * const * dst, const int n, const bool packed) {
    constexpr int unit = GGML_CUDA_MM_IDS_JOIN_UNIT;
    const ggml_tensor * src0 = dst[0]->src[0];
    const ggml_tensor * x0   = dst[0]->src[1];
    cudaStream_t stream = ctx.stream();
    const int    id     = ggml_cuda_get_device();
    const int    cc     = ggml_cuda_info().devices[id].cc;
    const size_t smpbo  = ggml_cuda_info().devices[id].smpbo;

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t s01  = src0->nb[1]/ggml_type_size(src0->type);
    const int64_t s02  = src0->nb[2]/ggml_type_size(src0->type);
    const int64_t neu  = dst[0]->src[2]->ne[0];
    const int64_t ne10_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);

    // a weight in a compute buffer: clear the padding, as ggml_cuda_mul_mat_q_ext
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0) && !src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    char * dst_min  = (char *) dst[0]->data;
    char * src1_min = (char *) x0->data;
    for (int m = 1; m < n; ++m) {
        dst_min  = std::min(dst_min,  (char *) dst[m]->data);
        src1_min = std::min(src1_min, (char *) dst[m]->src[1]->data);
    }
    ggml_cuda_mm_ids_join_parts parts = {};
    parts.n = n;
    for (int m = 0; m < n; ++m) {
        parts.first[m + 1] = parts.first[m] + (int32_t) dst[m]->src[2]->ne[1];
        parts.dst  [m]     = (int32_t) (((char *) dst[m]->data - dst_min)/(unit*sizeof(float)));
        parts.src1 [m]     = (int32_t) (((char *) dst[m]->src[1]->data - src1_min)/(unit*sizeof(float)));
    }
    parts.dst_channel  = (int32_t) (dst[0]->nb[1]/(unit*sizeof(float)));
    parts.dst_col      = (int32_t) (dst[0]->nb[2]/(unit*sizeof(float)));
    parts.src1_channel = (int32_t) (x0->nb[1]/(unit*sizeof(float)));
    parts.src1_col     = (int32_t) (x0->nb[2]/(unit*sizeof(float)));
    parts.nchannels_y  = (int32_t) x0->ne[1];

    const int64_t n_tokens = parts.first[n];
    const int64_t n_rows   = n_tokens*neu;
    const bool    fallback = ggml_cuda_mmq_needs_fallback(ne01);

    // GGML_CUDA_MMID_JOIN_J=<n>: the narrowest tile of at least n columns. Tiles of up to 32 columns can take the pipelined product (ggml_cuda_mmq_pipe_id_try),
    // wider ones read the weights fewer times. Unset: the widest that the rows per expert fill, as for one ubatch
    // RTX 4060 Ti, 4,096 rows on 256 experts: the gate and up products of Q4_K / Q5_K take 2.12 / 2.24 ms as pipelined product with 64 columns, 2.18 / 2.36 with 32
    // and 2.46 / 2.61 with the 128 columns of the plain kernel; IQ3_XXS, IQ3_S and all down products are fastest with 128. Not measured on RTX 30 and RTX 50
    static const int J_env = [] {
        const char * e = getenv("GGML_CUDA_MMID_JOIN_J");
        return e ? atoi(e) : 0;
    }();
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const bool pipe64 = J_env == 0 && cc == GGML_CUDA_CC_ADA_LOVELACE && ne00 >= 1024 && ne01 % 128 == 0 && n_rows > 48*ne02 &&
        (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K);
#else
    const bool pipe64 = false;
#endif
    int nthreads = 0;
    const int J = ggml_cuda_mmq_get_J_best(src0->type, J_env > 0 ? J_env : pipe64 ? 64 : (n_rows + ne02 - 1)/ne02, fallback, cc, smpbo, GGML_PREC_Q8, &nthreads);
    GGML_ASSERT(J > 0);
    const size_t chunk   = nthreads*sizeof(int);
    const size_t padding = (J*sizeof(block_q8_1_mmq) + chunk - 1)/chunk*chunk;

    // gate / up: one row of activations for all experts of a token, quantized once
    const bool dedup = x0->ne[1] == 1 && neu > 1;

    // first of all, as it can outlive the other allocations. The widest tile bounds the padding: the next product may take another one
    static_assert(ggml_cuda_mm_id_packed::MAX == GGML_CUDA_MM_IDS_JOIN_MAX, "one entry per part");
    const size_t src1_size = n_rows*ne10_padded*sizeof(block_q8_1_mmq)/QK8_1_MMQ + std::max(padding, 128*sizeof(block_q8_1_mmq) + 512*sizeof(int));
    ggml_cuda_mm_id_packed & keep = ctx.mm_id_packed;
    ggml_cuda_pool_alloc<char> src1_own(ctx.pool());
    char * src1_q8_1 = nullptr;
    if (packed) {
        src1_q8_1 = keep.ptr;
    } else if (dedup) {
        GGML_ASSERT(keep.ptr == nullptr);
        keep.pool = &ctx.pool();
        keep.ptr  = (char *) keep.pool->alloc(src1_size, &keep.size);
        src1_q8_1 = keep.ptr;
        keep.n         = n;
        keep.ne10      = ne00;
        keep.n_experts = ne02;
        keep.layout    = ggml_cuda_mmq_q8_1_ds_layout_id(src0->type);
        for (int m = 0; m < n; ++m) {
            keep.src1  [m] = dst[m]->src[1]->data;
            keep.ids   [m] = dst[m]->src[2]->data;
            keep.tokens[m] = dst[m]->src[2]->ne[1];
        }
    } else {
        src1_q8_1 = src1_own.alloc(src1_size);
    }

    ggml_cuda_pool_alloc<int32_t> ids     (ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst (ctx.pool(), n_rows + J - 1); // padded for unconditional memory access
    const int ntj = ggml_cuda_mm_ids_n_tiles(ne02, n_rows, J);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    for (int m = 0; m < n; ++m) {
        CUDA_CHECK(cudaMemcpyAsync(ids.get() + parts.first[m]*neu, dst[m]->src[2]->data, ggml_nbytes(dst[m]->src[2]), cudaMemcpyDeviceToDevice, stream));
    }

    // nrows = 0: the rows of the skipped slots are zeroed below, their places are not known here
    ggml_cuda_launch_mm_ids_helper(ctx.pool(), ids.get(), ids_src1.get(), ids_dst.get(), tile_spec.get(),
        ne02, n_tokens, neu, x0->ne[1], J, /*si1 =*/ neu, /*sis1 =*/ x0->nb[2]/x0->nb[1], /*write_inverse =*/ dedup,
        dst_min, /*nrows =*/ 0, dst[0]->nb[1]/sizeof(float), dst[0]->nb[2]/sizeof(float), GGML_TYPE_F32, stream);
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_launch_mm_ids_join(parts, ids_dst.get(), ids_src1.get(), neu, dedup, stream);
    CUDA_CHECK(cudaGetLastError());

    const char * src0_d = (const char *) src0->data;
    ggml_cuda_experts_at & at = ctx.experts_at;
    if (at.w == src0) {
        GGML_ASSERT(at.n_left >= n && (int64_t) at.place.size() == ne02);
        ggml_cuda_launch_mm_ids_place(tile_spec.get(), ntj, at.place.data(), ne02, stream);
        CUDA_CHECK(cudaGetLastError());
        src0_d = at.base;
        at.n_left -= n;
        if (at.n_left == 0) {
            at.w = nullptr;
        }
    }

    if (packed) {
        ctx.mm_id_reused++;
    } else if (dedup) {
        for (int m = 0; m < n; ++m) {
            const ggml_tensor * x = dst[m]->src[1];
            quantize_scatter_mmq_q8_1_cuda(x->data, x->type, ids_src1.get() + parts.first[m]*neu, src1_q8_1, src0->type, ne00,
                /*stride_token=*/x->nb[2]/sizeof(float), ne10_padded, x->ne[2], n_rows, neu, stream);
        }
    } else {
        quantize_mmq_q8_1_cuda(src1_min, x0->type, ids_src1.get(), src1_q8_1, src0->type, ne00, /*s01 =*/ unit, 0, 0,
            ne10_padded, n_rows, 1, 1, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_launch_mm_ids_join_zero(parts, ids.get(), (float *) dst_min, dst[0]->ne[0], neu, stream);
    CUDA_CHECK(cudaGetLastError());

    const int64_t s12 = ne10_padded*sizeof(block_q8_1)/(QK8_1*sizeof(int));
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1, ids_dst.get(), tile_spec.get(), dst_min, GGML_TYPE_F32,
        nullptr,
        ne00, ne01, n_rows, s01, n_rows, /*nrows_dst =*/ unit,
        ne02, 1, s02, s12, unit,
        1,    1, 0,   s12, unit,
        ntj, J, {}};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (pipe64 && ggml_cuda_mmq_pipe_id_try(args, stream, 64)) {
        return;
    }
#endif
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, GGML_PREC_Q8);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_XS:
        case GGML_TYPE_IQ1_XXS:
        case GGML_TYPE_IQ1_XXXS:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            // MMQ configs exist for NVIDIA only.
            mmq_supported = !GGML_CUDA_CC_IS_AMD(cc);
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    // sm_80: MMQ saturates earlier than cuBLAS.
    if (cc == GGML_CUDA_CC_AMPERE && n_experts == 0) {
        switch (type) {
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_TQ1_0:
                return ne11 < 192;
            case GGML_TYPE_Q1_0:
                return ne11 < 512;
            case GGML_TYPE_Q2_0:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_TQ2_0:
                return ne11 < 384;
            default:
                return ne11 < 256;
        }
    }

    if (turing_mma_available(cc)) {
        // For dense IQ1_M, dequantization + cuBLAS is faster for large batch sizes:
        if (type != GGML_TYPE_IQ1_M || n_experts > 0 || ne11 < 128) {
            return true;
        }
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ1_M:
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
