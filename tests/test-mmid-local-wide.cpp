// SPDX-License-Identifier: AGPL-3.0-only
// Bit-identity check: the mmid-local-wide path (GGML_CPU_MMID_LOCAL_WIDE=1 or trace) against the reference path (cplan.use_ref).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

static uint32_t g_rng = 0x12345678u;
static float frand() {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return ((float)(int32_t)(x & 0xFFFF) / 32768.0f) - 1.0f;
}

static void fill_quant_experts(ggml_tensor * t, const std::vector<int32_t> & ids_vals, float scale = 0.25f) {
    memset(t->data, 0, ggml_nbytes(t));
    const int64_t ne0 = t->ne[0];
    const int64_t rows = t->ne[1];
    std::vector<int32_t> uniq;
    for (int32_t e : ids_vals) {
        if (e >= 0 && std::find(uniq.begin(), uniq.end(), e) == uniq.end()) {
            uniq.push_back(e);
        }
    }
    // Quantize 16 distinct seed rows and tile across each active expert with expert-specific offset
    const int64_t n_seed = std::min<int64_t>(rows, 32);
    const size_t row_bytes = t->nb[1];
    std::vector<float> tmp(ne0);
    std::vector<uint8_t> seed_buf(n_seed * row_bytes);
    for (int32_t e : uniq) {
        for (int64_t r = 0; r < n_seed; ++r) {
            for (int64_t i = 0; i < ne0; ++i) tmp[i] = frand() * scale;
            void * dst = seed_buf.data() + r * row_bytes;
            if (t->type == GGML_TYPE_F32) {
                memcpy(dst, tmp.data(), ne0 * sizeof(float));
            } else {
                ggml_quantize_chunk(t->type, tmp.data(), dst, 0, 1, ne0, nullptr);
            }
        }
        char * exp_base = (char *) t->data + (size_t) e * t->nb[2];
        for (int64_t r = 0; r < rows; ++r) {
            memcpy(exp_base + r * row_bytes, seed_buf.data() + (r % n_seed) * row_bytes, row_bytes);
        }
    }
}

static void fill_f32_or_bf16(ggml_tensor * t, float scale = 0.5f) {
    const int64_t n = ggml_nelements(t);
    if (t->type == GGML_TYPE_F32) {
        float * p = (float *) t->data;
        for (int64_t i = 0; i < n; ++i) p[i] = frand() * scale;
    } else if (t->type == GGML_TYPE_BF16) {
        ggml_bf16_t * p = (ggml_bf16_t *) t->data;
        for (int64_t i = 0; i < n; ++i) p[i] = ggml_fp32_to_bf16(frand() * scale);
    }
}

static int run_mmid_case(
        const char * label,
        ggml_type wtype, ggml_type xtype, ggml_type dtype,
        int64_t k, int64_t rows, int64_t n_exp, int64_t n_ids, int64_t n_tok,
        bool broadcast, int scale_mode, const std::vector<int32_t> & ids_vals,
        int nth) {
    const size_t mem = 64 * 1024 * 1024;
    std::vector<uint8_t> buf(mem);
    ggml_init_params p = { mem, buf.data(), false };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * w   = ggml_new_tensor_3d(ctx, wtype, k, rows, n_exp);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, xtype, k, broadcast ? 1 : n_ids, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, n_tok);
    ggml_tensor * sc  = nullptr;
    if (scale_mode == 1) sc = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    else if (scale_mode == 2) sc = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_exp);
    else if (scale_mode == 3) sc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rows, n_exp);

    fill_quant_experts(w, ids_vals, 0.25f);
    fill_f32_or_bf16(x, 0.5f);
    memcpy(ids->data, ids_vals.data(), ids_vals.size() * sizeof(int32_t));
    if (sc) fill_f32_or_bf16(sc, 1.5f);

    ggml_tensor * dst = sc
        ? ggml_mul_mat_id_ext(ctx, w, x, ids, sc, nullptr)
        : ggml_mul_mat_id(ctx, w, x, ids);
    if (dtype == GGML_TYPE_BF16) {
        // BF16 output (only on trees where the CPU MUL_MAT_ID writes BF16)
        dst->type = GGML_TYPE_BF16;
        dst->nb[0] = sizeof(ggml_bf16_t);
        dst->nb[1] = dst->nb[0] * dst->ne[0];
        dst->nb[2] = dst->nb[1] * dst->ne[1];
        dst->nb[3] = dst->nb[2] * dst->ne[2];
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    ggml_threadpool_params tpp = ggml_threadpool_params_default(nth);
    ggml_threadpool * tp = ggml_threadpool_new(&tpp);

    // Reference: use_ref = true forces stock path even when GGML_CPU_MMID_LOCAL_WIDE=1
    ggml_cplan plan_ref = ggml_graph_plan(gf, nth, tp);
    plan_ref.use_ref = true;
    std::vector<uint8_t> wbuf(plan_ref.work_size + 4096);
    plan_ref.work_data = wbuf.data();
    memset(dst->data, 0xA5, ggml_nbytes(dst));
    ggml_graph_compute(gf, &plan_ref);
    std::vector<uint8_t> ref_out(ggml_nbytes(dst));
    memcpy(ref_out.data(), dst->data, ggml_nbytes(dst));

    // Candidate: use_ref = false hits GGML_CPU_MMID_LOCAL_WIDE=1
    ggml_cplan plan_opt = ggml_graph_plan(gf, nth, tp);
    plan_opt.use_ref = false;
    plan_opt.work_data = wbuf.data();
    memset(dst->data, 0x5A, ggml_nbytes(dst));
    ggml_graph_compute(gf, &plan_opt);

    int cmp = memcmp(ref_out.data(), dst->data, ggml_nbytes(dst));
    if (cmp != 0) {
        printf("FAIL MMID [%s] nth=%d cmp=%d\n", label, nth, cmp);
        if (dtype == GGML_TYPE_F32) {
            const float * a = (const float *) ref_out.data();
            const float * b = (const float *) dst->data;
            int shown = 0;
            for (int64_t i = 0; i < ggml_nelements(dst) && shown < 5; ++i) {
                if (memcmp(&a[i], &b[i], 4) != 0) {
                    printf("  idx %lld: ref=%.8g opt=%.8g\n", (long long)i, a[i], b[i]);
                    ++shown;
                }
            }
        }
    }

    ggml_threadpool_free(tp);
    ggml_free(ctx);
    return cmp == 0 ? 0 : 1;
}
static int g_hits = 0;
static const char * g_tag = nullptr;

static void count_log(enum ggml_log_level, const char * text, void *) {
    if (std::strncmp(text, g_tag, std::strlen(g_tag)) == 0) {
        ++g_hits;
    }
    std::fputs(text, stderr);
}

int main(int argc, char ** argv) {
    const bool expect = argc == 2 && std::strcmp(argv[1], "--expect-engaged") == 0;
    g_tag = "mmid-local-wide ";
    ggml_log_set(count_log, nullptr);
    setvbuf(stdout, nullptr, _IONBF, 0);
    ggml_cpu_init();
    int fails = 0;
    int total = 0;

    // --- 1. Exhaustive MMID exactness suite ---
    std::vector<int32_t> full8 = { 3, 17, 42, 65, 88, 101, 115, 127 };
    std::vector<int32_t> sp0   = { -1, -1, -1, -1, -1, -1, -1, -1 };
    std::vector<int32_t> sp1   = { -1, -1, 42, -1, -1, -1, -1, -1 };
    std::vector<int32_t> sp2   = { -1, 17, -1, -1, 88, -1, -1, -1 };
    std::vector<int32_t> dup8  = { 5, 17, 5, 42, 17, 5, -1, 99 };
    std::vector<int32_t> mtp3  = {
        3, 17, 42, 65, 88, 101, 115, 127,
        3, 19, 42, 66, 88, 102, 115, 126,
        3, 17, 43, 65, 89, 101, -1,  127
    };
    std::vector<int32_t> mtp4  = {
        1, 2, 3, 4, 5, 6, 7, 8,
        1, 2, 9, 10, 5, 6, 11, 12,
        1, 3, 9, 13, 5, 7, 14, -1,
        2, 4, 10, 13, 6, 8, -1, -1
    };

    for (int nth : {1, 7, 8}) {
        // Gemma-4 Q4_K_XL
        total++; fails += run_mmid_case("gemma4_gu_q4k",    GGML_TYPE_Q4_K,   GGML_TYPE_F32,  GGML_TYPE_F32,  512, 144, 128, 8, 1, true,  0, full8, nth);
        total++; fails += run_mmid_case("gemma4_dn_q51_sc", GGML_TYPE_Q5_1,   GGML_TYPE_F32,  GGML_TYPE_F32,  256, 288, 128, 8, 1, false, 2, full8, nth);
        total++; fails += run_mmid_case("gemma4_dn_q80_sc", GGML_TYPE_Q8_0,   GGML_TYPE_F32,  GGML_TYPE_F32,  256, 288, 128, 8, 1, false, 2, sp2,   nth);
        // Gemma-4 IQ3_XXS
        total++; fails += run_mmid_case("gemma4_gu_iq2s",   GGML_TYPE_IQ2_S,  GGML_TYPE_F32,  GGML_TYPE_F32,  512, 144, 128, 8, 1, true,  0, full8, nth);
        total++; fails += run_mmid_case("gemma4_dn_iq4nl",  GGML_TYPE_IQ4_NL, GGML_TYPE_F32,  GGML_TYPE_F32,  256, 288, 128, 8, 1, false, 2, full8, nth);
        // Qwen4 Q4_K_XL & IQ3_XXS + sparse cpu-share masks
        total++; fails += run_mmid_case("qwen4_gu_q5k_sp0", GGML_TYPE_Q5_K,   GGML_TYPE_F32,  GGML_TYPE_F32,  512, 128, 128, 8, 1, true,  0, sp0,   nth);
        total++; fails += run_mmid_case("qwen4_dn_q6k_sp1", GGML_TYPE_Q6_K,   GGML_TYPE_F32,  GGML_TYPE_F32,  512, 256, 128, 8, 1, false, 0, sp1,   nth);
        total++; fails += run_mmid_case("qwen4_gu_iq3xxs",  GGML_TYPE_IQ3_XXS,GGML_TYPE_F32,  GGML_TYPE_F32,  512, 128, 128, 8, 1, true,  0, full8, nth);
        total++; fails += run_mmid_case("qwen4_dn_iq3s",    GGML_TYPE_IQ3_S,  GGML_TYPE_F32,  GGML_TYPE_F32,  512, 256, 128, 8, 1, false, 0, sp2,   nth);
        total++; fails += run_mmid_case("qwen4_dn_iq4xs",   GGML_TYPE_IQ4_XS, GGML_TYPE_F32,  GGML_TYPE_F32,  512, 256, 128, 8, 1, false, 0, full8, nth);
        // Inkling-2 NVFP4 + scale + BF16 src1/dst
        total++; fails += run_mmid_case("ink2_nvfp4_sc",    GGML_TYPE_NVFP4,  GGML_TYPE_F32,  GGML_TYPE_F32,  512, 256, 128, 8, 1, true,  2, sp2,   nth);
        total++; fails += run_mmid_case("bf16_io_perch_sc", GGML_TYPE_Q4_K,   GGML_TYPE_BF16, GGML_TYPE_F32 , 512, 128, 128, 8, 1, false, 3, sp2,   nth);
        total++; fails += run_mmid_case("bf16_io_pert_sc",  GGML_TYPE_Q5_K,   GGML_TYPE_BF16, GGML_TYPE_F32 , 512, 128, 128, 8, 1, true,  1, full8, nth);
        total++; fails += run_mmid_case("f32_prequant",     GGML_TYPE_F32,    GGML_TYPE_F32,  GGML_TYPE_F32,  128,  64, 128, 8, 1, true,  2, full8, nth);
        // Odd rows & duplicate experts & MTP2 n_tok=3,4
        total++; fails += run_mmid_case("odd_rows_31",      GGML_TYPE_Q4_K,   GGML_TYPE_F32,  GGML_TYPE_F32,  256,  31, 128, 8, 1, true,  3, sp2,   nth);
        total++; fails += run_mmid_case("dup_experts_1t",   GGML_TYPE_Q6_K,   GGML_TYPE_F32,  GGML_TYPE_F32,  256, 128, 128, 8, 1, false, 2, dup8,  nth);
        total++; fails += run_mmid_case("mtp3_q4k_bcast",   GGML_TYPE_Q4_K,   GGML_TYPE_F32,  GGML_TYPE_F32,  512, 128, 128, 8, 3, true,  0, mtp3,  nth);
        total++; fails += run_mmid_case("mtp3_q51_dn_sc",   GGML_TYPE_Q5_1,   GGML_TYPE_F32,  GGML_TYPE_F32,  256, 256, 128, 8, 3, false, 2, mtp3,  nth);
        total++; fails += run_mmid_case("mtp4_q6k_bf16_sc", GGML_TYPE_Q6_K,   GGML_TYPE_BF16, GGML_TYPE_F32 , 256, 128, 128, 8, 4, false, 3, mtp4,  nth);
    }

    printf("\n=== EXACTNESS SUMMARY: %d/%d PASSED (fails=%d) ===\n\n", total - fails, total, fails);
    if (fails != 0) return 1;
    if (expect && g_hits == 0) {
        printf("mmid-local-wide did not engage (set GGML_CPU_MMID_LOCAL_WIDE=trace)\n");
        return 2;
    }
    printf("mmid-local-wide dispatches logged: %d\n", g_hits);
    return 0;
}


