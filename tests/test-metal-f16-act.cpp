// SPDX-License-Identifier: AGPL-3.0-only
//
// GGML_METAL_MM_F16_ACT / GGML_METAL_MM_NAX: which MUL_MATs convert their f32 activations to f16 before the tensor
// mul_mm, and which take the register-resident NAX mat-mat.
// Host-side predicate only (no device needed): mode 0 must never engage (the default stays bit-identical),
// mode 1 is gated at 128 src1 rows and 4 GFLOP, mode 2 takes every eligible product. The Metal kernels themselves
// are covered by test-backend-ops -o MUL_MAT with the env set, on a Mac with tensor units (M5).

#include "ggml.h"
#include "ggml-metal-common.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static int n_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); n_fail++; } } while (0)

static ggml_tensor * mm(ggml_context * ctx, ggml_type t0, int64_t k, int64_t n, int64_t m) {
    ggml_tensor * a = ggml_new_tensor_2d(ctx, t0, k, n);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    return ggml_mul_mat(ctx, a, b);
}

int main(void) {
    ggml_init_params params = { /*.mem_size =*/ 16*1024*1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(params);

    // Qwen3.8-27B ffn_up at a 512-row ubatch: 2*5120*17408*512 = 91 GFLOP
    ggml_tensor * big   = mm(ctx, GGML_TYPE_Q4_K, 5120, 17408, 512);
    // 64 rows: below the 128-row gate
    ggml_tensor * rows  = mm(ctx, GGML_TYPE_Q4_K, 5120, 17408, 64);
    // 512 rows but 2*2048*512*512 = 1.07 GFLOP: below the 4 GFLOP gate (small K/V projection)
    ggml_tensor * flop  = mm(ctx, GGML_TYPE_Q8_0, 2048, 512, 512);
    // 8 rows: the mat-vec paths, never the mul_mm
    ggml_tensor * vec   = mm(ctx, GGML_TYPE_Q4_K, 5120, 17408, 8);
    // src0 types without a kernel_mul_mm_tensor_<type>_f16 or that keep f32 operands
    ggml_tensor * bf16  = mm(ctx, GGML_TYPE_BF16, 5120, 17408, 512);
    ggml_tensor * f32   = mm(ctx, GGML_TYPE_F32,  5120, 17408, 512);
    // F16 weights do convert
    ggml_tensor * f16   = mm(ctx, GGML_TYPE_F16,  5120, 17408, 512);
    // K not a multiple of 4: the float4 conversion cannot read it
    ggml_tensor * odd   = mm(ctx, GGML_TYPE_F16,  5122, 17408, 512);
    // explicit F32 src1 precision forbids the rounding
    ggml_tensor * prec  = mm(ctx, GGML_TYPE_Q4_K, 5120, 17408, 512);
    const bool prec_ok = ggml_prec_set_src(prec, GGML_PREC_F32, 1);

    // mode 0 (env unset) never engages
    for (ggml_tensor * t : { big, rows, flop, vec, bf16, f32, f16, odd, prec }) {
        CHECK(!ggml_metal_op_mul_mat_f16_act_shape(t, 0));
    }

    // mode 1: gated
    CHECK( ggml_metal_op_mul_mat_f16_act_shape(big,  1));
    CHECK(!ggml_metal_op_mul_mat_f16_act_shape(rows, 1));
    CHECK(!ggml_metal_op_mul_mat_f16_act_shape(flop, 1));
    CHECK(!ggml_metal_op_mul_mat_f16_act_shape(vec,  1));
    CHECK(!ggml_metal_op_mul_mat_f16_act_shape(bf16, 1));
    CHECK(!ggml_metal_op_mul_mat_f16_act_shape(f32,  1));
    CHECK( ggml_metal_op_mul_mat_f16_act_shape(f16,  1));
    CHECK(!ggml_metal_op_mul_mat_f16_act_shape(odd,  1));
    if (prec_ok) {
        CHECK(!ggml_metal_op_mul_mat_f16_act_shape(prec, 1));
    }

    // mode 2: ungated, but the type / layout / mat-vec exclusions still hold
    CHECK( ggml_metal_op_mul_mat_f16_act_shape(big,  2));
    CHECK( ggml_metal_op_mul_mat_f16_act_shape(rows, 2));
    CHECK( ggml_metal_op_mul_mat_f16_act_shape(flop, 2));
    CHECK(!ggml_metal_op_mul_mat_f16_act_shape(vec,  2));
    CHECK(!ggml_metal_op_mul_mat_f16_act_shape(bf16, 2));
    CHECK(!ggml_metal_op_mul_mat_f16_act_shape(odd,  2));

    // GGML_METAL_MM_NAX (patch 92b): the register-resident NAX mat-mat from min_rows src1 rows
    {
        ggml_tensor * ub2048 = mm(ctx, GGML_TYPE_Q4_K, 5120, 17408, 2048);
        ggml_tensor * ub2048_iq = mm(ctx, GGML_TYPE_IQ3_XXS, 2048, 4096, 2048);
        ggml_tensor * ub2048_bf16 = mm(ctx, GGML_TYPE_BF16, 5120, 17408, 2048);
        // a 248K-row output head: its f16 copy (2.4 GiB) is over the 512 MiB bound
        ggml_tensor * head = mm(ctx, GGML_TYPE_Q6_K, 5120, 248320, 2048);
        // TQ1_0 has no kernel_mul_mm_dq_tq1_0_f16
        ggml_tensor * tq1 = mm(ctx, GGML_TYPE_TQ1_0, 5120, 4096, 2048);

        for (ggml_tensor * t : { big, ub2048, ub2048_iq, ub2048_bf16, head, tq1 }) {
            CHECK(!ggml_metal_op_mul_mat_nax_shape(t, 0));
        }
        CHECK(!ggml_metal_op_mul_mat_nax_shape(big,         1024)); // 512 rows: below the threshold
        CHECK( ggml_metal_op_mul_mat_nax_shape(big,          512));
        CHECK( ggml_metal_op_mul_mat_nax_shape(ub2048,      1024));
        CHECK( ggml_metal_op_mul_mat_nax_shape(ub2048_iq,   1024));
        CHECK(!ggml_metal_op_mul_mat_nax_shape(ub2048_bf16, 1024));
        CHECK(!ggml_metal_op_mul_mat_nax_shape(head,        1024));
        CHECK(!ggml_metal_op_mul_mat_nax_shape(tq1,         1024));
        CHECK(!ggml_metal_op_mul_mat_nax_shape(vec,           16));
        if (prec_ok) {
            CHECK(!ggml_metal_op_mul_mat_nax_shape(prec, 16));
        }
        if (getenv("GGML_METAL_MM_NAX") == nullptr) {
            CHECK(ggml_metal_mm_nax_min_rows() == 0);
        }
    }

    // a non-MUL_MAT op never engages
    CHECK(!ggml_metal_op_mul_mat_f16_act_shape(big->src[1], 1));

    // the env is read once; without it the mode is 0
    const char * env = getenv("GGML_METAL_MM_F16_ACT");
    if (env == nullptr) {
        CHECK(ggml_metal_mm_f16_act_mode() == 0);
    }

    ggml_free(ctx);

    if (n_fail == 0) {
        printf("test-metal-f16-act: OK\n");
        return 0;
    }
    printf("test-metal-f16-act: %d FAILED\n", n_fail);
    return 1;
}
