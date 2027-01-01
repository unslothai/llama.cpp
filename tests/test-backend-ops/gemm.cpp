// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common.h"

#include <algorithm>
#include <cstring>
#include <random>
#include <utility>


// The persistent SYCL weight reorder installs on the first small-batch mul_mat; a
// later >8-column mul_mat on the same weight goes through the fused-dequant GEMM /
// conversion routes, which must decode the reordered layout (regression test for the
// #29107 crash: the plain fused-dequant GEMM decoded standard layout unconditionally).
struct test_mul_mat_reorder_then_big_batch : public test_case {
    // lives in gemm.cpp, also when its output op belongs to another group
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type;
    const int n; // cols of the big batch
    const int m; // rows

    std::string vars() override {
        return VARS_TO_STR3(type, n, m);
    }

    test_mul_mat_reorder_then_big_batch(ggml_type type = GGML_TYPE_IQ3_S, int n = 64, int m = 64)
        : type(type), n(n), m(m) {}

    double max_nmse_err() override {
        return 5e-4; // same as test_mul_mat
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type, 1*256, m);
        ggml_set_name(w, "w");

        ggml_tensor * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1*256, 1);
        ggml_set_name(x1, "x1");

        ggml_tensor * x2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1*256, n);
        ggml_set_name(x2, "x2");

        ggml_tensor * mm1 = ggml_mul_mat(ctx, w, x1);
        ggml_set_name(mm1, "mm1");

        ggml_tensor * mm2 = ggml_mul_mat(ctx, w, x2);
        ggml_set_name(mm2, "mm2");

        // mm1 is the first source of the final ADD, so the reorder-installing
        // small-batch mul_mat is computed before the big-batch one
        return ggml_add(ctx, ggml_repeat(ctx, mm1, mm2), mm2);
    }
};

// GGML_OP_MUL_MAT
struct test_mul_mat : public test_case {
    // lives in gemm.cpp, its fused cases too
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs;  // dims 3 and 4
    const std::array<int64_t, 2> nr;  // repeat in dims 3 and 4
    const std::array<int64_t, 4> per; // permutation of dimensions
    const int64_t k_v; // size of k in memory, resulting in a non-contiguous view for k_v > k, no view for k_v == 0
    const uint32_t o; // number of outputs
    const bool src_overlap; // a and b are overlapping views of the same tensor
    const int64_t m_v; // rows of a in memory, the batches of a are strided for m_v > m, no view for m_v == 0
    const int64_t pad; // bytes after the m_v rows of each batch of a, so nb[2] of a is not a multiple of nb[1]
    const size_t offset_a; // byte offset of the a view when k_v > k or m_v > m
    const bool weights; // a in a weights buffer (CUDA with PDL reads weights early)
    const int scale_gran; // weight scale granularity: 0=default, 1=per-tensor, 2=per-output-channel
    const bool scale_view;

    std::string vars() override {
        std::string s = VARS_TO_STR16(type_a, type_b, m, n, k, bs, nr, per, k_v, o, src_overlap, m_v, pad, offset_a, scale_gran, scale_view);
        if (weights) {
            s += ",weights=1";
        }
        return s;
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // for blackwell we quantize activations to mxfp4 instead of q8_1 so we add higher tolerance
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) &&
                !graph_mul_mat_hi_prec_act(gf, GGML_OP_MUL_MAT) &&
                backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        // src1 may be converted to FP8 (cuBLASLt above 8 columns, Vulkan fp8 matmul at any n)
        if (type_a == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return 5e-3;
        }
        return max_nmse_err();
    }

    int64_t grad_nmax() override {
        return 20000;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * n * k * bs[0] * nr[0] * bs[1] * nr[1];
    }

    test_mul_mat(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {10, 10},
            std::array<int64_t, 2> nr = {2, 2},
            std::array<int64_t, 4> per = {0, 1, 2, 3},
            int64_t k_v = 0, uint32_t o = 1, bool src_overlap = false, int64_t m_v = 0, int64_t pad = 0, size_t offset_a = 0, bool weights = false, int scale_gran = 0, bool scale_view = false)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), bs(bs), nr(nr), per(per), k_v(k_v), o(o), src_overlap(src_overlap), m_v(m_v), pad(pad), offset_a(offset_a), weights(weights), scale_gran(scale_gran), scale_view(scale_view) {}

    bool use_weight_context() override {
        return weights;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        return build_graph(ctx, ctx);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_context * ctx_a = weights ? ctx_weights : ctx;
        GGML_ASSERT(ctx_a);

        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * a;
        ggml_tensor * b;

        const int npermuted = (per[0] != 0) + (per[1] != 1) + (per[2] != 2) + (per[3] != 3);
        if (npermuted > 0) {
            GGML_ASSERT(npermuted == 2);
            GGML_ASSERT(k_v == 0); // not handled
            GGML_ASSERT(m_v == 0); // not handled
            GGML_ASSERT(!ggml_is_quantized(type_a) || per[0] == 0);
            GGML_ASSERT(!ggml_is_quantized(type_b) || per[0] == 0);

            // Create tensors with the permuted dimensions, then permute them back to the dimensions given by m,n,k.
            const int64_t ne_a[4] = {k, m, bs[0],       bs[1]};
            const int64_t ne_b[4] = {k, n, bs[0]*nr[0], bs[1]*nr[1]};

            a = ggml_new_tensor_4d(ctx_a, type_a, ne_a[per[0]], ne_a[per[1]], ne_a[per[2]], ne_a[per[3]]);
            b = ggml_new_tensor_4d(ctx, type_b, ne_b[per[0]], ne_b[per[1]], ne_b[per[2]], ne_b[per[3]]);
            if (!ggml_is_quantized(type_a)) {
                // with weights, a is not a param: the backends do not treat params as constant weights
                if (bs[1] == 1 && nr[1] == 1 && !weights) {
                    ggml_set_param(a);
                }
                ggml_set_param(b);
            }
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");

            a = ggml_permute(ctx, a, per[0], per[1], per[2], per[3]);
            b = ggml_permute(ctx, b, per[0], per[1], per[2], per[3]);
            ggml_set_name(a, "a_permuted");
            ggml_set_name(b, "b_permuted");
        } else if (src_overlap) {
            GGML_ASSERT(type_a == type_b);
            GGML_ASSERT(k_v == 0);
            GGML_ASSERT(m_v == 0);
            GGML_ASSERT(ctx_a == ctx); // not handled: b is a view of the same tensor

            // a and b are interleaved views of the same tensor: (e.g. fused QKV in MiniMax-01)
            ggml_tensor * base = ggml_new_tensor_4d(ctx, type_a, 2*k, std::max(m, n), bs[0]*nr[0], bs[1]*nr[1]);
            ggml_set_name(base, "base");

            a = ggml_view_4d(ctx, base, k, m, bs[0],       bs[1],       base->nb[1], base->nb[2], base->nb[3], 0);
            b = ggml_view_4d(ctx, base, k, n, bs[0]*nr[0], bs[1]*nr[1], base->nb[1], base->nb[2], base->nb[3], k*ggml_type_size(type_a));
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");
        } else {
            const int64_t k_physical = k_v == 0 ? k : k_v;
            const int64_t m_physical = m_v == 0 ? m : m_v + (pad != 0);
            a = ggml_new_tensor_4d(ctx_a, type_a, k_physical, m_physical, bs[0], bs[1]);
            b = ggml_new_tensor_4d(ctx, type_b, k_physical, n,          bs[0]*nr[0], bs[1]*nr[1]);

            if (!ggml_is_quantized(type_a)) {
                // with weights, a is not a param: the backends do not treat params as constant weights
                if (bs[1] == 1 && nr[1] == 1 && !weights) {
                    ggml_set_param(a);
                }
                ggml_set_param(b);
            }

            if (k_v != 0) {
                GGML_ASSERT(k_v > k);
                GGML_ASSERT(offset_a <= ggml_row_size(type_a, k_v) - ggml_row_size(type_a, k));
                a = ggml_view_4d(ctx, a, k, m, bs[0],       bs[1],       a->nb[1], a->nb[2], a->nb[3], offset_a);
                b = ggml_view_4d(ctx, b, k, n, bs[0]*nr[0], bs[1]*nr[1], b->nb[1], b->nb[2], b->nb[3], 0);
            }
            if (m_v != 0) {
                GGML_ASSERT(m_v > m);
                GGML_ASSERT(pad < (int64_t) a->nb[1]);
                GGML_ASSERT(k_v != 0 || offset_a <= (m_v - m)*a->nb[1]);
                a = ggml_view_4d(ctx, a, k, m, bs[0], bs[1], a->nb[1], m_v*a->nb[1] + pad, a->nb[3], k_v == 0 ? offset_a : 0);
            }
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");
        }

        ggml_tensor * s = nullptr;
        if (scale_gran == 2) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
        } else if (scale_gran == 1 || ggml_needs_scale(type_a)) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        }
        if (s && scale_view) {
            s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, s->ne[0], s->ne[1]);
            s = ggml_view_3d(ctx, s, 1, s->ne[1], s->ne[2], s->nb[1], s->nb[2], sizeof(float));
            s = ggml_permute(ctx, s, 2, 0, 1, 3);
        }
        if (s) {
            ggml_set_name(s, "s");
        }

        ggml_tensor * out = ggml_mul_mat_ext(ctx, a, b, s, nullptr);
        ggml_set_name(out, "out");
        for (uint32_t i = 1; i < o; ++i) {
            ggml_tensor * out2 = ggml_mul_mat_ext(ctx, a, b, s, nullptr);
            ggml_set_name(out2, "out2");
            out = ggml_add(ctx, out, out2);
        }

        return out;
    }

    bool run_whole_graph() override { return o > 1; }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// weights that are almost constant within blocks of 32, but differ between the blocks: the steps of the quantized blocks are tiny against their range
struct test_mul_mat_flat_blocks : public test_mul_mat {
    test_mul_mat_flat_blocks(ggml_type type_a, int64_t m, int64_t n, int64_t k) : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}) {}

    std::string vars() override { return test_mul_mat::vars() + ",flat_blocks=1"; }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (!ggml_is_quantized(t->type)) {
                init_tensor_uniform(t);
                continue;
            }
            std::vector<float> w(t->ne[0]*t->ne[1]);
            for (int64_t r = 0; r < t->ne[1]; ++r) {
                for (int64_t i = 0; i < t->ne[0]; ++i) {
                    w[r*t->ne[0] + i] = -0.01f - 0.3f*((r + i/32) % 4) - 1e-3f*((r + 7*i) % 13)/13;
                }
            }
            std::vector<uint8_t> q(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, w.data(), q.data(), 0, t->ne[1], t->ne[0], nullptr);
            ggml_backend_tensor_set(t, q.data(), 0, q.size());
        }
    }
};

// activations with a few columns that are far larger than all others, as in the hidden states of LLMs, here larger than the range of fp16. Two of them with
// opposite signs in the same 32 values: the 8-bit product keeps the sum of 32 values in fp16, so a sum out of this range is inf there
struct test_mul_mat_large_columns : public test_mul_mat {
    test_mul_mat_large_columns(ggml_type type_a, int64_t m, int64_t n, int64_t k) : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}) {}

    std::string vars() override { return test_mul_mat::vars() + ",large_columns=1"; }

    // other backends (Vulkan) multiply in fp16 and cannot hold these values
    bool runs_on(ggml_backend_t backend) override { return strncmp(ggml_backend_name(backend), "CUDA", 4) == 0; }

    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat::initialize_tensors(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type != GGML_TYPE_F32 || t->op != GGML_OP_NONE) {
                continue;
            }
            std::vector<float> x(ggml_nelements(t));
            for (size_t i = 0; i < x.size(); ++i) {
                const int64_t c = i % t->ne[0], r = i/t->ne[0];
                const float   v = r % 2 ? 200000.0f : -200000.0f;
                x[i] = c % 192 == 77 ? v : c % 192 == 84 ? -v : ((c*31 + r*17) % 101)/50.0f - 1.0f;
            }
            ggml_backend_tensor_set(t, x.data(), 0, ggml_nbytes(t));
        }
    }
};
// SPDX-SnippetEnd

// GGML_OP_MUL_MAT with a contiguous a and a b that is a view of longer rows
struct test_mul_mat_view_b : public test_case {
    const ggml_type type;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs;
    const int64_t k_v;    // row length of b in memory
    const int64_t offset; // element offset of the b view

    std::string vars() override {
        return VARS_TO_STR7(type, m, n, k, bs, k_v, offset);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_view_b(ggml_type type = GGML_TYPE_F32, int64_t m = 2, int64_t n = 4, int64_t k = 16,
            std::array<int64_t, 2> bs = {2, 1}, int64_t k_v = 17, int64_t offset = 0)
        : type(type), m(m), n(n), k(k), bs(bs), k_v(k_v), offset(offset) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(offset + k <= k_v);
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, k, m, bs[0], bs[1]);
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k_v, n, bs[0], bs[1]);
        ggml_set_name(b, "b");
        b = ggml_view_4d(ctx, b, k, n, bs[0], bs[1], b->nb[1], b->nb[2], b->nb[3], offset*ggml_element_size(b));
        ggml_set_name(b, "b_view");

        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        ggml_set_name(out, "out");
        return out;
    }
};

// MUL_MAT with the result type set by ggml_set_compute_type, then changed by ggml_set_type if set_type is given
struct test_mul_mat_compute_type : public test_mul_mat {
    const ggml_type type_dst;
    const ggml_type set_type; // GGML_TYPE_COUNT: no ggml_set_type

    test_mul_mat_compute_type(ggml_type type_dst, ggml_type type_a, ggml_type type_b, int64_t m, int64_t n, int64_t k,
            std::array<int64_t, 2> bs = {1, 1}, std::array<int64_t, 2> nr = {1, 1}, int scale_gran = 0,
            ggml_type set_type = GGML_TYPE_COUNT)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran),
          type_dst(type_dst), set_type(set_type) {}

    std::string vars() override {
        std::string s = test_mul_mat::vars() + "," + VAR_TO_STR(type_dst);
        if (set_type != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(set_type);
        }
        return s;
    }

    using test_mul_mat::build_graph;
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        if (set_type != GGML_TYPE_COUNT) {
            ggml_set_type(out, set_type);
        }
        return out;
    }
};

// GGML_HINT_SRC0_IS_HADAMARD
struct test_mul_mat_hadamard : public test_mul_mat {
    const ggml_type type_dst;

    test_mul_mat_hadamard(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1},
            ggml_type type_dst = GGML_TYPE_F32)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr), type_dst(type_dst) {
            GGML_ASSERT(type_a == GGML_TYPE_F32);
        }

    std::string vars() override {
        std::string s = test_mul_mat::vars();
        if (type_dst != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_dst);
        }
        return s;
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        // Find the mul_mat op in the graph and set the hint
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_mul_mat_set_hint(t, GGML_HINT_SRC0_IS_HADAMARD);
            }
        }
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                const int64_t n_cols = t->ne[0];
                const int64_t n_rows = ggml_nrows(t);
                std::vector<float> data(n_cols * n_rows);
                float scale = 1.0f / sqrtf((float)n_cols);
                for (int64_t r = 0; r < n_rows; r++) {
                    float * row_data = data.data() + r * n_cols;
                    for (int64_t i = 0; i < n_cols; i++) {
                        int pop = 0;
                        int64_t val = r & i;
                        while (val) {
                            pop += (val & 1);
                            val >>= 1;
                        }
                        row_data[i] = (pop % 2 == 0) ? scale : -scale;
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) {
                init_tensor_uniform(t);
            }
        }
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_HADAMARD";
    }
};

// FP4 W4A8 path (GGML_PREC_Q8 on src1 disallows 4-bit activations), or with prec = GGML_PREC_Q4 the W4A4 path requested by the graph
struct test_mul_mat_w4a8 : public test_mul_mat {
    const ggml_prec prec;

    test_mul_mat_w4a8(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1},
            ggml_prec prec = GGML_PREC_Q8)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr), prec(prec) {}
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, prec, 1);
            }
        }
        return out;
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return prec == GGML_PREC_Q4 ? "MUL_MAT_W4A4_REQ" : "MUL_MAT_W4A8";
    }
};

// src1 GGML_PREC_BF16: the implementation may keep src1 in F32 or BF16, but must not convert it down to F16,
// which cannot hold the src1 values that the BF16 range allows
struct test_mul_mat_prec_src1_bf16 : public test_mul_mat {
    test_mul_mat_prec_src1_bf16(ggml_type type_a = GGML_TYPE_F32, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, bs, nr) {}
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, GGML_PREC_BF16, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_SRC1_BF16";
    }
};

// accumulation precision GGML_PREC_BF16, as the picture encoders and some text models ask for it, with src1 values outside the F16 range:
// the implementation may compute in a scaled F16, but the values must not become inf or 0
struct test_mul_mat_prec_acc_bf16 : public test_mul_mat {
    const float limit; // of the src1 values

    test_mul_mat_prec_acc_bf16(ggml_type type_a = GGML_TYPE_F16, float limit = 4e5f, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1},
            std::array<int64_t, 4> per = {0, 1, 2, 3})
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, bs, nr, per), limit(limit) {}
    std::string vars() override {
        return test_mul_mat::vars() + "," + VAR_TO_STR(limit);
    }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_acc(t, GGML_PREC_BF16);
                if (ggml_is_quantized(type_a)) {
                    // F16 is allowed for src1, 8 bits are not: their blocks keep the scale in F16 (Vulkan with integer dot products)
                    ggml_prec_set_src(t, GGML_PREC_F16, 1);
                }
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -limit, limit);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_ACC_BF16";
    }
};

// src1 GGML_PREC_F32: the implementation can not convert src1 or the F32 src0 tiles down to F16 or TF32
struct test_mul_mat_prec_src1_f32 : public test_mul_mat {
    test_mul_mat_prec_src1_f32(ggml_type type_a = GGML_TYPE_F32, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, bs, nr) {}
    double max_nmse_err() override {
        return 1e-10;
    }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, GGML_PREC_F32, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_SRC1_F32";
    }
};

// src1 GGML_PREC_BF16 with src0 values outside the F16 range: the F32 src0 tiles must not be downcast to F16
struct test_mul_mat_prec_src1_bf16_src0 : public test_mul_mat_prec_src1_bf16 {
    test_mul_mat_prec_src1_bf16_src0(ggml_type type_a = GGML_TYPE_F32, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat_prec_src1_bf16(type_a, m, n, k, bs, nr) {}
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_SRC1_BF16_SRC0";
    }
};

// grid IQ blocks with d = 1 and integer activations: the exact result has a fraction (1/8 or 1/2) that MMVQ must keep
struct test_mul_mat_iq_exact : public test_mul_mat {
    test_mul_mat_iq_exact(ggml_type type_a = GGML_TYPE_IQ2_XXS, int64_t n = 1)
        : test_mul_mat(type_a, GGML_TYPE_F32, 64, n, 256, {1, 1}, {1, 1}) {}
    double max_err() override {
        return 0.0;
    }
    double max_err(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        return 0.0;
    }
    double err(const float * a, const float * b, size_t n) override {
        double max_diff = 0.0;
        for (size_t i = 0; i < n; i++) {
            max_diff = std::max(max_diff, (double) fabsf(a[i] - b[i]));
        }
        return max_diff;
    }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_acc(t, GGML_PREC_F32);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                // all bytes 0 except d = 1, grid index 1 (or 5) for values 16-23 (16-19) and scale 1 for these values
                const ggml_fp16_t d = ggml_fp32_to_fp16(1.0f);
                std::vector<uint8_t> data(ggml_nbytes(t), 0);
                for (size_t i = 0; i < data.size(); i += ggml_type_size(type_a)) {
                    uint8_t * x = data.data() + i;
                    memcpy(x, &d, sizeof(d));
                    switch (type_a) {
                        case GGML_TYPE_IQ2_XXS: x[4] = 1; x[9]  = 0x10; break;
                        case GGML_TYPE_IQ2_XS:  x[6] = 1; x[66] = 0x10; break;
                        case GGML_TYPE_IQ2_S:   x[4] = 1; x[74] = 0x10; break;
                        case GGML_TYPE_IQ3_XXS: x[6] = 5; x[69] = 0x10; break;
                        default: GGML_ABORT("fatal error");
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size());
            } else if (strcmp(t->name, "b") == 0) {
                std::vector<float> data(ggml_nelements(t), 0.0f);
                for (int64_t j = 0; j < t->ne[1]; ++j) {
                    data[j*t->ne[0] +  0] = -127.0f;
                    data[j*t->ne[0] + 16] =    9.0f;
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_IQ_EXACT";
    }
};

// FP4 native W4A4 path (default precision)
struct test_mul_mat_w4a4 : public test_mul_mat {
    test_mul_mat_w4a4(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr) {}
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_W4A4";
    }
};

// GGML_OP_MUL_MAT on a weight that an earlier mat-vec used: a backend that reorders the weight on
// its first mat-vec must compute the wider product from the reordered layout. The second input
// depends on the first product, so the mat-vec runs first.
struct test_mul_mat_reused_weight : public test_case {
    const ggml_type type_a;
    const int64_t   k;
    const int64_t   n;

    std::string vars() override {
        return VARS_TO_STR3(type_a, k, n);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * k * k * n;
    }

    test_mul_mat_reused_weight(ggml_type type_a = GGML_TYPE_Q8_0, int64_t k = 256, int64_t n = 128)
        : type_a(type_a), k(k), n(n) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type_a, k, k);
        ggml_set_name(w, "w");
        ggml_tensor * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(x1, "x1");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w, x1);
        ggml_set_name(y1, "y1");
        ggml_tensor * xn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(xn, "xn");
        // scaled down so that the shared y1 term does not hide errors in single columns
        ggml_tensor * xb = ggml_add(ctx, xn, ggml_scale(ctx, y1, 1.0f / k));
        ggml_set_name(xb, "xb");
        ggml_tensor * out = ggml_mul_mat(ctx, w, xb);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_MUL_MAT_ID
struct test_mul_mat_id : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int n_mats;
    const int n_used;
    const bool b; // broadcast b matrix
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t m_v; // rows of as in memory, the experts of as are strided for m_v > m, no view for m_v == 0
    const bool ids_offset;
    const bool skip; // set some ids to a negative value
    const int scale_gran; // weight scale granularity: 0=default, 1=per-expert scalar, 2=per-channel-per-expert, 3=per-tensor scalar
    const bool scale_view;

    std::string vars() override {
        return VARS_TO_STR13(type_a, type_b, n_mats, n_used, b, m, n, k, m_v, ids_offset, skip, scale_gran, scale_view);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // for blackwell we quantize activations to mxfp4 instead of q8_1 so we add higher tolerance
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) &&
                !graph_mul_mat_hi_prec_act(gf, GGML_OP_MUL_MAT_ID) &&
                backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        // src1 may be converted to FP8 (cuBLASLt above 8 columns, Vulkan fp8 matmul at any n)
        if (type_a == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return 5e-3;
        }
        return max_nmse_err();
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * k * n * n_used;
    }

    test_mul_mat_id(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            int64_t m_v = 0, bool ids_offset = false, bool skip = false, int scale_gran = 0, bool scale_view = false)
        : type_a(type_a), type_b(type_b), n_mats(n_mats), n_used(n_used), b(b),
            m(m), n(n), k(k), m_v(m_v), ids_offset(ids_offset), skip(skip), scale_gran(scale_gran), scale_view(scale_view) {
            GGML_ASSERT(n_used <= n_mats);
            GGML_ASSERT(m_v == 0 || m_v > m);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m_v == 0 ? m : m_v, n_mats);
        if (m_v != 0) {
            as = ggml_view_3d(ctx, as, k, m, n_mats, as->nb[1], as->nb[2], 0);
        }
        ggml_set_name(as, "as");

        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats + int(ids_offset), n);
        ggml_set_name(ids, "ids");
        if (n_used != n_mats || ids_offset) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], ids_offset ? sizeof(int32_t) : 0);
            ggml_set_name(ids, "view_of_ids");
        }

        ggml_tensor * b = ggml_new_tensor_3d(ctx, type_b, k, this->b ? 1 : n_used, n);
        ggml_set_name(b, "b");

        ggml_tensor * s = nullptr;
        if (scale_gran == 3) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        } else if (scale_gran == 2) {
            s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, n_mats);
        } else if (scale_gran == 1 || ggml_needs_scale(type_a)) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_mats);
        }
        if (s && skip && !scale_view && scale_gran != 3) {
            const int64_t n_channels = scale_gran == 2 ? m : 1;
            ggml_tensor * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_channels, n_mats + 1);
            ggml_set_name(storage, "scale_storage");
            s = scale_gran == 2 ? ggml_view_2d(ctx, storage, m, n_mats, storage->nb[1], storage->nb[1]) :
                ggml_view_1d(ctx, storage, n_mats, sizeof(float));
        }
        if (s && scale_view) {
            s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, s->ne[0], s->ne[1]);
            s = ggml_view_3d(ctx, s, 1, s->ne[1], s->ne[2], s->nb[1], s->nb[2], sizeof(float));
            s = ggml_permute(ctx, s, 2, 0, 1, 3);
        }
        if (s) {
            ggml_set_name(s, "s");
        }

        ggml_tensor * out = ggml_mul_mat_id_ext(ctx, as, b, ids, s, nullptr);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats, skip);
        if (ggml_tensor * storage = ggml_get_tensor(ctx, "scale_storage")) {
            // A skipped expert must not read the scale row before the view.
            std::vector<float> prefix(storage->ne[0], NAN);
            ggml_backend_tensor_set(storage, prefix.data(), 0, prefix.size()*sizeof(float));
        }
        if (scale_gran == 3) {
            for (const char * name : {"as", "b"}) {
                init_tensor_uniform(ggml_get_tensor(ctx, name), 0.1f, 1.0f);
            }
            // Infinity exposes scaling of skipped zeros. A finite scale exposes repeated scaling.
            const float s = skip ? INFINITY : 4.0f;
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "s"), &s, 0, sizeof(float));
        }
    }

    void reinit_perf_iter(ggml_context * ctx) override {
        init_mul_mat_id_ids(ctx, n_mats, skip);
    }
};

// MUL_MAT_ID with the result type set by ggml_set_compute_type, then changed by ggml_set_type if set_type is given
struct test_mul_mat_id_compute_type : public test_mul_mat_id {
    const ggml_type type_dst;
    const ggml_type set_type; // GGML_TYPE_COUNT: no ggml_set_type

    test_mul_mat_id_compute_type(ggml_type type_dst, ggml_type type_a, ggml_type type_b, int n_mats, int n_used, bool b,
            int64_t m, int64_t n, int64_t k, int scale_gran = 0, ggml_type set_type = GGML_TYPE_COUNT, bool skip = false)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k, 0, false, skip, scale_gran),
          type_dst(type_dst), set_type(set_type) {}

    std::string vars() override {
        std::string s = test_mul_mat_id::vars() + "," + VAR_TO_STR(type_dst);
        if (set_type != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(set_type);
        }
        return s;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        if (set_type != GGML_TYPE_COUNT) {
            ggml_set_type(out, set_type);
        }
        return out;
    }
};

// MUL_MAT_ID with expert ids repeated within a token's row
struct test_mul_mat_id_dup : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;
    std::string vars() override { return test_mul_mat_id::vars() + ",dup=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        std::default_random_engine rng(1234);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = (rng() % 4 == 0) ? (int32_t) (rng() % n_mats) : 0;   // repeated ids, mostly expert 0
                    }
                    if (r == ggml_nrows(t) - 1) {
                        data[ids_offset ? 1 : 0] = n_mats - 1;
                    }
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// MUL_MAT_ID with fixed per-expert token counts around the 16 / 64 / 128 column edges of the CUDA kernels and optionally
// padded src1 rows. BF16 weights get a tight tolerance: every BF16 path accumulates in FP32.
struct test_mul_mat_id_tiles : public test_case {
    const ggml_type type_a;
    const int n_mats;
    const int n_used;
    const bool b;       // broadcast b matrix
    const int64_t m;
    const int64_t k;
    const int64_t pad_k; // extra elements per src1 row
    std::vector<int> counts; // tokens per expert
    int64_t n;

    std::string vars() override {
        return VARS_TO_STR8(type_a, n_mats, n_used, b, m, n, k, pad_k);
    }

    double max_nmse_err() override {
        return type_a == GGML_TYPE_BF16 ? 1e-5 : 5e-4;
    }

    test_mul_mat_id_tiles(ggml_type type_a, int n_mats, int n_used, bool b, int64_t m, int64_t k, int64_t pad_k = 0)
        : type_a(type_a), n_mats(n_mats), n_used(n_used), b(b), m(m), k(k), pad_k(pad_k) {
        static const int edges[] = { 64, 65, 0, 63, 1, 128, 129, 127, 16, 15, 17, 192, 191, 2, 193 };
        int64_t total = 0;
        for (int e = 0; e < n_mats; e++) {
            counts.push_back(edges[e % (sizeof(edges)/sizeof(edges[0]))]);
            total += counts.back();
        }
        n = (total + n_used - 1)/n_used;
        counts[n_mats - 1] += int(n*n_used - total);
        GGML_ASSERT(*std::max_element(counts.begin(), counts.end()) <= n);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        ggml_set_name(as, "as");

        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n);
        ggml_set_name(ids, "ids");

        const int64_t ne11 = b ? 1 : n_used;
        ggml_tensor * bt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k + pad_k, ne11, n);
        ggml_set_name(bt, "b_storage");
        if (pad_k != 0) {
            bt = ggml_view_3d(ctx, bt, k, ne11, n, bt->nb[1], bt->nb[2], 0);
            ggml_set_name(bt, "b");
        }

        ggml_tensor * out = ggml_mul_mat_id(ctx, as, bt, ids);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // slot-major runs of counts[e] slots per expert: a run never covers one token twice, so ids within a token are distinct
        std::vector<int32_t> data(n*n_used);
        int64_t pos = 0;
        for (int e = 0; e < n_mats; e++) {
            for (int i = 0; i < counts[e]; i++, pos++) {
                data[(pos % n)*n_used + pos / n] = e;
            }
        }
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (!ggml_is_view_op(t->op)) {
                init_tensor_uniform(t);
            }
        }
    }
};

// MUL_MAT_ID with weights beyond the f16 range (|w| up to 1e5), which a BF16 weight can hold
struct test_mul_mat_id_wide_range : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;
    std::string vars() override { return test_mul_mat_id::vars() + ",wide_range=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "as"), -1e5f, 1e5f);
    }
};

// MUL_MAT_ID with all slots skipped, the result is all zeros
struct test_mul_mat_id_skip_all : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;
    std::string vars() override { return test_mul_mat_id::vars() + ",skip_all=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32 && !ggml_is_view_op(t->op)) {
                std::vector<int32_t> data(ggml_nelements(t), -1);
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            }
        }
    }
};

// FP4 W4A8 path on the MoE path (GGML_PREC_Q8 on src1 disallows 4-bit activations)
struct test_mul_mat_id_w4a8 : public test_mul_mat_id {
    test_mul_mat_id_w4a8(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k) {}
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_Q8, 1);
            }
        }
        return out;
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_W4A8";
    }
};

// src1 GGML_PREC_BF16: the implementation may keep src1 in F32 or BF16, but must not convert it down to F16
struct test_mul_mat_id_prec_src1_bf16 : public test_mul_mat_id {
    test_mul_mat_id_prec_src1_bf16(ggml_type type_a = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, b, m, n, k) {}
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_BF16, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                continue;
            }
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
        init_mul_mat_id_ids(ctx, n_mats, skip);
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_PREC_SRC1_BF16";
    }
};

struct test_mul_mat_id_prec_src1_f32 : public test_mul_mat_id {
    test_mul_mat_id_prec_src1_f32(ggml_type type_a = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, b, m, n, k) {}
    double max_nmse_err() override {
        if (type_a == GGML_TYPE_F32 || type_a == GGML_TYPE_F16) {
            return 1e-10;
        }
        return test_mul_mat_id::max_nmse_err();
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_F32, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                continue;
            }
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
        init_mul_mat_id_ids(ctx, n_mats, skip);
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_PREC_SRC1_F32";
    }
};

// FP4 native W4A4 path on the MoE path (default precision)
struct test_mul_mat_id_w4a4 : public test_mul_mat_id {
    test_mul_mat_id_w4a4(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k) {}
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_W4A4";
    }
};

// GGML_OP_OUT_PROD
struct test_out_prod : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs; // dims 3 and 4
    const std::array<int64_t, 2> nr; // repeat in dims 3 and 4
    const bool trans_b;
    const bool view_a;

    std::string vars() override {
        return VARS_TO_STR9(type_a, type_b, m, n, k, bs, nr, trans_b, view_a);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_out_prod(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {10, 10},
            std::array<int64_t, 2> nr = {2, 2},
            bool trans_b = false, bool view_a = false)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), bs(bs), nr(nr), trans_b(trans_b), view_a(view_a) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type_a, m + (view_a ? 4 : 0), k, bs[0], bs[1]);
        if (view_a) {
            a = ggml_view_4d(ctx, a, m, k, bs[0], bs[1], a->nb[1], a->nb[2], a->nb[3], ggml_type_size(type_a));
        }
        ggml_set_name(a, "a");

        ggml_tensor * b;
        if (trans_b) {
            b = ggml_new_tensor_4d(ctx, type_b, k, n, bs[0]*nr[0], bs[1]*nr[1]);
            b = ggml_transpose(ctx, b);
        } else {
            b = ggml_new_tensor_4d(ctx, type_b, n, k, bs[0]*nr[0], bs[1]*nr[1]);
        }
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_out_prod(ctx, a, b);
        ggml_set_name(out, "out");

        return out;
    }
};

// mul_mat with src1 in [0, 1]: a zero-mean src1 hides errors in the zero point or the min of a quantized src0
struct test_mul_mat_pos : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1=[0,1]";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_F32) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// mul_mat with 4-bit src1 requested by the graph (GGML_PREC_Q4): the FP4 W4A4 path also where the default src1 is 8-bit (CUDA few-row MMQ)
struct test_mul_mat_src1_q4 : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1_prec=q4";
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, GGML_PREC_Q4, 1);
            }
        }
        return out;
    }
};

// mul_mat with 4-bit src1 and the src1 rows scaled by 1, 5, ..., 25 (period 7): with a src1 scale per row (FP4 W4A4) the scale of a wrong row changes the result.
// Period 7 does not divide the row offsets of other channels and samples for the shapes used here, so a wrong channel or sample also changes it.
struct test_mul_mat_rows_scaled : public test_mul_mat_src1_q4 {
    using test_mul_mat_src1_q4::test_mul_mat_src1_q4;

    std::string vars() override {
        return test_mul_mat_src1_q4::vars() + ",src1_rows=x1..x25";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
            if (std::string(ggml_get_name(t)) != "b") {
                continue;
            }
            GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
            std::vector<float> data(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            for (size_t i = 0; i < data.size(); ++i) {
                data[i] *= 1.0f + 4.0f*((int64_t) i / t->ne[0] % 7);
            }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
    }
};

// mul_mat with the default src1 precision and at most 8 columns: CUDA keeps 8-bit src1 there (MMVQ or few-row MMQ W4A8), so the W4A8 tolerance applies also on Blackwell.
// Checks that the default does not switch to 4-bit src1.
struct test_mul_mat_8bit_default : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1_prec=default_8bit";
    }

    double max_nmse_err(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        GGML_ASSERT(n <= 8);
        return test_mul_mat::max_nmse_err();
    }
};

// mul_mat with the src1 values scaled by 2^(r % 3 + u % 3), r the src1 row and u the block of 256 values in the row.
// CUDA few-row MMQ for F8_E4M3 converts src1 to F16 with a power of 2 scale per 256 values and src1 row. With these values the scales differ, so a wrong or missing scale changes the result.
struct test_mul_mat_src1_pow2 : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1=x2^(r%3+u%3)";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
            if (std::string(ggml_get_name(t)) != "b") {
                continue;
            }
            GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
            std::vector<float> data(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            for (size_t i = 0; i < data.size(); ++i) {
                const int64_t r = (int64_t) i / t->ne[0];
                const int64_t u = (int64_t) i % t->ne[0] / 256;
                data[i] = ldexpf(data[i], (int) (r % 3 + u % 3));
            }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
    }
};

static const ggml_type other_types[] = {
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_0,
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_TQ2_0,
    GGML_TYPE_TQ1_0,
    GGML_TYPE_PTQ1_0,
    GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ1_XS, GGML_TYPE_IQ1_XXS, GGML_TYPE_IQ1_XXXS,
    GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS,
    GGML_TYPE_BF16,
};

#ifdef _MSC_VER
// Workaround long compile time with msvc
#pragma optimize("", off)
#endif

static void add_f16_wmma_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // prompt batches of the fp16 WMMA kernels (GGML_HIP_MMQ_F16_WMMA=1 on RDNA3 / RDNA3.5)
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 64, 8, true,   512, 512, 2048));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 64, 8, false, 2048, 300,  512));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 4, false,  200, 256,  256, 0, false, true));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 1024,  64,  320, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32,  260, 512, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32,  256, 300, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2048, 512, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 512,  256, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 1000, 130, 2048, {1, 1}, {1, 1}));
}

void add_eval_cases_gemm(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // tiny inner dimension, e.g. NemoChonk hyper-connection read [3,1], mix [3,3], write [1,3]
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (int64_t k : {1, 2, 3, 5, 8}) {
            for (int64_t m : {1, 3, 16}) {
                for (int64_t n : {1, 7, 3072}) {
                    if (type_a == GGML_TYPE_BF16 && n == 1) {
                        // the CPU rounds src1 to BF16: with so few results, one that cancels to almost 0 fails the NMSE check
                        continue;
                    }
                    test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
                }
            }
        }
        // many columns, the last block is not full
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3, 100003, 3, {1, 1}, {1, 1}));
    }
    // just outside the small-K limits, a strided src0 view and a broadcast
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 17, 4096, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 9, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 3, {1, 1}, {1, 1}, {0, 1, 2, 3}, 8));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 3, {2, 1}, {1, 1}));
    // weight scale, per tensor and per output channel
    for (int scale_gran : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 4096, 3, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran));
    }

    // mat-vec with a last row group that is not full: the multi-row kernels must not read past the end of src0
    for (ggml_type type_a : all_types) {
        for (int m : {5, 9, 13, 15}) { // m = 1 has a single sum that can cancel to nearly zero, its relative error says nothing
            test_cases.emplace_back(new test_mul_mat   (type_a, GGML_TYPE_F32, m, 1, 512, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, m, 1, 512));
        }
    }

    // rows whose blocks do not fill the last round of 32 lanes (GGML_METAL_MV_LANES=1)
    for (ggml_type type : {GGML_TYPE_NVFP4, GGML_TYPE_MXFP4, GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_K, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS,
                           GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S}) {
        for (int64_t k : {768, 1152, 2304, 2560}) {
            if (k % ggml_blck_size(type) != 0) {
                continue;
            }
            for (int64_t m : {512, 1001}) {
                test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, m, 3, k));
            }
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 1001, 1, k, {1, 1}, {1, 1}));
        }
    }
    // few src1 rows and few weight rows (GGML_METAL_MV_FEW_ROWS)
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int64_t k : {640, 2304, 4608}) {
            for (int64_t m : {24, 64, 127}) {
                for (int64_t n : {2, 3, 5}) {
                    test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
                }
            }
        }
    }
    // the same with skipped ids, several matrices and a few src1 rows
    for (ggml_type type : {GGML_TYPE_NVFP4, GGML_TYPE_MXFP4, GGML_TYPE_Q4_K, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S}) {
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 8, 4, true, 1024, 3, 2304, 0, false, true));
        test_cases.emplace_back(new test_mul_mat   (type, GGML_TYPE_F32, 513, 1, 2304, {2, 3}, {2, 1}));
        for (int64_t n : {2, 3}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 1001, n, 2304, {1, 1}, {1, 1}));
        }
    }
    // a few src1 rows times a matrix with few rows (GGML_METAL_MV_FEW_ROWS)
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int64_t m : {1, 64, 256, 257}) {
            for (int64_t n : {2, 4, 5, 6}) {
                test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, m, n, 768, {1, 1}, {1, 1}));
            }
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, m, 3, 512, {2, 3}, {2, 1}));
        }
    }
    // experts of NVFP4 and MXFP4 in long prompts (GGML_METAL_MM_ID_NAX=1 GGML_METAL_MM_ID_NAX_FP4=1)
    for (ggml_type type : {GGML_TYPE_NVFP4, GGML_TYPE_MXFP4}) {
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 4, false, 2304, 512, 1152));
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 4, true,   320, 300, 2304));
        for (int64_t k : {64, 320, 448}) { // rows that end inside a group of 256 weights
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 8, 4, false, 96, 200, k));
        }
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 8, 4, true, 160, 200, 1152, 0, false, true));
    }

    std::default_random_engine rng(0);
    for (ggml_type type : {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_reorder_then_big_batch(type));
    }
    // past the fused dequant GEMM's column limit the reordered weight goes through the conversion kernels
    for (ggml_type type : {GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_reorder_then_big_batch(type, 128));
    }

    // FWHT tests
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 4, 128, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 32, 1, 32)); // too small (N<64)
    test_cases.emplace_back(
        new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 16384, 1, 16384));               // too big (N>8192)
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 4, 128, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 1024, 1, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 2048, 1, 2048));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 4096, 1, 4096));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 8192, 1, 8192));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 1024, 7, 1024));  // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 1, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 2048, 1, 2048));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 4096, 1, 4096));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 8192, 1, 8192));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 7, 1024));  // many rows

    // src1 precision: few-row paths, aligned tiles, partial tiles (K and output), broadcast batches
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        // Q8_0 requires K to be a multiple of its block size (32)
        const int64_t k_partial = type_a == GGML_TYPE_Q8_0 ? 96 : 100;
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,   8, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a, 128, 512, 512));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  67,  33, k_partial));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,  32, 256, {2, 3}, {2, 1}));
    }

    // accumulation precision with src1 outside the F16 range: the same paths, a src1 that is not contiguous, F16 and quantized weights
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0}) {
        const bool quant = ggml_is_quantized(type_a);
        test_cases.emplace_back(new test_mul_mat_prec_acc_bf16(type_a, 4e5f,   64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_prec_acc_bf16(type_a, 4e5f,   64,   8, 256));
        test_cases.emplace_back(new test_mul_mat_prec_acc_bf16(type_a, 4e5f,   64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_prec_acc_bf16(type_a, 4e5f,  128, 512, 512));
        test_cases.emplace_back(new test_mul_mat_prec_acc_bf16(type_a, 4e5f, 2048, 257, 6144)); // the last product of an encoder block
        test_cases.emplace_back(new test_mul_mat_prec_acc_bf16(type_a, 4e5f,   67,  33, quant ? 512 : 100));
        test_cases.emplace_back(new test_mul_mat_prec_acc_bf16(type_a, 4e5f,   64,  32, 256, {2, 3}, {2, 1}));
        test_cases.emplace_back(new test_mul_mat_prec_acc_bf16(type_a, 4e5f,   64,  32, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    }
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS}) {
        for (float limit : {1e-7f, 1.0f, 1e9f}) {
            test_cases.emplace_back(new test_mul_mat_prec_acc_bf16(type_a, limit,  64,  32, 256));
            test_cases.emplace_back(new test_mul_mat_prec_acc_bf16(type_a, limit, 128, 512, 512));
        }
    }

    // src1 precision: same shapes with GGML_PREC_F32, which the backends must not round down to F16 or TF32
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,   8, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a, 128, 512, 512));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  67,  33, 100));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,  32, 256, {2, 3}, {2, 1}));
    }

    // src0 range: an F32 src0 must not be downcast to F16 when src1 requests BF16
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,   1, 256));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,   8, 256));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,  32, 256));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32, 128, 512, 512));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  67,  33, 100));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,  32, 256, {2, 3}, {2, 1}));

    // src1 precision on the MoE path: mm_id (n >= 32) and mv_id (n < 32), broadcast and partial K
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_MXFP4}) {
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  8, 2, false,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  8, 2, false,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  8, 2, false,  64, 512, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a, 16, 4, true,   72,  33, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  4, 2, false,  67, 100, 256));
    }

    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_MXFP4}) {
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  8, 2, false,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  8, 2, false,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  8, 2, false,  64, 512, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a, 16, 4, true,   72,  33, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  4, 2, false,  67, 100, 256));
    }

    // FP4 activation precision (default = native W4A4, src1 GGML_PREC_Q8 = W4A8)
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32,  1, 256));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 64, 16, 512));
    test_cases.emplace_back(new test_mul_mat_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32,  1, 256));
    test_cases.emplace_back(new test_mul_mat_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, true,  64, 16, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, true,  64, 16, 256));
    // stream-k fixup with a partial column tile
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 4, false, 32, 17, 1024));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32, 64, 16, 512));
    test_cases.emplace_back(new test_mul_mat_w4a4(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));

    // draft-verify batches over several K iterations per wave (HIP: GGML_HIP_MMVQ_DENSE_UNROLL)
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_Q4_0 }) {
        for (int64_t m : { 2, 3, 4, 7 }) {
            for (int64_t k : { 2816, 4096, 5120 }) {
                test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 67, m, k, {1, 1}, {1, 1}));
            }
        }
    }

    // small K at batch > 8, e.g. LoRA B matrices with K = rank
    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int64_t k : {16, 32, 48}) {
            for (int64_t n : {9, 33, 128}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 100, n, k, {1, 1}, {1, 1}));
            }
        }
    }

    // few weight rows at 2-16 columns (CUDA split-K small-M kernel): hyper-connection inject, GDN alpha/beta, MoE router shapes
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (int64_t m : {4, 32, 256}) {
            for (int64_t n : {2, 9, 16}) {
                for (int64_t k : {512, 8192}) {
                    test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
                }
            }
        }
        // strided weight rows (a multiple of 4 elements: MMF, which takes these on other GPUs, needs an even stride of pairs)
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 32, 12, 2048, {1, 1}, {1, 1}, {0, 1, 2, 3}, 2056));
    }
    for (int64_t n : {2, 16}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_BF16, 256, n, 2048, {1, 1}, {1, 1}));
    }

    // one column with BF16 weights (CUDA 16-byte GEMV): long and short rows, few and many rows, 1 to 8 warps per row
    for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{ {8192, 256}, {256, 8192}, {1003, 264}, {33, 2048}, {4, 8192}, {2048, 512} }) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, type_b, m, 1, k, {1, 1}, {1, 1}));
        }
        // strided weight rows, 16-byte aligned
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, type_b, 512, 1, 2048, {1, 1}, {1, 1}, {0, 1, 2, 3}, 2056));
    }

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F8_E4M3}) {
        for (int64_t n : {1, 9}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, n, 32, 0, false, true, 3));
        }
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, 9, 32, 0, true, true, 3));
    }

    for (int scale_gran : {1, 2}) {
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F8_E4M3}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 1, 1, false, 32, 4, 32, 0, false, false, scale_gran));
            for (int64_t n : {1, 4}) {
                test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 4, false, 64, n, 256, 0, false, true, scale_gran));
            }
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 32, 4, 32, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, 4, 32, 0, false, false, scale_gran, true));
            // misaligned ids view
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, 9, 32, 0, true, true, scale_gran));
        }
        for (int64_t n : {1, 8}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 32, n, 256, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran));
        }
    }
    // per-tensor weight scale applied by cuBLAS as alpha (strided batched GEMM)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 256, 64, 1024, {2, 3}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, 1));

    for (int64_t n : {1, 16}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, false, 32, n, 256, 0, false, false, 0, true));
    }

    // dense NVFP4 mat-vec at Muse Glimmer 1.5 shapes (K = 4096 / 6656 / 19968): the table launch unless GGML_CUDA_MMVQ_NVFP4_PACK opts into 32 lanes
    for (int64_t k : {4096, 6656, 19968}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4, GGML_TYPE_F32, 256, 1, k, {1, 1}, {1, 1}));
    }

    // CUDA lane-packed NVFP4 mat-vec (one column): 16 lanes per row at K = 512..992, 32 lanes from K = 1024
    for (int64_t k : {256, 512, 768, 1024, 2048}) {
        for (int64_t m : {8, 24, 33, 1000}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4, GGML_TYPE_F32, m, 1, k, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4, GGML_TYPE_F32, 8, 2, false, 64, 1, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4, GGML_TYPE_F32, 8, 2, true,  40, 1, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4, GGML_TYPE_F32, 8, 2, false, 64, 1, k, 0, false, true));
    }

#if 0
    // > 2^31-element dst (8.9 GB), about 45 GB peak memory. Too large to be enabled by default.
    // kernel_mul_mm dst offset of the last batch is past INT32_MAX: rows 0-31 use full tiles, rows 32-39 use edge tiles.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1048576, 40, 64, {1, 1}, {53, 1}));
    // CUDA mul_mat_q: > 2^31-element dst (8.9 GB), the dst offset of column tiles starting past column 8648 does not fit in 32 bits
    // (same shape class as a 248k-vocab output head with a 16k ubatch of outputs)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 248320, 8960, 32, {1, 1}, {1, 1}));

    // kernel_mul_mm_id: the index of tokens 32768-33791 does not fit in 16 bits (about 0.3 GB peak memory).
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 64, 33792, 64));
    // kernel_mul_mm_id: > 2^31-element dst (8.7 GB), about 45 GB peak memory. Tokens 32514+ have a dst offset past INT32_MAX, tokens 32768+ also need a 32-bit token index.
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 8, false, 8256, 32832, 64));
    // CUDA mul_mat_f_ids: 160 F16 experts of 4096 x 7168 (9.4 GB), about 36 GB peak memory. Experts 147-159 start past INT32_MAX half2 values, 32 tokens x 8 random experts.
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 160, 8, true, 4096, 32, 7168));
#endif

#if 0
    // > 4GB A matrix. Too slow to be enabled by default.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16,  900000,  3, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000, 96, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000,  3, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000,  1, 2592, {1, 1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 128, false, 8192, 2, 5120)); // Llama-4-Maverick-17B-128E-PAB-Q8_0
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 128, false, 8192, 1, 5120)); // Llama-4-Maverick-17B-128E-PAB-Q8_0
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 1, 5120, {128, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 512, 5120, {128, 1}, {1, 1}));
#endif

    for (ggml_type type_a : all_types) {
        for (int i = 1; i < 10; ++i) {
            test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  i, 1*256, { 1,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 12,  i, 2*256, { 2,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 11,  i, 3*256, { 1,  3}, {5, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 13,  i, 4*256, { 2,  3}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 17,  i, 31*256, { 4,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 18,  i, 32*256, { 1,  1}, {8, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 19,  i, 33*256, { 1,  1}, {1, 1}));
        }
        // mat-vec shaders split k across lanes and loop over the blocks in strides. k must be
        // long enough that the loop wraps, else the stride is never exercised
        test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  1, 16*256, { 1,  1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  8, 16*256, { 1,  1}, {1, 1}));
    }

    // Multi-column MMVQ coverage for the Q4_K and IQ4 weight-reuse paths and a Q5_K control.
    for (ggml_type type_a : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS }) {
        for (int n = 1; n <= 8; ++n) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4096, n, 1024, { 1, 1 }, { 1, 1 }));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1023, n, 4096, { 1, 1 }, { 1, 1 }));
        }
    }

    // The SYCL backend picks between one and two output rows per subgroup by row count when there
    // are two destination columns (Q4_K_MMVQ_ROW_PAIR_MIN_NROWS in ggml-sycl/mmvq.cpp). Cover both
    // sides of that boundary, including an odd row count above it for the row-pair tail.
    for (int64_t m : {6271, 6272, 6273}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, m, 2, 1024, { 1, 1 }, { 1, 1 }));
    }

    // Flash-Next BF16 hyper-connection up projection, single-token decode.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 10240, 1, 320, {1, 1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP4, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));


    // m == 1, with n on both sides of MMVF_MAX_BATCH_SIZE (8): mmvf below, operand swap above
    for (int64_t n : {1, 7, 8, 9, 16, 127, 128, 511, 512}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1, n, 2048, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1, 512, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1, 512, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1, 509, 2051, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1, 509, 2051, {1, 1}, {1, 1}));
    // f32 -> f16 convert of src1 with a launch range past INT_MAX (qwen4 PLE conv shape, n_tokens = 2048)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1, 2048, 4, {8192, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 4, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 4, 256, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 65, 13, 33, {1, 1}, {2, 1}));

    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        for (int64_t n : {1, 8, 32}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_BF16, 64, n, 256, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_BF16, 2880, 32, 2880, {1, 1}, {1, 1}));
    }

    // FP8 views with an odd byte offset must use the cuBLAS fallback instead of MMVF.
    for (int n : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 2, n, 64, {1, 1}, {1, 1}, {0, 1, 2, 3}, 66, 1, false, 0, 0, 1));
    }
    // The restricted MTP draft head read in place: a one-token product over two row ranges of a larger output head. The Qwen
    // ranges are rows 0 to 98270 and 248044 to 248076 of 248320; here 0 to 394 and 992 to 1024 of 1040, at the widths in use.
    for (ggml_type type_a : {GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        for (int64_t k : {2048, 2560, 4096, 5120}) {
            const size_t row = ggml_row_size(type_a, k);
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 395, 1, k, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 1040, 0, 0, true));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  33, 1, k, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 1040, 0, 992*row, true));
        }
    }
    // Native FP8 cuBLASLt requires 16-byte alignment, including each batch pointer.
    for (size_t offset_a : {1, 2, 4, 16}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 16, 16, 64, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 17, 0, offset_a));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 16, 16, 64, {2, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 17, 4));
    // scaled weights sliced out of a larger tensor
    for (ggml_type type : {GGML_TYPE_F8_E4M3, GGML_TYPE_NVFP4}) {
        for (int scale_gran : {1, 2}) {
            for (int64_t n : {1, 16}) {
                for (int64_t bs : {1, 2}) {
                    test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 16, n, 64, {bs, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 20, 0, 3*ggml_row_size(type, 64), false, scale_gran));
                }
            }
        }
    }

    // testing very large N
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 16, 2105344, 32, {1, 1}, {1, 1}));

    for (ggml_type type_a : {GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        for (int64_t k : {256, 512, 768, 1024}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 2048, 1, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 67,   1, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 32, 8, false, 2048, 1, k));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 4, false, 67,   3, k));
        }
    }

#if 0
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 16, 8400000, 32, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 8400000, 32, {1, 1}, {1, 1}));
    // same shapes with a repeat in dim 3
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 16, 8400000, 32, {1, 1}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 8400000, 32, {1, 1}, {2, 1}));
#endif

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 31, 509, 2051, {1, 1}, {1, 1}));

    // a few rows of a few columns against many rows, batched (the weighted sum over the depth states of Inkling 2)
    for (int64_t m : {1, 3, 8, 33}) {
        for (int64_t k : {2, 5, 24, 31}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, m, 2304, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, m, 97, k, {7, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, m, 33, k, {2, 3}, {2, 1}));
        }
    }
    // K up to 8 and M up to 16, and 9 and 17, just past the Vulkan small-K limits
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3}) {
        for (int64_t k : {1, 3, 4, 7, 8, 9}) {
            for (int64_t m : {1, 3, 16, 17}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 4099, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {2, 3}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {1, 2}, {2, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {1, 1}, {2, 3}));
            }
        }
        // non-contiguous: permuted dims, rows wider than K; then a weight scale per row of A
        for (int64_t k : {3, 8, 9}) {
            for (int64_t m : {3, 17}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {3, 2}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {1, 1}, {2, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {2, 1}, {1, 1}, {0, 1, 2, 3}, k + 5));
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, 37, k, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, 2));
            }
        }
    }
    // more elements of D than 65535 workgroups of 256 invocations cover
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 16, 1048577, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 32, 509, 2112, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 32, 509, 2112, {1, 1}, {1, 1}));

    // weight matrices with few rows just past 16 src1 rows (Metal GGML_METAL_MMA_ROWS_MORE): two to four groups of 16 src1 rows
    for (int64_t n : {17, 31, 32, 33, 48, 64}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
            for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{1, 2048}, {260, 8192}, {1024, 2048}, {1025, 512}, {2048, 512}}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
            }
        }
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 64, n, 256, {3, 2}, {2, 1}));
    }

    // few src1 rows (speculative verify): odd m, a single K block, long K, every tile width, broadcast batches
    for (int64_t n : {2, 3, 5, 8, 9, 13, 16}) {
        for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{40, 32}, {100, 96}, {1000, 5120}, {3000, 1024}, {6144, 5120}, {17408, 512}}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 64, n, 256, {3, 2}, {2, 1}));
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
                                 GGML_TYPE_Q8_0, GGML_TYPE_Q1_0, GGML_TYPE_Q2_0, GGML_TYPE_MXFP4, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
                                 GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_TQ2_0,
                                 GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                                 GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 48,  n, 2560, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3000, n, 512,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4100, n, 256,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 64,  n, 256,  {3, 2}, {2, 1}));
            // a K that is not a multiple of the 64-weight chunk takes the other kernels
            if (96 % ggml_blck_size(type_a) == 0) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 100, n, 96, {1, 1}, {1, 1}));
            }
        }
        // the widest tiles with two src1 tiles, and src1 rows padded in memory
        for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 8192, n, 512,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}, {0, 1, 2, 3}, 1280));
        }
        // a src1 with a nonzero mean, for the zero points and mins of quantized src0 types
        for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K}) {
            test_cases.emplace_back(new test_mul_mat_pos(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}));
        }
    }
    // CUDA few-row MMQ: 1-3 column groups, 32-row tiles (6170 rows), K = 18 units (uneven over the warps) and 9 units (one unit per ring stage)
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4, GGML_TYPE_NVFP4}) {
        for (int64_t k : {4608, 2304}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000,  8, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 6170, 13, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, 21, k, {1, 1}, {1, 1}));
        }
        // MUL_MAT_ID: K = 8 units (the warps split K, broadcast src1), K = 2 units (the warps split the rows, more than 8 tokens per expert, unaligned experts)
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 4, true,   72, 13, 2048));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32,  4, 2, false, 202, 24,  512));
    }
    // MXFP4 3 column groups (17-24 columns) and BF16 src1 with few-row MMQ (on Blackwell W4A8 exercises ncg=3)
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32,  1000, 21, 4608));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_BF16, 1000, 13, 2304));
    test_cases.emplace_back(new test_mul_mat     (GGML_TYPE_MXFP4, GGML_TYPE_F32,    64, 13, 4608, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat_id  (GGML_TYPE_MXFP4, GGML_TYPE_BF16,   16,  4, true, 72, 13, 2048));
    // Metal k-quant expert mat-vec: 4 rows a simdgroup, and two row groups a simdgroup for q5_K rows of 512 inputs; partial row groups (202 rows)
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS}) {
        for (int64_t k : {512, 1024, 2048}) {
            for (int n : {1, 3, 8}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 4, false, 202, n, k));
            }
        }
    }
    // permuted and broadcast src0/src1 for the 2 byte aligned types
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K,  GGML_TYPE_F32, 64, 13, 2304, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K,  GGML_TYPE_F32, 63,  5, 2304, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q3_K,  GGML_TYPE_F32, 64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 63,  5, 4608, {3, 2}, {2, 2}));
    // GGML_CUDA_MMQ_I8: prompt-sized products of Q4_K and Q5_K weights. One block, an odd number of blocks, rows and columns that do not fill the
    // last tile, tiles that are split over blocks (fewer tiles than SMs, more tiles than SMs), one tile per block.
    for (ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K }) {
        for (const auto & [m, n, k] : std::vector<std::array<int64_t, 3>>{
                {128, 128, 256}, {256, 512, 768}, {256, 512, 6656}, {128, 100, 1280}, {1024, 499, 4096}, {4096, 512, 6656}, {6656, 130, 2304}, {6650, 510, 4096}, {19968, 512, 1024}}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
        }
        // large enough for the kernel on cards with up to 256 SMs
        test_cases.emplace_back(new test_mul_mat_flat_blocks(type, 2048, 256, 2048));
        test_cases.emplace_back(new test_mul_mat_large_columns(type, 2048, 256, 2048));
    }
    // partial column group, broadcast, padded rows, src1 in [0, 1], src0 in a weights buffer
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 1000,  5, 4608, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32,   64, 13, 4608, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat_pos(GGML_TYPE_Q4_K, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat_pos(GGML_TYPE_Q5_K, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, 1000, 21, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    // CUDA few-row MMQ for MUL_MAT_ID: strided experts, more than 32 experts
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32,  16, 4, true,  72, 13, 2048, 80));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 8, false, 72, 16, 2048));
    // MUL_MAT_ID tiles of 16-64 columns (8-64 tokens per expert), the MMQ MoE tiles at 2 blocks per SM (GGML_CUDA_MMQ_MOE_OCC)
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS}) {
        for (int n : {64, 128, 192, 256, 512}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 32, 4, n == 192, 256, n, 512));
        }
    }
    // CUDA few-row MMQ for NVFP4 (also in the loop above): 8-bit src1 (by default and with GGML_PREC_Q8) from 7 tokens (DGX Spark: 9),
    // 4-bit src1 only with GGML_PREC_Q4, from 6 tokens (DGX Spark: 8), K = 8 units and not a multiple of 256
    for (int64_t n : {7, 8, 9, 21, 24}) {
        test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 4608));
        if (n <= 8) {
            test_cases.emplace_back(new test_mul_mat_8bit_default(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 2048, {1, 1}, {1, 1}));
        } else {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 2048, {1, 1}, {1, 1}));
        }
    }
    for (int64_t n : {6, 8, 9, 21, 24}) {
        test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 4608, {1, 1}, {1, 1}, GGML_PREC_Q4));
    }
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 6170, 13, 4608));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 21, 2304));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000,  8, 4160));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32,   64, 13, 4608, {3, 2}, {2, 2}));
    // 4-bit src1 with broadcast: src1 rows of different magnitudes, so a wrong row, channel or sample of the src1 scales changes the result
    test_cases.emplace_back(new test_mul_mat_rows_scaled(GGML_TYPE_NVFP4, GGML_TYPE_F32, 63, 13, 4608, {3, 2}, {2, 2}));
    // 8-bit and 4-bit src1 with the weights in a WEIGHTS buffer (with PDL the kernel reads them before the wait)
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    // 4-bit and 8-bit src1 with padded and permuted rows of src0 and src1
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32,   64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32,   64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    // BF16 src1: 8-bit (NVFP4 value order) and 4-bit src1, contiguous and as a permuted view (rows 4*k values apart)
    for (int64_t n : {8, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_BF16, 1000, n, 4608, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_BF16, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // weight scale as a strided view: per tensor (applied in the few-row write-back) and per output channel (a separate pass)
    for (int scale_gran : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
        test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
    }
    // CUDA few-row MMQ for F8_E4M3 with F16 src1 (Blackwell): 2-24 columns, 1-3 column groups, partial row tiles, K = 18 units (uneven over the warps) and K = 9 units (odd, one unit per ring stage)
    for (int64_t n : {2, 3, 5, 8, 9, 13, 16, 17, 21, 24}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}));
    for (int64_t n : {8, 13, 21}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, n, 2304, {1, 1}, {1, 1}));
    }
    // more src1 rows than the few-row kernels take and fewer than a full tensor tile, on both sides of the limits
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS, GGML_TYPE_BF16}) {
        for (int64_t n : {16, 17, 24, 32, 33, 48, 64, 65}) {
            for (int64_t m : {32, 1023, 4096}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, n, 1024, {1, 1}, {1, 1}));
            }
        }
    }
    // k-quant rows of 256 weights and up, full and partial tiles on both sides, broadcast
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (int64_t k : {256, 768, 2304}) {
            for (int64_t n : {17, 33, 64, 129, 300}) {
                for (int64_t m : {1, 63, 64, 1000}) {
                    test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
                }
            }
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 100, 130, k, {2, 3}, {2, 1}));
        }
    }
    // src1 scales that differ per src1 row and 256 values, also with broadcast
    for (int64_t n : {4, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat_src1_pow2(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat_src1_pow2(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 63, 13, 4608, {3, 2}, {2, 2}));
    // broadcast, permuted src0 and src1, padded src0 rows, src0 in a weights buffer
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   64, 13, 4608, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    // BF16 src1, contiguous and as a permuted view (rows 4*k values apart)
    for (int64_t n : {4, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // weight scale as a strided view: per tensor (applied in the few-row write-back) and per output channel (a separate pass)
    for (int scale_gran : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
    }
    // KQV with an F8_E4M3 V cache without flash attention: V^T rows padded to the cache size (8192 > n_kv 4096), GQA broadcast 6
    for (int64_t n : {8, 16}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 256, n, 4096, {4, 1}, {6, 1}, {0, 1, 2, 3}, 8192));
    }
    // MUL_MAT_ID with more than 8 tokens runs a MUL_MAT per expert, few-row MMQ for the experts with 2-24 tokens: all experts with all tokens, random routing, strided experts with per-channel scales
    for (int64_t n : {9, 16, 24}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 4, 4, false, 72, n, 2304));
    }
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 8, 2, false, 72, 16, 2304));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 4, 4, false, 72, 16, 2304, 80, false, false, 2));

    for (int n : {2, 4, 8}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4, GGML_TYPE_F32, 16, 8, false, 256, n, 1152));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4, GGML_TYPE_F32, 16, 8, false, 258, n, 512));
    }

    // CUDA pipelined Q8_0 product (GGML_CUDA_MMQ_PIPE): every tile config, partial token tiles, K of 2 to 16 stages,
    // and shapes it refuses (rows % 64, K % 256, batched)
    for (int64_t m : {64, 128, 192, 256, 384}) {
        for (int64_t n : {128, 129, 200, 256, 511}) {
            for (int64_t k : {256, 768, 2048}) {
                test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
            }
        }
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 1024, 300, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 4096, 640, 512, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 96, 160, 256, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 256, 160, 384, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 256, 160, 512, {2, 1}, {1, 1}));

    // CUDA pipelined MUL_MAT_ID (GGML_CUDA_MMQ_PIPE_ID): 16 / 32 / 64-column tiles (16-64 routed rows per expert),
    // 64 / 128-row tiles, partial expert tiles, broadcast activations, strided experts, skipped ids, and refused shapes
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL}) {
        for (int64_t m : {64, 128, 192, 256}) {
            for (int64_t k : {1024, 2048, 2560}) {
                test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 4, false, m, 128, k));
                test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 8, false, m, 100, k));
                test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 4, false, m, 256, k));
            }
        }
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 32, 8, false, 256, 64, 2048));
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 4, true,  256, 128, 1024));
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 4, false, 128, 128, 1024, 160));
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 4, false, 128, 160, 1024, 0, false, true));
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 8, false, 256, 512, 512));
    }

    // the same for the types of GGML_CUDA_MMQ_PIPE_ID_IQ3=1 and GGML_CUDA_MMQ_PIPE_ID_IQ2=1 (fewer shapes, their quantization is slow)
    for (ggml_type type : {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S}) {
        for (int64_t m : {64, 128, 192, 256}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 4, false, m, 128, 1024));
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 8, false, m, 100, 2048));
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 4, false, m, 256, 1024));
        }
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 32, 8, true,  256,  64, 2816));
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 4, false, 128, 128, 1024, 160));
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 4, false, 128, 160, 1024, 0, false, true));
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 8, false, 256, 512, 512));
    }

    for (int n : {2, 4, 8}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4, GGML_TYPE_F32, 16, 8, false, 256, n, 1152));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4, GGML_TYPE_F32, 16, 8, false, 258, n, 512));
    }

#if 0
    {
        // Test paths in OpenCL
        std::vector<int> ns = {32, 64, 128, 256, 512, 1024, 4096};
        std::vector<int> ks = {896, 1536, 4096};
        for (auto n : ns) {
            for (auto k : ks) {
                test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 1024, n, k, {1, 1}, {1, 1}));
            }
        }
    }
#endif
#if 1
    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            std::vector<int> ks = { 256 };
            if (ggml_blck_size(type_a) == 1) {
                ks.push_back(4);
            }
            for (auto k : ks) {
                // test cases without permutation
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {2, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  4, k, {3, 2}, {2, 2}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {2, 2}));

                // test cases with permutation
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  4, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                // test cases with permutation and a broadcast of a in dim 3 (e.g. a weight against a per-stream attention output)
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 2}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {1, 1}, {1, 2}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {1, 1}, {4, 2}, {0, 2, 1, 3}));
            }

            // test cases with large ne00/ne10 to cover stream-k fixup
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, 1024, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, 1024, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, 1024, {3, 2}, {1, 1}));

            // test cases with large batch size
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 8, 256, {1536, 1}, {1, 1}));
        }
    }

    // stream-k with more tiles than SMs, also batched
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3968, 512, 1024, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 2688, 384, 1024, {3, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1025, 383, 1024, {2, 2}, {1, 1}));
    }

    // F32 and BF16 matrices of few rows and a long K at small batch sizes (MMVF instead of MMF)
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int n : {2, 3, 4, 5, 8}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  320, n, 10240, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  512, n,  2560, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  128, n,  2560, {1, 1}, {1, 1}));
        }
    }

    // BF16 mat-vec with short rows (CUDA: one warp per row): nw 2..8, partial last chunks (K 96, 300, 350), a partial last block
    for (int k : {96, 192, 256, 300, 350, 448, 512}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 1003, 1, k, {1, 1}, {1, 1}));
    }
    // the same with a row stride longer than the row
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 1003, 1, 192, {1, 1}, {1, 1}, {0, 1, 2, 3}, 256));

    for (int n : {2, 4, 6, 8}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,   64, n, 4608, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  384, n, 2304, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1024, n, 2304, {1, 1}, {1, 1}));
        }
    }

    // BF16 is absent from base_types: add the 3 standard non-contig permutations explicitly
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));

    // BF16 in src1, as ggml_conv_1d_dw emits it for a BF16 kernel
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_BF16, 16, 1, 256, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_BF16, 16, 1, 256, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_BF16, 16, 8, 256, {1, 1}, {1, 1}));

    // BF16 in src1 (activations): MMVQ, few-row MMQ, MMQ with each layout of the Q8_1 src1 and the FP4 src1,
    // cuBLAS for F16 weights, MMVF for BF16 weights and the transposed F32 vector
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0,  GGML_TYPE_BF16, 256,  1, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 256,  8, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,  GGML_TYPE_BF16, 256,  8, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,  GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q2_K,  GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4, GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP4, GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16,   GGML_TYPE_BF16, 256,  1, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16,  GGML_TYPE_BF16, 256,  1, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32,   GGML_TYPE_BF16,   1, 16, 2048, {1, 1}, {1, 1}));
    // FP8 weights with more tokens than MMVF takes: src1 quantized to FP8 for cuBLASLt
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 16, 64, {1, 1}, {1, 1}));
    // BF16 src1 as a permuted view (rows 4*k values apart, channels k apart): MMVQ, few-row MMQ, MMQ with the Q8_1 and the FP4 src1,
    // FP8 on cuBLASLt, MMVF for BF16 and FP8 weights
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 16,  3,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 16, 64,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4,    GGML_TYPE_BF16, 16, 64,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3,  GGML_TYPE_BF16, 16, 16,   64, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16,     GGML_TYPE_BF16, 16,  3,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3,  GGML_TYPE_BF16, 16,  3,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // MUL_MAT_ID: MMVQ, MMQ without and with a broadcast src1 (quantized once per token), MMVF with several tokens
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 8, 2, true,  256,  1, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 8, 2, true,  256, 32, 1024));
    // MUL_MAT_ID few-row MMQ (CUDA, from MMVQ's max. batch size up to 24 tokens)
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 16, 4, false, 72, 13, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4,    GGML_TYPE_BF16, 8, 2, true,  256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_MXFP4,    GGML_TYPE_BF16, 8, 2, true,  256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3,  GGML_TYPE_BF16, 8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 4, 4, true, 65, 13, 33));
    // MUL_MAT_ID with BF16 activations and F32 or FP8 weights
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32,     GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    // K not a multiple of 64: exercises the coopmat2 K-padded Y staging
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,     GGML_TYPE_BF16, 8, 2, false, 256, 32, 1056));
    // float experts (MMF reads only an F32 src1): MMVF for BF16 experts up to 8 tokens, the fallback that sorts src1 by expert for F16
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16,     GGML_TYPE_BF16, 8, 2, false, 256,  1, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16,     GGML_TYPE_BF16, 8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,      GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));

    // BF16 result (ggml_set_compute_type): MMVF for BF16 weights (also a transposed vector), MMF, MMVQ, few-row MMQ, MMQ (stream-k fixup, batched and with a partial row tile; native FP4), few-row MMQ for NVFP4 and F8_E4M3 (weight scale in the kernel)
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_BF16, 256,  3, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F32,   GGML_TYPE_BF16,   1, 16, 2048));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,   GGML_TYPE_F32,  256,  8, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_0,  GGML_TYPE_BF16, 256,  3, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K,  GGML_TYPE_BF16, 256,  8, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 256, 64, 4096, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 1000, 64, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4, GGML_TYPE_BF16, 256, 64, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4, GGML_TYPE_BF16, 256, 16, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256, 16, 4096));
    // BF16 result: cuBLAS with BF16 compute (single, strided batched, broadcast batched), with F16 and F32 compute (FP8 cuBLASLt: the weight-scale case below)
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_F32,  256, 64, 1024));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_F32,   64, 32,  256, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_F32,   64, 32,  256, {2, 1}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,   GGML_TYPE_BF16, 256, 64, 1024));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F32,   GGML_TYPE_F32,  256, 64, 1024));
    // BF16 result of a Hadamard-hinted MUL_MAT: the FWHT writes only F32, so the general path runs
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 4, 128, {1, 1}, {1, 1}, GGML_TYPE_BF16));
    // BF16 result of MUL_MAT_ID: MMVQ (1 token, and 4 tokens except on DGX Spark), few-row MMQ, MMQ, MMVF (BF16 experts), MMF and the fallback that sorts src1 by expert
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  1, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16, 16, 4, false,  72, 13, 2048));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_BF16,  8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,  GGML_TYPE_F32,   8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,  GGML_TYPE_BF16,  8, 2, false, 256, 32, 1024));
    // BF16 result of MUL_MAT_ID with skipped slots (id -1), zeroed by MMVQ (1 token, and 4 tokens except on DGX Spark), few-row MMQ and MMQ
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  1, 1024, 0, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  4, 1024, 0, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16, 16, 4, false,  72, 13, 2048, 0, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256, 32, 1024, 0, GGML_TYPE_COUNT, true));
    // BF16 result with a weight scale: per-expert NVFP4 scale applied by MMQ, per-tensor scale applied by cuBLAS as alpha (BF16 weights); on routes that do not apply it (FP8 per channel on MMVF and cuBLASLt, per expert on MMVF, per channel and expert in the fallback) the BF16 result is scaled afterwards
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4,   GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,    GGML_TYPE_F32,  256, 64, 1024, {1, 1}, {1, 1}, 1));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256,  4, 1024, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256, 64, 1024, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024, 2));
    // F32 src1 so the mat-mat ID route with a weight scale runs on every backend
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   8, 2, false, 256, 32, 1024, 3));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   8, 2, false, 256, 32, 1024, 1));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4,   GGML_TYPE_F32,   8, 2, false, 256, 32, 1024, 2));
    // n and k select split-K or stream-K on the bf16-dst mat-mat route, m leaves a partial output tile
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256, 32, 4096, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 180, 64, 1024, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   8, 2, false, 180, 32, 1024, 2));
    // ggml_set_type: an F32 result in a BF16 context (the logits), a BF16 result of MUL_MAT_ID in an F32 context
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q6_K, GGML_TYPE_BF16, 256, 8, 1024, {1, 1}, {1, 1}, 0, GGML_TYPE_F32));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_F32, 8, 2, false, 256, 32, 1024, 0, GGML_TYPE_BF16));

    // token-tile boundary coverage. With n_used == n_mats every token routes to every expert, so
    // each expert receives exactly n rows, with no dependence on the random draw. mul_mm_id is used
    // from 32 tokens up: n = 32, 33, 47, 48, 49 reach it, leaving a last tile of 32, 1, 15, 16 and
    // 17 rows - 16 and 17 straddle the point where the upper half stops being skipped. The smaller
    // n cover the same row counts on the mat-vec path.
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_IQ2_XS, GGML_TYPE_F16}) {
        for (int n : {1, 15, 16, 17, 31, 32, 33, 47, 48, 49}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 512, n, 256));
        }
        // experts that receive no rows at all
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 1, false, 512, 1, 256));
    }

    // 1-bit i-quants on the MMQ path: batch sizes on both sides of the MMVQ/MMQ switch and every MMQ J tile,
    // row counts with and without the out-of-bounds fallback, and MoE shapes with many experts.
    for (ggml_type type_a : {GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_S}) {
        for (int64_t k : {256, 1024, 4096, 5376}) {
            for (int64_t n : {1, 2, 8, 9, 16, 64, 128, 512, 2048}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 256, n, k, {1, 1}, {1, 1}));
            }
            for (int64_t n : {9, 77, 512}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 129, n, k, {1, 1}, {1, 1}));
            }
        }
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 128, 64, 1024, {2, 3}, {1, 1}));
        for (int n_mats : {256, 512}) {
            for (int n_used : {9, 22}) {
                for (int n : {1, 9, 64, 512}) {
                    test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, false, 128, n, 1024));
                }
            }
        }
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 32, 4, true, 136, 100, 2048));
    }

    // K-quant mat-vec with less superblocks per row than groups of threads, m = 70 leaves a partial last workgroup
    for (ggml_type type_a : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (int64_t k : {256, 512, 768}) {
            for (int n : {1, 2, 8}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 70, n, k, {1, 1}, {1, 1}));
            }
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, false, 70, 2, k));
        }
    }

    // many experts with several column tiles over the batch, few tokens per expert: empty and partial tiles
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS}) {
        for (bool b : {false, true}) {
            for (int m : {320, 512}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 64, 6, b, m, 300, 256));
            }
        }
    }
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ4_XS}) {
        for (bool b : {false, true}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 256,  8, b, 128, 512, 256));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 512, 10, b, 128, 300, 256));
        }
    }
    // several k iterations per tile, tile count not a multiple of the SM count: stream-k fixup with empty tiles
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
        for (bool b : {false, true}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 128, 8, b, 128, 128, 2048));
        }
    }
    // too many experts for the counting sort and too many used for the single-warp kernel: host fallback
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 32768, 1024, true, 16, 4, 16));

    for (ggml_type type_a : other_types) {
        for (ggml_type type_b : {GGML_TYPE_F32}) {
            if (ggml_blck_size(type_a) != 256) {
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 1, ggml_blck_size(type_a), {1,  1}, {1, 1}));
            }
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 1, 256, {1,  1}, {1, 1}));
        }
    }

    // Test IQP panel path for all grid IQ types
    for (ggml_type type_a : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 16, 10, 256, {1, 1}, {1, 1}));
    }

    // Tile-aligned shapes for NVFP4 and IQ2_XXS across GEMV (n=1, 2) and HMX (n=16, 64) paths
    for (ggml_type type_a : {GGML_TYPE_NVFP4, GGML_TYPE_IQ2_XXS}) {
        for (int n : {1, 2, 16, 64}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 64, n, 256, {1, 1}, {1, 1}));
        }
    }

    for (ggml_type type_a : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS}) {
        for (int n : {1, 8, 16}) {
            // n = 16 takes MMQ on CUDA, which re-quantizes IQ2_XS and IQ2_S weights to q8_0 on load (upstream #35243, #35307):
            // that path is close but no longer exact, so the exact check covers the MMVQ batch sizes for those two types
            if (n == 16 && (type_a == GGML_TYPE_IQ2_XS || type_a == GGML_TYPE_IQ2_S)) {
                continue;
            }
            test_cases.emplace_back(new test_mul_mat_iq_exact(type_a, n));
        }
    }
#else
    // m = a rows
    // n = b rows
    // k = cols
    std::uniform_int_distribution<> dist_m(1, 128);
    std::uniform_int_distribution<> dist_n(16, 128);
    std::uniform_int_distribution<> dist_k(1, 16);
    for (int i = 0; i < 1000; i++) {
        for (ggml_type type_a : all_types) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                int m = dist_m(rng);
                int n = dist_n(rng);
                int k = dist_k(rng) * ggml_blck_size(type_a);
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, m, n, k, { 1,  1}, {1, 1}));
            }
        }
    }
#endif
    // Exercise both small and larger batches with negative Q8 codes.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128,  8, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q2_K, GGML_TYPE_F32, 128, 43, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 43, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 43, 4096, {1, 1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 2,  128, { 8,  1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  83, 2,  128, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 2,   64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  83, 2,   64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 45, 128, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 128, 45,  64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1056, 1, 193, {1,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1056, 1, 67,  {1,  1}, {4, 1}, {0, 2, 1, 3}));
    // one column of Q8_0 with F32 activations and K <= 512 (CUDA: one warp per row, one or two spans of 8 blocks), the
    // hyper-connection up projections (8192 x 256, 10240 x 320); 260 and 1185 rows leave a partial block
    for (int64_t k : {32, 224, 256, 320, 512}) {
        for (int64_t m : {7, 260, 1185, 8192}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, 1, k, {1, 1}, {1, 1}));
        }
    }
    // one column of Q8_0 with F32 activations (CUDA: MMVQ without the q8_1 quantize), the shapes of the Inkling 2 projections.
    // At least 7 rows: the reference rounds the activations to 8 bits, and the NMSE over one or two dot products passes 5e-4
    // in up to one draw of eight. 1185 rows leaves a partial block when two rows share one.
    for (int64_t k : {2304, 3072, 4096}) {
        for (int64_t m : {7, 384, 1024, 1185, 2304, 3072}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, 1, k, {1, 1}, {1, 1}));
        }
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 3072, 1, 4128, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 16, 32, 32, { 1,  1}, {1, 1}, {0, 1, 2, 3}, 64, 3));
    // a thin F32 src0 per src1 channel at a few channels (Inkling 2 loop controllers in a speculative verify batch)
    for (int64_t m : {1, 2, 16}) {
        for (int64_t n : {1, 4, 8}) {
            for (int64_t bs : {2, 3, 8, 9}) {
                test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, m, n, 2304, {bs, 1}, {1, 1}));
            }
        }
    }
    // a 2D src0 broadcast over a src1 batch (the Inkling 2 relative-bias table: 16 features, 24 heads, a few tokens)
    for (int64_t nb : {2, 3, 8}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1280, 24, 16, {1, 1}, {nb, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1024, 24, 16, {1, 1}, {nb, 2}));
    }
    // the same thin F32 src0 per channel with a strided b view: odd row stride, odd offset, and an aligned view for MMVF
    for (int64_t n : {1, 3, 5, 8}) {
        for (int64_t bs : {2, 3}) {
            test_cases.emplace_back(new test_mul_mat_view_b(GGML_TYPE_F32, 2,  n, 16, {bs, 1}, 17, 0));
            test_cases.emplace_back(new test_mul_mat_view_b(GGML_TYPE_F32, 16, n, 16, {bs, 1}, 18, 1));
            test_cases.emplace_back(new test_mul_mat_view_b(GGML_TYPE_F32, 2,  n, 16, {bs, 1}, 18, 2));
        }
    }
    // few rows, many columns: the kernel for skinny matrices reads b in pairs, which an odd offset does not allow
    for (int64_t offset : {0, 1, 2}) {
        test_cases.emplace_back(new test_mul_mat_view_b(GGML_TYPE_F32, 32, 12, 512, {1, 1}, 514, offset));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 77, 77, {12,1}, {1,1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 32, 4, 96, {3, 2}, {1, 1}, {0, 1, 2, 3}, 0, 1, true));
    // the first rows of a KV cache: a is a view whose batches are strided by the cache length
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 8,  1, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 5120));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 8, 16, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 5120));
    // the batches of a are padded, nb[2] is not a multiple of nb[1]
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 8, 1, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 16, 16));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 8, 16, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 16, 16));
    // One column with skipped slots and rows that are not a multiple of the rows per block (small K): the stores of
    // a slot's last row block must stay inside the slot.
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
        for (int64_t m : {65, 67}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 16, 8, false, m, 1, 1024, 0, false, true));
        }
    }
    // Ragged expert slices, strided routing IDs and broadcast activations.
    for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ2_XXS}) {
        for (int n : {3, 17, 33}) {
            for (bool broadcast : {false, true}) {
                test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 37, 2, broadcast, 65, n, 256));
            }
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 37, 2, false, 65, n, 256, 0, false, true));
        }
    }

    // Both experts receive every token
    for (ggml_type type : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K}) {
        for (int n : {64, 65}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 2, 2, false, 33, n, 512));
        }
    }

    for (ggml_type type : {GGML_TYPE_Q5_0, GGML_TYPE_IQ4_NL, GGML_TYPE_MXFP4, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                           GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS}) {
        for (int n : {2, 3, 5, 7, 8, 9}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 4, false, 33, n, 512));
        }
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 4, true, 33, 3, 512));
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 8, 4, false, 33, 5, 512));
    }

    // as is a view whose experts are strided by more rows than it uses
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 8,  1, 64, 64));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 4, 2, false, 8, 16, 64, 64));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 576, 512, 576, {1,1}, {1,1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 1, 2048, 8192, {1,  1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 128, 128,  4352, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32,  64, 192, 17664, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 128, 128, 4096, {1, 1}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 512, 1, 256, {1, 1}, {1, 1}, {0, 1, 2, 3}, 512));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 512, 1, 512, {1, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 576));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 512, 1, 512, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 576, 0, 64*ggml_row_size(GGML_TYPE_Q8_0, 512)));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 512, 1, 512, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 515, 0, 0));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 512, 1, 512, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 576, 0, 64*ggml_row_size(GGML_TYPE_Q4_0, 512)));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 256, 4096, {1, 1}, {1, 1}));

    for (ggml_type type_a : all_types) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1, 64, 256, {1,  1}, {1, 1}));
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6, 4096, 5120, {1, 1}, {1, 1}));

    // The dense ESIMD cases below are smaller than GGML_SYCL_DENSE_ESIMD_MIN_WEIGHTS (16M weights), so with the default
    // thresholds they check the paths that replace the dense ESIMD GEMM. Lower the threshold to run them on it.
    // Dense ESIMD K ranges (few row tiles, K of >= 16 stored blocks): ranges on separate threads, summed atomically.
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0}) {
        for (int n : {17, 64, 100}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 64, n, 4096, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 96, n, 8192, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat_reused_weight(type, 4096, 64));
    }

    // Dense ESIMD tile tails and reuse after the single-column weight reorder.
    for (ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
                            GGML_TYPE_IQ4_XS }) {
        for (int n : {2, 31, 32, 33, 63, 64, 65, 80, 81, 127, 128, 129}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 96, n, 256, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat_reused_weight(type, 256, n));
        }
        test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 97, 65, 256, {1, 1}, {1, 1}));
    }

    // Dense ESIMD: short and odd K, row counts not a multiple of the row tile.
    for (ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
                            GGML_TYPE_IQ4_XS }) {
        for (int n : {33, 65, 129}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 24, n, 768, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 32, 129, 1536, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 25, 65, 768, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat_reused_weight(type, 768, 65));
    }

    // These reach the dense ESIMD GEMM with the default thresholds in a GGML_SYCL_F16 build: 2048 rows split K into
    // ranges, 2064 rows use 16-row tiles, 8192 rows keep the whole K per thread, and the reused-weight products have
    // more columns than the XMX mat-vec takes (80).
    for (ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
                            GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS }) {
        for (int n : {17, 127}) {
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 2048, n, 8192, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 2064, 65, 8192, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 8192, 65, 2048, {1, 1}, {1, 1}));
        for (int n : {81, 127}) {
            test_cases.emplace_back(new test_mul_mat_reused_weight(type, 4096, n));
        }
    }

    // SIMD K boundaries, including tails shorter than one vector.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (int k : {1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48}) {
            test_cases.emplace_back(new test_mul_mat(type, type, 64, 17, k, {1, 1}, {1, 1}));
            if (type != GGML_TYPE_F32) {
                test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 64, 17, k, {1, 1}, {1, 1}));
            }
        }
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  65, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 80, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 64, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4)); // misaligned A batch offset, K a multiple of the tile K
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4)); // misaligned A batch offset, K aligned for the large tile
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_BF16, 131, 137, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4)); // misaligned A batch offset, K aligned for the large tile
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 128, 128, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4)); // A batch stride is 1 mod 4
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 128, 128, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 2)); // A batch stride is 1 mod 8
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_BF16, 128, 128, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 2)); // A batch stride is 1 mod 8
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 128, 128, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 0, 4)); // A base pointer is 4-byte aligned
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4)); // A batch stride is 1 mod 4, mat-vec
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 129, 0, 4)); // A offset is 1 mod 4, mat-vec
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 128, 128, 128, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 2)); // A batch stride is 2 mod 4
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 1, 37, 4, {8, 1}, {1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32, 588, {1, 1}, {1, 1})); // 14*14*3, e.g. conv_2d im2col
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  80, {4, 1}, {1, 1}));

#if 0
    // test the mat-mat path for Metal
    for (int k = 1; k < 512; ++k) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 127, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 127, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 77, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 77, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 128, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 128, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
    }
#endif

    for (auto bs2 : {1,3}) {
        for (auto bs : {1,2,4,8}) {
            for (auto nr : {1,4}) {
                for (uint32_t m = 0; m < 2; ++m) {
                    for (uint32_t k = 0; k < 2; ++k) {
                        for (ggml_type type: {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
                            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 1056 + m, 1, 128 + k,  {bs,  bs2}, {nr, 1}, {0, 2, 1, 3}));
                            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 128 + m,  1, 1056 + k, {bs,  bs2}, {nr, 1}, {0, 1, 2, 3}, 2*1056 + k));
                        }
                    }
                }
            }
        }
    }

    // sycl backend will limit task global_range < MAX_INT
    // test case for f16-type-convert-to-fp32 kernel with large k under fp32 compute dtype (occurs in stable-diffusion)
    // however this case needs to alloc more memory which may fail in some devices (Intel Arc770, etc.)
    // this case is verified (pass) in Intel(R) Data Center GPU Max 1100 (sycl backend) and NV A30 (cuda backend)
    // test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 512, 262144, 9216, {1, 1}, {1, 1}));

    // test large experts*tokens
    for (bool b : {false, true}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, b, 32, 1024, 16));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 2, 2, b, 32, 8192, 64));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, b, 50, 200, 64));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, b, 32, 1024, 16));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, b, 50, 200, 64));
    }

    // One very large one to trigger a code path in CUDA requiring >1 pass over expert IDs due to shared memory limits:
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 16, false, 32, 65536, 256));

    // F16/BF16 MUL_MAT_ID batches past the vector and mmf kernels (grouped GEMM on CUDA)
    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (bool b : {false, true}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 512, 10, b,  640,  600, 2048));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 256,  8, b, 1280, 1024, 2048));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 128,  8, b, 2048,  512, 4096));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 512,  2, b,  136,  700,   64));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32,  16,  4, b,  200, 8192,  128));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 128,  8, b,  640, 1024, 2048, 768));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32,  16,  4, b,  200,  512,  256, 264));
        }
    }
    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_BF16}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 512, 10, false,  640,  512, 2048));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 512, 10, false,  640, 2048, 2048));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 512, 10, false,  640, 2048, 2560));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 512, 10, false, 2560, 2048,  640));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 512,  8, false,  640,   64, 2560));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 256,  8, false, 1280,  512, 2048));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 256,  8,  true, 1280,  512, 2048));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 128,  8, false, 2048, 1024, 4096));
    }
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,  GGML_TYPE_F32, 128,  8, false,  640, 1024, 4096));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 128,  8,  true,  640, 2048, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 256,  8, false, 2048, 1024, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 128,  8, false, 1280, 4096, 4096));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 512, 10, false,  640, 8192, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 512, 10, false,  640, 8192, 2560));
    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_BF16}) {
        test_cases.emplace_back(new test_mul_mat_id_tiles(type_a,  7, 3, false, 200, 2048));
        test_cases.emplace_back(new test_mul_mat_id_tiles(type_a, 13, 5, false, 136,  192));
        test_cases.emplace_back(new test_mul_mat_id_tiles(type_a, 13, 5,  true, 128,   64));
        test_cases.emplace_back(new test_mul_mat_id_tiles(type_a, 33, 4, false,  72,  256));
        test_cases.emplace_back(new test_mul_mat_id_tiles(type_a,  7, 3, false, 200,  512, 3));
        test_cases.emplace_back(new test_mul_mat_id_tiles(type_a, 13, 5,  true, 136,  512, 3));
        test_cases.emplace_back(new test_mul_mat_id_tiles(type_a,  7, 3, false, 200,   96));
    }
    // Metal: whole sub-blocks per thread and 64 entries per tile, the id map is built in chunks of n_mats tokens
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        test_cases.emplace_back(new test_mul_mat_id_tiles(type_a,  7, 3, false, 200, 2048));
        test_cases.emplace_back(new test_mul_mat_id_tiles(type_a, 13, 5,  true, 136,  512));
        test_cases.emplace_back(new test_mul_mat_id_tiles(type_a, 33, 4, false,  72,  256));
        test_cases.emplace_back(new test_mul_mat_id_tiles(type_a, 13, 5, false, 136,  512, 32));
        test_cases.emplace_back(new test_mul_mat_id_dup(type_a, GGML_TYPE_F32, 28, 10, false, 1024, 130, 256));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 4, false, 200, 1030, 256, 0, false, true));
        // 31 and 32 entries per expert: the two sides of the q6_K limit
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 8, true,  130, 62, 512));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 8, false, 130, 64, 512));
    }

    // For issue 27873
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 1, 1, false, 1, 8192, 4096));

    // expert rows not a multiple of the small-K mat-vec rows per block
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0}) {
        for (int n : {1, 2, 4}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 32, 16, false, 66, n, 1024));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 40, 32, false, 70, n, 2048));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 32, 16,  true, 66, n, 1024));
        }
    }

    for (int k : {1, 63, 65}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 1, 1, false, 8, 16, k));
    }
    // odd k with few tokens, e.g. lora_b of a rank 1 LoRA on expert weights
    for (int n : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 32, n, 1));
    }

    // gpt-oss issue with Vulkan mmq_id
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 2, false, 2880, 32, 2880));
    // more than 256 experts (hoisted row-id path): 512 as in Qwen3.8-Flash-Next,
    // and 1024 at the LLAMA_MAX_EXPERTS limit
    for (int n : {1, 5, 64, 300}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ3_S,  GGML_TYPE_F32,  512, 10, false, 128, n, 512));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0,   GGML_TYPE_F32,  512, 10, false, 256, n, 128));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ3_S,  GGML_TYPE_F32, 1024, 10, false, 128, n, 512));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0,   GGML_TYPE_F32, 1024, 10, false, 256, n, 128));
    }
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 32, 2, false, 2880, 32, 2880));

    // multiple blocks per row: exercises the block-stride loop and the
    // per-expert base offset, which k == 256 alone leaves untested
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_TQ1_0, GGML_TYPE_F32, 28, 10, false, 1024, 1, 4096));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_TQ1_0, GGML_TYPE_F32, 128, 8, false, 1024, 1, 2048));

    // repeated expert ids within a row (IQ1_M: the cuBLAS fallback, host sort up to n = 33, device sort at n = 64)
    for (ggml_type ta : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_IQ1_M}) {
        for (int n : {9, 16, 33, 64}) {
            test_cases.emplace_back(new test_mul_mat_id_dup(ta, GGML_TYPE_F32, 28, 10, false, 1024, n, 256));
        }
    }

    for (ggml_type ta : {GGML_TYPE_F16, GGML_TYPE_Q4_0}) {
        test_cases.emplace_back(new test_mul_mat_id_dup(ta, GGML_TYPE_F32, 1025, 10, false, 64, 33, 256, 0, true));
        test_cases.emplace_back(new test_mul_mat_id_dup(ta, GGML_TYPE_F32, 2050, 10, true, 64, 33, 256));
    }

    for (ggml_type type_a : all_types) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 64, 16, 3*ggml_blck_size(type_a)));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 96, 1, 256));
    }

    // one token, short K (several rows per block), rows not a multiple of the block: the last block of an expert slot must not write into the next slot
    for (ggml_type type_a : all_types) {
        if (ggml_blck_size(type_a) < 32) {
            continue;
        }
        for (int n_used : {2, 4}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, n_used, false, 67, 1, 2*ggml_blck_size(type_a)));
        }
        // the same with skipped experts (id < 0): their zero rows must not go into the next slot either
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 67, 1, 2*ggml_blck_size(type_a), 0, false, true));
    }

    // Test IQP panel path for all grid IQ types
    for (ggml_type type_a : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 16, 10, 256));
    }

    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32 /*, GGML_TYPE_F16 */}) {
            for (int n_mats : {4, 8}) {
                for (int n_used : {1, 2, 4}) {
                    for (bool b : {false, true}) {
                        for (int n : {1, 4, 5, 17, 32, 129}) {
                            int m = 512;
                            int k = 256;
                            test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k));
                        }
                    }
                }
            }
        }
    }

    // many experts with several column tiles over the batch, few tokens per expert: empty and partial tiles
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS}) {
        for (bool b : {false, true}) {
            for (int m : {320, 512}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 64, 6, b, m, 300, 256));
            }
        }
    }
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ4_XS}) {
        for (bool b : {false, true}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 256,  8, b, 128, 512, 256));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 512, 10, b, 128, 300, 256));
        }
    }
    // several k iterations per tile, tile count not a multiple of the SM count: stream-k fixup with empty tiles
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
        for (bool b : {false, true}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 128, 8, b, 128, 128, 2048));
        }
    }
    // too many experts for the counting sort and too many used for the single-warp kernel: host fallback
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 32768, 1024, true, 16, 4, 16));

    for (ggml_type type_a : other_types) {
        for (ggml_type type_b : {GGML_TYPE_F32 /*, GGML_TYPE_F16 */}) {
            for (int n_mats : {4}) {
                for (int n_used : {2}) {
                    for (bool b : {false}) {
                        for (int n : {1, 32}) {
                            int m = 512;
                            int k = 256;
                            test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k));
                        }
                    }
                }
            }
        }
    }

    // the same shapes with F16 then BF16 weights: the second F16 evaluation captures a CUDA graph, which must not be replayed
    // for the BF16 weights that the allocator places at the same address
    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 1, false, 512, 4, 256));
    }
    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 512, 4, 256, {1, 1}, {1, 1}));
    }

    // skipped slots (negative ids)
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4}) {
        for (int n_used : {1, 2, 4}) {
            for (bool b : {false, true}) {
                for (int n : {1, 4, 33, 129}) {
                    test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, n_used, b, 512, n, 256, 0, false, true));
                }
            }
        }
    }
    // skipped slots at 2 to 32 tokens with K = 2 units of 256 values, e.g. for the CUDA few-row MMQ, and with all slots skipped
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q4_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K,
                             GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4, GGML_TYPE_NVFP4}) {
        for (bool b : {false, true}) {
            for (int n : {2, 3, 5, 8, 9, 16, 32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, b, 96, n, 512, 0, false, true));
            }
        }
        for (int n : {1, 2, 8, 9, 33}) {
            test_cases.emplace_back(new test_mul_mat_id_skip_all(type_a, GGML_TYPE_F32, 8, 4, false, 96, n, 512, 0, false, true));
        }
    }
    // BF16 src1, CUDA takes MMVF for these
    for (int n : {1, 2, 8}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_BF16, 8, 4, false, 96, n, 512, 0, false, true));
        test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_BF16, GGML_TYPE_BF16, 8, 4, false, 96, n, 512, 0, false, true));
    }
    // BF16 weights beyond the f16 range keep it in the grouped paths
    for (int n : {8, 64, 256}) {
        test_cases.emplace_back(new test_mul_mat_id_wide_range(GGML_TYPE_BF16, GGML_TYPE_F32, 8, 2, false, 256, n, 1024));
    }
    // more tokens than the CUDA MMF takes, the experts are done one by one
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 32, 600, 64, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 32, 600, 64, 0, false, true));
    // more tokens than a GPU has SMs, a CUDA block zeroes the rows of several tokens
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 8, 4, false, 96, 600, 512, 0, false, true));
    // large n_mats (e.g. MoE cache bank with >6143 slots): exercises hash mmq-few and tiles_by_col mm_ids_helper paths
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, false));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, true,  16, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_dup(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_dup(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,  GGML_TYPE_F32, 6400, 10, false, 32, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,  GGML_TYPE_F32, 6400, 10, true,  32, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_F16, GGML_TYPE_F32, 6400, 10, false, 32, 32, 512, 0, false, true));
    // nentries > 1024 with few-row MMQ: exercises the non-hash fallback quantizer
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 128, false, 16, 9, 512, 0, false, true));
    // large n_mats (e.g. MoE cache bank with >6143 slots): exercises hash mmq-few and tiles_by_col mm_ids_helper paths
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, false));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, true,  16, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_dup(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_dup(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,  GGML_TYPE_F32, 6400, 10, false, 32, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,  GGML_TYPE_F32, 6400, 10, true,  32, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_F16, GGML_TYPE_F32, 6400, 10, false, 32, 32, 512, 0, false, true));
    // nentries > 1024 with few-row MMQ: exercises the non-hash fallback quantizer
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 128, false, 16, 9, 512, 0, false, true));
    // single-expert prefill (n_used == 1): exercises mm_ids_helper<1> in both MMF and MMQ, with skipped slots
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 1, false, 64, 512, 256, 0, false, true));
    }
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_BF16, GGML_TYPE_F32, 4, 1, false, 64, 512, 256, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 1, false, 96, 600, 512, 0, false, true));
    // large n_mats (e.g. MoE cache bank with >6143 slots): exercises hash mmq-few and tiles_by_col mm_ids_helper paths
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, false));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, true,  16, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_dup(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_dup(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,  GGML_TYPE_F32, 6400, 10, false, 32, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,  GGML_TYPE_F32, 6400, 10, true,  32, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_F16, GGML_TYPE_F32, 6400, 10, false, 32, 32, 512, 0, false, true));
    // nentries > 1024 with few-row MMQ: exercises the non-hash fallback quantizer
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 128, false, 16, 9, 512, 0, false, true));
    // n_used == n_mats, so every expert can be skipped
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 4, 4, false, 512, 64, 256, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 1, 1, false, 8, 16, 1, 0, false, true));

    // multi-token (2 <= n <= 8) MoE MMVQ edge cases: strided experts (m_v > m), ids_offset, skip, and non-512-multiple k
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4}) {
        for (int n : {2, 4, 8}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 2, false, 128, n, 256, 0, true, true));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 2, false, 128, n, 256, 256, true, true));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, true, 128, n, 768, 0, false, false));
        }
    }


    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (int n : {1, 16}) {
                for (int k : {1, 16}) {
                    for (int bs2 : {1, 3}) {
                        for (int bs3 : {1, 3}) {
                            for (int nr2 : {1, 2}) {
                                for (int nr3 : {1, 2}) {
                                    test_cases.emplace_back(new test_out_prod(type_a, type_b, 256, n, k, {bs2, bs3}, {nr2, nr3}));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // weighted sums of the blocks of Inkling 2
    for (int64_t k : {2, 5, 7}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 2304, 1, k, {33, 1}, {1, 1}, true));
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 2304, 4, k, {33, 1}, {1, 1}, true));
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 8192, 3, k, {1, 1}, {4, 1}, false));
    }
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 256, 3, 16, {2, 1}, {2, 1}, true));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 256, 3, 17, {2, 1}, {2, 1}, true));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 256, 3,  4, {2, 1}, {2, 1}, true, true));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 254, 3,  4, {2, 1}, {2, 1}, true));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 32, 13, 17, {2, 2}, {2, 1}, true, true));
    // a transposed b with one column (k = 1) or one row (n = 1) has equal strides
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 32, 13, 1, {2, 2}, {2, 1}, true));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 32, 1, 17, {2, 2}, {2, 1}, true));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 128, 128, 128, {1, 1}, {2, 1}, false, true));
    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 128, 128, 128, {1, 1}, {2, 1}, true, true));

    // ne2 sweep to cover the cublasSgemmStridedBatched path (dps2 == 1, ne2 > 1)
    for (int64_t ne2 : {1, 8, 16, 32}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32,
                                                  256, 16, 16, {ne2, 1}, {1, 1}));
    }

    // nr2 sweep to cover the cublasSgemmBatched pointer-array path (dps2 > 1)
    for (int64_t nr2 : {8, 16, 32}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32,
                                                  256, 16, 16, {1, 1}, {nr2, 1}));
    }

    // iq4_nl mat-vec: m > 8192 takes the small-workgroup path on Intel, and m = 9218
    // leaves a short last row group (m % 4 != 0). n spans both TPB branches.
    // Only f32 activations are checked: the CPU reference does not support
    // iq4_nl weights with f16 src1.
    for (int64_t m : {9216, 9218}) {
        for (int64_t n : {1, 5, 8}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, m, n, 2560, {1, 1}, {1, 1}));
        }
    }

    // the multi-matrix mat-vec (fusion.cpp) matches these bitwise: the unrolled K loop (few rows, long K) and the rows per block
    // of a short K (rows a multiple of 4 or not)
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_Q4_0 }) {
        for (int64_t m : { 1, 3, 8 }) {
            for (int64_t rows : { 67, 320, 1000 }) {
                test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, rows, m, 10240, {1, 1}, {1, 1}));
            }
            for (int64_t rows : { 1024, 1023 }) {
                test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, rows, m, type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0 ? 320 : 256, {1, 1}, {1, 1}));
            }
        }
    }
    add_f16_wmma_cases(test_cases);
}
#ifdef _MSC_VER
#pragma optimize("", on)
#endif

void add_perf_cases_gemm(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // NemoChonk hyper-connection shapes: n = n_embd (3072) x n_tokens (1 = decode, 512 = one prefill ubatch)
    for (int64_t n : {3072, 3072*512}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32,  GGML_TYPE_F32, 1, n, 3, {1, 1}, {1, 1})); // read
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 3, n, 3, {1, 1}, {1, 1})); // mix
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32,  GGML_TYPE_F32, 3, n, 1, {1, 1}, {1, 1})); // write
    }

    // hyper-connection stream mixes: 3 streams, 3072 features, 512 tokens
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1, 3072*512, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 3072*512, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 3, 3072*512, 1, {1, 1}, {1, 1}));

    // mat-vec with a last row group that is not full (m = 1: the shared expert gate of an MoE), and the full control
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1, 1, 2048, {1, 1}, {1, 1}));
    for (int m : {2048, 2049}) {
        for (ggml_type t : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
            test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, m, 1, 2048, {1, 1}, {1, 1}));
        }
    }


    // MoE expert projections at decode sizes, 256 experts, 8 used: gate/up [2048 -> 512] and down [512 -> 2048]
    for (int n : {1, 2, 4, 8}) {
        for (ggml_type t : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS}) {
            test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 256, 8, false, 512, n, 2048));
            test_cases.emplace_back(new test_mul_mat_id(t, GGML_TYPE_F32, 256, 8, false, 2048, n, 512));
        }
    }

    // long drafts and prompts: narrow, middle and wide products
    for (ggml_type t : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
        for (int64_t n : {17, 64, 128, 512, 2048}) {
            test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32,   512, n, 2048, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32,  2112, n, 2816, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, 12288, n, 4096, {1, 1}, {1, 1}));
        }
    }

    // LoRA at prefill: B is [rank, n_out], so K = rank
    for (int64_t k : {16, 32, 48, 64}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 2048, 512, k, {1, 1}, {1, 1}));
    }

    // one column of Q8_0 with F32 activations: the Inkling 2 projections and LM head
    for (int64_t k : {2304, 3072}) {
        for (int64_t m : {384, 1024, 2304, 3072, 201024}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, 1, k, {1, 1}, {1, 1}));
        }
    }
    // one column of Q8_0 with F32 activations and K <= 512: the hyper-connection up projections
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 1, 256, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 10240, 1, 320, {1, 1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 16416, 1, 128, {8,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 128, 1, 16416, {8,  1}, {4, 1}, {0, 1, 2, 3}, 2*16416));

    for (int64_t bs : {1, 3}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 2, 4, 2304, {bs, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1280, 24, 16, {1, 1}, {bs, 1}));
    }

    // FWHT tests
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 2048, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 2048, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 2048, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 512, 2048, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 2048, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 2048, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 2048, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 512, 2048, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 2048, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 4096, 2048, 4096));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 8192, 2048, 8192));

    for (int bs : {1, 2, 3, 4, 5, 8, 512}) {
        for (ggml_type type_a : all_types) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 4096, bs, 14336, {1,  1}, {1, 1}));
            }
        }
    }

    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 24, 25, 32, 33}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 4096, n, 14336, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 14336, n, 4096, {1, 1}, {1, 1}));
    }

    // The same product on a weight an earlier mat-vec used: a backend that reorders weights on their first mat-vec
    // (as in real inference, after the first decode) computes these from the reordered layout. Only the last node
    // is repeated; the mat-vec and add before it run once per graph and add a small share to the time.
    // Square sizes from 4M to 67M weights, also as a plain product (canonical layout), to place the dense ESIMD
    // GEMM's size threshold (GGML_SYCL_DENSE_ESIMD_MIN_WEIGHTS).
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ3_S}) {
        for (int64_t k : {2048, 4096, 8192}) {
            for (int n : {32, 64, 128, 256, 512}) {
                test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, k, n, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat_reused_weight(type, k, n));
            }
        }
    }

    // Dense FFN gate/up and down shapes of a 27B model (17408 x 5120).
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS}) {
        for (auto mk : std::vector<std::array<int64_t, 2>>{ { 17408, 5120 }, { 5120, 17408 } }) {
            for (int n : {16, 32, 64, 128, 256, 512, 1024}) {
                test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, mk[0], n, mk[1], {1, 1}, {1, 1}));
            }
        }
    }

    // Q4_K multi-column mat-vec
    for (int64_t m : {4096, 6144, 6272, 14336}) {
        for (int bs : {1, 2, 3, 4, 8}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, m, bs, 4096, {1, 1}, {1, 1}));
        }
    }

    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 128, 8, false, 768, 64, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 128, 8, false, 768, 64, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 128, 8, false, 768, 512, 2048));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 768, 64, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 768, 512, 2048, {1, 1}, {1, 1}));

    // qwen3-30b-a3b
    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_XS, GGML_TYPE_NVFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 128, 8, false, 768, bs, 2048));
            }
        }
    }

    // prompt-sized MoE: gate/up (broadcast src1) and down, many experts with few tokens each
    for (int bs : {512, 2048}) {
        for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 256,  8, true,   512, bs, 2048)); // qwen3.6-35b-a3b
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 256,  8, false, 2048, bs,  512));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 512, 10, true,   640, bs, 2560)); // 512 experts, 10 used
        }
        // GGML_CUDA_MMQ_PIPE_ID types not in the list above (Q5_K / Q6_K experts), same shapes
        for (ggml_type type_a : {GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 256,  8, true,   512, bs, 2048)); // qwen3.6-35b-a3b
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 256,  8, false, 2048, bs,  512));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 512, 10, true,   640, bs, 2560)); // 512 experts, 10 used
        }
        // down projection of 640 columns: types with 32-value blocks
        for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 512, 10, false, 2560, bs,  640));
        }
    }

    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_XS}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 32, 4, false, 1792, bs, 2048));
            }
        }
    }

    // 1-bit i-quant MoE up projections with many experts (Nemotron-3.5 style: 240-496 experts, top-9, k = 1024)
    for (ggml_type type_a : {GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS}) {
        for (int n_mats : {240, 496}) {
            for (int bs : {1, 8, 32, 128, 512, 2048}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, 9, false, 2560, bs, 1024));
            }
        }
        for (int bs : {16, 128, 512}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4096, bs, 4096, {1, 1}, {1, 1}));
        }
        // smaller MoE shape, cheap enough to set up on slow hosts
        for (int bs : {1, 32, 128, 512}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 64, 8, false, 512, bs, 1024));
        }
    }

    // gpt-oss-20b
    for (int bs : {1, 4, 8, 512}) {
        for (ggml_type type_a : {GGML_TYPE_MXFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 32, 4, false, 2880, bs, 2880));
            }
        }
    }

    // prompt-sized MoE at the ubatch sizes of 8-16 GB cards: 32-48 tokens per expert, the expert types of UD-Q4_K_XL / UD-IQ3_XXS,
    // and the short prompts below them: 2-8 tokens per expert
    for (int bs : {64, 128, 256, 1024, 1536}) {
        for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 256, 8, true,   512, bs, 2048)); // qwen3.6-35b-a3b gate/up
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 256, 8, false, 2048, bs,  512)); // down
        }
    }

    // qwen4exp decode matmul shapes
    for (auto mk : std::vector<std::array<int64_t, 2>>{{12288, 2048}, {2048, 4096}, {8192, 2048}, {512, 2048}, {2048, 512}, {260, 8192}, {8192, 256}, {64, 2048}}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, mk[0], 1, mk[1], {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32,  GGML_TYPE_F32, 256,    1, 2048, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 512,    1, 2048, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, 248320, 1, 2048, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 256, 8, false, 512,  1, 2048));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 256, 8, false, 2048, 1, 512));
    }

    for (int bs : {1, 2, 3, 4, 7}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ3_S,  GGML_TYPE_F32, 8, 8, false,  640, bs, 2560));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 8, 8, false, 2560, bs,  640));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q5_0,   GGML_TYPE_F32, 8, 8, false, 2560, bs,  640));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,   GGML_TYPE_F32, 8, 8, false,  640, bs, 2560));
    }
    add_f16_wmma_cases(test_cases);
}
