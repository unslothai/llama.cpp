// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common.h"

#include "ggml-fa-hot.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <regex>
#include <string>
#include <string_view>
#include <utility>


// GGML_OP_SOFT_MAX
struct test_soft_max : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool mask;
    const bool sinks;
    const ggml_type m_prec;
    const std::array<int64_t, 2> nr23; // broadcast only dims 2 and 3
    const float scale;
    const float max_bias;
    const bool inplace;

    std::string vars() override {
        return VARS_TO_STR9(type, ne, mask, sinks, m_prec, nr23, scale, max_bias, inplace);
    }

    // the 1024 test with bias occasionally fails:
    // SOFT_MAX(type=f32,ne=[1024,16,1,1],mask=1,scale=1.000000,max_bias=8.000000): [SOFT_MAX] NMSE = 0.000000103 > 0.000000100 FAIL
    virtual double max_nmse_err() override {
        return 1e-6;
    }

    test_soft_max(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            bool mask = false,
            bool sinks = false,
            ggml_type m_prec = GGML_TYPE_F32,
            std::array<int64_t, 2> nr23 = {1, 1},
            float scale = 1.0f,
            float max_bias = 0.0f,
            bool inplace = false)
        : type(type), ne(ne), mask(mask), sinks(sinks), m_prec(m_prec), nr23(nr23), scale(scale), max_bias(max_bias), inplace(inplace) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2]*nr23[0], ne[3]*nr23[1]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * mask = nullptr;
        if (this->mask) {
            mask = ggml_new_tensor_4d(ctx, m_prec, ne[0], ne[1], ne[2], ne[3]);
            ggml_set_name(mask, "mask");
        }

        ggml_tensor * sinks = nullptr;
        if (this->sinks) {
            sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[2]*nr23[0]);
            ggml_set_name(sinks, "sinks");
        }

        ggml_tensor * out;
        if (inplace) {
            out = ggml_soft_max_ext_inplace(ctx, a, mask, scale, max_bias);
        } else {
            out = ggml_soft_max_ext(ctx, a, mask, scale, max_bias);
        }
        ggml_soft_max_add_sinks(out, sinks);
        ggml_set_name(out, "out");

        return out;
    }

    bool grad_precise() override {
        return true;
    }
};

// each row keeps only the first column of one block, so the result is wrong if the max of that block is lost
struct test_soft_max_sparse_mask : public test_soft_max {
    const int64_t block_size;

    std::string vars() override {
        return test_soft_max::vars() + "," + VAR_TO_STR(block_size);
    }

    test_soft_max_sparse_mask(int64_t n_blocks, int64_t block_size, bool sinks)
        : test_soft_max(GGML_TYPE_F32, {n_blocks*block_size, n_blocks, 1, 1}, true, sinks), block_size(block_size) {}

    void initialize_tensors(ggml_context * ctx) override {
        test_soft_max::initialize_tensors(ctx);

        ggml_tensor * mask = ggml_get_tensor(ctx, "mask");
        std::vector<float> data(ggml_nelements(mask), -INFINITY);
        for (int64_t row = 0; row < ne[1]; row++) {
            data[row*(ne[0] + block_size)] = 0.0f;
        }
        ggml_backend_tensor_set(mask, data.data(), 0, ggml_nbytes(mask));
    }
};

// GGML_OP_SOFT_MAX_BACK
struct test_soft_max_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float scale;
    const float max_bias;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, scale, max_bias);
    }

    test_soft_max_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            float scale = 1.0f,
            float max_bias = 0.0f)
        : type(type), ne(ne), scale(scale), max_bias(max_bias) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_soft_max_ext_back(ctx, a, b, scale, max_bias);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ROPE + GGML_OP_ROPE_BACK
struct test_rope : public test_case {
    // lives in attention.cpp, its fused cases too
    test_group group(ggml_tensor *) override { return TEST_GROUP_ATTENTION; }

    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int n_dims;
    int mode;
    int n_ctx; // used to generate positions
    float fs; // freq_scale
    float ef; // ext_factor
    float af; // attn_factor
    bool ff;
    int v; // view (1 : non-contiguous a)
    bool forward;
    bool inplace;
    int n_offs; // offset of the rotated dims window, set via ggml_rope_set_offset()
    int n_ctx_orig;
    float freq_base;
    float beta_fast;
    bool truncate;
    ggml_type type_cast; // the rope result is cast to this type, GGML_TYPE_COUNT = no cast

    std::string vars() override {
        // forward can be inferred from the op, does not need to be printed
        std::string s = VARS_TO_STR16(type, ne_a, n_dims, mode, n_ctx, fs, ef, af, ff, v, inplace, n_offs, n_ctx_orig, freq_base, beta_fast, truncate);
        if (type_cast != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(type_cast);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        return type_cast != GGML_TYPE_COUNT ? "ROPE_CPY" : test_case::op_desc(t);
    }

    bool run_whole_graph() override { return type_cast != GGML_TYPE_COUNT; }

    test_rope(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 5, 3, 1},
            int n_dims = 10, int mode = GGML_ROPE_TYPE_NORMAL, int n_ctx = 512, float fs = 1.0f,
            float ef = 0.0f, float af = 0.0f, bool ff = false, int v = 0, bool forward = true, bool inplace = false,
            int n_offs = 0, int n_ctx_orig = 0, float freq_base = 10000.0f, float beta_fast = 1.0f, bool truncate = true,
            ggml_type type_cast = GGML_TYPE_COUNT)
        : type(type), ne_a(ne_a), n_dims(n_dims), mode(mode), n_ctx(n_ctx), fs(fs), ef(ef), af(af), ff(ff), v(v), forward(forward), inplace(inplace), n_offs(n_offs),
          n_ctx_orig(n_ctx_orig), freq_base(freq_base), beta_fast(beta_fast), truncate(truncate), type_cast(type_cast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 2; ne[1] *= 4; ne[2] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            if (forward && n_offs == 0) {
                // FIXME: support gradients with n_offs > 0
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else if (v == 2) {
            // second-half slice along dim 0 (mimics build_rope_2d in tools/mtmd/mtmd-graph.cpp).
            // The non-zero view offset (ne_a[0] * elem_size) often produces a
            // non-aligned buffer offset, which exercises backends' alignment paths.
            auto ne = ne_a; ne[0] *= 2;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            if (forward && n_offs == 0) {
                // FIXME: support gradients with n_offs > 0
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3],
                             a->nb[1], a->nb[2], a->nb[3],
                             ne_a[0] * ggml_element_size(a));
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            if (forward && n_offs == 0) {
                // FIXME: support gradients with n_offs > 0
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");
        }

        const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
        const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

        ggml_tensor * pos;
        if (is_mrope || is_vision) {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2] * 4);
        } else {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2]);
        }
        ggml_set_name(pos, "pos");

        ggml_tensor * freq = nullptr;
        if (ff) {
            freq = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_dims/2);
            ggml_set_name(freq, "freq");
        }

        ggml_tensor * out;
        if (is_mrope) {
            if (is_vision) {
                GGML_ASSERT(n_dims/4 > 0);
                int rope_sections[4] = {n_dims/4, n_dims/4, 0, 0}; // Vision-RoPE only use first two dimension for image (x, y) coordinate
                if (forward) {
                    if (inplace) {
                        out = ggml_rope_multi_inplace(ctx, a, pos, freq, n_dims/2, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                    } else {
                        out = ggml_rope_multi(ctx, a, pos, freq, n_dims/2, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                    }
                } else {
                    out = ggml_rope_multi_back(ctx, a, pos, freq, n_dims/2, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                }
            } else {
                GGML_ASSERT(n_dims/3 > 0);
                int rope_sections[4] = {n_dims/3, n_dims/3, n_dims/3, 0};
                if (forward) {
                    if (inplace) {
                        out = ggml_rope_multi_inplace(ctx, a, pos, freq, n_dims, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                    } else {
                        out = ggml_rope_multi(ctx, a, pos, freq, n_dims, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                    }
                } else {
                    out = ggml_rope_multi_back(ctx, a, pos, freq, n_dims, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                }
            }
        } else {
            if (forward) {
                if (inplace) {
                    out = ggml_rope_ext_inplace(ctx, a, pos, freq, n_dims, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                } else {
                    out = ggml_rope_ext(ctx, a, pos, freq, n_dims, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                }
            } else {
                out = ggml_rope_ext_back(ctx, a, pos, freq, n_dims, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
            }
        }
        ggml_rope_set_truncate(out, truncate);
        if (n_offs != 0) {
            out = ggml_rope_set_offset(out, n_offs);
        }
        if (type_cast != GGML_TYPE_COUNT) {
            out = ggml_cast(ctx, out, type_cast);
        }
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                // pos
                const int num_pos_ids = (mode & GGML_ROPE_TYPE_MROPE) ? ne_a[2] * 4 : ne_a[2];
                std::vector<int> data(num_pos_ids);
                for (int i = 0; i < num_pos_ids; i++) {
                    data[i] = rand() % n_ctx;
                }
                ggml_backend_tensor_set(t, data.data(), 0, num_pos_ids * sizeof(int));
            } else {
                if (t->ne[0] == n_dims/2) {
                    // frequency factors in the range [0.9f, 1.1f]
                    init_tensor_uniform(t, 0.9f, 1.1f);
                } else {
                    init_tensor_uniform(t);
                }
            }
        }
    }

    double max_nmse_err() override {
        // the f32 rotation angle of a position below n_ctx carries a rounding error of up to n_ctx*FLT_EPSILON radians
        // backends compute the angle with different rounding sequences, so their agreement is bounded by that error
        const double eps_theta = n_ctx * FLT_EPSILON;
        if (type == GGML_TYPE_BF16 && type_cast == GGML_TYPE_F32) {
            // the reference rounds the rope result to BF16 before the cast, the fused rope + cast does not
            return 1e-5;
        }
        if (type == GGML_TYPE_BF16) {
            // with BF16 output that error can also change the rounding: a step of 2^-7 with a chance of about eps_theta/2^-7
            return std::max(test_case::max_nmse_err(), eps_theta / 128.0);
        }
        return std::max(test_case::max_nmse_err(), eps_theta * eps_theta);
    }

    double max_maa_err() override {
        return 1e-3;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_FLASH_ATTN_EXT
struct test_flash_attn_ext : public test_case {
    const int64_t hsk; // K head size
    const int64_t hsv; // V head size
    const int64_t nh; // num heads
    const std::array<int64_t, 2> nr23; // repeat in dim 2 and 3, tests for grouped-query attention
    const int64_t kv; // kv size
    const int64_t nb; // batch size

    const bool mask; // use mask
    const bool sinks; // use sinks

    const float max_bias; // ALiBi
    const float logit_softcap; // Gemma 2

    const ggml_prec prec;
    const ggml_type type_K;
    const ggml_type type_V;
    std::array<int32_t, 4> permute;
    const bool kv_view; // create K/V as views of a larger buffer (like a KV cache)
    const bool v_is_view_of_k;
    const int64_t n_kv_max;
    const int64_t q_head_padding;
    const int64_t mask_heads;
    const bool mask_padded;

    std::string vars() override {
        return VARS_TO_STR20(hsk, hsv, nh, nr23, kv, nb, mask, sinks, max_bias, logit_softcap, prec, type_K, type_V, permute, kv_view, v_is_view_of_k, n_kv_max, q_head_padding, mask_heads, mask_padded);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // Q and P may be converted to FP8 (Vulkan fp8 flash attention)
        if (type_K == GGML_TYPE_F8_E4M3 && type_V == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return 5e-3;
        }
        return max_nmse_err();
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        // Just counting matmul costs:
        // Q*K^T is nb x hsk x kv, P*V is nb x kv x hsv, per head
        return (2 * nh*nr23[0] * nb * (hsk + hsv) * kv)*nr23[1];
    }

    test_flash_attn_ext(int64_t hsk = 128, int64_t hsv = 128, int64_t nh = 32, std::array<int64_t, 2> nr23 = {1, 1}, int64_t kv = 96, int64_t nb = 8,
                        bool mask = true, bool sinks = false, float max_bias = 0.0f, float logit_softcap = 0.0f, ggml_prec prec = GGML_PREC_F32,
                        ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16, std::array<int32_t, 4> permute = {0, 1, 2, 3},
                        bool kv_view = true, bool v_is_view_of_k = false, int64_t n_kv_max = 0, int64_t q_head_padding = 0, int64_t mask_heads = 1, bool mask_padded = false)
        : hsk(hsk), hsv(hsv), nh(nh), nr23(nr23), kv(kv), nb(nb), mask(mask), sinks(sinks), max_bias(max_bias), logit_softcap(logit_softcap), prec(prec),
          type_K(type_K), type_V(type_V), permute(permute), kv_view(kv_view), v_is_view_of_k(v_is_view_of_k), n_kv_max(n_kv_max), q_head_padding(q_head_padding), mask_heads(mask_heads), mask_padded(mask_padded) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t hsk_padded = GGML_PAD(hsk, ggml_blck_size(type_K));
        const int64_t hsv_padded = GGML_PAD(hsv, ggml_blck_size(type_V));

        auto const &create_permuted = [&](ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, bool is_view) -> ggml_tensor * {
            int64_t ne[4] = {ne0, ne1, ne2, ne3};
            int64_t ne_perm[4];
            for (int i = 0; i < 4; ++i) {
                ne_perm[permute[i]] = ne[i];
            }
            ggml_tensor * t;
            if (is_view) {
                ggml_tensor * t0 = ggml_new_tensor_4d(ctx, type, ne_perm[0], 2*ne_perm[1], ne_perm[2], ne_perm[3]);
                t = ggml_view_4d(ctx, t0, ne_perm[0], ne_perm[1], ne_perm[2], ne_perm[3], t0->nb[1], t0->nb[2], t0->nb[3], 0);
            } else {
                t = ggml_new_tensor_4d(ctx, type, ne_perm[0], ne_perm[1], ne_perm[2], ne_perm[3]);
            }
            if (permute != std::array<int32_t, 4>{0, 1, 2, 3}) {
                t = ggml_permute(ctx, t, permute[0], permute[1], permute[2], permute[3]);
            }
            return t;
        };

        ggml_tensor * q = create_permuted(GGML_TYPE_F32, hsk_padded + q_head_padding, nb, nh*nr23[0], nr23[1], false);
        if (q_head_padding > 0) {
            ggml_set_name(q, "q_padded");
            q = ggml_view_4d(ctx, q, hsk_padded, q->ne[1], q->ne[2], q->ne[3], q->nb[1], q->nb[2], q->nb[3], 0);
        }
        ggml_set_name(q, "q");

        ggml_tensor * k = create_permuted(type_K,        hsk_padded, kv, nh,         nr23[1], kv_view); // the K tensor is usually a view of the K cache
        ggml_set_name(k, "k");

        ggml_tensor * v = nullptr;
        if (v_is_view_of_k) {
            // the V cache is a sub-view of the K cache. this is used by some MLA-based models
            // for more info:
            //   - https://github.com/ggml-org/llama.cpp/pull/13435
            //   - https://github.com/ggml-org/llama.cpp/pull/18953#issuecomment-3774948392
            //   - https://github.com/ggml-org/llama.cpp/pull/18986
            GGML_ASSERT(type_K == type_V && hsv_padded <= hsk_padded);

            v = ggml_view_4d(ctx, k, hsv_padded, kv, nh, nr23[1], k->nb[1], k->nb[2], k->nb[3], 0);
        } else {
            v = create_permuted(type_V,        hsv_padded, kv, nh,         nr23[1], kv_view); // the V tensor is usually a view of the V cache
        }
        ggml_set_name(v, "v");

        ggml_tensor * m = nullptr;
        if (mask) {
            m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, mask_padded ? GGML_PAD(nb, 32) : nb, mask_heads, nr23[1]);
            ggml_set_name(m, "m");
        }

        ggml_tensor * s = nullptr;
        if (sinks) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, q->ne[2]);
            ggml_set_name(s, "s");
        }

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf(hsk), max_bias, logit_softcap);
        ggml_flash_attn_ext_set_sinks(out, s);
        ggml_flash_attn_ext_set_n_kv_max(out, n_kv_max);
        ggml_prec_set_acc(out, prec);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "s") == 0) {
                // make the sink values more noticeable in order to trigger a test failure when the implementation is wrong
                init_tensor_uniform(t, -10.0f, 10.0f);
            } else if (strcmp(t->name, "m") == 0) {
                if (mask_heads > 1) {
                    std::vector<ggml_fp16_t> data(ggml_nelements(t));
                    for (int64_t b = 0; b < t->ne[3]; ++b) {
                        for (int64_t h = 0; h < t->ne[2]; ++h) {
                            for (int64_t q = 0; q < t->ne[1]; ++q) {
                                for (int64_t k = 0; k < t->ne[0]; ++k) {
                                    const int64_t i = ((b*t->ne[2] + h)*t->ne[1] + q)*t->ne[0] + k;
                                    const float bias = 0.125f*((k + 3*q + 5*h + 7*b) % 17 - 8);
                                    data[i] = ggml_fp32_to_fp16(k < (h + 1)*kv/mask_heads ? bias : -INFINITY);
                                }
                            }
                        }
                    }
                    ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
                } else if (n_kv_max > 0) {
                    init_tensor_kq_mask_sparse(t, n_kv_max);
                } else {
                    init_tensor_kq_mask(t);
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    bool grad_precise() override {
        return true;
    }
};

struct test_flash_attn_ext_swa : public test_flash_attn_ext {
    const int64_t n_swa;
    const int64_t pos_shift;
    const bool hole_blocks;

    test_flash_attn_ext_swa(int64_t nh, int64_t gqa, int64_t kv, int64_t nb, int64_t n_swa, int64_t pos_shift = 0, bool hole_blocks = false)
        : test_flash_attn_ext(128, 128, nh, {gqa, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}),
          n_swa(n_swa), pos_shift(pos_shift), hole_blocks(hole_blocks) {
        GGML_ASSERT(kv > 0 && nb > 0 && nb <= kv);
        GGML_ASSERT(n_swa >= 0 && n_swa <= kv && pos_shift >= 0 && pos_shift < kv);
    }

    std::string vars() override {
        return test_flash_attn_ext::vars() + "," + VARS_TO_STR3(n_swa, pos_shift, hole_blocks);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        ggml_tensor * m = ggml_get_tensor(ctx, "m");
        std::vector<ggml_fp16_t> data(ggml_nelements(m), ggml_fp32_to_fp16(-INFINITY));

        // Rotate logical key positions into physical cache slots without a sparse attention hint.
        for (int64_t iq = 0; iq < nb; ++iq) {
            const int64_t pos_q = kv - nb + iq;
            for (int64_t ik = std::max<int64_t>(0, pos_q - n_swa + 1); ik <= pos_q; ++ik) {
                if (hole_blocks && (ik/64)%3 == 1) {
                    continue;
                }
                data[iq*kv + (ik + pos_shift)%kv] = ggml_fp32_to_fp16(0.0f);
            }
        }

        ggml_backend_tensor_set(m, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
    }
};

// With one KV row, attention must return V for every query. Three queries exercise
// tiled attention on RDNA3, which converts contiguous Q8_0 values to FP16.
struct test_flash_attn_ext_q8_signed_values : public test_flash_attn_ext {
    test_flash_attn_ext_q8_signed_values()
        : test_flash_attn_ext(64, 64, 1, {1, 1}, 1, 3, false, false, 0, 0, GGML_PREC_F32,
                              GGML_TYPE_F16, GGML_TYPE_Q8_0, {0, 1, 2, 3}, false) {}

    std::string vars() override { return test_flash_attn_ext::vars() + ",signed_values=1"; }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        ggml_tensor * v = ggml_get_tensor(ctx, "v");
        // Set the raw codes: quantizing floats with the reference encoder never emits -128.
        constexpr int8_t codes[] = {-128, -1, 0, 127};
        const ggml_fp16_t scale = ggml_fp32_to_fp16(1.0f);
        std::vector<int8_t> block(ggml_type_size(GGML_TYPE_Q8_0));
        memcpy(block.data(), &scale, sizeof(scale));
        for (size_t i = 0; i < block.size() - sizeof(scale); ++i) {
            block[sizeof(scale) + i] = codes[i % 4];
        }
        for (size_t offset = 0; offset < ggml_nbytes(v); offset += block.size()) {
            ggml_backend_tensor_set(v, block.data(), offset, block.size());
        }
    }
};

// A long text with large values: K = 0 and V = 32, -32, 1 in every cell. The output is V, but the weighted sum over all cells is larger than
// the largest FP16 number (65,504). A kernel that sums in FP32 must not store that sum as FP16.
struct test_flash_attn_ext_large_sum : public test_flash_attn_ext {
    test_flash_attn_ext_large_sum(int64_t hs, int64_t gqa, int64_t nb, ggml_type type = GGML_TYPE_F16)
        : test_flash_attn_ext(hs, hs, 4, {gqa, 1}, 98304, nb, true, false, 0, 0, GGML_PREC_F32, type, type, {0, 2, 1, 3}, false) {}

    std::string vars() override { return test_flash_attn_ext::vars() + ",large_sum=1"; }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        ggml_tensor * m = ggml_get_tensor(ctx, "m");
        std::vector<ggml_fp16_t> zero(ggml_nelements(m), ggml_fp32_to_fp16(0.0f));
        ggml_backend_tensor_set(m, zero.data(), 0, ggml_nbytes(m));
        for (const char * name : { "k", "v" }) {
            ggml_tensor * t = ggml_get_tensor(ctx, name);
            ggml_tensor * p = t->view_src ? t->view_src : t;
            std::vector<float> row(p->ne[0], 0.0f);
            for (size_t i = 0; name[0] == 'v' && i < row.size(); ++i) {
                row[i] = i % 3 == 0 ? 32.0f : i % 3 == 1 ? -32.0f : 1.0f;
            }
            std::vector<uint8_t> data(ggml_row_size(p->type, p->ne[0]));
            ggml_quantize_chunk(p->type, row.data(), data.data(), 0, 1, p->ne[0], nullptr);
            for (size_t offset = 0; offset < ggml_nbytes(p); offset += p->nb[1]) {
                ggml_backend_tensor_set(p, data.data(), offset, data.size());
            }
        }
    }
};

// Attention without a mask over cells with the same key and value, like the patches of a plain area in a picture encoder,
// or with a mask that hides nothing, like a long text.
// The output is the value itself. One FP16 sum over all cells rounds each step in the same direction and is off by a few percent.
// high_v: K = 0 and values of this size. The weighted sum over all cells is then larger than the largest FP16 number, the output is not.
struct test_flash_attn_ext_spread : public test_flash_attn_ext {
    const float high_v;

    test_flash_attn_ext_spread(int64_t hs, int64_t kv, int64_t nb, int64_t gqa = 1, bool mask = false, float high_v = 0.0f)
        : test_flash_attn_ext(hs, hs, 4, {gqa, 1}, kv, nb, mask, false, 0, 0, GGML_PREC_F32,
                              GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false), high_v(high_v) {}

    std::string vars() override { return test_flash_attn_ext::vars() + ",spread=1" + (high_v > 0.0f ? ",high_v=" + std::to_string((int) high_v) : ""); }

    // with a mask the values are summed in FP16 for some thousand cells, the total is FP32
    double max_nmse_err() override { return mask ? 1e-2 : 1e-6; }
    double max_nmse_err(ggml_backend_t backend) override { GGML_UNUSED(backend); return max_nmse_err(); }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        if (ggml_tensor * m = ggml_get_tensor(ctx, "m")) {
            std::vector<ggml_fp16_t> zero(ggml_nelements(m), ggml_fp32_to_fp16(0.0f));
            ggml_backend_tensor_set(m, zero.data(), 0, ggml_nbytes(m));
        }
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (const char * name : { "k", "v" }) {
            // [n_embd_head, n_head, n_kv]: the same row for all heads and cells
            ggml_tensor * t = ggml_get_tensor(ctx, name);
            ggml_tensor * p = t->view_src ? t->view_src : t;
            std::vector<ggml_fp16_t> row(p->ne[0]);
            for (ggml_fp16_t & x : row) {
                x = ggml_fp32_to_fp16(dist(rng));
            }
            if (high_v > 0.0f) {
                for (size_t i = 0; i < row.size(); i++) {
                    row[i] = ggml_fp32_to_fp16(name[0] == 'k' ? 0.0f : i % 3 == 0 ? high_v : i % 3 == 1 ? -high_v : 1.0f);
                }
            }
            for (size_t offset = 0; offset < ggml_nbytes(p); offset += p->nb[1]) {
                ggml_backend_tensor_set(p, row.data(), offset, row.size()*sizeof(ggml_fp16_t));
            }
        }
    }
};

static void add_fa_q8_verify6_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // Interleaved Q8 KV heads, three-token GQA-6 verification and dispatch controls.
    for (int nb : { 2, 3, 4 }) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 16384, nb, true, false, 0, 0,
                GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    }
    for (int kv : { 4096, 8192, 65536 }) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, kv, 3, true, false, 0, 0,
                GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    }
}

// GGML_OP_FLASH_ATTN_EXT_BANDED
struct test_flash_attn_ext_banded : public test_case {
    const int64_t d;
    const int64_t n_head;
    const int64_t n_head_kv;
    const int64_t n_q;
    const int64_t n_kv;
    const int64_t rel_extent;
    const int mask_kind; // 0: none, 1: causal, 2: causal sliding window with dist < rel_extent, 3: causal over a padded n_kv,
                         // 4: causal with the first query fully masked
    const ggml_type kv_type;
    const ggml_type rel_type;
    const bool strided;
    ggml_type v_type = GGML_TYPE_COUNT; // the V type when it differs from K, set by the mixed constructor

    std::string vars() override {
        if (v_type != GGML_TYPE_COUNT) {
            return VARS_TO_STR11(d, n_head, n_head_kv, n_q, n_kv, rel_extent, mask_kind, kv_type, rel_type, strided, v_type);
        }
        return VARS_TO_STR10(d, n_head, n_head_kv, n_q, n_kv, rel_extent, mask_kind, kv_type, rel_type, strided);
    }

    double max_nmse_err() override {
        if (kv_type == GGML_TYPE_F32 && rel_type == GGML_TYPE_F32) {
            return 2e-6;
        }
        // Metal accumulates the bf16 O in bfloat, so long bf16 bands sit just above 5e-4
        if (kv_type == GGML_TYPE_BF16) {
            return 1e-3;
        }
        return n_kv > 8192 ? 1e-3 : 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 4*n_head*n_q*n_kv*d;
    }

    test_flash_attn_ext_banded(
            int64_t d, int64_t n_head, int64_t n_head_kv,
            int64_t n_q, int64_t n_kv, int64_t rel_extent,
            int mask_kind, ggml_type kv_type, ggml_type rel_type, bool strided = false)
        : d(d), n_head(n_head), n_head_kv(n_head_kv), n_q(n_q), n_kv(n_kv),
          rel_extent(rel_extent), mask_kind(mask_kind), kv_type(kv_type), rel_type(rel_type), strided(strided) {}

    // K of kv_type, V of v_type (GGML_TYPE_COUNT: kv_type)
    test_flash_attn_ext_banded(
            int64_t d, int64_t n_head, int64_t n_head_kv,
            int64_t n_q, int64_t n_kv, int64_t rel_extent,
            int mask_kind, ggml_type kv_type, ggml_type rel_type, bool strided, ggml_type v_type)
        : test_flash_attn_ext_banded(d, n_head, n_head_kv, n_q, n_kv, rel_extent, mask_kind, kv_type, rel_type, strided) {
        this->v_type = v_type;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, n_q, n_head, 1);
        ggml_tensor * k;
        ggml_tensor * v;
        ggml_tensor * r;
        if (strided && v_type != GGML_TYPE_COUNT) {
            // a V cache type that differs from K
            ggml_tensor * kb = ggml_new_tensor_4d(ctx, kv_type, 2*d, n_kv, n_head_kv, 1);
            ggml_tensor * vb = ggml_new_tensor_4d(ctx, v_type,  2*d, n_kv, n_head_kv, 1);
            ggml_tensor * rb = ggml_new_tensor_4d(ctx, rel_type, 2*rel_extent, n_head, n_q, 1);
            k = ggml_view_4d(ctx, kb, d, n_kv, n_head_kv, 1, kb->nb[1], kb->nb[2], kb->nb[3], 0);
            v = ggml_view_4d(ctx, vb, d, n_kv, n_head_kv, 1, vb->nb[1], vb->nb[2], vb->nb[3], 0);
            r = ggml_view_4d(ctx, rb, rel_extent, n_head, n_q, 1, rb->nb[1], rb->nb[2], rb->nb[3], 0);
        } else if (strided) {
            ggml_tensor * kb = ggml_new_tensor_4d(ctx, kv_type, 2*d, n_kv, n_head_kv, 1);
            ggml_tensor * vb = ggml_new_tensor_4d(ctx, kv_type, 2*d, n_kv, n_head_kv, 1);
            ggml_tensor * rb = ggml_new_tensor_4d(ctx, rel_type, 2*rel_extent, n_head, n_q, 1);
            k = ggml_view_4d(ctx, kb, d, n_kv, n_head_kv, 1, kb->nb[1], kb->nb[2], kb->nb[3], 0);
            v = ggml_view_4d(ctx, vb, d, n_kv, n_head_kv, 1, vb->nb[1], vb->nb[2], vb->nb[3], 0);
            r = ggml_view_4d(ctx, rb, rel_extent, n_head, n_q, 1, rb->nb[1], rb->nb[2], rb->nb[3], 0);
        } else {
            k = ggml_new_tensor_4d(ctx, kv_type, d, n_kv, n_head_kv, 1);
            if (v_type == GGML_TYPE_COUNT) {
                v = ggml_new_tensor_4d(ctx, kv_type, d, n_kv, n_head_kv, 1);
            } else {
                v = ggml_new_tensor_4d(ctx, v_type, d, n_kv, n_head_kv, 1);
            }
            r = ggml_new_tensor_4d(ctx, rel_type, rel_extent, n_head, n_q, 1);
        }
        ggml_set_name(q, "q");
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");
        ggml_set_name(r, "rel_logits");

        ggml_tensor * m = nullptr;
        if (mask_kind != 0) {
            m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_q, 1, 1);
            ggml_set_name(m, "m");
            if (strided) {
                // the first n_kv cells of a wider mask, as the model views it
                ggml_tensor * mb = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv + 64, n_q, 1, 1);
                ggml_set_name(mb, "m_wide");
                m = ggml_view_4d(ctx, mb, n_kv, n_q, 1, 1, mb->nb[1], mb->nb[2], mb->nb[3], 0);
            }
        }

        ggml_tensor * out = ggml_flash_attn_ext_banded(ctx, q, k, v, m, r, 1.0f/float(d), rel_extent);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m_wide") == 0 || (strcmp(t->name, "m") == 0 && mask_kind == 3)) {
                // padded n_kv (mask_kind 3): the last cells are empty, the queries are the tail of the cells before them
                const int64_t nw = t->ne[0];
                const int64_t n_empty = mask_kind == 3 ? std::min<int64_t>(n_kv - n_q, n_kv/8 + 37) : 0;
                std::vector<ggml_fp16_t> data(n_q*nw);
                for (int64_t iq = 0; iq < n_q; ++iq) {
                    for (int64_t ik = 0; ik < nw; ++ik) {
                        const int64_t rel_dist = iq + (n_kv - n_empty - n_q) - ik;
                        const bool visible = ik < n_kv - n_empty && rel_dist >= 0 && (mask_kind != 2 || rel_dist < rel_extent);
                        data[iq*nw + ik] = ggml_fp32_to_fp16(visible ? 0.0f : -INFINITY);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(data[0]));
            } else if (strcmp(t->name, "m") == 0 && mask_kind != 3) {
                std::vector<ggml_fp16_t> data(n_q*n_kv);
                for (int64_t iq = 0; iq < n_q; ++iq) {
                    for (int64_t ik = 0; ik < n_kv; ++ik) {
                        const int64_t rel_dist = iq + (n_kv - n_q) - ik;
                        const bool visible = rel_dist >= 0 && (mask_kind != 2 || rel_dist < rel_extent) && (mask_kind != 4 || iq != 0);
                        data[iq*n_kv + ik] = ggml_fp32_to_fp16(visible ? 0.0f : -INFINITY);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(data[0]));
            } else if (strcmp(t->name, "rel_logits") == 0) {
                init_tensor_uniform(t, -1.0f, 1.0f);
            } else {
                init_tensor_uniform(t, -0.25f, 0.25f);
            }
        }
    }
};

struct test_flash_attn_ext_banded_sinks : public test_flash_attn_ext_banded {
    const int sinks;

    std::string vars() override {
        return test_flash_attn_ext_banded::vars() + ",sinks=" + std::to_string(sinks);
    }

    test_flash_attn_ext_banded_sinks(int64_t d, int64_t n_head, int64_t n_head_kv, int64_t n_q, int64_t n_kv, int64_t rel_extent,
            int mask_kind, ggml_type kv_type, ggml_type rel_type, int sinks, bool strided = false, ggml_type v_type = GGML_TYPE_COUNT)
        : test_flash_attn_ext_banded(d, n_head, n_head_kv, n_q, n_kv, rel_extent, mask_kind, kv_type, rel_type, strided, v_type), sinks(sinks) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_flash_attn_ext_banded::build_graph(ctx);
        ggml_tensor * s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head, sinks == 2 ? n_q : 1);
        ggml_set_name(s, "sinks");
        ggml_flash_attn_ext_set_sinks(out, s);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext_banded::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "sinks"), -4.0f, 4.0f);
    }
};

// banded attention over K/V layouts the cache builds or the backends must refuse: a permuted [d, n_head_kv, n_kv]
// cache view (the row stride spans all KV heads), or a V with its own head count or length
struct test_flash_attn_ext_banded_layout : public test_flash_attn_ext_banded {
    const int sinks; // 0: none, 1: per head, 2: per head and query
    const bool interleaved;
    const int64_t n_head_v;
    const int64_t n_kv_v;

    std::string vars() override {
        return test_flash_attn_ext_banded::vars() +
            (interleaved ? ",interleaved=1" : "") + (n_head_v ? ",n_head_v=" + std::to_string(n_head_v) : "") +
            (n_kv_v ? ",n_kv_v=" + std::to_string(n_kv_v) : "") + (sinks ? ",sinks=" + std::to_string(sinks) : "");
    }

    test_flash_attn_ext_banded_layout(int64_t d, int64_t n_head, int64_t n_head_kv, int64_t n_q, int64_t n_kv, int64_t rel_extent,
            int mask_kind, ggml_type kv_type, ggml_type rel_type, int sinks, bool interleaved, int64_t n_head_v = 0, int64_t n_kv_v = 0)
        : test_flash_attn_ext_banded(d, n_head, n_head_kv, n_q, n_kv, rel_extent, mask_kind, kv_type, rel_type),
          sinks(sinks), interleaved(interleaved), n_head_v(n_head_v), n_kv_v(n_kv_v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, n_q, n_head, 1);
        ggml_tensor * k;
        ggml_tensor * v;
        if (interleaved) {
            // exactly sized, like the KV cache: the last head's last row ends at the end of the buffer
            k = ggml_permute(ctx, ggml_new_tensor_4d(ctx, kv_type, d, n_head_kv, n_kv, 1), 0, 2, 1, 3);
            v = ggml_permute(ctx, ggml_new_tensor_4d(ctx, kv_type, d, n_head_kv, n_kv, 1), 0, 2, 1, 3);
        } else {
            k = ggml_new_tensor_4d(ctx, kv_type, d, n_kv, n_head_kv, 1);
            v = ggml_new_tensor_4d(ctx, kv_type, d, n_kv_v ? n_kv_v : n_kv, n_head_v ? n_head_v : n_head_kv, 1);
        }
        ggml_tensor * r = ggml_new_tensor_4d(ctx, rel_type, rel_extent, n_head, n_q, 1);
        ggml_set_name(q, "q");
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");
        ggml_set_name(r, "rel_logits");

        ggml_tensor * m = nullptr;
        if (mask_kind != 0) {
            m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_q, 1, 1);
            ggml_set_name(m, "m");
        }

        ggml_tensor * out = ggml_flash_attn_ext_banded(ctx, q, k, v, m, r, 1.0f/float(d), rel_extent);
        if (sinks) {
            ggml_tensor * s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head, sinks == 2 ? n_q : 1);
            ggml_set_name(s, "sinks");
            ggml_flash_attn_ext_set_sinks(out, s);
        }
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext_banded::initialize_tensors(ctx);
        if (sinks) {
            init_tensor_uniform(ggml_get_tensor(ctx, "sinks"), -4.0f, 4.0f);
        }
    }
};

struct test_flash_attn_ext_banded_large_rel : public test_flash_attn_ext_banded_sinks {
    static constexpr int rel_range = 20;

    using test_flash_attn_ext_banded_sinks::test_flash_attn_ext_banded_sinks;

    std::string vars() override {
        return test_flash_attn_ext_banded_sinks::vars() + ",rel_range=" + std::to_string(rel_range);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext_banded_sinks::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "rel_logits"), -(float) rel_range, (float) rel_range);
    }
};

struct test_flash_attn_ext_banded_tight : public test_flash_attn_ext_banded_sinks {
    using test_flash_attn_ext_banded_sinks::test_flash_attn_ext_banded_sinks;

    double max_nmse_err() override {
        return 1e-6;
    }
};

// banded attention over shapes beyond the cache layout: sequences, mask/rel broadcast, padded or wide masks, permuted Q, sinks
struct test_flash_attn_ext_banded_shapes : public test_case {
    const int64_t d, n_head, n_head_kv, n_q, n_kv, rel_extent;
    const int mask_kind; // 0: all visible, 1: causal, 2: causal sliding window with dist < rel_extent
    const ggml_type kv_type;
    const int64_t n_seq;
    const bool rel_bcast;
    const bool mask_heads;
    const bool mask_seq_bcast;
    const int64_t mask_rows;
    const int64_t mask_cols;
    const bool q_perm;
    const bool sinks_seq;

    std::string vars() override {
        return VARS_TO_STR8(d, n_head, n_head_kv, n_q, n_kv, rel_extent, mask_kind, kv_type) + "," +
            VARS_TO_STR8(n_seq, rel_bcast, mask_heads, mask_seq_bcast, mask_rows, mask_cols, q_perm, sinks_seq);
    }

    double max_nmse_err() override {
        return kv_type == GGML_TYPE_F32 ? 2e-6 : 5e-4;
    }

    test_flash_attn_ext_banded_shapes(int64_t d, int64_t n_head, int64_t n_head_kv, int64_t n_q, int64_t n_kv, int64_t rel_extent,
            int mask_kind, ggml_type kv_type, int64_t n_seq, bool rel_bcast, bool mask_heads, bool mask_seq_bcast,
            int64_t mask_rows, int64_t mask_cols, bool q_perm, bool sinks_seq)
        : d(d), n_head(n_head), n_head_kv(n_head_kv), n_q(n_q), n_kv(n_kv), rel_extent(rel_extent), mask_kind(mask_kind),
          kv_type(kv_type), n_seq(n_seq), rel_bcast(rel_bcast), mask_heads(mask_heads), mask_seq_bcast(mask_seq_bcast),
          mask_rows(mask_rows), mask_cols(mask_cols), q_perm(q_perm), sinks_seq(sinks_seq) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = q_perm
            ? ggml_permute(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, n_head, n_q, n_seq), 0, 2, 1, 3)
            : ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, n_q, n_head, n_seq);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, kv_type, d, n_kv, n_head_kv, n_seq);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, kv_type, d, n_kv, n_head_kv, n_seq);
        ggml_tensor * r = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, rel_extent, n_head, n_q, rel_bcast ? 1 : n_seq);
        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, mask_cols, mask_rows, mask_heads ? n_head : 1, mask_seq_bcast ? 1 : n_seq);
        ggml_tensor * sk = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, n_q, sinks_seq ? n_seq : 1);
        ggml_set_name(q, "q");
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");
        ggml_set_name(r, "rel_logits");
        ggml_set_name(m, "m");
        ggml_set_name(sk, "sinks");

        ggml_tensor * out = ggml_flash_attn_ext_banded(ctx, q, k, v, m, r, 1.0f/float(d), rel_extent);
        ggml_flash_attn_ext_set_sinks(out, sk);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                // columns past n_kv and rows past n_q are -inf: a kernel that reads them as K columns zeroes the output
                std::vector<ggml_fp16_t> data(ggml_nelements(t));
                for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
                    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
                        for (int64_t iq = 0; iq < t->ne[1]; ++iq) {
                            for (int64_t ik = 0; ik < t->ne[0]; ++ik) {
                                const int64_t rel_dist = iq + (n_kv - n_q) - ik;
                                bool visible = iq < n_q && ik < n_kv &&
                                    (mask_kind == 0 || (rel_dist >= 0 && (mask_kind == 1 || rel_dist < rel_extent)));
                                if (visible && rel_dist != 0 && (ik + 3*i2 + 5*i3) % 7 == 0) {
                                    visible = false;
                                }
                                data[((i3*t->ne[2] + i2)*t->ne[1] + iq)*t->ne[0] + ik] = ggml_fp32_to_fp16(visible ? 0.0f : -INFINITY);
                            }
                        }
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(data[0]));
            } else if (strcmp(t->name, "rel_logits") == 0) {
                init_tensor_uniform(t, -1.0f, 1.0f);
            } else if (strcmp(t->name, "sinks") == 0) {
                init_tensor_uniform(t, -4.0f, 4.0f);
            } else {
                init_tensor_uniform(t, -0.25f, 0.25f);
            }
        }
    }
};

// banded attention with different K and V cache types (e.g. -ctk q8_0 -ctv q4_0), causal mask, per-query sinks
// banded attention with every relative bias at the bottom of the F16 range: the padded keys of a ragged n_kv
// must stay out of the softmax, they would otherwise tie the real keys
struct test_flash_attn_ext_banded_rel_floor : public test_flash_attn_ext_banded {
    using test_flash_attn_ext_banded::test_flash_attn_ext_banded;

    std::string vars() override {
        return test_flash_attn_ext_banded::vars() + ",rel_floor=1";
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext_banded::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "rel_logits"), -65504.0f, -65500.0f);
    }
};

// K/V layouts and masks the Metal banded / mixed K/V kernels cannot address (backends may refuse them):
// K and V with their own types and head counts, K/V rows padded to a stride the 4-vector loads would round down,
// a mask wider than K
struct test_flash_attn_ext_kv_layout : public test_case {
    const bool banded;
    const int64_t d, n_head, n_q, n_kv;
    const ggml_type type_k, type_v;
    const int64_t n_head_k, n_head_v, row_pad, mask_cols;

    std::string vars() override {
        return VARS_TO_STR10(banded, d, n_head, n_q, n_kv, type_k, type_v, n_head_k, n_head_v, row_pad) +
            ",mask_cols=" + std::to_string(mask_cols);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_flash_attn_ext_kv_layout(bool banded, int64_t d, int64_t n_head, int64_t n_q, int64_t n_kv, ggml_type type_k, ggml_type type_v,
            int64_t n_head_k, int64_t n_head_v, int64_t row_pad, int64_t mask_cols)
        : banded(banded), d(d), n_head(n_head), n_q(n_q), n_kv(n_kv), type_k(type_k), type_v(type_v),
          n_head_k(n_head_k), n_head_v(n_head_v), row_pad(row_pad), mask_cols(mask_cols) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, n_q, n_head, 1);
        // the row padding applies to the non-quantized side(s) only (a quantized row is whole blocks)
        const int64_t pad_k = ggml_is_quantized(type_k) ? 0 : row_pad;
        const int64_t pad_v = ggml_is_quantized(type_v) ? 0 : row_pad;
        ggml_tensor * kb = ggml_new_tensor_4d(ctx, type_k, d + pad_k, n_kv, n_head_k, 1);
        ggml_tensor * vb = ggml_new_tensor_4d(ctx, type_v, d + pad_v, n_kv, n_head_v, 1);
        ggml_tensor * k  = pad_k ? ggml_view_4d(ctx, kb, d, n_kv, n_head_k, 1, kb->nb[1], kb->nb[2], kb->nb[3], 0) : kb;
        ggml_tensor * v  = pad_v ? ggml_view_4d(ctx, vb, d, n_kv, n_head_v, 1, vb->nb[1], vb->nb[2], vb->nb[3], 0) : vb;
        ggml_tensor * m  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, mask_cols, n_q, 1, 1);
        ggml_set_name(q, "q");
        ggml_set_name(kb, "kb");
        ggml_set_name(vb, "vb");
        ggml_set_name(m, "m");
        ggml_tensor * out;
        if (banded) {
            ggml_tensor * r = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, n_head, n_q, 1);
            ggml_set_name(r, "rel_logits");
            out = ggml_flash_attn_ext_banded(ctx, q, k, v, m, r, 1.0f/float(d), 16);
        } else {
            out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/float(d), 0.0f, 0.0f);
        }
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                // causal over the first n_kv columns, the rest masked
                std::vector<ggml_fp16_t> data(n_q*mask_cols);
                for (int64_t iq = 0; iq < n_q; ++iq) {
                    for (int64_t ik = 0; ik < mask_cols; ++ik) {
                        const bool visible = ik < n_kv && iq + (n_kv - n_q) - ik >= 0;
                        data[iq*mask_cols + ik] = ggml_fp32_to_fp16(visible ? 0.0f : -INFINITY);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(data[0]));
            } else if (t->view_src == nullptr) {
                init_tensor_uniform(t, -0.25f, 0.25f);
            }
        }
    }
};

struct test_flash_attn_ext_banded_kv2 : public test_case {
    const int64_t d;
    const int64_t n_head;
    const int64_t n_head_kv;
    const int64_t n_q;
    const int64_t n_kv;
    const int64_t rel_extent;
    const ggml_type type_k;
    const ggml_type type_v;

    std::string vars() override {
        return VARS_TO_STR8(d, n_head, n_head_kv, n_q, n_kv, rel_extent, type_k, type_v);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_flash_attn_ext_banded_kv2(int64_t d, int64_t n_head, int64_t n_head_kv, int64_t n_q, int64_t n_kv, int64_t rel_extent,
            ggml_type type_k, ggml_type type_v)
        : d(d), n_head(n_head), n_head_kv(n_head_kv), n_q(n_q), n_kv(n_kv), rel_extent(rel_extent), type_k(type_k), type_v(type_v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, n_q, n_head, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, type_k, d, n_kv, n_head_kv, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, type_v, d, n_kv, n_head_kv, 1);
        ggml_tensor * r = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, rel_extent, n_head, n_q, 1);
        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_q, 1, 1);
        ggml_tensor * s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head, n_q);
        ggml_set_name(r, "rel_logits");
        ggml_set_name(m, "m");
        ggml_set_name(s, "sinks");

        ggml_tensor * out = ggml_flash_attn_ext_banded(ctx, q, k, v, m, r, 1.0f/float(d), rel_extent);
        ggml_flash_attn_ext_set_sinks(out, s);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                std::vector<ggml_fp16_t> data(n_q*n_kv);
                for (int64_t iq = 0; iq < n_q; ++iq) {
                    for (int64_t ik = 0; ik < n_kv; ++ik) {
                        const bool visible = iq + (n_kv - n_q) - ik >= 0;
                        data[iq*n_kv + ik] = ggml_fp32_to_fp16(visible ? 0.0f : -INFINITY);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(data[0]));
            } else if (strcmp(t->name, "rel_logits") == 0) {
                init_tensor_uniform(t, -1.0f, 1.0f);
            } else if (strcmp(t->name, "sinks") == 0) {
                init_tensor_uniform(t, -4.0f, 4.0f);
            } else {
                init_tensor_uniform(t, -0.25f, 0.25f);
            }
        }
    }
};

// banded attention with cell and query positions: the cells are not the positions
// layout 1: n_seq sequences interleaved in one unified cache, layout 2: one sequence in a wrapped ring cache
// some cells are empty (position -1, masked); the mask separates the sequences and, for mask_kind 2, keeps the window
struct test_flash_attn_ext_banded_pos : public test_case {
    const int64_t d;
    const int64_t n_head;
    const int64_t n_head_kv;
    const int64_t n_q;
    const int64_t n_kv;
    const int64_t rel_extent;
    const int layout;
    const int64_t n_seq;
    const int mask_kind;
    const ggml_type kv_type;
    const ggml_type rel_type;
    const ggml_type v_type; // V type when it differs from K, else kv_type

    std::string vars() override {
        return VARS_TO_STR11(d, n_head, n_head_kv, n_q, n_kv, rel_extent, layout, n_seq, mask_kind, kv_type, rel_type) +
            (v_type != kv_type ? ",v_type=" + std::string(ggml_type_name(v_type)) : "");
    }

    double max_nmse_err() override {
        if (kv_type == GGML_TYPE_F32 && rel_type == GGML_TYPE_F32) {
            return 2e-6;
        }
        // Metal accumulates the bf16 O in bfloat, so long bf16 bands sit just above 5e-4
        if (kv_type == GGML_TYPE_BF16) {
            return 1e-3;
        }
        return n_kv > 8192 ? 1e-3 : 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 4*n_head*n_q*n_kv*d;
    }

    test_flash_attn_ext_banded_pos(int64_t d, int64_t n_head, int64_t n_head_kv, int64_t n_q, int64_t n_kv, int64_t rel_extent,
            int layout, int64_t n_seq, int mask_kind, ggml_type kv_type, ggml_type rel_type, ggml_type v_type = GGML_TYPE_COUNT)
        : d(d), n_head(n_head), n_head_kv(n_head_kv), n_q(n_q), n_kv(n_kv), rel_extent(rel_extent),
          layout(layout), n_seq(n_seq), mask_kind(mask_kind), kv_type(kv_type), rel_type(rel_type),
          v_type(v_type == GGML_TYPE_COUNT ? kv_type : v_type) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, n_q, n_head, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, kv_type, d, n_kv, n_head_kv, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, v_type,  d, n_kv, n_head_kv, 1);
        ggml_tensor * r = ggml_new_tensor_4d(ctx, rel_type, rel_extent, n_head, n_q, 1);
        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_q, 1, 1);
        ggml_tensor * s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head, n_q);
        ggml_tensor * kp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv);
        ggml_tensor * qp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_q);
        ggml_set_name(q, "q");
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");
        ggml_set_name(r, "rel_logits");
        ggml_set_name(m, "m");
        ggml_set_name(s, "sinks");
        ggml_set_name(kp, "k_pos");
        ggml_set_name(qp, "q_pos");

        ggml_tensor * out = ggml_flash_attn_ext_banded(ctx, q, k, v, m, r, 1.0f/float(d), rel_extent);
        ggml_flash_attn_ext_set_sinks(out, s);
        ggml_flash_attn_ext_banded_set_pos(out, kp, qp);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");
        return out;
    }

    // cell -> (sequence, position), position -1 = empty; query -> (sequence, position)
    void layout_cells(std::vector<int32_t> & k_seq, std::vector<int32_t> & k_pos, std::vector<int32_t> & q_seq, std::vector<int32_t> & q_pos) const {
        k_seq.assign(n_kv, -1);
        k_pos.assign(n_kv, -1);
        q_seq.assign(n_q, 0);
        q_pos.assign(n_q, 0);
        if (layout == 1) {
            // cell j of sequence j % n_seq at position j / n_seq, the last n_q cells are the queries, every 7th cell empty
            for (int64_t j = 0; j < n_kv; ++j) {
                if (j % 7 != 3 || j >= n_kv - n_q) {
                    k_seq[j] = int32_t(j % n_seq);
                    k_pos[j] = int32_t(j / n_seq);
                }
            }
            for (int64_t i = 0; i < n_q; ++i) {
                const int64_t j = n_kv - n_q + i;
                q_seq[i] = int32_t(j % n_seq);
                q_pos[i] = int32_t(j / n_seq);
            }
        } else {
            // one sequence of n_total positions in a ring of n_kv cells: cell p % n_kv holds position p, the queries are the last n_q
            const int64_t n_total = 3*n_kv + n_kv/3 + 1;
            for (int64_t p = 0; p < n_total; ++p) {
                k_seq[p % n_kv] = 0;
                k_pos[p % n_kv] = int32_t(p);
            }
            k_seq[(n_total + 5) % n_kv] = -1; // an empty cell outside the queries
            k_pos[(n_total + 5) % n_kv] = -1;
            for (int64_t i = 0; i < n_q; ++i) {
                q_pos[i] = int32_t(n_total - n_q + i);
            }
        }
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::vector<int32_t> k_seq, k_pos, q_seq, q_pos;
        layout_cells(k_seq, k_pos, q_seq, q_pos);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                std::vector<ggml_fp16_t> data(n_q*n_kv);
                for (int64_t iq = 0; iq < n_q; ++iq) {
                    for (int64_t ik = 0; ik < n_kv; ++ik) {
                        const int64_t dist = int64_t(q_pos[iq]) - k_pos[ik];
                        const bool visible = k_pos[ik] >= 0 && k_seq[ik] == q_seq[iq] && dist >= 0 &&
                            (mask_kind != 2 || dist < rel_extent);
                        data[iq*n_kv + ik] = ggml_fp32_to_fp16(visible ? 0.0f : -INFINITY);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(data[0]));
            } else if (strcmp(t->name, "k_pos") == 0) {
                ggml_backend_tensor_set(t, k_pos.data(), 0, k_pos.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "q_pos") == 0) {
                ggml_backend_tensor_set(t, q_pos.data(), 0, q_pos.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "rel_logits") == 0) {
                init_tensor_uniform(t, -1.0f, 1.0f);
            } else if (strcmp(t->name, "sinks") == 0) {
                init_tensor_uniform(t, -4.0f, 4.0f);
            } else {
                init_tensor_uniform(t, -0.25f, 0.25f);
            }
        }
    }
};

// Verify a single three-query batch against a cache with unrelated cells.
struct test_flash_attn_verify6_list : public test_flash_attn_ext {
    const int layout;

    test_flash_attn_verify6_list(int64_t cells, int layout)
        : test_flash_attn_ext(256, 256, 4, {6, 1}, cells, 3, true, false, 0, 0, GGML_PREC_F32,
                              GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false), layout(layout) {}

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",verify6_list=" + std::to_string(layout);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        ggml_tensor * m = ggml_get_tensor(ctx, "m");
        GGML_ASSERT(m && m->ne[0] == kv && m->ne[1] == 3 && ggml_is_contiguous(m));
        std::vector<ggml_fp16_t> data(3*kv, ggml_fp32_to_fp16(-INFINITY));
        for (int j = 0; j < 3; ++j) {
            for (int64_t p = 0; p < kv; ++p) {
                const bool keep = layout == 0 ? p < 597 + j :
                                  layout == 1 ? p < 29 || (p >= kv - 597 && p < kv - 2 + j) :
                                  layout == 2 ? p == 33*j + 15 : p < kv - 2 + j;
                if (keep) {
                    data[j*kv + p] = ggml_fp32_to_fp16(0.0f);
                }
            }
        }
        ggml_backend_tensor_set(m, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
    }
};

// large Q values, so the online softmax has to rescale the partial results
struct test_flash_attn_ext_large_logits : public test_flash_attn_ext {
    static constexpr int q_range = 20;

    using test_flash_attn_ext::test_flash_attn_ext;

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",q_range=" + std::to_string(q_range);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "q"), -(float) q_range, (float) q_range);
    }
};

enum test_fa_mask_pattern {
    TEST_FA_MASK_SWA,
    TEST_FA_MASK_PAD,
    TEST_FA_MASK_BLOCKS,
};

struct test_flash_attn_ext_masked_kv : public test_flash_attn_ext {
    const test_fa_mask_pattern pattern;
    const int64_t n_live; // SWA: window size, PAD: live KV length, BLOCKS: block size

    test_flash_attn_ext_masked_kv(test_fa_mask_pattern pattern, int64_t n_live, int64_t hs, int64_t nh, std::array<int64_t, 2> nr23,
                                  int64_t kv, int64_t nb, ggml_type type_KV)
        : test_flash_attn_ext(hs, hs, nh, nr23, kv, nb, true, false, 0.0f, 0.0f, GGML_PREC_F32, type_KV, type_KV),
          pattern(pattern), n_live(n_live) {}

    std::string vars() override {
        static const char * names[] = {"swa", "pad", "blocks"};
        return test_flash_attn_ext::vars() + ",masked_kv=" + names[pattern] + ",n_live=" + std::to_string(n_live);
    }

    bool visible(int64_t k, int64_t q) const {
        switch (pattern) {
            case TEST_FA_MASK_SWA:
                {
                    const int64_t pos = kv - nb + q;
                    return k <= pos && k > pos - n_live;
                }
            case TEST_FA_MASK_PAD:
                return k < n_live - nb + q + 1;
            case TEST_FA_MASK_BLOCKS:
                {
                    const int64_t pos    = kv - nb + q;
                    const int64_t stride = std::max<int64_t>(3, kv/2048);
                    return k <= pos && ((k / n_live) % stride == 0 || k / n_live == pos / n_live);
                }
        }
        return true;
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);

        ggml_tensor * m = ggml_get_tensor(ctx, "m");
        std::vector<ggml_fp16_t> data(ggml_nelements(m));
        for (int64_t i3 = 0; i3 < m->ne[3]; ++i3) {
            for (int64_t i1 = 0; i1 < m->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < m->ne[0]; ++i0) {
                    const float bias = 0.125f*((i0 + 3*i1 + 7*i3) % 17 - 8);
                    data[(i3*m->ne[1] + i1)*m->ne[0] + i0] = ggml_fp32_to_fp16(visible(i0, i1) ? bias : -INFINITY);
                }
            }
        }
        ggml_backend_tensor_set(m, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
    }
};

// mask with 2 heads and 2 batches, broadcast over the Q heads and batches
struct test_flash_attn_ext_mask_bcast : public test_flash_attn_ext {
    using test_flash_attn_ext::test_flash_attn_ext;

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",mask_ne23=[2,2]";
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * ref = test_flash_attn_ext::build_graph(ctx);
        ggml_set_name(ref, "ref");

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 2, 2);
        ggml_set_name(m, "m");

        ggml_tensor * out = ggml_flash_attn_ext(ctx, ref->src[0], ref->src[1], ref->src[2], m, 1.0f/sqrtf(hsk), max_bias, logit_softcap);
        ggml_flash_attn_ext_set_sinks(out, ref->src[4]);
        ggml_prec_set_acc(out, prec);
        ggml_set_name(out, "out");

        return out;
    }
};

// one mask (ne[3] == 1) shared by every Q sequence, viewed as slice 0 of a tensor whose other slices are +inf,
// so a sequence that reads its mask past slice 0 skips every key and the result differs
struct test_flash_attn_ext_mask_shared : public test_flash_attn_ext {
    using test_flash_attn_ext::test_flash_attn_ext;

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",mask_shared";
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * ref = test_flash_attn_ext::build_graph(ctx);
        ggml_set_name(ref, "ref");

        ggml_tensor * mb = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, nr23[1]);
        ggml_set_name(mb, "mb");

        ggml_tensor * m = ggml_view_4d(ctx, mb, kv, nb, 1, 1, mb->nb[1], mb->nb[2], mb->nb[3], 0);

        ggml_tensor * out = ggml_flash_attn_ext(ctx, ref->src[0], ref->src[1], ref->src[2], m, 1.0f/sqrtf(hsk), max_bias, logit_softcap);
        ggml_prec_set_acc(out, prec);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);

        ggml_tensor * mb = ggml_get_tensor(ctx, "mb");
        std::vector<ggml_fp16_t> data(ggml_nelements(mb), ggml_fp32_to_fp16(INFINITY));
        for (int64_t i = 0; i < mb->ne[0]*mb->ne[1]; ++i) {
            data[i] = ggml_fp32_to_fp16(0.0f);
        }
        ggml_backend_tensor_set(mb, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
    }
};

// GGML_OP_FLASH_ATTN_EXT with kv_rows: each q slice attends to its own list of K/V cache rows
struct test_flash_attn_ext_kv_rows : public test_case {
    const int64_t hs;
    const int64_t nh;       // K/V heads
    const int64_t gqa;
    const int64_t n_cells;  // rows of the K/V cache
    const int64_t kv;       // list length per slice
    const int64_t nb;       // queries per slice
    const int64_t n_slices;
    const ggml_type type_KV;
    const bool empty_slice;
    const bool v_is_view_of_k;
    const bool widening;    // query j of a slice sees only the first (j+1)/nb of its list
    const int64_t run;      // > 0: the lists are made of runs of this many consecutive cells, 0: single random cells

    std::vector<int32_t> rows;

    std::string vars() override {
        return VARS_TO_STR12(hs, nh, gqa, n_cells, kv, nb, n_slices, type_KV, empty_slice, v_is_view_of_k, widening, run);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // Q and P may be converted to FP8 (Vulkan fp8 flash attention)
        if (type_KV == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return 5e-3;
        }
        return max_nmse_err();
    }

    test_flash_attn_ext_kv_rows(int64_t hs = 256, int64_t nh = 2, int64_t gqa = 8, int64_t n_cells = 2048, int64_t kv = 512,
                                int64_t nb = 8, int64_t n_slices = 4, ggml_type type_KV = GGML_TYPE_F16, bool empty_slice = false, bool v_is_view_of_k = false,
                                bool widening = false, int64_t run = 0)
        : hs(hs), nh(nh), gqa(gqa), n_cells(n_cells), kv(kv), nb(nb), n_slices(n_slices), type_KV(type_KV), empty_slice(empty_slice), v_is_view_of_k(v_is_view_of_k),
          widening(widening), run(run) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nb, nh*gqa, n_slices);
        ggml_set_name(q, "q");

        // cache layout [hs, nh, n_cells], shared by all slices
        ggml_tensor * k0 = ggml_new_tensor_3d(ctx, type_KV, hs, nh, n_cells);
        ggml_set_name(k0, "k0");

        ggml_tensor * v0 = v_is_view_of_k ? k0 : ggml_new_tensor_3d(ctx, type_KV, hs, nh, n_cells);
        if (!v_is_view_of_k) {
            ggml_set_name(v0, "v0");
        }

        ggml_tensor * k = ggml_permute(ctx, k0, 0, 2, 1, 3);
        ggml_tensor * v = ggml_permute(ctx, v0, 0, 2, 1, 3);

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, n_slices);
        ggml_set_name(m, "m");

        ggml_tensor * r = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kv, n_slices);
        ggml_set_name(r, "r");

        ggml_tensor * out = ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, 1.0f/sqrtf(hs), 0.0f, 0.0f);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 gen(0x6B76);

        // per slice: distinct random cells, the tail of the list is padding
        rows.assign(kv*n_slices, -1);
        std::vector<int32_t> order(n_cells);
        for (int64_t s = 0; s < n_slices - empty_slice; ++s) {
            for (int64_t i = 0; i < n_cells; ++i) {
                order[i] = i;
            }
            if (run > 0) {
                std::vector<int32_t> starts(n_cells/run);
                for (size_t i = 0; i < starts.size(); ++i) {
                    starts[i] = i;
                }
                std::shuffle(starts.begin(), starts.end(), gen);
                for (int64_t i = 0; i < (int64_t) starts.size()*run; ++i) {
                    order[i] = starts[i/run]*run + i%run;
                }
            } else {
                std::shuffle(order.begin(), order.end(), gen);
            }
            const int64_t n_used = std::min<int64_t>(n_cells, kv - (s*37) % std::max<int64_t>(1, kv/2));
            for (int64_t i = 0; i < n_used; ++i) {
                rows[s*kv + i] = order[i];
            }
        }

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->view_src) {
                continue;
            }
            if (strcmp(t->name, "r") == 0) {
                ggml_backend_tensor_set(t, rows.data(), 0, rows.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "m") == 0) {
                std::vector<float> f(ggml_nelements(t));
                std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
                for (int64_t s = 0; s < n_slices; ++s) {
                    for (int64_t j = 0; j < nb; ++j) {
                        for (int64_t i = 0; i < kv; ++i) {
                            const bool pad = rows[s*kv + i] < 0;
                            const bool drop = (i + 3*j + 5*s) % 11 == 0 || (widening && i >= kv*(j + 1)/nb);
                            f[(s*nb + j)*kv + i] = pad || drop ? -INFINITY : dis(gen);
                        }
                    }
                }
                std::vector<ggml_fp16_t> h(f.size());
                ggml_fp32_to_fp16_row(f.data(), h.data(), f.size());
                ggml_backend_tensor_set(t, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// lists as a cache makes them: runs of cells in order, some of them broken up
struct test_flash_attn_ext_kv_rows_runs : public test_flash_attn_ext_kv_rows {
    using test_flash_attn_ext_kv_rows::test_flash_attn_ext_kv_rows;

    std::string vars() override {
        return test_flash_attn_ext_kv_rows::vars() + ",runs=1";
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext_kv_rows::initialize_tensors(ctx);
        for (int64_t s = 0; s < n_slices; ++s) {
            for (int64_t i = 0; i < kv; ++i) {
                int32_t & row = rows[s*kv + i];
                row = row < 0 ? -1 : int32_t((i + i/300*5 + s*70) % n_cells);
            }
            std::swap(rows[s*kv + 20], rows[s*kv + 21]);
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "r"), rows.data(), 0, rows.size()*sizeof(int32_t));
    }
};

// chats of very different length in one cache: the lists of all are padded to the longest one
struct test_flash_attn_ext_kv_rows_uneven : public test_flash_attn_ext_kv_rows {
    const bool shifted; // the first cells of the long chat are gone and later cells wrapped into the holes

    std::string vars() override {
        return test_flash_attn_ext_kv_rows::vars() + ",uneven=1," + VARS_TO_STR1(shifted);
    }

    test_flash_attn_ext_kv_rows_uneven(int64_t hs, int64_t nh, int64_t gqa, int64_t kv, int64_t nb, int64_t n_slices, ggml_type type_KV, bool shifted)
        : test_flash_attn_ext_kv_rows(hs, nh, gqa, kv, kv, nb, n_slices, type_KV), shifted(shifted) {}

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext_kv_rows::initialize_tensors(ctx);

        std::vector<ggml_fp16_t> mask(kv*nb*n_slices, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t s = 0; s < n_slices; ++s) {
            // slice 1 has every cell, the others a few
            const int64_t n = s == 1 ? kv : 40 + 30*s;
            for (int64_t i = 0; i < kv; ++i) {
                rows[s*kv + i] = i < n ? int32_t(shifted ? (i + (i/200)*7 + kv/3 + s*11) % kv : (i + s*50) % kv) : -1;
                for (int64_t j = 0; j < nb && i < n; ++j) {
                    mask[(s*nb + j)*kv + i] = ggml_fp32_to_fp16((i + j + s) % 13 == 0 ? -INFINITY : 0.0f);
                }
            }
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "r"), rows.data(), 0, rows.size()*sizeof(int32_t));
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "m"), mask.data(), 0, mask.size()*sizeof(ggml_fp16_t));
    }
};

// GGML_OP_FLASH_ATTN_EXT with the sparse hint (n_kv_max) and a top-k like mask, sized for the chunked mask compaction of the
// CUDA backend (mask->ne[0] >= 4096 cells, 256 cells per chunk up to 64k cells). The compaction lists per query tile (ncols1 =
// 1 for up to 4 queries, else 8) the cells any query of the tile sees; the list holds min(kv, ncols1*n_kv_max) cells. Every
// mask row holds at most n_kv_max finite cells (the ggml_flash_attn_ext_set_n_kv_max contract: the HIP sparse tile kernel
// lists each query on its own, n_kv_max cells). The mask fills most lists to the most cells that bound allows (capacity for
// ncols1 1), the causal tail (highest cells, written last) carries most of the softmax mass: a compaction that lists masked
// cells as visible overflows the list and drops the tail. Cells masked for every query hold
// large K/V values, so a kernel that reads one without its -inf mask changes the output.
// misaligned: the mask is a view whose sequence stride (nb[2], nb[3]) is not a multiple of 16 bytes, which takes the scalar
// (non-int4) compaction kernels. The data and the row stride stay 16-byte aligned (with ne[2] = ne[3] = 1 that stride is
// never stepped), so the flash attention kernels, which load the mask rows with vector loads, see a valid layout.
struct test_flash_attn_ext_sparse_compact : public test_case {
    const int64_t hs;
    const int64_t gqa;
    const int64_t kv;
    const int64_t nb;       // queries
    const int64_t n_kv_max; // sparse hint per query
    const bool misaligned;

    static constexpr int64_t n_tail = 32; // causal tail cells per query

    std::string vars() override {
        return VARS_TO_STR6(hs, gqa, kv, nb, n_kv_max, misaligned) + ",mask=topk_compact";
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_flash_attn_ext_sparse_compact(int64_t hs = 256, int64_t gqa = 8, int64_t kv = 4096, int64_t nb = 64, int64_t n_kv_max = 256,
                                       bool misaligned = false)
        : hs(hs), gqa(gqa), kv(kv), nb(nb), n_kv_max(n_kv_max), misaligned(misaligned) {
        GGML_ASSERT(kv >= nb + n_tail + 1024);
        GGML_ASSERT(n_kv_max > n_tail);
    }

    // cells never visible to any query: 8-cell blocks, so the int4 loads of the compaction see whole -inf groups
    bool always_masked(int64_t c) const {
        return c < kv - nb - n_tail && (c/8) % 7 == 3;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nb, gqa, 1);
        ggml_set_name(q, "q");
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hs, kv, 1, 1);
        ggml_set_name(k, "k");
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hs, kv, 1, 1);
        ggml_set_name(v, "v");

        ggml_tensor * m = nullptr;
        if (misaligned) {
            // aligned data and rows (nb[1] = kv*2 bytes, a multiple of 16), sequence stride one half past the rows
            ggml_tensor * m0 = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, kv*nb + 8);
            ggml_set_name(m0, "m0");
            m = ggml_view_4d(ctx, m0, kv, nb, 1, 1, kv*sizeof(ggml_fp16_t), (kv*nb + 1)*sizeof(ggml_fp16_t),
                             (kv*nb + 1)*sizeof(ggml_fp16_t), 0);
        } else {
            m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, 1);
        }
        ggml_set_name(m, "m");

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf(hs), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(out, n_kv_max);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");

        return out;
    }

    std::vector<float> make_mask() const {
        std::mt19937 gen(uint32_t(0xC0A7 + 131*kv + 7*nb + n_kv_max));
        std::uniform_real_distribution<float> dis(-1.0f, 0.5f);

        // query i sits at cell kv - nb + i and sees the n_tail cells up to it
        const int64_t scatter_end = kv - nb - n_tail;
        std::vector<int32_t> cand;
        for (int64_t c = 0; c < scatter_end; ++c) {
            if (!always_masked(c)) {
                cand.push_back(int32_t(c));
            }
        }

        const int64_t ncols1 = nb <= 4 ? 1 : 8;
        const int64_t cap    = std::min(kv, ncols1*n_kv_max);
        const int64_t n_list = (nb + ncols1 - 1)/ncols1;

        std::vector<float> f(kv*nb, -INFINITY);
        std::vector<uint8_t> in_list(kv);
        for (int64_t l = 0; l < n_list; ++l) {
            const int64_t q0 = l*ncols1;
            const int64_t q1 = std::min(nb, q0 + ncols1);
            std::fill(in_list.begin(), in_list.end(), 0);
            int64_t n_union = 0;
            for (int64_t i = q0; i < q1; ++i) {
                const int64_t pos = kv - nb + i;
                for (int64_t c = pos - n_tail + 1; c <= pos; ++c) {
                    f[i*kv + c] = 4.0f + 0.03125f*(pos - c); // the tail dominates the softmax
                    n_union += !in_list[c];
                    in_list[c] = 1;
                }
            }
            // every row sees its n_tail cells plus at most room scattered cells, so no row has more than n_kv_max finite cells
            const int64_t room = n_kv_max - n_tail;
            std::vector<int64_t> room_left(q1 - q0, room);
            // every 5th list sees only its tail (empty chunks), the others are filled to the most cells the rows allow
            // (capacity for ncols1 1) minus 0..3 cells
            const int64_t target = l % 5 == 4 ? n_union : std::min(cap, n_union + (q1 - q0)*room) - l % 4;
            GGML_ASSERT(target - n_union <= int64_t(cand.size()));
            std::shuffle(cand.begin(), cand.end(), gen);
            for (int64_t j = 0; j < target - n_union; ++j) {
                int64_t i = int64_t(gen() % uint32_t(q1 - q0)); // each scattered cell is seen by one query
                while (room_left[i] == 0) {
                    i = (i + 1) % (q1 - q0);
                }
                room_left[i]--;
                f[(q0 + i)*kv + cand[j]] = dis(gen);
            }
        }
        return f;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m0") == 0) {
                std::vector<ggml_fp16_t> h(ggml_nelements(t), ggml_fp32_to_fp16(-INFINITY));
                ggml_backend_tensor_set(t, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
            } else if (strcmp(t->name, "m") == 0) {
                const std::vector<float> f = make_mask();
                std::vector<ggml_fp16_t> h(f.size());
                ggml_fp32_to_fp16_row(f.data(), h.data(), f.size());
                ggml_backend_tensor_set(t, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
            } else if (strcmp(t->name, "k") == 0 || strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t);
                const float big = strcmp(t->name, "k") == 0 ? 4.0f : 512.0f;
                std::vector<ggml_fp16_t> row(hs);
                for (int64_t c = 0; c < kv; ++c) {
                    if (!always_masked(c)) {
                        continue;
                    }
                    for (int64_t d = 0; d < hs; ++d) {
                        row[d] = ggml_fp32_to_fp16((d + c) % 2 ? big : -big);
                    }
                    ggml_backend_tensor_set(t, row.data(), c*t->nb[1], hs*sizeof(ggml_fp16_t));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_FLASH_ATTN_EXT with an indexed bias: mask[key, query] += bias[bias_idxs[key, query], head, query]
struct test_flash_attn_ext_bias_indexed : public test_case {
    const int64_t hs;
    const int64_t nh;       // K/V heads
    const int64_t gqa;
    const int64_t kv;       // mask columns
    const int64_t nb;       // queries per stream
    const int64_t n_stream;
    const int64_t n_bins;
    const bool kv_rows;     // all streams read one K/V cache of 2*kv rows through kv_rows
    const bool sinks;
    const ggml_type type_KV;
    const float logit_softcap;
    const bool mask_row;    // query 0 of each stream sees no key
    const bool causal;      // prefix of 0 per query, -inf after, distance bins
    const int64_t n_kv_max; // sparse hint
    const bool idle;        // no query sees the middle half of the cells (chats that do not write)

    std::vector<int32_t> rows;
    std::vector<int64_t> visible;

    std::string vars() override {
        return VARS_TO_STR14(hs, nh, gqa, kv, nb, n_stream, n_bins, kv_rows, sinks, type_KV, logit_softcap, mask_row, causal, n_kv_max) + (idle ? ",idle=1" : "");
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_flash_attn_ext_bias_indexed(int64_t hs = 128, int64_t nh = 2, int64_t gqa = 3, int64_t kv = 768, int64_t nb = 7, int64_t n_stream = 2,
                                     int64_t n_bins = 17, bool kv_rows = false, bool sinks = true, ggml_type type_KV = GGML_TYPE_F16,
                                     float logit_softcap = 0.0f, bool mask_row = false, bool causal = false, int64_t n_kv_max = 0, bool idle = false)
        : hs(hs), nh(nh), gqa(gqa), kv(kv), nb(nb), n_stream(n_stream), n_bins(n_bins), kv_rows(kv_rows), sinks(sinks), type_KV(type_KV),
          logit_softcap(logit_softcap), mask_row(mask_row), causal(causal), n_kv_max(n_kv_max), idle(idle) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nb, nh*gqa, n_stream);
        ggml_set_name(q, "q");

        ggml_tensor * k = ggml_new_tensor_4d(ctx, type_KV, hs, kv_rows ? 2*kv : kv, nh, kv_rows ? 1 : n_stream);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, type_KV, hs, kv_rows ? 2*kv : kv, nh, kv_rows ? 1 : n_stream);
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, n_stream);
        ggml_set_name(m, "m");

        ggml_tensor * r = nullptr;
        if (kv_rows) {
            r = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kv, n_stream);
            ggml_set_name(r, "r");
        }

        ggml_tensor * bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_bins, nh*gqa, nb*n_stream);
        ggml_set_name(bias, "bias");

        ggml_tensor * bias_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kv, nb*n_stream);
        ggml_set_name(bias_idxs, "bias_idxs");

        ggml_tensor * out = ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, 1.0f/sqrtf(hs), 0.0f, logit_softcap);
        if (sinks) {
            ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh*gqa);
            ggml_set_name(s, "s");
            ggml_flash_attn_ext_set_sinks(out, s);
        }
        ggml_flash_attn_ext_set_bias(out, bias, bias_idxs);
        ggml_flash_attn_ext_set_n_kv_max(out, n_kv_max);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 gen(0x1B1A);

        // distinct random cells per stream, some of them padding
        rows.assign(kv*n_stream, -1);
        if (kv_rows) {
            std::vector<int32_t> order(2*kv);
            for (int64_t s = 0; s < n_stream; ++s) {
                for (int64_t i = 0; i < 2*kv; ++i) {
                    order[i] = i;
                }
                std::shuffle(order.begin(), order.end(), gen);
                for (int64_t i = 0; i < kv; ++i) {
                    rows[s*kv + i] = i % 19 == 7 ? -1 : order[i];
                }
            }
        }

        visible.assign(nb*n_stream, kv);
        if (causal) {
            for (int64_t s = 0; s < n_stream; ++s) {
                for (int64_t j = 0; j < nb; ++j) {
                    visible[s*nb + j] = kv/2 + (j + 1)*(kv/2)/nb - 37*s;
                }
            }
        }

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "r") == 0) {
                ggml_backend_tensor_set(t, rows.data(), 0, rows.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "m") == 0 && n_kv_max > 0) {
                init_tensor_kq_mask_sparse(t, n_kv_max);
            } else if (strcmp(t->name, "m") == 0) {
                std::vector<float> f(ggml_nelements(t));
                std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
                for (int64_t s = 0; s < n_stream; ++s) {
                    for (int64_t j = 0; j < nb; ++j) {
                        for (int64_t i = 0; i < kv; ++i) {
                            const bool masked = (kv_rows && rows[s*kv + i] < 0) || (mask_row && j == 0) || (idle && i >= kv/4 && i < 3*kv/4);
                            if (causal) {
                                f[(s*nb + j)*kv + i] = masked || i >= visible[s*nb + j] ? -INFINITY : 0.0f;
                                continue;
                            }
                            const bool drop = (i + 3*j + 5*s) % 11 == 0;
                            f[(s*nb + j)*kv + i] = masked || drop ? -INFINITY : dis(gen);
                        }
                    }
                }
                std::vector<ggml_fp16_t> h(f.size());
                ggml_fp32_to_fp16_row(f.data(), h.data(), f.size());
                ggml_backend_tensor_set(t, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
            } else if (strcmp(t->name, "bias_idxs") == 0) {
                std::vector<int32_t> idx(ggml_nelements(t));
                std::uniform_int_distribution<int32_t> dis(0, n_bins - 1);
                for (auto & i : idx) {
                    i = dis(gen);
                }
                if (causal) {
                    for (int64_t q = 0; q < nb*n_stream; ++q) {
                        for (int64_t i = 0; i < kv; ++i) {
                            const int64_t dist = visible[q] - 1 - i;
                            idx[q*kv + i] = dist < 0 ? n_bins - 1 : (int32_t) std::min<int64_t>(dist, n_bins - 1);
                        }
                    }
                }
                ggml_backend_tensor_set(t, idx.data(), 0, idx.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "bias") == 0) {
                init_tensor_uniform(t, -4.0f, 4.0f);
            } else if (strcmp(t->name, "s") == 0) {
                init_tensor_uniform(t, -10.0f, 10.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_LIGHTNING_INDEXER
struct test_lightning_indexer : public test_case {
    const int64_t hsk; // indexer K head size
    const int64_t nh; // num indexer heads
    const int64_t kv; // kv size
    const int64_t nb; // batch size
    const int64_t ns; // num streams
    const int64_t nm; // ne[3] of mask

    const ggml_type type_K;
    const int pad;
    const bool range_mask; // I32 [2, nb] [lo, hi) mask instead of the dense F16 [kv, nb] mask

    std::string vars() override {
        return VARS_TO_STR7(hsk, nh, kv, nb, ns, nm, type_K) + (pad ? ",pad=" + std::to_string(pad) : "") + (range_mask ? ",range_mask=1" : "");
    }

    double max_nmse_err() override {
        return 1e-6;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        if (nb >= 8 && pad % 8 == 0 && strcmp(ggml_backend_reg_name(reg), "SYCL") == 0) {
            // BF16 XMX rounds both operands before the F32 accumulation.
            const int type_bit = type_K == GGML_TYPE_F32 ? 1 : type_K == GGML_TYPE_F16 ? 2 : type_K == GGML_TYPE_BF16 ? 4 : 0;
            const char * enabled   = std::getenv("GGML_SYCL_LIGHTNING_INDEXER");
            const char * precision = std::getenv("GGML_SYCL_DYNAMIC_PRECISION");
            const char * types     = std::getenv("GGML_SYCL_LIGHTNING_INDEXER_XMX_TYPES");
            const char * shapes    = std::getenv("GGML_SYCL_LIGHTNING_INDEXER_XMX_SHAPES");
            static const std::regex bf16("BF16", std::regex::icase);
            if (enabled && std::atoi(enabled) && precision && std::regex_match(precision, bf16) &&
                    ((types ? std::atoi(types) : 7) & type_bit) && (!shapes || (std::atoi(shapes) & (64 | 128)))) {
                return 1e-5;
            }
        }
        return test_case::max_nmse_err(backend);
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return ((2 * hsk + 2) * nh + 1) * kv * nb * ns;
    }

    test_lightning_indexer(int64_t hsk = 128, int64_t nh = 64, int64_t kv = 256, int64_t nb = 128, int64_t ns = 1, int64_t nm = 1, ggml_type type_K = GGML_TYPE_F16, int pad = 0,
            bool range_mask = false)
        : hsk(hsk), nh(nh), kv(kv), nb(nb), ns(ns), nm(nm), type_K(type_K), pad(pad), range_mask(range_mask) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hsk + pad, nh, nb, ns);
        ggml_set_param(q);
        if (pad) {
            ggml_set_name(q, "q_base");
            q = ggml_view_4d(ctx, q, hsk, nh, nb, ns, q->nb[1], q->nb[2], q->nb[3], pad * sizeof(float));
        }
        ggml_set_name(q, "q");

        ggml_tensor * k = ggml_new_tensor_4d(ctx, type_K, hsk + pad, 1, kv, ns);
        ggml_set_param(k);
        if (pad) {
            ggml_set_name(k, "k_base");
            k = ggml_view_4d(ctx, k, hsk, 1, kv, ns, k->nb[1], k->nb[2], k->nb[3], pad * ggml_type_size(type_K));
        }
        ggml_set_name(k, "k");

        ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nh, nb, 1, ns);
        ggml_set_param(w);
        ggml_set_name(w, "w");

        ggml_tensor * m = range_mask
            ? ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, nb, 1, nm)
            : ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, nm);
        ggml_set_param(m);
        ggml_set_name(m, "m");

        ggml_tensor * out = ggml_lightning_indexer(ctx, q, k, w, m);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                if (range_mask) {
                    std::vector<int32_t> rng(2 * nb * nm);
                    for (int64_t s = 0; s < nm; ++s) {
                        for (int64_t b = 0; b < nb; ++b) {
                            const int32_t lo = (int32_t) (((b * 7 + s * 13) % std::max<int64_t>(1, kv + 1)));
                            const int32_t hi = (int32_t) std::min<int64_t>(kv, lo + ((b * 11 + s * 5) % std::max<int64_t>(1, kv + 1)));
                            rng[2 * (s * nb + b) + 0] = lo;
                            rng[2 * (s * nb + b) + 1] = hi;
                        }
                    }
                    ggml_backend_tensor_set(t, rng.data(), 0, rng.size() * sizeof(int32_t));
                } else {
                    init_tensor_kq_mask(t);
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_TOP_K_MASK
struct test_top_k_mask : public test_case {
    const ggml_type type;
    const int64_t n_kv;
    const int64_t n_blk;   // 0: no blocks, a pick is a cell
    const int64_t n_pick;  // number of blocks, ignored without blocks
    const int64_t n_top;
    const int64_t n_extra; // 0: no extra cells
    const bool    score;   // false: every pick is live
    const int64_t nb;      // rows per stream
    const int64_t nh;      // rows of top_k per mask row, broadcast over ne2
    const int64_t ns;      // streams
    const bool    real;    // blocks of consecutive cells, live picks, as in a real cache
    const bool    bcast;   // one mask row for all rows and streams

    std::string vars() override {
        return VARS_TO_STR12(type, n_kv, n_blk, n_pick, n_top, n_extra, score, nb, nh, ns, real, bcast);
    }

    // the result is a copy of the mask or -inf, the harness checks the -inf pattern, the finite values must match exactly
    double max_err() override {
        return 0.0;
    }

    double err(const float * a, const float * b, size_t n) override {
        double result = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (std::isfinite(a[i]) && std::isfinite(b[i])) {
                result = std::max(result, (double) fabsf(a[i] - b[i]));
            }
        }
        return result;
    }

    size_t op_size(ggml_tensor * t) override {
        const size_t ts = ggml_type_size(type);
        const size_t nc = std::max<int64_t>(n_blk, 1);
        return ggml_nbytes(t) + nb*nh*ns*(n_top*(sizeof(int32_t) + (score ? sizeof(float) : 0) + nc*(sizeof(int32_t) + 2*ts)) + n_extra*(sizeof(int32_t) + 2*ts));
    }

    test_top_k_mask(ggml_type type = GGML_TYPE_F16, int64_t n_kv = 256, int64_t n_blk = 4, int64_t n_pick = 64,
            int64_t n_top = 16, int64_t n_extra = 3, bool score = true, int64_t nb = 32, int64_t nh = 1, int64_t ns = 1, bool real = false,
            bool bcast = false)
        : type(type), n_kv(n_kv), n_blk(n_blk), n_pick(n_blk ? n_pick : n_kv), n_top(n_top), n_extra(n_extra), score(score),
          nb(nb), nh(nh), ns(ns), real(real), bcast(bcast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * m = bcast ? ggml_new_tensor_1d(ctx, type, n_kv) : ggml_new_tensor_4d(ctx, type, n_kv, nb, 1, ns);
        ggml_set_name(m, "m");

        ggml_tensor * top_k = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_top, nb, nh, ns);
        ggml_set_name(top_k, "top_k");

        ggml_tensor * s = nullptr;
        if (score) {
            s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_pick, nb, nh, ns);
            ggml_set_name(s, "score");
        }

        ggml_tensor * blocks = nullptr;
        if (n_blk > 0) {
            blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_blk, n_pick);
            ggml_set_name(blocks, "blocks");
        }

        ggml_tensor * extra = nullptr;
        if (n_extra > 0) {
            extra = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_extra, nb, nh, ns);
            ggml_set_name(extra, "extra");
        }

        ggml_tensor * out = ggml_top_k_mask(ctx, m, top_k, s, blocks, extra);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 gen(0x4B50);

        // cells and picks sometimes fall out of range, the op skips them
        auto init_cells = [&](ggml_tensor * t) {
            std::vector<int32_t> data(ggml_nelements(t));
            if (real) {
                // block p holds cells p*n_blk..p*n_blk + n_blk - 1, the extra cells are the last cells
                const bool is_blocks = strcmp(t->name, "blocks") == 0;
                for (int64_t i = 0; i < (int64_t) data.size(); ++i) {
                    const int64_t c = is_blocks ? i : n_kv - 1 - i % t->ne[0];
                    data[i] = c < n_kv ? (int32_t) c : (int32_t) n_kv;
                }
            } else {
                std::uniform_int_distribution<int32_t> cell(0, n_kv - 1);
                for (auto & c : data) {
                    const uint32_t r = gen() % 16;
                    c = r == 0 ? (int32_t) n_kv : r == 1 ? -1 : cell(gen);
                }
            }
            ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
        };

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                if (type == GGML_TYPE_F16) {
                    init_tensor_kq_mask(t);
                } else {
                    std::vector<float> data(ggml_nelements(t));
                    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
                    for (auto & v : data) {
                        v = gen() % 4 == 0 ? -INFINITY : dis(gen);
                    }
                    ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
                }
            } else if (strcmp(t->name, "score") == 0) {
                // -inf marks the picks a row cannot see
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
                for (auto & v : data) {
                    v = !real && gen() % 4 == 0 ? -INFINITY : dis(gen);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else if (strcmp(t->name, "top_k") == 0) {
                std::vector<int32_t> data(ggml_nelements(t));
                std::vector<int32_t> order(n_pick);
                for (int64_t r = 0; r < ggml_nrows(t); ++r) {
                    for (int64_t i = 0; i < n_pick; ++i) {
                        order[i] = i;
                    }
                    std::shuffle(order.begin(), order.end(), gen);
                    for (int64_t j = 0; j < n_top; ++j) {
                        const bool out = !real && j == 0 && r % 5 == 0;
                        data[r*n_top + j] = out ? (r % 2 ? -1 : (int32_t) n_pick) : order[j % n_pick];
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "blocks") == 0 || strcmp(t->name, "extra") == 0) {
                init_cells(t);
            } else {
                // the harness sentinels and the output, the callback checks the sentinels for NaN
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_CUSTOM: the internal op "ggml_internal_top_k_rows" (qwen4exp QSA), the inputs of test_top_k_mask,
// the result is a list of cells per group of n_group rows or the mask of each row over its group's list
struct test_top_k_rows : public test_top_k_mask {
    // lives in attention.cpp, also when its output op belongs to another group
    test_group group(ggml_tensor *) override { return TEST_GROUP_ATTENTION; }

    const ggml_type type_res;
    const int64_t   n_pad;
    const int64_t   n_group;

    std::string vars() override {
        return VARS_TO_STR11(type_res, n_kv, n_blk, n_pick, n_top, n_extra, score, nb, ns, n_pad, n_group);
    }

    test_top_k_rows(ggml_type type_res = GGML_TYPE_I32, int64_t n_kv = 256, int64_t n_blk = 4, int64_t n_pick = 64,
            int64_t n_top = 16, int64_t n_extra = 3, bool score = true, int64_t nb = 32, int64_t ns = 1, int64_t n_pad = 5,
            bool real = false, int64_t n_group = 1)
        : test_top_k_mask(GGML_TYPE_F16, n_kv, n_blk, n_pick, n_top, n_extra, score, nb, 1, ns, real), type_res(type_res), n_pad(n_pad),
          n_group(n_group) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * top_k = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_top, nb, 1, ns);
        ggml_set_name(top_k, "top_k");

        ggml_tensor * s = nullptr;
        if (score) {
            s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_pick, nb, 1, ns);
            ggml_set_name(s, "score");
        }

        ggml_tensor * blocks = nullptr;
        if (n_blk > 0) {
            blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_blk, n_pick);
            ggml_set_name(blocks, "blocks");
        }

        ggml_tensor * extra = nullptr;
        if (n_extra > 0) {
            extra = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_extra, nb, 1, ns);
            ggml_set_name(extra, "extra");
        }

        const int64_t n_list = n_group == 1 ? n_top : std::min(n_pick, n_group*n_top);
        const int64_t n_res  = n_list*std::max<int64_t>(n_blk, 1) + n_group*n_extra + n_pad;

        const int64_t n_grp1 = (nb + n_group - 1)/n_group;
        const int64_t ne1    = type_res == GGML_TYPE_I32 ? n_grp1 : n_grp1*n_group;

        ggml_tensor * args[] = { top_k, s, blocks, extra };
        ggml_tensor * out = ggml_custom_4d(ctx, type_res, n_res, ne1, 1, ns, args, 4, nullptr, GGML_N_TASKS_MAX,
                const_cast<char *>("ggml_internal_top_k_rows"));
        const int32_t params[2] = { (int32_t) n_kv, (int32_t) n_group };
        memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
        ggml_set_name(out, "out");

        return out;
    }
};

// ---- FA vec (Q,NE): forced-config numerical slice (Metal only) ----
using set_fa_vec_override_t   = void (*)(int, int);
using clear_fa_vec_override_t = void (*)(void);

// NL = 32/NE must divide both dk/4 and dv/4.
static std::vector<int> fa_vec_legal_ne(int dk, int dv) {
    std::vector<int> r;
    for (int ne : {1, 2, 4}) {
        const int nl = 32 / ne;
        if ((dk/4) % nl == 0 && (dv/4) % nl == 0) {
            r.push_back(ne);
        }
    }
    return r;
}

static bool op_names_filter_selects(const char * op_names_filter, const char * op_name) {
    if (op_names_filter == nullptr) {
        return true;
    }
    for (const auto & entry : op_filter_entries(op_names_filter)) {
        // a full test case string is matched by its op name prefix
        const auto lparen_pos = entry.find_first_of('(');
        const auto op_entry = lparen_pos != std::string_view::npos ? entry.substr(0, lparen_pos) : entry;
        if (op_filter_entry_matches(op_entry, op_name)) {
            return true;
        }
    }
    return false;
}

// Covers padded rows, sinks, kvpad, multi-SIMDgroup reduction, quantized K/V, and MLA views.
// The override is backend-global, so this runs after all parallel workers have joined.
bool run_fa_vec_slice(ggml_backend_t backend, ggml_backend_t backend_cpu, const char * op_names_filter, const char * params_filter, const char * test_file_path) {
    const char * LLAMA_TEST_FA_VEC_DISABLE = getenv("LLAMA_TEST_FA_VEC_DISABLE");
    if (LLAMA_TEST_FA_VEC_DISABLE) {
        return true;
    }

    if (test_file_path != nullptr || !op_names_filter_selects(op_names_filter, "FLASH_ATTN_EXT")) {
        return true;
    }

    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto set_ov   = (set_fa_vec_override_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_set_fa_vec_override");
    auto clear_ov = (clear_fa_vec_override_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_clear_fa_vec_override");
    if (!set_ov || !clear_ov) {
        return true;  // not the Metal backend: nothing to force
    }

    std::regex params_filter_regex;
    if (params_filter != nullptr) { params_filter_regex = std::regex(params_filter); }

    struct shape_t { int dk, dv; };
    const shape_t   shapes[] = { { 128, 128 }, { 576, 512 } };  // mainstream head size + MLA shared K/V view
    const int       ne01_pts[] = { 1, 3 };                      // decode, and padded rows for Q=2 and Q=4
    const int       ne11_pts[] = { 512, 4097 };                 // nsg=1, and nsg>=2 together with kvpad
    const ggml_type types[]    = { GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_BF16 };

    int n_run = 0;
    int n_fail = 0;
    for (auto s : shapes) {
        for (int ne : fa_vec_legal_ne(s.dk, s.dv)) {
            for (int Q : { 1, 2, 4 }) {
                for (ggml_type type_kv : types) {
                    for (bool sinks : { false, true }) {
                        for (int ne01 : ne01_pts) {
                            for (int ne11 : ne11_pts) {
                                test_flash_attn_ext tc(s.dk, s.dv, /*nh=*/4, { 1, 1 }, /*kv=*/ne11, /*nb=*/ne01,
                                                       /*mask=*/true, sinks, 0.0f, 0.0f, GGML_PREC_F32,
                                                       type_kv, type_kv);
                                if (params_filter != nullptr && !std::regex_search(tc.vars(), params_filter_regex)) { continue; }
                                if (n_run == 0) { printf("Running FA vec slice tests (env LLAMA_TEST_FA_VEC_DISABLE=1 to skip)\n"); }

                                set_ov(Q, ne);
                                auto st = tc.eval(backend, backend_cpu, "FLASH_ATTN_EXT", nullptr);
                                clear_ov();

                                if (st == test_status_t::FAIL) {
                                    printf("  FAIL fa_vec slice: dk=%d dv=%d Q=%d ne=%d type=%s ne01=%d ne11=%d sinks=%d\n",
                                           s.dk, s.dv, Q, ne, ggml_type_name(type_kv), ne01, ne11, (int) sinks);
                                    n_fail++;
                                }
                                n_run++;
                            }
                        }
                    }
                }
            }
        }
    }

    if (n_run > 0) { printf("  fa_vec (Q,NE) slice: %d cases run, %d failed\n", n_run, n_fail); }

    return n_fail == 0;
}

// banded attention without a mask, causal by the sign of the distance (ggml_flash_attn_ext_banded_set_causal)
struct test_flash_attn_ext_banded_causal : public test_flash_attn_ext_banded_sinks {
    test_flash_attn_ext_banded_causal(int64_t d, int64_t n_head, int64_t n_head_kv, int64_t n_q, int64_t n_kv, int64_t rel_extent,
            ggml_type kv_type, int sinks, bool strided = false)
        : test_flash_attn_ext_banded_sinks(d, n_head, n_head_kv, n_q, n_kv, rel_extent, 0, kv_type, GGML_TYPE_F32, sinks, strided) {}

    std::string vars() override {
        return test_flash_attn_ext_banded_sinks::vars() + ",causal=1";
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_flash_attn_ext_banded_sinks::build_graph(ctx);
        ggml_flash_attn_ext_banded_set_causal(out, true);
        return out;
    }
};

// the causal attention without a mask over cell positions (a cache of one sequence: padded spans, decode-banded steps,
// the reserve graph): a cell is visible iff its position is not -1 and not after the query's. One sequence with a few
// empty cells, a gap of positions, empty cells after the queries and two cells of later positions
// idle: the middle half of the cells belongs to chats that do not write (GGML_CUDA_SKIP_IDLE_CELLS=1 skips their tiles)
struct test_flash_attn_ext_banded_causal_pos : public test_flash_attn_ext_banded_pos {
    const bool idle;

    test_flash_attn_ext_banded_causal_pos(int64_t d, int64_t n_head, int64_t n_head_kv, int64_t n_q, int64_t n_kv, int64_t rel_extent,
            ggml_type kv_type, bool idle = false)
        : test_flash_attn_ext_banded_pos(d, n_head, n_head_kv, n_q, n_kv, rel_extent, 3, 1, 0, kv_type, GGML_TYPE_F32), idle(idle) {}

    std::string vars() override {
        return test_flash_attn_ext_banded_pos::vars() + ",causal=1" + (idle ? ",idle=1" : "");
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, n_q, n_head, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, kv_type, d, n_kv, n_head_kv, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, v_type,  d, n_kv, n_head_kv, 1);
        ggml_tensor * r = ggml_new_tensor_4d(ctx, rel_type, rel_extent, n_head, n_q, 1);
        ggml_tensor * s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head, n_q);
        ggml_tensor * kp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv);
        ggml_tensor * qp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_q);
        ggml_set_name(q, "q");
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");
        ggml_set_name(r, "rel_logits");
        ggml_set_name(s, "sinks");
        ggml_set_name(kp, "k_pos");
        ggml_set_name(qp, "q_pos");

        ggml_tensor * out = ggml_flash_attn_ext_banded(ctx, q, k, v, nullptr, r, 1.0f/float(d), rel_extent);
        ggml_flash_attn_ext_set_sinks(out, s);
        ggml_flash_attn_ext_banded_set_pos(out, kp, qp);
        ggml_flash_attn_ext_banded_set_causal(out, true);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // the queries are cells [q0, q0 + n_q); cell j < q0 + n_q holds position j, plus 9 from n_kv/2 on (a gap), every
        // 13th cell before the queries is empty; after the queries two cells of later positions, then empty cells
        const int64_t q0 = n_kv - n_q - 4;
        std::vector<int32_t> k_pos(n_kv, -1);
        std::vector<int32_t> q_pos(n_q);
        auto pos_of = [&](int64_t j) { return int32_t(j + (j >= n_kv/2 ? 9 : 0)); };
        for (int64_t j = 0; j < q0 + n_q; ++j) {
            if ((j % 13 != 7 && !(idle && j >= n_kv/4 && j < 3*n_kv/4)) || j >= q0) {
                k_pos[j] = pos_of(j);
            }
        }
        k_pos[q0 + n_q + 0] = pos_of(q0 + n_q) + 3;
        k_pos[q0 + n_q + 1] = pos_of(q0 + n_q) + 4;
        for (int64_t i = 0; i < n_q; ++i) {
            q_pos[i] = pos_of(q0 + i);
        }
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "k_pos") == 0) {
                ggml_backend_tensor_set(t, k_pos.data(), 0, k_pos.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "q_pos") == 0) {
                ggml_backend_tensor_set(t, q_pos.data(), 0, q_pos.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "rel_logits") == 0) {
                init_tensor_uniform(t, -1.0f, 1.0f);
            } else if (strcmp(t->name, "sinks") == 0) {
                init_tensor_uniform(t, -4.0f, 4.0f);
            } else {
                init_tensor_uniform(t, -0.25f, 0.25f);
            }
        }
    }
};


#ifdef _MSC_VER
// Workaround long compile time with msvc
#pragma optimize("", off)
#endif

// Only row 1 is visible. Reading row 0 for padding would multiply infinity by zero.
struct test_flash_attn_ext_kv_rows_padding : public test_flash_attn_ext_kv_rows {
    test_flash_attn_ext_kv_rows_padding(int64_t nb, bool poison_k = false)
        : test_flash_attn_ext_kv_rows(256, 2, 12, 2, 256, nb, 1, GGML_TYPE_Q8_0), poison_k(poison_k) {}

    const bool poison_k;

    std::string vars() override {
        return test_flash_attn_ext_kv_rows::vars() + ",kv_padding=1," + VARS_TO_STR1(poison_k);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext_kv_rows::initialize_tensors(ctx);
        rows.assign(kv, -1);
        rows[0] = 1;
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "r"), rows.data(), 0, rows.size()*sizeof(int32_t));

        std::vector<ggml_fp16_t> mask(kv*nb, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t j = 0; j < nb; ++j) {
            mask[j*kv] = 0;
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "m"), mask.data(), 0, mask.size()*sizeof(ggml_fp16_t));

        std::vector<int8_t> block(ggml_type_size(type_KV), 1);
        const ggml_fp16_t scale = ggml_fp32_to_fp16(INFINITY);
        memcpy(block.data(), &scale, sizeof(scale));
        ggml_backend_tensor_set(ggml_get_tensor(ctx, poison_k ? "k0" : "v0"), block.data(), 0, block.size());
    }
};

// GGML_OP_FLASH_ATTN_EXT with blocks of 256 cells in a second K/V type (ggml-fa-hot.h), in the layout of a KV cache.
// type_H = GGML_TYPE_COUNT: the same node without a pool (the plain arm of the timing)
struct test_flash_attn_ext_hot : public test_case {
    const int64_t hsk;
    const int64_t hsv;
    const int64_t nh;    // KV heads
    const int64_t nr2;   // query heads per KV head
    const int64_t kv;
    const int64_t nb;
    const int64_t n_hot; // hot cells
    const int64_t ns;    // streams
    const ggml_type type_K;
    const ggml_type type_H;
    const int  fill;     // 0: the last n_hot cells are hot, 1: every other block, 2: one stream or all blocks cold, 3: causal timing mask
    const bool sinks;
    const float max_bias;
    const float logit_softcap;
    const int64_t n_kv_max; // > 0: at most that many visible cells per query (sparse)
    const int64_t n_bins;   // > 0: indexed bias, a cell's bin is its distance
    const int rows;         // > 0: one cache for all streams, each reads kv cells through a list: 1 of whole blocks in any order, 2 of any cells
    const ggml_type type_V; // = type_K unless given

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "FLASH_ATTN_EXT_HOT";
    }

    std::string vars() override {
        return VARS_TO_STR9(hsk, hsv, nh, nr2, kv, nb, n_hot, ns, type_K) + ",type_H=" +
            (type_H == GGML_TYPE_COUNT ? "none" : ggml_type_name(type_H)) + "," + VARS_TO_STR6(fill, sinks, max_bias, logit_softcap, n_kv_max, n_bins) +
            (rows ? ",rows=" + std::to_string(rows) : "") + (type_V != type_K ? std::string(",type_V=") + ggml_type_name(type_V) : "");
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2*nh*nr2*nb*(hsk + hsv)*kv*ns;
    }

    test_flash_attn_ext_hot(int64_t hsk, int64_t hsv, int64_t nh, int64_t nr2, int64_t kv, int64_t nb, int64_t n_hot, int64_t ns,
            ggml_type type_K, ggml_type type_H, int fill = 0, bool sinks = false, float max_bias = 0.0f, float logit_softcap = 0.0f, int64_t n_kv_max = 0, int64_t n_bins = 0, int rows = 0, ggml_type type_V = GGML_TYPE_COUNT)
        : hsk(hsk), hsv(hsv), nh(nh), nr2(nr2), kv(kv), nb(nb), n_hot(n_hot), ns(ns), type_K(type_K), type_H(type_H), fill(fill), sinks(sinks),
          max_bias(max_bias), logit_softcap(logit_softcap), n_kv_max(n_kv_max), n_bins(n_bins), rows(rows), type_V(type_V == GGML_TYPE_COUNT ? type_K : type_V) {}

    int64_t n_blocks() const {
        return (kv + GGML_FA_HOT_BLOCK - 1)/GGML_FA_HOT_BLOCK;
    }

    // cells of the cache: with a list 3 blocks more than all lists together
    int64_t n_cells() const {
        return rows ? (n_blocks()*ns + 3)*GGML_FA_HOT_BLOCK : kv;
    }

    // -1 at the end of a list
    int64_t pad() const {
        return rows && fill != 3 ? GGML_FA_HOT_BLOCK : 0;
    }

    bool is_hot(int64_t s, int64_t b) const {
        switch (fill) {
            case 1:  return (b + s) % 2 == 0;
            case 2:  return s == 1;
            default: return b >= n_blocks() - n_hot/GGML_FA_HOT_BLOCK;
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const bool    mla  = hsk != hsv; // V is the first hsv elements of each K head
        const int64_t n_kv = n_cells();
        const int64_t n_st = rows ? 1 : ns;

        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hsk, nb, nh*nr2, ns);
        ggml_set_name(q, "q");

        ggml_tensor * kc = ggml_new_tensor_3d(ctx, type_K, hsk*nh, n_kv + 256, n_st);
        ggml_set_name(kc, "kc");
        ggml_tensor * vc = mla ? kc : ggml_new_tensor_3d(ctx, type_V, hsv*nh, n_kv + 256, n_st);
        ggml_set_name(vc, mla ? "kc" : "vc");

        ggml_tensor * k = ggml_view_4d(ctx, kc, hsk, nh, n_kv, n_st, ggml_row_size(type_K, hsk),             kc->nb[1], kc->nb[2], 0);
        ggml_tensor * v = ggml_view_4d(ctx, vc, hsv, nh, n_kv, n_st, ggml_row_size(type_V, mla ? hsk : hsv), vc->nb[1], vc->nb[2], 0);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        v = ggml_permute(ctx, v, 0, 2, 1, 3);

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, ns);
        ggml_set_name(m, "m");

        ggml_tensor * out;
        if (rows) {
            ggml_tensor * list = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kv, ns);
            ggml_set_name(list, "rows");
            out = ggml_flash_attn_ext_rows(ctx, q, k, v, m, list, 1.0f/sqrtf(hsk), max_bias, logit_softcap);
        } else {
            out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf(hsk), max_bias, logit_softcap);
        }
        if (sinks) {
            ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh*nr2);
            ggml_set_name(s, "s");
            ggml_flash_attn_ext_set_sinks(out, s);
        }
        if (n_bins > 0) {
            ggml_tensor * bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_bins, nh*nr2, nb*ns);
            ggml_set_name(bias, "bias");
            ggml_tensor * bias_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kv, nb*ns);
            ggml_set_name(bias_idxs, "bias_idxs");
            ggml_flash_attn_ext_set_bias(out, bias, bias_idxs);
        }
        ggml_flash_attn_ext_set_n_kv_max(out, n_kv_max);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        if (type_H != GGML_TYPE_COUNT) {
            // two spare blocks, so that the pool order differs from the order of the cells
            const int64_t n_map  = rows ? n_kv/GGML_FA_HOT_BLOCK : n_blocks();
            const int64_t n_rows = (n_map*n_st + 2)*GGML_FA_HOT_BLOCK;
            const int64_t n_pool = !rows && (fill == 0 || fill == 3) ? (n_hot/GGML_FA_HOT_BLOCK*ns + 2)*GGML_FA_HOT_BLOCK : n_rows;
            ggml_tensor * hot = ggml_new_tensor_1d(ctx, type_H, n_pool*nh*(hsk + (mla ? 0 : hsv)));
            ggml_set_name(hot, "hot");
            ggml_tensor * map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_map, n_st);
            ggml_set_name(map, "map");
            ggml_flash_attn_ext_set_hot(out, hot, map, n_pool);
            if (rows == 1) {
                ggml_flash_attn_ext_set_hot_block_rows(out);
            }
        }
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "s") == 0) {
                init_tensor_uniform(t, -10.0f, 10.0f);
            } else if (strcmp(t->name, "bias_idxs") == 0) {
                std::vector<int32_t> idx(ggml_nelements(t));
                for (int64_t q = 0; q < t->ne[1]; ++q) {
                    for (int64_t c = 0; c < kv; ++c) {
                        idx[q*kv + c] = (int32_t) std::min<int64_t>(std::abs(kv - nb + q % nb - c), n_bins - 1);
                    }
                }
                ggml_backend_tensor_set(t, idx.data(), 0, idx.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "rows") == 0) {
                std::vector<int32_t> list(ggml_nelements(t), -1);
                const int64_t n_all = n_cells()/GGML_FA_HOT_BLOCK;
                for (int64_t s = 0; s < ns; ++s) {
                    for (int64_t c = 0; c < kv - pad(); ++c) {
                        const int64_t block = ((s*n_blocks() + c/GGML_FA_HOT_BLOCK)*5 + 2) % n_all;
                        list[s*kv + c] = (int32_t) (rows == 1 ? block*GGML_FA_HOT_BLOCK + c%GGML_FA_HOT_BLOCK : (c*37 + s*11 + 5) % n_cells());
                    }
                }
                ggml_backend_tensor_set(t, list.data(), 0, list.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "map") == 0) {
                std::vector<int32_t> map(ggml_nelements(t), -1);
                std::vector<int64_t> hot;
                for (int64_t s = 0; s < t->ne[1]; ++s) {
                    for (int64_t b = 0; b < t->ne[0]; ++b) {
                        if (is_hot(s, b)) {
                            hot.push_back(s*t->ne[0] + b);
                        }
                    }
                }
                for (size_t i = 0; i < hot.size(); ++i) {
                    map[hot[i]] = (int32_t) (hot.size() - i); // block 0 stays unused
                }
                ggml_backend_tensor_set(t, map.data(), 0, map.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "m") == 0) {
                std::vector<ggml_fp16_t> data(ggml_nelements(t));
                for (int64_t b = 0; b < t->ne[3]; ++b) {
                    for (int64_t i = 0; i < t->ne[1]; ++i) {
                        int64_t n_vis = 0;
                        for (int64_t c = 0; c < t->ne[0]; ++c) {
                            bool  keep = (c*7 + i*13 + b*5) % 11 != 0;
                            float bias = 0.125f*((c + 3*i + 5*b) % 17 - 8);
                            if (fill == 3) {
                                keep = c <= kv - nb + i;
                                bias = 0.0f;
                            }
                            if (n_kv_max > 0) {
                                keep = (c*31 + i*17) % (kv/n_kv_max + 1) == 0 && n_vis < n_kv_max;
                                n_vis += keep;
                            }
                            keep = keep && c < kv - pad();
                            data[(b*t->ne[1] + i)*t->ne[0] + c] = ggml_fp32_to_fp16(keep ? bias : -INFINITY);
                        }
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// rows of single heads of a K/V cache with a pool (ggml_get_rows_set_hot)
struct test_get_rows_hot : public test_case {
    const int64_t hs;
    const int64_t nh;
    const int64_t kv;
    const int64_t r;  // rows per stream
    const int64_t ns;
    const ggml_type type_K;
    const ggml_type type_H;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GET_ROWS_HOT";
    }

    test_group group(ggml_tensor *) override { return TEST_GROUP_ATTENTION; } // the rows of a K/V cache with a pool

    std::string vars() override {
        return VARS_TO_STR7(hs, nh, kv, r, ns, type_K, type_H);
    }

    test_get_rows_hot(int64_t hs, int64_t nh, int64_t kv, int64_t r, int64_t ns, ggml_type type_K, ggml_type type_H)
        : hs(hs), nh(nh), kv(kv), r(r), ns(ns), type_K(type_K), type_H(type_H) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_map = kv/GGML_FA_HOT_BLOCK;
        ggml_tensor * in = ggml_new_tensor_3d(ctx, type_K, hs, nh*kv, ns);
        ggml_set_name(in, "in");
        ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, r, ns);
        ggml_set_name(rows, "rows");
        ggml_tensor * hot = ggml_new_tensor_2d(ctx, type_H, hs*nh, (n_map*ns/2 + 2)*GGML_FA_HOT_BLOCK);
        ggml_set_name(hot, "hot");
        ggml_tensor * map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_map, ns);
        ggml_set_name(map, "map");
        ggml_tensor * out = ggml_get_rows(ctx, in, rows);
        ggml_get_rows_set_hot(out, hot, map, nh);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            const bool is_map = strcmp(t->name, "map") == 0;
            if (is_map || strcmp(t->name, "rows") == 0) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); ++i) {
                    // every other block is hot, slot 0 stays unused
                    data[i] = is_map ? (i % 2 ? (int32_t) (data.size()/2 - i/2) : -1) : (int32_t) ((i*7919 + 13) % (nh*kv));
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (t->op == GGML_OP_NONE) {
                init_tensor_uniform(t);
            }
        }
    }
};

static void add_fa_hot_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    const ggml_type F16 = GGML_TYPE_F16;
    const ggml_type Q8  = GGML_TYPE_Q8_0;
    const ggml_type Q4  = GGML_TYPE_Q4_0;
    const ggml_type pairs[][2] = { { Q4, Q8 }, { Q4, F16 }, { Q8, F16 } };
    for (const auto & p : pairs) {
        for (int hs : { 64, 128, 256, 512 }) {
            for (int nr2 : { 1, 2, 4, 6, 8 }) {
                if (hs == 512 && nr2 == 1) {
                    continue; // no kernel for this head size without grouped heads
                }
                for (int nb : { 1, 2, 3, 8, 64, 512 }) {
                    for (int fill : { 0, 1 }) {
                        test_cases.emplace_back(new test_flash_attn_ext_hot(hs, hs, 2, nr2, 2304, nb, 512, 1, p[0], p[1], fill));
                    }
                }
            }
        }
    }
    for (ggml_type tk : { Q4, Q8 }) {
        for (ggml_type th : { Q4, Q8 }) {
            for (int hs : { 32, 64, 96, 128, 256 }) {
                for (int ns : { 1, 2 }) {
                    test_cases.emplace_back(new test_get_rows_hot(hs, 3, 1024, 777, ns, tk, th));
                }
            }
        }
    }
    // the other head sizes of the models
    const int sizes[][2] = { { 32, 32 }, { 96, 64 }, { 96, 96 }, { 128, 96 }, { 160, 160 }, { 192, 128 }, { 192, 192 }, { 320, 256 }, { 576, 512 } };
    for (const auto & hs : sizes) {
        for (int nr2 : { 1, 4 }) {
            for (int nb : { 1, 3, 32 }) {
                for (int rows : { 0, 1, 2 }) {
                    test_cases.emplace_back(new test_flash_attn_ext_hot(hs[0], hs[1], 3, nr2, 1024, nb, 256, 1, Q4, Q8, 1, false, 0.0f, 0.0f, 0, 0, rows));
                }
            }
        }
    }
    for (int hs : { 64, 128 }) {
        for (int nr2 : { 1, 3, 4, 6, 8 }) {
            for (int nb : { 1, 2, 4 }) {
                for (int ns : { 1, 2 }) {
                    test_cases.emplace_back(new test_flash_attn_ext_hot(hs, hs, 2, nr2, 2304, nb, 512, ns, Q4, Q8, 1, nr2 == 4, 0.0f, 0.0f, 0, 1024));
                }
            }
        }
    }
    // lists of cells of one cache, as for several sequences in one cache. 5 divides no number of blocks here, so the blocks are all different
    for (int hs : { 64, 128, 256, 512 }) {
        for (int nr2 : { 2, 4, 8 }) {
            for (int nb : { 1, 3, 32, 512 }) {
                for (int ns : { 1, 3 }) {
                    for (int rows : { 1, 2 }) {
                        test_cases.emplace_back(new test_flash_attn_ext_hot(hs, hs, 2, nr2, 2048, nb, 0, ns, Q4, Q8, 1, false, 0.0f, 0.0f, 0, 0, rows));
                    }
                }
            }
        }
    }
    // K all in q8_0, only V has cells in q4_0
    for (int hs : { 64, 128, 256, 512 }) {
        for (int nr2 : { 1, 2, 3, 4, 6, 8 }) {
            for (int nb : { 1, 3, 32, 512 }) {
                if (hs == 512 && nr2 == 1) {
                    continue;
                }
                test_cases.emplace_back(new test_flash_attn_ext_hot(hs, hs, 2, nr2, 2304, nb, 512, 1, Q8, Q8, 1, false, 0.0f, 0.0f, 0, 0, 0, Q4));
                if (nr2 % 2 == 0) {
                    test_cases.emplace_back(new test_flash_attn_ext_hot(hs, hs, 2, nr2, 2048, nb, 0, 3, Q8, Q8, 1, false, 0.0f, 0.0f, 0, 0, 1, Q4));
                }
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext_hot(128, 128, 2, 4, 2304, 1, 512, 1, Q8, Q8, 1, false, 0.0f, 0.0f, 0, 1024, 0, Q4)); // indexed bias
    for (int nr2 : { 3, 5, 7, 12, 16 }) {
        for (int hs : { 64, 128, 256, 512 }) {
            test_cases.emplace_back(new test_flash_attn_ext_hot(hs, hs, 2, nr2, 2304, 4, 512, 1, Q4, Q8, 1));
        }
    }
    for (int nb : { 1, 2, 32 }) {
        for (int ns : { 1, 2, 3 }) {
            for (int fill : { 0, 1, 2 }) {
                test_cases.emplace_back(new test_flash_attn_ext_hot(128, 128, 4, 4, 1024, nb, 256, ns, Q4, Q8, fill));
                test_cases.emplace_back(new test_flash_attn_ext_hot(128, 128, 4, 1, 1024, nb, 256, ns, Q4, Q8, fill, true));
            }
        }
        for (int nr2 : { 1, 2, 3 }) {
            test_cases.emplace_back(new test_flash_attn_ext_hot(128, 128, 4, nr2, 1024, nb, 256, 1, Q4, Q8, 1, false, 8.0f));
            test_cases.emplace_back(new test_flash_attn_ext_hot(256, 256, 4, nr2, 1024, nb, 256, 1, Q4, Q8, 1, false, 0.0f, 50.0f));
        }
        test_cases.emplace_back(new test_flash_attn_ext_hot(576, 512, 1, 16, 1024, nb, 256, 1, Q4, Q8, 1));
        test_cases.emplace_back(new test_flash_attn_ext_hot(128, 128, 2, 8, 16384, nb, 1024, 1, Q4, Q8, 1, false, 0.0f, 0.0f, 512)); // sparse
        test_cases.emplace_back(new test_flash_attn_ext_hot(128, 128, 2, 8,  1100, nb, 256, 1, Q4, Q8, 0)); // the last block is not full
    }
}

static void add_fa_hot_perf_cases(std::vector<std::unique_ptr<test_case>> & test_cases) {
    const ggml_type Q8 = GGML_TYPE_Q8_0;
    const ggml_type Q4 = GGML_TYPE_Q4_0;
    const ggml_type NO = GGML_TYPE_COUNT;
    struct { int hs, nh, nr2, n_bins; } shapes[] = { { 256, 4, 6, 0 }, { 128, 4, 8, 0 }, { 512, 2, 8, 0 }, { 128, 8, 4, 0 }, { 64, 8, 4, 0 }, { 128, 8, 3, 1024 } };
    for (const auto & s : shapes) {
        for (int kv : { 8192, 32768, 102400 }) {
            for (int nb : { 1, 3, 512 }) {
                test_cases.emplace_back(new test_flash_attn_ext_hot(s.hs, s.hs, s.nh, s.nr2, kv, nb, 0, 1, Q8, NO, 3, false, 0.0f, 0.0f, 0, s.n_bins));
                test_cases.emplace_back(new test_flash_attn_ext_hot(s.hs, s.hs, s.nh, s.nr2, kv, nb, 0, 1, Q4, NO, 3, false, 0.0f, 0.0f, 0, s.n_bins));
                if (kv > 4096) {
                    test_cases.emplace_back(new test_flash_attn_ext_hot(s.hs, s.hs, s.nh, s.nr2, kv, nb, 4096, 1, Q8, Q8, 3, false, 0.0f, 0.0f, 0, s.n_bins, 0, Q4)); // K all in q8_0
                }
                for (int n_hot : { 1024, 4096, 16384 }) {
                    if (n_hot < kv) {
                        test_cases.emplace_back(new test_flash_attn_ext_hot(s.hs, s.hs, s.nh, s.nr2, kv, nb, n_hot, 1, Q4, Q8, 3, false, 0.0f, 0.0f, 0, s.n_bins));
                    }
                }
                test_cases.emplace_back(new test_flash_attn_ext_hot(s.hs, s.hs, s.nh, s.nr2, kv, nb, 0, 1, Q8, NO, 3, false, 0.0f, 0.0f, 0, s.n_bins)); // A/A
            }
        }
    }
}

void add_eval_cases_attention(std::vector<std::unique_ptr<test_case>> & test_cases) {
    std::default_random_engine rng(0);

    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        // blocks with extra cells and scores (k-pool)
        test_cases.emplace_back(new test_top_k_mask(type));
        test_cases.emplace_back(new test_top_k_mask(type, 1001, 4, 70, 16, 3, true, 7));
        test_cases.emplace_back(new test_top_k_mask(type, 256, 4, 64, 64, 0, true, 33));
        test_cases.emplace_back(new test_top_k_mask(type, 512, 8, 16, 32, 7, true, 5, 1, 4));
        test_cases.emplace_back(new test_top_k_mask(type, 4096, 4, 1024, 512, 3, true, 1));
        test_cases.emplace_back(new test_top_k_mask(type, 4096, 4, 1024, 512, 3, true, 64, 1, 2));
        // cells without scores (DSA)
        test_cases.emplace_back(new test_top_k_mask(type, 256, 0, 0, 16, 0, false, 32));
        test_cases.emplace_back(new test_top_k_mask(type, 1001, 0, 0, 64, 0, false, 7, 1, 3));
        test_cases.emplace_back(new test_top_k_mask(type, 4096, 0, 0, 2048, 0, false, 5));
        // one row, no blocks, fewer than 128 picks: no read past the pick list
        test_cases.emplace_back(new test_top_k_mask(type, 1001, 0, 0, 16, 3, false, 1));
        test_cases.emplace_back(new test_top_k_mask(type, 256, 0, 0, 40, 0, true, 1));
        // one row (single-row kernel) with each optional input combination: no score and no extra, blocks only, blocks and extra without score
        test_cases.emplace_back(new test_top_k_mask(type, 512, 0, 0, 16, 0, false, 1));
        test_cases.emplace_back(new test_top_k_mask(type, 1024, 4, 200, 32, 0, false, 1));
        test_cases.emplace_back(new test_top_k_mask(type, 1024, 4, 200, 32, 5, false, 1));
        // cells with scores and extra cells
        test_cases.emplace_back(new test_top_k_mask(type, 512, 0, 0, 32, 5, true, 9));
        // blocks picked per head, the mask broadcast over the heads
        test_cases.emplace_back(new test_top_k_mask(type, 512, 16, 32, 4, 0, true, 6, 4, 1));
        test_cases.emplace_back(new test_top_k_mask(type, 1024, 8, 128, 16, 8, false, 3, 2, 2));
        // one mask row for all rows and streams (QSA)
        test_cases.emplace_back(new test_top_k_mask(type, 1001, 4, 70, 16, 3, true, 7, 1, 1, false, true));
        test_cases.emplace_back(new test_top_k_mask(type, 512, 8, 16, 32, 7, true, 5, 1, 4, false, true));
    }

    for (ggml_type type : {GGML_TYPE_I32, GGML_TYPE_F16, GGML_TYPE_F32}) {
        test_cases.emplace_back(new test_top_k_rows(type));
        test_cases.emplace_back(new test_top_k_rows(type, 1001, 4, 70, 16, 3, true, 7, 1, 0));
        test_cases.emplace_back(new test_top_k_rows(type, 512, 8, 16, 32, 7, true, 5, 4, 37));
        test_cases.emplace_back(new test_top_k_rows(type, 256, 0, 0, 16, 0, false, 32, 1, 0));
        test_cases.emplace_back(new test_top_k_rows(type, 1024, 4, 200, 32, 5, false, 3, 2, 11));
        // QSA decode: 512 pools of 4 cells and 3 tail cells, padded to 2304
        test_cases.emplace_back(new test_top_k_rows(type, 8192, 4, 2048, 512, 3, true, 1, 1, 253, true));
        test_cases.emplace_back(new test_top_k_rows(type, 8192, 4, 2048, 512, 3, true, 4, 1, 253));
        // one list per group of rows
        test_cases.emplace_back(new test_top_k_rows(type, 256, 4, 64, 16, 3, true, 32, 1, 5, false, 8));
        test_cases.emplace_back(new test_top_k_rows(type, 1001, 4, 70, 16, 3, true, 8, 1, 0, false, 4));
        test_cases.emplace_back(new test_top_k_rows(type, 512, 8, 16, 32, 7, true, 10, 4, 37, false, 2));
        test_cases.emplace_back(new test_top_k_rows(type, 256, 0, 0, 16, 0, false, 32, 1, 0, false, 8));
        test_cases.emplace_back(new test_top_k_rows(type, 1024, 4, 200, 32, 5, false, 6, 2, 11, false, 3));
        test_cases.emplace_back(new test_top_k_rows(type, 4096, 4, 1024, 16, 3, true, 64, 1, 7, false, 32));
        // pairs of rows: QSA prompts, picks that are no multiple of four, too many picks to merge in shared memory
        test_cases.emplace_back(new test_top_k_rows(type, 8192, 4, 2048, 512, 3, true, 8, 1, 253, true, 2));
        test_cases.emplace_back(new test_top_k_rows(type, 1024, 4, 200, 30, 5, false, 7, 2, 11, false, 2));
        test_cases.emplace_back(new test_top_k_rows(type, 8192, 4, 2048, 1030, 3, true, 3, 1, 9, false, 2));
        // a partial last group
        test_cases.emplace_back(new test_top_k_rows(type, 256, 4, 64, 16, 3, true, 10, 1, 5, false, 4));
        test_cases.emplace_back(new test_top_k_rows(type, 1001, 4, 70, 16, 3, true, 13, 2, 0, false, 8));
        test_cases.emplace_back(new test_top_k_rows(type, 256, 0, 0, 16, 2, false, 3, 1, 1, false, 8));
        // QSA prefill: 8 tokens per list
        test_cases.emplace_back(new test_top_k_rows(type, 32768, 4, 8192, 512, 3, true, 64, 1, 232, false, 8));
        test_cases.emplace_back(new test_top_k_rows(type, 32768, 4, 8192, 512, 3, true, 16, 1, 232, true, 8));
        test_cases.emplace_back(new test_top_k_rows(type, 32768, 4, 8192, 512, 3, true, 21, 1, 232, true, 8));
    }

#if 0
    std::uniform_int_distribution<> dist_ne1(1, 50);
    int exponent = 1;
    while (exponent < (1 << 17)) {
        std::uniform_int_distribution<> dist_ne0(exponent, 2*exponent);

        for (int n = 0; n < 10; ++n) {
            int64_t ne0 = dist_ne0(rng);
            int64_t ne1 = dist_ne1(rng);
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, GGML_TYPE_F32, {ne0, ne1, 1, 1}, n/2 == 0, 0.1f, ne0 < 1000 ? 4.0f : 0.0f));
        }

        exponent <<= 1;
    }
#endif
    for (int64_t ne0 : {1, 3, 4, 8}) {
        for (bool mask : {false, true}) {
            for (bool sinks : {false, true}) {
                for (float max_bias : {0.0f, 8.0f}) {
                    if (!mask && max_bias > 0.0f) continue;
                    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0, 37, 2, 3}, mask, sinks, GGML_TYPE_F16, {1, 1}, 0.1f, max_bias));
                }
            }
        }
    }
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4, 37, 2, 3}, true, true, GGML_TYPE_F16, {2, 3}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4, 300000, 1, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    for (bool mask : {false, true}) {
        for (bool sinks : {false, true}) {
            for (float max_bias : {0.0f, 8.0f}) {
                if (!mask && max_bias > 0.0f) continue;
                for (float scale : {1.0f, 0.1f}) {
                    for (int64_t ne0 : {16, 1024}) {
                        for (int64_t ne1 : {16, 1024}) {
                            if (mask) {
                                for (ggml_type m_prec : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                                    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0,   ne1,   1, 1}, mask, sinks, m_prec, {1, 1}, scale, max_bias));
                                    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, mask, sinks, m_prec, {1, 1}, scale, max_bias));

                                    if (ne0 <= 32 && ne1 <= 32) {
                                        test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0,   ne1,   1, 3}, mask, sinks, m_prec, {3, 1}, scale, max_bias));
                                        test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, mask, sinks, m_prec, {2, 3}, scale, max_bias));
                                    }
                                }
                            } else {
                                /* The precision of mask here doesn't matter as boolean mask is false */
                                test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0,   ne1,   1, 1}, mask, sinks, GGML_TYPE_F32, {1, 1}, scale, max_bias));
                                test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, mask, sinks, GGML_TYPE_F32, {1, 1}, scale, max_bias));
                            }
                        }
                    }
                }
            }
            // inplace tests
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, mask, sinks, GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f, true));
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, mask, sinks, GGML_TYPE_F16, {1, 1}, 0.1f, 0.0f, true));
        }
    }
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, true,  true,  GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, true,  false, GGML_TYPE_F16, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, false, true,  GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  true,  GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  false, GGML_TYPE_F16, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  true,  GGML_TYPE_F32, {1, 1}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  true,  GGML_TYPE_F16, {1, 1}, 0.1f, 8.0f));

    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200001, 2, 3, 1}, true,   true,  GGML_TYPE_F32, {1, 1}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200001, 2, 3, 1}, true,   true,  GGML_TYPE_F16, {1, 1}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200000, 1, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200000, 4, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4,      1, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4,   1023, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {643251, 3, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max_sparse_mask(40, 512, false));
    test_cases.emplace_back(new test_soft_max_sparse_mask(40, 512, true));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 65537, 1, 1}));


    for (float max_bias : {0.0f, 8.0f}) {
        for (float scale : {1.0f, 0.1f}) {
            for (int64_t ne0 : {16, 1024}) {
                for (int64_t ne1 : {16, 1024}) {
                    test_cases.emplace_back(new test_soft_max_back(GGML_TYPE_F32, {ne0,   ne1,   1, 1}, scale, max_bias));
                    test_cases.emplace_back(new test_soft_max_back(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, scale, max_bias));
                    test_cases.emplace_back(new test_soft_max_back(GGML_TYPE_F32, {ne0,   ne1,   2, 3}, scale, max_bias));
                }
            }
        }
    }

    for (bool fw : {true, false}) { // fw == forward
        bool all = true;

        for (float fs : { 1.0f, 1.4245f }) {
            for (float ef : { 0.0f, 0.7465f }) {
                for (float af : { 1.0f, 1.4245f }) {
                    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                        for (bool ff : {false, true}) { // freq_factors
                            for (float v : { 0, 1 }) {
                                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 7B

                                if (all) {
                                    test_cases.emplace_back(new test_rope(type, {128,  40, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 13B
                                    test_cases.emplace_back(new test_rope(type, {128,  52, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 30B
                                    test_cases.emplace_back(new test_rope(type, {128,  64, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 65B
                                    test_cases.emplace_back(new test_rope(type, {16, 16, 8192, 1}, 16, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));
                                }

                                if (all) {
                                    test_cases.emplace_back(new test_rope(type, { 64,   1, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 7B)
                                    test_cases.emplace_back(new test_rope(type, { 64,  71, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 7B)
                                    test_cases.emplace_back(new test_rope(type, { 64,   8, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 40B)

                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  20, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  32, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 4, 1},  32, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));

                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  20, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (stablelm)
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  32, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (phi-2)
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 4, 1},  32, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (phi-2)
                                    test_cases.emplace_back(new test_rope(type, { 16, 16, 8192, 1},  16, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw));
                                }

                                if (all) {
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1}, 128, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen2vl 2B)
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1}, 128, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen2vl 7B)
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1},  20, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1},  32, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1}, 128, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,imrope (qwen3vl 2B)
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1}, 128, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,imrope (qwen3vl 7B)
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1},  20, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1},  32, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, { 80,  16, 2, 1},  80, GGML_ROPE_TYPE_VISION, 512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen2vl ViT)
                                    test_cases.emplace_back(new test_rope(type, {128,  16, 2, 1}, 128, GGML_ROPE_TYPE_IMROPE, 512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen3vl)
                                    test_cases.emplace_back(new test_rope(type, {16, 16, 8192, 1}, 16, GGML_ROPE_TYPE_IMROPE, 512, fs, ef, af, ff, v, fw));
                                }

                                test_cases.emplace_back(new test_rope(type, { 64, 128, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 40B)
                            }

                            // build_rope_2d-style: ROPE on a non-contiguous view
                            // that starts at a non-zero offset along dim 0
                            // (e.g. gemma4v vision second-half view).
                            for (int rmode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION }) {
                                test_cases.emplace_back(new test_rope(type, { 36, 16, 2457, 1}, 36, rmode, 512, fs, ef, af, ff, 2, fw));
                            }
                        }
                    }

                    all = false;
                }
            }
        }
    }

    // single inplace test per type/mode/ff
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION}) {
            for (bool ff : {false, true}) {
                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 0, true, true));
                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true, true));
                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 3}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true, true));
            }
        }
    }

    // BF16: each mode forward on a strided view and backward on an offset view, with and without freq factors, and one in place
    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION}) {
        for (bool ff : {false, true}) {
            test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true));
            test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 2, false));
        }
        test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, true));
    }

    // BF16 rope cast to F32 (CUDA fuses the two): norm/neox/multi with and without freq factors, partial rotation (also at an offset), and a cast to F16, which does not fuse
    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_IMROPE}) {
        for (bool ff : {false, true}) {
            test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true, false, 0, 0, 10000.0f, 1.0f, true, GGML_TYPE_F32));
        }
    }
    test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1},  64, GGML_ROPE_TYPE_NEOX,   512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, false,  0, 0, 10000.0f, 1.0f, true, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1},  32, GGML_ROPE_TYPE_NORMAL, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, false, 32, 0, 10000.0f, 1.0f, true, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 12, 2, 1},  24, GGML_ROPE_TYPE_IMROPE, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, false, 32, 0, 10000.0f, 1.0f, true, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1}, 128, GGML_ROPE_TYPE_NEOX, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, false, 0, 0, 10000.0f, 1.0f, true, GGML_TYPE_F16));

    // rotated dims window at an offset (ggml_rope_set_offset), not supported for vision mode
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (bool fw : {true, false}) { // fw == forward
            for (bool ff : {false, true}) {
                test_cases.emplace_back(new test_rope(type, {128, 32, 2, 1}, 32, GGML_ROPE_TYPE_NORMAL, 512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
                test_cases.emplace_back(new test_rope(type, {128, 32, 2, 1}, 32, GGML_ROPE_TYPE_NEOX,   512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
                test_cases.emplace_back(new test_rope(type, {128, 12, 2, 1}, 24, GGML_ROPE_TYPE_MROPE,  512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
                test_cases.emplace_back(new test_rope(type, {128, 12, 2, 1}, 24, GGML_ROPE_TYPE_IMROPE, 512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
            }
        }
        // inplace with an offset
        test_cases.emplace_back(new test_rope(type, {128, 32, 2, 1}, 32, GGML_ROPE_TYPE_NEOX, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, true, 32));
    }

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION}) {
            for (bool truncate : {false, true}) {
                for (bool fw : {false, true}) {
                    test_cases.emplace_back(new test_rope(type, {128, 2, 3, 1}, 128, mode, 8192, 1.0f/256, 1.0f, 1.0f, false, 0, fw, false, 0, 4096, 1000000.0f, 32.0f, truncate));
                }
                test_cases.emplace_back(new test_rope(type, {128, 2, 3, 1}, 128, mode, 8192, 1.0f/256, 1.0f, 1.0f, true, 1, true, true, 0, 4096, 1000000.0f, 32.0f, truncate));
            }
        }
    }

    // Partial n_dims < ne0 (e.g. Qwen3.5 partial RoPE: n_dims = 64, 96 with ne0 = 128) across modes, freq_factors, and strided views.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int n_dims : {64, 96}) {
            for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
                for (bool ff : {false, true}) {
                    for (int v : {0, 1, 2}) {
                        test_cases.emplace_back(new test_rope(type, {128, 16, 2, 1}, n_dims, mode, 512, 1.0f, 0.0f, 1.0f, ff, v, true));
                    }
                }
            }
        }
    }

    // Real-model RoPE: F32/F16 forward, packed Q, 512-token prefill.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_rope(type, {256,  8, 512, 1},  64, GGML_ROPE_TYPE_IMROPE, 512, 1.0f, 0.0f, 1.0f, false, 0, true)); // qwen3.5 0.8B
        test_cases.emplace_back(new test_rope(type, {256, 16, 512, 1},  64, GGML_ROPE_TYPE_IMROPE, 512, 1.0f, 0.0f, 1.0f, false, 0, true)); // qwen3.5 4B
        test_cases.emplace_back(new test_rope(type, {256,  8, 512, 1}, 256, GGML_ROPE_TYPE_NEOX,   512, 1.0f, 0.0f, 1.0f, false, 0, true)); // gemma4 E2B sliding
        test_cases.emplace_back(new test_rope(type, {512,  8, 512, 1}, 128, GGML_ROPE_TYPE_NEOX,   512, 1.0f, 0.0f, 1.0f, true,  0, true)); // gemma4 E4B global
    }

    add_fa_q8_verify6_cases(test_cases);

    add_fa_hot_cases(test_cases);

    // q8_0 K/V decode at head size 128: a partial 256-key tile, one key past a tile, key splits, 1, 15 and 16 rows per KV head
    for (int kv : { 1, 257, 4097, 20001, }) {
        for (int nr2 : { 1, 3, 16, }) {
            for (bool sinks : { false, true, }) {
                const int nb = nr2 == 3 ? 5 : 1;
                test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {nr2, 1}, kv, nb, true, sinks, 0, 0, GGML_PREC_F32,
                                                                GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
            }
        }
    }

    // prefill-shaped cases with long KV (nb >= 32, kv >= 1024): covers the
    // XMX/GEMM-accelerated SYCL FA path which only activates for these shapes.
    for (int kv : { 1024, 2048, }) {
        for (int hs : { 64, 128, 256, }) {
            for (int nb : { 32, 64, }) {
                for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_F8_E4M3, }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 8, {4, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV));
                }
            }
        }
    }

    // Gemma global attention. Interleave both KV heads in each token, as in the cache.
    // Width four is a fallback control for the one-to-three query CUDA kernel.
    for (int nb : { 1, 2, 3, 4 }) {
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, {8, 1}, 16384, nb, true, false, 0, 0,
                GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    }

    // Prompts of the Gemma 4 family: Q heads / KV heads 8/1, 8/2, 16/1, 16/2, 32/4
    for (auto h : { std::array<int64_t, 2>{ 1, 8 }, { 2, 4 }, { 1, 16 }, { 2, 8 }, { 4, 8 } }) {
        for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            test_cases.emplace_back(new test_flash_attn_ext(512, 512, h[0], {h[1], 1}, 4096, 512, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 2, 1, 3}));
        }
    }

    // A partial prefill batch with long KV fails the scalar attention check on Adreno 830.
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {4, 1}, 9216, 55, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));

    // KV-head counts that do not divide the device count
    for (int hs : { 128, 256, 512, }) {
        for (int nh : { 1, 2, 6, }) {
            for (int nr2 : { 4, 8, }) {
                for (int nb : { 75, 1024, }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, nh, {nr2, 1}, 1024, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
                }
            }
        }
    }

    for (int hsk : { 40, 64, 72, 80, 96, 128, 192, 256, 320, 512, 576 }) {
        for (int hsv : { 40, 64, 72, 80, 96, 128, 192, 256, 512 }) {
            if (hsk != 96 && hsk != 192 && hsk != 320 && hsk != 576 && hsk != hsv) continue;
            if (hsk ==  96 && (hsv !=  64 && hsv !=  96)) continue; // MiniCPM3
            if (hsk == 192 && (hsv != 128 && hsv != 192)) continue;
            if (hsk == 576 && hsv != 512) continue; // DeepSeek MLA
            if (hsk == 320 && hsv != 256) continue; // Mistral4 MLA

            for (bool mask : { true, false } ) {
                for (bool sinks : { true, false } ) {
                    for (float max_bias : { 0.0f, 8.0f }) {
                        if (!mask && max_bias > 0.0f) continue;
                        for (float logit_softcap : {0.0f, 10.0f}) {
                            if (hsk != 128 && logit_softcap != 0.0f) continue;
                            for (int nh : { 1, 4 }) {
                                if (nh == 1 && hsk != 320 && hsk != 576) continue;
                                for (int nr3 : { 1, 3, }) {
                                    if (hsk > 64 && nr3 > 1) continue; // skip broadcast for large head sizes
                                    for (int nr2 : { 1, 2, 3, 4, 8, 12, 16, 20, 32 }) {
                                        if ((nr2 == 2 || nr2 == 3) && hsk != 576) continue; // MLA with a GQA ratio below 4
                                        if (nr2 ==  8 && hsk != 192) continue;
                                        if (nr2 == 12 && hsk != 128) continue;
                                        if (nr2 == 16 && hsk != 192) continue;
                                        if (nr2 == 20 && (nh != 1 || hsk != 576)) continue;
                                        if (nr2 == 32 && (nh != 1 || hsk != 320)) continue;
                                        //for (int kv : { 1, 17, 31, 33, 61, 113, 65, 127, 129, 130, 255, 260, 371, 380, 407, 512, 1024, }) {
                                        for (int kv : { 113, 512, 1024, }) {
                                            if (nr2 != 1 && kv != 512) continue;
                                            for (int nb : { 1, 3, 32, 75, }) {
                                                for (ggml_prec prec : {GGML_PREC_F32, GGML_PREC_BF16, GGML_PREC_UNDEFINED}) {
                                                    if (hsk != 128 && prec != GGML_PREC_F32) continue;
                                                    for (ggml_type type_KV : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL}) {
                                                        if (type_KV != GGML_TYPE_F16 && hsk != 64 && hsk != 72) continue;
                                                        // DeepSeek MLA: the V cache is a sub-view of the K cache
                                                        const bool v_is_view_of_k = hsk == 576;
                                                        test_cases.emplace_back(new test_flash_attn_ext(
                                                                    hsk, hsv, nh, {nr2, nr3}, kv, nb, mask, sinks, max_bias, logit_softcap, prec, type_KV, type_KV, {0, 1, 2, 3}, true, v_is_view_of_k));
                                                        // run fewer test cases permuted
                                                        if (mask == true && max_bias == 0.0f && logit_softcap == 0 && kv == 512) {
                                                            test_cases.emplace_back(new test_flash_attn_ext(
                                                                        hsk, hsv, nh, {nr2, nr3}, kv, nb, mask, sinks, max_bias, logit_softcap, prec, type_KV, type_KV, {0, 2, 1, 3}, true, v_is_view_of_k));
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Single-row Q8 shared cache, just below the split-D cutoff and above the compact reserve.
    for (int kv : { 16128, 32768 }) {
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, {8, 1}, kv, 1, true, false, 0, 0,
                GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    }

    // Small head sizes can need fewer threads than the default scalar Vulkan workgroup.
    for (int h : {8, 16}) {
        for (int nb : {1, 5}) {
            test_cases.emplace_back(new test_flash_attn_ext(h, h, 4, {2, 1}, 128, nb));
        }
    }

    test_cases.emplace_back(new test_flash_attn_ext_q8_signed_values());

    // single token decode with a quantized K/V cache, the CUDA vec kernel groups the Q heads of a K/V head for long K/V
    for (int hs : { 64, 128, 256, }) {
        for (int nr2 : { 2, 3, 4, 6, 8, 12, }) {
            for (ggml_type type_KV : { GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q4_0, }) {
                test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {nr2, 1}, 2048, 1, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV));
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {6, 2}, 2048, 1, true, true,  0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {6, 1}, 2048, 1, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {6, 1}, 2048, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {6, 1}, 2048, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 0, 32));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {6, 1}, 2048, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 0, 0, 24));

    test_cases.emplace_back(new test_flash_attn_verify6_list(16384, 0));
    test_cases.emplace_back(new test_flash_attn_verify6_list(16640, 1));
    test_cases.emplace_back(new test_flash_attn_verify6_list(16384, 2));
    test_cases.emplace_back(new test_flash_attn_verify6_list(16384, 3));

    // the same through K/V row lists: runs of cells (the usual cache of one sequence), short runs and single cells
    for (int64_t run : { 4096, 100, 0, }) {
        for (int nb : { 1, 3, 4, 9, }) {
            for (int n_slices : { 1, 2, }) {
                test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 2, 16, 4096, 2304, nb, n_slices, GGML_TYPE_F16, false, false, false, run));
                test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2,  8, 4096, 4096, nb, n_slices, GGML_TYPE_BF16, false, false, false, run));
                test_cases.emplace_back(new test_flash_attn_ext_kv_rows(512, 2,  8, 4096, 2304, nb, n_slices, GGML_TYPE_F16, false, false, false, run));
            }
        }
    }

    // 7 draft tokens and the last one, 32 query heads on 2 K/V heads: contiguous, mixed and scattered K/V rows
    for (int64_t run : { 4096, 100, 0, }) {
        test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 2, 16, 4096, 2304, 8, 1, GGML_TYPE_F16, false, false, false, run));
    }

    // small batches with many query heads per K/V head: the sibling heads can share one matrix tile (GGML_METAL_FA_GQA_MATRIX)
    for (int nr2 : { 2, 4, 6, 8, 16, }) {
        for (int kv : { 256, 2100, 4096, }) {
            for (int nb : { 1, 2, 3, 4, 5, 9, 17, }) {
                for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, }) {
                    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {nr2, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV));
                }
            }
        }
    }
    for (int hs : { 64, 256, 512, }) {
        for (int nb : { 1, 3, 9, 33, }) {
            for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_Q8_0, }) {
                test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 2, {8, 2}, 2048, nb, true,  false, 0, 0,     GGML_PREC_F32, type_KV, type_KV));
                test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 2, {8, 1}, 2110, nb, true,  true,  0, 0,     GGML_PREC_F32, type_KV, type_KV));
                test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 2, {8, 1}, 2110, nb, false, true,  0, 50.0f, GGML_PREC_F32, type_KV, type_KV));
                test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 2, {8, 1}, 2048, nb, true,  false, 0, 0,     GGML_PREC_F32, type_KV, type_KV, {0, 2, 1, 3}));
            }
        }
    }

    // asymmetric head_dim (hsk != hsv) with one or both sides not 64-aligned
    test_cases.emplace_back(new test_flash_attn_ext(72, 64, 4, {1, 1}, 256, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 72, 4, {1, 1}, 256, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(65, 67, 4, {1, 1}, 113, 75, true, true, 8.0f, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 3));
    test_cases.emplace_back(new test_flash_attn_ext(65, 67, 4, {1, 1}, 17, 75, false, false, 0, 1.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 3));
    test_cases.emplace_back(new test_flash_attn_ext(65, 67, 4, {1, 1}, 113, 75, false, false, 0, 1.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 3));

    for (int nb : { 1, 2, 3, 4, 5, 8 }) {
        for (int kv : { 256, 1024 }) {
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {3, 1}, kv, nb, true, true, 0, 0, GGML_PREC_F32,
                GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 0, 24));
        }
    }

    // a negative max_bias disables ALiBi, it must not select the banded MMA branch
    for (bool sinks : {true, false}) {
        test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 32, true, sinks, -2.0f, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }

    // mixed quant and Q1_0 test cases
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 256, 1, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_Q1_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 128, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q1_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 64, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q2_0, GGML_TYPE_Q2_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q2_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 128, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q2_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 64, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q2_0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 128, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {1, 1}, 128, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 256, 32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 4, {1, 1}, 256, 32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, 1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, 1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0));
    // prefill over a quantized cache in the cache layout, long enough that coopmat2 converts it to f16 first
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {8, 1}, 8192, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {8, 1}, 8192, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL, {0, 2, 1, 3}, false));
    // FP8 cache, dense cache layout, long prefill over the dequant-KV path
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {8, 1}, 8192, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 2, 1, 3}, false));

    // Only the kernels of AMD cards that sum in FP32.
    if (ggml_backend_reg_by_name("ROCm")) {
        for (int64_t hs : { 64, 72, 128, 256 }) {
            test_cases.emplace_back(new test_flash_attn_ext_large_sum(hs, 1, 512));
        }
        test_cases.emplace_back(new test_flash_attn_ext_large_sum(512, 8, 64));
        test_cases.emplace_back(new test_flash_attn_ext_large_sum(512, 8, 64, GGML_TYPE_Q8_0));
        // the matrix kernel of RDNA3 and RDNA4: 4 and 3 Q heads per K/V head
        for (int64_t hs : { 64, 128, 256 }) {
            test_cases.emplace_back(new test_flash_attn_ext_large_sum(hs, 4, 512));
        }
        test_cases.emplace_back(new test_flash_attn_ext_large_sum(128, 3, 512, GGML_TYPE_Q8_0));
    }
    // picture encoders: no mask, thousands of cells, and tiles with fewer queries than columns
    for (int64_t hs : { 64, 72, 80, 96, 112, 128, 256 }) {
        test_cases.emplace_back(new test_flash_attn_ext_spread(hs, 4096, 200));
    }
    for (int64_t kv : { 740, 2956, 8284 }) {
        test_cases.emplace_back(new test_flash_attn_ext_spread(64, kv, 128));
    }
    // long texts: a mask and one sum per query over 98,304 cells. Only NVIDIA cards have the FP32 total, one FP16 sum does not pass
    if (ggml_backend_reg_by_name("CUDA")) {
        for (int64_t hs : { 64, 128, 256, 512 }) {
            test_cases.emplace_back(new test_flash_attn_ext_spread(hs, 98304, 128, 4, true));
        }
        test_cases.emplace_back(new test_flash_attn_ext_spread(256, 98304, 128, 1, true));
        // with fewer queries the cells of a query are split over many CUDA blocks and one FP16 sum is good enough to pass
        test_cases.emplace_back(new test_flash_attn_ext_spread(96, 98304, 1280, 1, true));
        test_cases.emplace_back(new test_flash_attn_ext_spread(96, 98304, 384, 4, true));
        // large values in a long text: the weighted sum does not fit into FP16. With 16 one FP16 sum stops at 32,768
        test_cases.emplace_back(new test_flash_attn_ext_spread(256, 98304, 128, 4, true, 16.0f));
        for (int64_t hs : { 96, 128, 512 }) {
            test_cases.emplace_back(new test_flash_attn_ext_spread(hs, 98304, 128, 4, true, 32.0f));
        }
        test_cases.emplace_back(new test_flash_attn_ext_spread(64, 98304, 512, 1, false, 32.0f));
    }

    // F16 decode in the cache layout: 4 to 32 query heads per KV head, sinks, no mask, 2 sequences
    for (int nr2 : { 4, 12, 16, 32, }) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 32 / nr2, {nr2, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    }
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {5, 1}, 2048, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {16, 1}, 8192, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {16, 1}, 8192, 1, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {16, 2}, 8192, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    for (int hs : {32, 64, 96, 128, 192, 256, 512}) {
        for (ggml_type type_K : {GGML_TYPE_F16, GGML_TYPE_F8_E4M3}) {
            test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, type_K, GGML_TYPE_F8_E4M3));
        }
    }

    test_cases.emplace_back(new test_flash_attn_ext( 96,  64, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(128,  96, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    // cache layout with an odd head count, K/V rows aligned to 16 but not 32 bytes
    test_cases.emplace_back(new test_flash_attn_ext( 48,  48, 3, {1, 1}, 1024, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(144, 144, 3, {1, 1}, 1024, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 2, 1, 3}, false));

    // bidirectional (unmasked) square self-attention (n_q == n_kv > 1, mask == nullptr)
    test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 4, {1, 1}, 64, 64, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 64, 64, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // q8_0 KV cases: decode and prompt batches, KV pad, permuted KV, feature flags, and long context
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},   113,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1024,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1024,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 2},  1025,   1, true, true,  8, 30, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1025,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 16384,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    // F16 KV cases: staged single-token decode at G >= 6, dense mask at 2 KV heads, unstaged single token above 16 heads per KV head
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {8, 1}, 1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {17, 1}, 1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // Dense Q8 KV pre-dequantization: both query thresholds and a partial final tile.
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 1, {8, 1}, 4096, 1024, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 1, {8, 1}, 8192,  512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 1, {8, 1}, 8193,  513, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));

    // Grouped decode uses Q's head stride, which is not eight-element aligned here.
    for (int nb : {1, 3}) {
        for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {2, 1}, 512, nb, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 2, 1, 3}, false, false, 0, 4));
        }
    }

    // q4_0 and q8_0 KV in the tile kernel: 256 at 32 Q columns per block (nbatch_K 64), and large heads under the 64 column cap
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, { 8, 1}, 512, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 2, { 8, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 1, {32, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, { 4, 1}, 512, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 2, { 4, 1}, 512, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 1, 2, 3}, true, true));

    // MLA shape: the V cache is a sub-view of the K cache, with quantized KV
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1},  113,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1}, 1024,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1},  129,  75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));

    // Quantized and asymmetric KV tiled prefill (nb >= 64)
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, true,  8, 30, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_F16,  GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 4, {1, 1},  129,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_F16,  GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext(256, 128, 2, {4, 1},  129,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1},  129,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_Q1_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1},  129,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q2_0, GGML_TYPE_Q2_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1},  129,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1}, 1024,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1}, 4096,  24, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {8, 1}, 4096,  24, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false));

    // Two interleaved Q8 KV heads, one shared mask and eight queries per KV head.
    for (const int kv : {32768, 33024}) {
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, {8, 1}, kv, 4, true, false, 0, 0,
            GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false, false));
    }

    // Sparse mask hint: supported decode/prefill layouts and dense fallbacks.
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 2}, 4096, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  768));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,   512));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 2}, 4096, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,   768));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2304));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, { 8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));

    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 4, true, false, 8.0f, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));

    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int64_t nb : {1, 2}) {
            test_cases.emplace_back(new test_flash_attn_ext_masked_kv(TEST_FA_MASK_SWA,     512, 128, 4, {1, 1}, 2048, nb, type_KV));
            test_cases.emplace_back(new test_flash_attn_ext_masked_kv(TEST_FA_MASK_SWA,     100,  64, 2, {4, 1}, 1024, nb, type_KV));
            test_cases.emplace_back(new test_flash_attn_ext_masked_kv(TEST_FA_MASK_PAD,     700, 256, 2, {2, 1}, 1024, nb, type_KV));
            test_cases.emplace_back(new test_flash_attn_ext_masked_kv(TEST_FA_MASK_PAD,       5, 128, 4, {1, 2},  256, nb, type_KV));
            test_cases.emplace_back(new test_flash_attn_ext_masked_kv(TEST_FA_MASK_BLOCKS,   64, 128, 2, {4, 1}, 4096, nb, type_KV));
            test_cases.emplace_back(new test_flash_attn_ext_masked_kv(TEST_FA_MASK_BLOCKS,   48, 256, 2, {1, 1}, 1024, nb, type_KV));
        }
    }

    // flash attention over a list of K/V rows per slice (unified KV cache)
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows_padding(1));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows_padding(8));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows_padding(1, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows_padding(8, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 257, 3, 2, GGML_TYPE_F16, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(64, 2, 1, 1000, 257, 256, 2, GGML_TYPE_F16, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 1, 4096, 256, 1, 2, GGML_TYPE_F16, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 8, 4, 4096, 1024, 64, 2, GGML_TYPE_F16, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 256, 8, 2, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 256, 256, 2, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(64, 2, 1, 1000, 257, 256, 2, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(96, 2, 1, 1000, 512, 256, 2, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 256, 256, 2, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 257, 3, 2, GGML_TYPE_F8_E4M3, true, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(64, 2, 1, 1000, 257, 256, 2, GGML_TYPE_F8_E4M3, true, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(512, 2, 2, 1000, 256, 64, 2, GGML_TYPE_F8_E4M3));
    for (int64_t nb : {1, 3, 8, 64, 512}) {
        for (int64_t n_slices : {1, 4}) {
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 4096, 1024, nb, n_slices));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 8, 4, 4096, 512,  nb, n_slices));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 256,  nb, n_slices));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q8_0));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q4_0));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q5_1));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q5_0));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q4_1));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_IQ4_NL));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(512, 2, 8, 4096, 1024, nb, n_slices));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 8, 2, 4096, 1280, nb, n_slices));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(512, 2, 8, 4096, 1024, nb, n_slices, GGML_TYPE_Q8_0));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 8, 2, 8192, 1280, nb, n_slices, GGML_TYPE_Q8_0));
        }
    }
    // 8-row lists shorter than the cache but long enough for the mask opt
    for (bool shifted : { false, true }) {
        for (int64_t nb : { 1, 3, 8, 64 }) {
            for (int64_t n_slices : { 3, 4 }) {
                test_cases.emplace_back(new test_flash_attn_ext_kv_rows_uneven(256, 2, 8, 4096, nb, n_slices, GGML_TYPE_F16, shifted));
                test_cases.emplace_back(new test_flash_attn_ext_kv_rows_uneven(128, 2, 8, 2304, nb, n_slices, GGML_TYPE_BF16, shifted));
            }
        }
    }
    // several lists that together are longer than the cache and than 16384 rows: a backend may copy the rows in groups of chats
    for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0 }) {
        test_cases.emplace_back(new test_flash_attn_ext_kv_rows_uneven(128, 2, 4, 8192, 64, 3, type_KV, false));
        test_cases.emplace_back(new test_flash_attn_ext_kv_rows_uneven(128, 2, 4, 6144, 130, 4, type_KV, true));
    }
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows_uneven(512, 2, 8, 6144, 64, 4, GGML_TYPE_F16, false));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows_uneven(256, 8, 1, 6144, 128, 5, GGML_TYPE_F16, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 8192, 4608, 8, 4));
    for (ggml_type type_KV : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        for (int64_t hs : { 64, 128, 256, 512 }) {
            for (int64_t nb : { 1, 3 }) {
                test_cases.emplace_back(new test_flash_attn_ext_kv_rows_runs(hs, 2, 6, 3000, 1280, nb, 2, type_KV));
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 8192, 4608, 8, 4, GGML_TYPE_Q8_0));
    // later queries need K/V blocks that the first ones mask out
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(40, 2, 2, 8192, 4608, 8, 4, GGML_TYPE_F16, false, false, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 8192, 4608, 8, 4, GGML_TYPE_F16, false, false, true));
    // decode: one token per slice, non-f16 K/V take the vec kernel
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int64_t n_slices : {1, 3, 8}) {
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 12, 8192, 2304, 1, n_slices, type_KV));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 4, 5000, 512, 2, n_slices, type_KV));
        }
    }
    // QSA prefill: a few tokens per slice over their group's cells
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        for (int64_t nb : {2, 7, 8}) {
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 12, 32768, nb*2304, nb, 4, type_KV));
        }
    }
    // many lists over a short quantized cache (f16 copy of the whole cache)
    for (ggml_type type_KV : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int64_t nb : {1, 8}) {
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 3000, 2304, nb, 16, type_KV));
        }
    }

    // flash attention with an indexed bias (Inkling 2 relative-position bias)
    for (bool kv_rows : {false, true}) {
        for (int64_t nb : {1, 7, 65}) {
            for (int64_t n_stream : {1, 2}) {
                test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, nb, n_stream, 17, kv_rows));
            }
        }
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed( 64, 2, 3, 768,  7, 2,   17, kv_rows, false));
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 8, 3, 512, 65, 1, 1025, kv_rows));
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, 1, 1, 17, kv_rows, true, GGML_TYPE_F8_E4M3));
        for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, 1, 1, 17, kv_rows, true, type));
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, 7, 2, 17, kv_rows, true, type));
        }
        // q4_0 KV with a partial last KV tile (700 is not a multiple of nbatch_fa 64)
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 700, 7, 2, 17, kv_rows, true, GGML_TYPE_Q4_0));
        for (int64_t nb : {1, 7}) {
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 700, nb, 2, 17, kv_rows));
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, nb, 2, 17, kv_rows, true,  GGML_TYPE_F16, 10.0f));
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, nb, 2, 17, kv_rows, false, GGML_TYPE_F16, 0.0f, true));
        }
    }
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0}) {
        for (int64_t nb : {1, 4, 64}) {
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 2048, nb, 2, 33, false, true, type, 0.0f, false, true));
        }
    }
    for (int64_t nb : {1, 4}) {
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 4096, nb, 2, 33, false, true, GGML_TYPE_F16, 0.0f, false, false, 512));
    }
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(256, 2, 3, 768, 65, 2, 17));
    // the heads of Inkling 2 beside idle chats, steps of 1 to 4 tokens skip the masked tiles (above 8192 cells with GGML_CUDA_SKIP_IDLE_CELLS=1)
    for (int64_t nb : { 1, 3, 4 }) {
        for (int64_t kv : { 4096, 12288 }) {
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 8, 3, kv, nb, 1, 1025, false, true, GGML_TYPE_F16, 0.0f, false, true, 0, true));
        }
    }
    for (int64_t hs : {128, 256}) {
        for (int64_t nb : {1, 7, 65}) {
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(hs, 2, 3, 1000, nb, 2, 17));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 8, 3, 1100, 256, 2, 33, false, true, GGML_TYPE_F16, 0.0f, false, true));
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 1100,   7, 2, 33, false, true, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(72, 2, 3, 545, 65, 1, 17, false, true, GGML_TYPE_F16, 10.0f, true));
    // the CUDA mma kernel is used from 64 columns on NVIDIA and from 9 or 17 columns on AMD, grouped Q heads count as columns
    for (int64_t nb : {12, 20, 64}) {
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 4, 768, nb, 2, 17));
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed( 64, 2, 2, 768, nb, 2, 17, false, false));
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, nb, 2, 17, false, true, GGML_TYPE_F16, 10.0f));
    }
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 1000, 65, 2, 17, false, true, GGML_TYPE_F16, 10.0f, true));
    // on Turing and newer GQA 12 uses MMA tiles of 8 Q heads and pads the second group, 4 queries stay on the tile kernel
    for (int64_t nb : {4, 65}) {
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 1, 12, 768, nb, 2, 17));
    }
    // at the 64 column MMA cutoff on Turing and newer: GQA 2 in groups of 2 (also with a fully masked query), GQA 3 pads 1 of 4 Q heads, GQA 12 pads the second group of 8
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2,  2, 768, 32, 2, 17));
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2,  2, 768, 32, 2, 17, false, true, GGML_TYPE_F16, 10.0f, true));
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed( 64, 2,  3, 768, 16, 2, 17));
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed( 64, 1, 12, 768,  8, 2, 17));
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 1, 12, 768,  8, 2, 17, false, true, GGML_TYPE_F16, 10.0f));

    // Head and KV tails in non-causal vision attention.
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 4, {1, 1}, 64, 65, false, false));
    test_cases.emplace_back(new test_flash_attn_ext(80, 80, 4, {1, 1}, 65, 65, false, false));
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 4, {1, 1}, 65, 65, false, false));

    // Sliding windows without the sparse hint: circular cache slots, empty splits, and partial blocks.
    for (int64_t gqa : {1, 6}) {
        for (int64_t nb : {1, 4}) {
            for (int64_t shift : {0, 129}) {
                test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2560, nb, 512, shift));
            }
        }
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2573, 4,  512, 29));
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2573, 4,    1));
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2560, 1,    0));
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2560, 4,    0));
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2560, 4, 2560));
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2560, 4,  512, 129, true));
    }
    test_cases.emplace_back(new test_flash_attn_ext_swa(2, 6, 2048, 8, 512, 129));

    // Gemma-4-26B-A4B global-attention shapes (head 512, 2 KV heads, GQA 8, Q permuted, K/V cache views): the
    // GGML_HIP_FA_WMMA_512 prompt tiles at -ub 512 (end of an 8K prompt) and -ub 2048 (Studio's spilled 16 GB plan),
    // plus the n_q = 8 / 9 boundary (8 stays on the tile kernel) and the 3-token MTP verify width.
    for (const auto & [kv, nb] : std::vector<std::pair<int64_t, int64_t>>{{8192, 512}, {4096, 2048}, {4096, 9}, {4096, 8}, {16384, 3}}) {
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, {8, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32,
            GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, true, false));
    }
    // the same kernel with F16 and Q8_0 K/V, 4 (stays on the tile kernel), 8 and 16 query heads per K/V head, 9 = its first width,
    // 75 = a partial tile; its value sum has blocks of 512 cells: none, one that ends with the cells, and several
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        for (int kv : {256, 512, 544, 2048}) {
            for (int nb : {9, 75, 512}) {
                for (int gqa : {4, 8, 16}) {
                    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {gqa, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32,
                        type_KV, type_KV, {0, 2, 1, 3}, true, false));
                }
            }
        }
    }

    // sparse mask with large batch size
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,   512));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,  2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));

    // sparse attn (qwen4 shape - gqa 12)
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 4096,  1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, {12, 2}, 8192, 67, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));

    // sparse mask + quantized cache
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096,  1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096,  1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, false, 512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, false, 512));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096,  1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, true,  512));

    // Qwen QSA: 256/256, gqa 12, budget 2048.
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    // quantized cache, deep enough to take the sparse path
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, false, 2048));
    // sparse decode over a q8_0 / q4_0 cache in the KV cache layout (cells of all heads, {0, 2, 1, 3}): converts only the selected rows
    for (auto [type_K, type_V] : std::vector<std::pair<ggml_type, ggml_type>>{
            {GGML_TYPE_Q8_0, GGML_TYPE_Q8_0}, {GGML_TYPE_Q4_0, GGML_TYPE_Q4_0}, {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}, {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}}) {
        for (int64_t gqa : {4, 6, 8, 12, 16}) {
            for (int64_t kv : {4096, 16384, 65536}) {
                test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {gqa, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, type_K, type_V, {0, 2, 1, 3}, false, false, 2048));
            }
        }
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 16384, 1, true, true, 0, 0, GGML_PREC_F32, type_K, type_V, {0, 2, 1, 3}, false, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 2}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, type_K, type_V, {0, 2, 1, 3}, false, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {12, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, type_K, type_V, {0, 2, 1, 3}, false, false, 2048));
        for (int64_t nb : {2, 3, 4, 8, 64}) {
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 16384, nb, true, false, 0, 0, GGML_PREC_F32, type_K, type_V, {0, 2, 1, 3}, false, false, 2048));
        }
        // MTP verify rows x concurrent conversations in one unified cache: 2-3 rows each, up to 4 conversations
        for (int64_t nb : {2, 3, 6, 9, 12}) {
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {8, 1}, 65536, nb, true, false, 0, 0, GGML_PREC_F32, type_K, type_V, {0, 2, 1, 3}, false, false, 2048));
        }
    }
    // single head with quantized K (MMQ on Vulkan)
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 1, 1}, 8192, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 1, 1}, 8192, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, {0, 1, 2, 3}, true, false, 512));
    // KV not a multiple of the compaction workgroup size.
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 5003, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));

    // Long-context sparse attention selection: sparse tiles and dense fallbacks.
    test_cases.emplace_back(new test_flash_attn_ext( 72,  72, 2, {12, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext( 80,  80, 2, {12, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {12, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {12, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 2, {32, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1},  4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  256));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, { 2, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, { 2, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 1, {32, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 1, {64, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {16, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {32, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,   512));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 2},  4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  256));

    // GCN sparse attention with independent masks for multiple query tokens.
    for (int64_t nq : {2, 4, 8, 9, 16}) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 16384, nq, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    }
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192,  8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 4096,  8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {12, 1}, 32768,  8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 2}, 16384,  4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));

    // Chunked sparse mask compaction (CUDA): 256/256 with GQA 8 takes the sparse MMA kernel with ncols1 8 for more than 4
    // queries when kv >= 16*n_kv_max, with ncols1 1 for up to 4 queries when kv >= 2*nb*n_kv_max; kv a multiple of 256.
    // int4 (vec) kernels: 16 chunks (the 4096 threshold), 17 chunks, 130 chunks, partial tile (nb % 8 != 0), the 512 query batch.
    for (auto [kv, nb, n_kv_max] : std::initializer_list<std::array<int64_t, 3>>{
            { 4096,  64,   256}, { 4352,  61,   272}, {33280,  64,  2080}, {33280, 509,  2048}, {33280, 512,  2048},
            // ncols1 1: one list per query; 65792 cells use 512 cell chunks and a partial last chunk
            { 4096,   1,  2048}, {33280,   1, 16384}, {33280,   3,  4096}, {65792,   2,  8192}}) {
        test_cases.emplace_back(new test_flash_attn_ext_sparse_compact(256, 8, kv, nb, n_kv_max, false));
    }
    // scalar kernels: the mask sequence stride is not a multiple of 16 bytes (data and rows stay aligned)
    for (auto [kv, nb, n_kv_max] : std::initializer_list<std::array<int64_t, 3>>{
            {33280,  64,  2080}, {33280,  61,  2048}, { 4352,   2,  1024}, { 4352,   1,  2048}}) {
        test_cases.emplace_back(new test_flash_attn_ext_sparse_compact(256, 8, kv, nb, n_kv_max, true));
    }
    // kv not a multiple of 256: no GQA tile on CUDA, the dense kernel (control)
    test_cases.emplace_back(new test_flash_attn_ext_sparse_compact(256, 8, 33000, 64, 2048, false));

    // Sparse gather: native block sizes, padded slots, and head/batch strides.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL}) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 96, 2, {8, 2}, 5003, 3, true, false, 0, 0, GGML_PREC_F32, type, type, {0, 1, 2, 3}, true, false, 257));
    }
    test_cases.emplace_back(new test_flash_attn_ext(128, 96, 2, {8, 2}, 5003, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_F16, {0, 2, 1, 3}, true, false, 257));
    test_cases.emplace_back(new test_flash_attn_ext(128, 96, 2, {8, 2}, 5003, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, {0, 2, 1, 3}, true, false, 257));
    test_cases.emplace_back(new test_flash_attn_ext(128, 96, 2, {8, 2}, 5003, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_F32, {0, 1, 2, 3}, true, false, 257));
    test_cases.emplace_back(new test_flash_attn_ext(128, 96, 2, {8, 2}, 5003, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F32, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 257));

    // more V-is-sub-view-of-K cases: other head shapes, and full views with equal head sizes
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 1, {32, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 4, {8, 1},  512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1},  512, 8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(64,  64,  4, {1, 1},  512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));

    // large-KV F16 cases (Qwen3.6-27B geometry and a llama-class control): the upstream matrix
    // stops at kv=1024, blind to long-context FA bugs (e.g. the oneDNN SDPA ordering race on BMG).
    for (int64_t kv : { 4096, 16384 }) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, kv, 512, true, false, 0, 0,
                                                        GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, kv, 512, true, false, 0, 0,
                                                        GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }
    test_cases.emplace_back(new test_flash_attn_ext_banded( 64, 2, 1,  8,  8,   8, 1, GGML_TYPE_F32,  GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext_banded(128, 8, 2, 16, 16,   8, 1, GGML_TYPE_F16,  GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext_banded( 64, 8, 2,  1, 64,   8, 1, GGML_TYPE_F32,  GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext_banded(128, 8, 2, 64, 64,   8, 2, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_banded( 64, 8, 1, 64, 64, 512, 1, GGML_TYPE_F16,  GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext_banded(128, 8, 2, 17, 33,   8, 1, GGML_TYPE_F16,  GGML_TYPE_F16, true));
    // Inkling 2 at a few tokens (a speculative verify batch): 24 Q heads on 8 KV heads, cells split one tile per block
    for (int64_t n_q : {2, 3, 4, 8}) {
        for (int64_t n_kv : {64, 256, 1088}) {
            for (int mask_kind : {1, 3}) {
                test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, n_q, n_kv, 1024, mask_kind, GGML_TYPE_F16, GGML_TYPE_F32, 1));
            }
        }
    }
    // a fully masked query is 0, also on the FA kernel the op delegates to without sinks
    for (int64_t n_kv : {64, 4096}) {
        test_cases.emplace_back(new test_flash_attn_ext_banded(128, 8, 2,  1, n_kv, 32, 4, GGML_TYPE_F16,  GGML_TYPE_F32));
        test_cases.emplace_back(new test_flash_attn_ext_banded( 64, 8, 2, 33, n_kv, 32, 4, GGML_TYPE_Q8_0, GGML_TYPE_F32));
    }
    // layouts and masks backends may refuse: K/V rows padded off a 4-element boundary, a mask wider than K, and (banded)
    // K/V head counts that differ. Left out: plain FA with a padded F16 K or V, which CUDA FA reads in place: wrong for
    // F16/F16, and an abort on rows off a 4-byte boundary since the FA loads take half2 strides (ggml-org#32901)
    //                                                   banded,   d, nh, n_q, n_kv, type_k,          type_v,     hk, hv, pad, mask_cols
    for (int64_t n_q : { 1, 33 }) {
        test_cases.emplace_back(new test_flash_attn_ext_kv_layout(true, 128, 4, n_q, 64, GGML_TYPE_F16, GGML_TYPE_F16, 2, 2, 1, 64));
    }
    for (bool banded : { false, true }) {
        if (banded) {
            test_cases.emplace_back(new test_flash_attn_ext_kv_layout(banded, 128, 4,  1,  64, GGML_TYPE_F16,  GGML_TYPE_Q8_0, 2, 2, 1,  64));
            test_cases.emplace_back(new test_flash_attn_ext_kv_layout(banded, 128, 4, 33,  64, GGML_TYPE_F16,  GGML_TYPE_Q8_0, 2, 2, 1,  64));
        }
        test_cases.emplace_back(new test_flash_attn_ext_kv_layout(banded, 128, 4, 20,  64, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, 2, 2, 0, 128));
        test_cases.emplace_back(new test_flash_attn_ext_kv_layout(banded, 128, 4, 20,  64, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, 2, 2, 0,  64));
    }
    test_cases.emplace_back(new test_flash_attn_ext_kv_layout(true, 128, 4, 1, 64, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, 2, 1, 0, 64));
    // cells that are not the positions: several sequences in a unified cache, a wrapped SWA ring
    for (ggml_type kv_type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        // decode (one token per sequence: the decode kernel up to 8 or 32 queries), short and long prefill (MMA tiles)
        for (int64_t nq : {1, 4, 17, 33, 64, 130}) {
            test_cases.emplace_back(new test_flash_attn_ext_banded_pos(128, 8, 2, nq, 1024, 256, 1, 4, 1, kv_type, GGML_TYPE_F32));
            test_cases.emplace_back(new test_flash_attn_ext_banded_pos( 64, 8, 1, nq,  512,  64, 2, 1, 2, kv_type, GGML_TYPE_F32));
        }
    }
    // every quantized K/V type of the cache, and mixed K/V types: decode (split-KV) and prefill (MMA)
    for (ggml_type kv_type : {GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1}) {
        for (int64_t nq : {1, 4, 33, 64}) {
            test_cases.emplace_back(new test_flash_attn_ext_banded_pos(128, 8, 2, nq, 1024, 256, 1, 4, 1, kv_type, GGML_TYPE_F32));
            test_cases.emplace_back(new test_flash_attn_ext_banded_pos(128, 8, 2, nq,  512,  64, 2, 1, 2, kv_type, GGML_TYPE_F32));
        }
    }
    for (auto kv : std::vector<std::pair<ggml_type, ggml_type>>{ {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}, {GGML_TYPE_Q8_0, GGML_TYPE_F16},
            {GGML_TYPE_F16, GGML_TYPE_Q8_0}, {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0} }) {
        for (int64_t nq : {4, 17, 64, 130}) {
            test_cases.emplace_back(new test_flash_attn_ext_banded_pos(128, 8, 2, nq, 1024, 256, 1, 4, 1, kv.first, GGML_TYPE_F32, kv.second));
            test_cases.emplace_back(new test_flash_attn_ext_banded_pos(128, 8, 2, nq,  512,  64, 2, 1, 2, kv.first, GGML_TYPE_F32, kv.second));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext_banded_pos(128, 48, 8,   1, 4096, 1024, 1, 4, 1, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext_banded_pos(128, 48, 8,  64, 4096, 1024, 1, 3, 1, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext_banded_pos(128, 48, 8, 512, 2048,  512, 2, 1, 2, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext_banded_pos(128,  8, 2,  33,  700,   32, 1, 2, 2, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_banded_pos( 64,  8, 2,   7,  300,   16, 2, 1, 1, GGML_TYPE_F16, GGML_TYPE_F16));
    for (int sinks : {1, 2}) {
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks( 64, 8, 2,  1,  64,  8, 1, GGML_TYPE_F32, GGML_TYPE_F32, sinks));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 8, 2, 33,  64, 16, 2, GGML_TYPE_F16, GGML_TYPE_F32, sinks));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 8, 1, 64, 256, 32, 2, GGML_TYPE_F32, GGML_TYPE_F32, sinks));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 48, 8, 1, 4096, 1024, 2, GGML_TYPE_F32, GGML_TYPE_F32, sinks));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 48, 8, 4, 2048, 1024, 2, GGML_TYPE_F16, GGML_TYPE_F32, sinks));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks( 64,  8, 2, 1, 1000,    8, 1, GGML_TYPE_F32, GGML_TYPE_F32, sinks));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128,  8, 2,   16,    16,   8, 1, GGML_TYPE_F16,  GGML_TYPE_F32,  sinks));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks( 64,  4, 1,   77,  1000,   8, 1, GGML_TYPE_F16,  GGML_TYPE_F16,  sinks));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128,  4, 2,   64,   300,  16, 0, GGML_TYPE_F16,  GGML_TYPE_F32,  sinks));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128,  8, 2,  100,   100,  64, 1, GGML_TYPE_BF16, GGML_TYPE_BF16, sinks));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128,  8, 2,   65,   333,  32, 2, GGML_TYPE_F16,  GGML_TYPE_F32,  sinks, true));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128,  6, 1,   17, 16403, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32,  sinks));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 48, 8,  512,  4096, 1024, 2, GGML_TYPE_F16, GGML_TYPE_F32,  sinks));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128,  8, 2,  512,  4096, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32,  sinks));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128,  8, 1, 2048,  2048, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32,  sinks));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128,  8, 1,  511, 16403, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32,  sinks));
    }
    // quantized K/V cache: q8_0 / q4_0 tiles, other types via an F16 copy, scalar kernels for small n_q
    for (ggml_type kv_type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_1 }) {
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128,  8, 2,  64,  300,   16, 2, kv_type, GGML_TYPE_F32, 2));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks( 64,  4, 1,  77, 1000,    8, 1, kv_type, GGML_TYPE_F32, 1));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128,  8, 2,  65,  333,   32, 2, kv_type, GGML_TYPE_F32, 2, true));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 48, 8,   1, 4096, 1024, 2, kv_type, GGML_TYPE_F32, 2));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 48, 8, 512, 3000, 1024, 1, kv_type, GGML_TYPE_F32, 2));
        test_cases.emplace_back(new test_flash_attn_ext_banded(128, 8, 2, 64, 64, 8, 2, kv_type, GGML_TYPE_F32));
    }
    test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 8, 1, 512, 32768, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32, 2));
    // small ubatches over a padded n_kv (Inkling-2-Mini decode): empty cells past the sequence are masked
    for (ggml_type kv_type : { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        for (int64_t n_q : { 1, 2, 3, 4, 8, 16, 32 }) {
            test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, n_q, 4096, 1280, 3, kv_type, GGML_TYPE_F32, 2));
        }
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, 1, 256, 1280, 3, kv_type, GGML_TYPE_F32, 2));
        for (int64_t n_q : { 3, 8, 48 }) {
            test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, n_q, 4096, 1280, 3, kv_type, GGML_TYPE_F32, 2, true));
        }
    }
    // the other cache types and mixed K/V, read in place by the decode kernel up to 32 queries
    for (auto [kt, vt] : std::vector<std::pair<ggml_type, ggml_type>>{
             { GGML_TYPE_Q4_1, GGML_TYPE_Q4_1 }, { GGML_TYPE_Q5_0, GGML_TYPE_Q5_0 }, { GGML_TYPE_Q5_1, GGML_TYPE_Q5_1 },
             { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }, { GGML_TYPE_Q8_0, GGML_TYPE_F16 }, { GGML_TYPE_F16, GGML_TYPE_Q8_0 } }) {
        for (int64_t n_q : { 1, 2, 3, 8, 9, 16, 32, 33 }) {
            test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, n_q, 4096, 1280, 3, kt, GGML_TYPE_F32, 2, false, vt));
        }
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, 1, 256, 1280, 3, kt, GGML_TYPE_F32, 2, false, vt));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, 3, 4096, 1280, 3, kt, GGML_TYPE_F32, 2, true, vt));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks( 64,  8, 2, 3, 1000,    8, 1, kt, GGML_TYPE_F32, 2, false, vt));
    }
    // causal without a mask (a cache of one sequence): decode, small, scalar, split and tensor-core shapes, every cache type
    for (ggml_type kv_type : { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_1 }) {
        for (int64_t n_q : { 1, 3, 17, 64, 512 }) {
            test_cases.emplace_back(new test_flash_attn_ext_banded_causal(128, 24, 8, n_q, 4096, 1280, kv_type, 2));
        }
        test_cases.emplace_back(new test_flash_attn_ext_banded_causal( 64,  8, 2,  77,  1000,    8, kv_type, 1));
        test_cases.emplace_back(new test_flash_attn_ext_banded_causal(128,  8, 1, 511, 16403, 1024, kv_type, 2));
        test_cases.emplace_back(new test_flash_attn_ext_banded_causal(128,  8, 2,  65,   333,   32, kv_type, 2, true));
    }
    // causal without a mask over cell positions: decode (vec), MMA and split shapes
    for (ggml_type kv_type : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        for (int64_t n_q : { 1, 17, 512 }) {
            test_cases.emplace_back(new test_flash_attn_ext_banded_causal_pos(128, 24, 8, n_q, n_q == 512 ? 2048 : 1000, 1280, kv_type));
        }
        test_cases.emplace_back(new test_flash_attn_ext_banded_causal_pos(64, 8, 2, 17, 700, 64, kv_type));
        for (int64_t n_q : { 1, 4, 17, 300 }) {
            test_cases.emplace_back(new test_flash_attn_ext_banded_causal_pos(128, 24, 8, n_q, 12288, 1280, kv_type, true));
        }
    }
    // K/V the MMA kernel does not read take the split kernel
    for (ggml_type kv_type : { GGML_TYPE_F32, GGML_TYPE_Q5_1 }) {
        test_cases.emplace_back(new test_flash_attn_ext_banded_causal_pos(128, 24, 8, 17, 1000, 1280, kv_type));
        test_cases.emplace_back(new test_flash_attn_ext_banded_causal_pos(128, 24, 8, 300, 1000, 1280, kv_type));
    }

    // Inkling-2-Small shapes
    for (int64_t n_q : { 1, 3, 8, 512 }) {
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 48, 8, n_q, 9000, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32, 2));
    }
    test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 48, 8, 2048, 4096, 1024, 1, GGML_TYPE_F16,  GGML_TYPE_F32, 2));
    test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 48, 8,  512, 3000, 1024, 2, GGML_TYPE_BF16, GGML_TYPE_F32, 2));
    // Inkling-2-Mini shapes
    for (int64_t n_q : { 33, 512 }) {
        for (int64_t n_kv : { 4096, 32785 }) {
            for (int mask_kind : { 1, 2 }) {
                test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, n_q, n_kv, 1024, mask_kind, GGML_TYPE_F16, GGML_TYPE_F32, 2));
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext_banded_large_rel(128, 24, 8, 512, 9000, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32, 2));
    for (int64_t n_q : { 33, 100 }) {
        for (int64_t n_kv : { 300, 1000 }) {
            for (int mask_kind : { 0, 1, 2 }) {
                test_cases.emplace_back(new test_flash_attn_ext_banded_tight(128, 24, 8, n_q, n_kv, 96, mask_kind, GGML_TYPE_F16, GGML_TYPE_F32, 2));
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext_banded_tight(128, 24, 8, 100, 1000, 96, 2, GGML_TYPE_F16,  GGML_TYPE_F16,  2));
    // interleaved K/V cache views with a ragged n_kv: the pad pass must stay inside K/V
    for (int64_t n_kv : { 72, 1000 }) {
        for (int mask_kind : { 0, 1 }) {
            test_cases.emplace_back(new test_flash_attn_ext_banded_layout(128, 24, 8, 33, n_kv, 96, mask_kind, GGML_TYPE_F16, GGML_TYPE_F32, 2, true));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext_banded_layout(128, 24, 8, 512, 4161, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32, 2, true));
    test_cases.emplace_back(new test_flash_attn_ext_banded_layout( 64,  8, 2,  77,  333,   16, 2, GGML_TYPE_F32, GGML_TYPE_F32, 1, true));
    // shapes beyond the cache layout (backends may refuse some):
    //            d, nh, nkv, n_q, n_kv, ext, mk, kv type,     seq, rel_bc, m_heads, m_seq_bc, m_rows, m_cols, q_perm, s_seq
    test_cases.emplace_back(new test_flash_attn_ext_banded_shapes(128, 8, 2, 33,  300, 16, 1, GGML_TYPE_F16, 2, false, true,  false,  33,  300, true,  true));
    test_cases.emplace_back(new test_flash_attn_ext_banded_shapes( 64, 4, 1, 17, 1000,  8, 2, GGML_TYPE_F32, 2, true,  false, true,   17, 1000, false, false));
    test_cases.emplace_back(new test_flash_attn_ext_banded_shapes(128, 8, 2, 33,  333, 32, 1, GGML_TYPE_F16, 1, false, false, false,  64,  333, true,  false));
    test_cases.emplace_back(new test_flash_attn_ext_banded_shapes(128, 8, 2,  7,  100, 16, 1, GGML_TYPE_F16, 1, false, true,  false,   7,  100, true,  false));
    test_cases.emplace_back(new test_flash_attn_ext_banded_shapes(128, 8, 2,  1,  100, 16, 1, GGML_TYPE_F16, 2, false, false, false,   1,  100, true,  true));
    test_cases.emplace_back(new test_flash_attn_ext_banded_shapes(128, 24, 8, 512, 4161, 1024, 1, GGML_TYPE_F16, 2, true, false, false, 512, 4161, true, true));
    // mask wider than K (the mask block classification must not use the mask width as the K length)
    test_cases.emplace_back(new test_flash_attn_ext_banded_shapes( 64, 1, 1, 16,   64,  8, 0, GGML_TYPE_F16, 1, false, false, false,  16,  128, false, false));
    test_cases.emplace_back(new test_flash_attn_ext_banded_shapes(128, 8, 2, 100, 1000, 96, 1, GGML_TYPE_F16, 1, false, false, false, 100, 1037, false, false));
    test_cases.emplace_back(new test_flash_attn_ext_banded_layout( 64, 8, 2,  8,  64,  8, 1, GGML_TYPE_F16, GGML_TYPE_F32, 0, false, 1));
    test_cases.emplace_back(new test_flash_attn_ext_banded_layout(128, 8, 4, 33, 100, 16, 2, GGML_TYPE_F16, GGML_TYPE_F32, 2, false, 2));
    test_cases.emplace_back(new test_flash_attn_ext_banded_layout(128, 8, 1, 33, 100, 16, 1, GGML_TYPE_F16, GGML_TYPE_F32, 1, false, 4));
    // V with more rows than K, and 65536 queries; backends may refuse these
    test_cases.emplace_back(new test_flash_attn_ext_banded_layout( 64, 8, 2,     8,  64,  8, 1, GGML_TYPE_F16, GGML_TYPE_F32, 0, false, 0, 100));
    test_cases.emplace_back(new test_flash_attn_ext_banded( 64, 1, 1, 65536,  64,  1, 0, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, 100, 1000, 96, 2, GGML_TYPE_BF16, GGML_TYPE_F32,  2));
    test_cases.emplace_back(new test_flash_attn_ext_banded(128, 8, 1, 1, 4096, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32));
    // Inkling-2-Mini decode and small batches (vec / split-KV kernels on Metal), F16 and quantized K/V,
    // ragged and aligned n_kv, sliding-window masks that skip whole KV chunks
    for (ggml_type kv_type : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        for (int64_t n_q : { 1, 2, 4, 19, 20 }) {
            test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, n_q, 1100, 1024, 1, kv_type, GGML_TYPE_F32, 2));
        }
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8,  1, 4096, 1024, 2, kv_type, GGML_TYPE_F32, 2));
        test_cases.emplace_back(new test_flash_attn_ext_banded_layout(128, 24, 8,  3, 1000,   96, 2, kv_type, GGML_TYPE_F32, 2, true));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks( 64,  8, 2,  3,  333,   16, 2, kv_type, GGML_TYPE_F32, 1));
    }
    test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, 1, 1000, 96, 1, GGML_TYPE_F16, GGML_TYPE_F16,  2));
    test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, 2, 1000, 96, 1, GGML_TYPE_F16, GGML_TYPE_BF16, 2));
    test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, 33, 300, 16, 1, GGML_TYPE_F16, GGML_TYPE_BF16, 2));
    test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128,  8, 2, 4,  300, 16, 0, GGML_TYPE_F16, GGML_TYPE_F32,  1));
    // the other inline-dequant cache types (q4_1, q5_0): prefill, decode and a ragged small batch
    for (ggml_type kv_type : { GGML_TYPE_Q4_1, GGML_TYPE_Q5_0 }) {
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, 512, 1100, 1024, 1, kv_type, GGML_TYPE_F32, 2));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8,   1, 4096, 1024, 2, kv_type, GGML_TYPE_F32, 2));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks( 64,  8, 2,   3,  333,   16, 2, kv_type, GGML_TYPE_F32, 1));
    }
    // padded keys of a ragged n_kv out of the softmax when the band pushes every score to the F16 floor
    for (int64_t n_q : { 1, 4, 33 }) {
        for (int mask_kind : { 0, 1 }) {
            test_cases.emplace_back(new test_flash_attn_ext_banded_rel_floor(128, 8, 2, n_q, 333, 512, mask_kind, GGML_TYPE_F16, GGML_TYPE_F32));
        }
    }
    // mixed K/V cache types (-ctk != -ctv), banded and dense, decode / small batches / prefill
    for (auto [type_k, type_v] : std::initializer_list<std::pair<ggml_type, ggml_type>>{
            { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }, { GGML_TYPE_Q8_0, GGML_TYPE_F16 },
            { GGML_TYPE_F16,  GGML_TYPE_Q8_0 }, { GGML_TYPE_Q4_0, GGML_TYPE_F16 },
            { GGML_TYPE_F16,  GGML_TYPE_Q4_0 }, { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 } }) {
        for (int64_t n_q : { 1, 4, 33, 512 }) {
            test_cases.emplace_back(new test_flash_attn_ext_banded_kv2(128, 24, 8, n_q, 1100, 1024, type_k, type_v));
        }
        test_cases.emplace_back(new test_flash_attn_ext_banded_kv2(128, 24, 8, 33, 1024, 1024, type_k, type_v)); // n_kv % 64 == 0: no pad
        test_cases.emplace_back(new test_flash_attn_ext_banded_kv2(64, 8, 2, 3, 333, 16, type_k, type_v));
        test_cases.emplace_back(new test_flash_attn_ext_banded_kv2(64, 8, 2, 33, 333, 16, type_k, type_v)); // head size 64, half8x8
        for (int64_t nb : { 1, 4, 33 }) {
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {3, 1}, 1100, nb, true, true, 0, 0, GGML_PREC_F32, type_k, type_v));
        }
        test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {1, 1}, 333, 3, true, false, 0, 0, GGML_PREC_F32, type_k, type_v));
        test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {1, 1}, 333, 33, true, false, 0, 0, GGML_PREC_F32, type_k, type_v));
    }
    test_cases.emplace_back(new test_flash_attn_ext_banded(128, 8, 1, 512,  8192, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext_banded(128, 8, 1, 512, 16384, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext_banded(128, 8, 1, 512, 16403, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext_banded(128, 8, 1, 512, 16896, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext_banded(128, 8, 1, 512, 17024, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext_banded(128, 8, 1,   1, 17024, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext_banded(128, 8, 1, 512, 32768, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32));

    // one mask shared by every Q sequence
    for (int64_t nb : { 1, 32 }) {
        test_cases.emplace_back(new test_flash_attn_ext_mask_shared(128, 128, 4, {1, 4}, 1024, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }

    // mask broadcast over Q heads and batches
    for (bool sinks : { false, true }) {
        for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            test_cases.emplace_back(new test_flash_attn_ext_mask_bcast(128, 128, 4, {8, 4}, 1024, 32, true, sinks, 0, 0, GGML_PREC_F32, type, type));
        }
    }

    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1},   512, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1},  4096,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1},  4096,  16, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {2, 1},  4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {4, 1},  4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // GQA with 2-8 query tokens (speculative decoding verify); Vulkan puts several tokens in one GQA row tile
    for (int nr2 : { 2, 3, 4, 5, 8 }) {
        for (int nb : { 5, 8 }) {
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {nr2, 1}, 1024, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        }
    }
    // folded tiles without a mask, with ALiBi, with sinks
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 4096, 4, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 4096, 4, true, false, 8.0f, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {3, 1}, 4096, 5, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // many KV heads: split_k is 0 or 1 on small GPUs, so folded rows take the direct store
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 80, {4, 1}, 512, 8, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // Folded CM2 rows: large GQA groups, padded masks, permuted Q, and padded head dimensions.
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {16, 1}, 4096, 5, true, true, 8.0f, 10.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 64, {16, 1}, 512, 5, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 0, 1, true));
    test_cases.emplace_back(new test_flash_attn_ext(72, 64, 4, {3, 1}, 113, 7, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 2}, 4096, 5, true, false, 0, 0, GGML_PREC_UNDEFINED, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1}, 4096, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, { 3, 1},  512,  32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // GQA with more query tokens than tile rows still uses split_k; one KV head so devices with few cores split too
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {4, 1}, 1024, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // dense-allocated (non-view) quant K/V at batch >= 64, in cache and native layouts
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {4, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {4, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 1, 2, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    // q8_0 K/V prefill on the dequant scratch: head sizes, gqa, unaligned kv and query tails, sinks
    for (int hs : { 64, 128, 256 }) {
        for (int nr2 : { 1, 4 }) {
            for (int kv : { 512, 1057 }) {
                for (int nb : { 64, 300 }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {nr2, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
                }
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 1057, 128, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 2, {8, 1}, 1024, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));

    // quantized K/V decode: gqa above 16 and 32, batch 8, unaligned kv tail with gqa, mixed K/V types, sinks
    for (int hs : { 128, 256 }) {
        for (ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0 }) {
            for (int nr2 : { 4, 24, 48 }) {
                for (int nb : { 1, 8 }) {
                    for (int kv : { 300, 1057 }) {
                        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 2, {nr2, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, t, t, {0, 2, 1, 3}));
                    }
                }
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1}, 300, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1}, 300, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_F16, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1}, 300, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 1057, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}));

    // dense quant K/V at batch >= 64 for the remaining dequant+transpose types: prefill, the model-shaped 256/256 shape, and mixed pairs with different block layouts
    for (ggml_type type_KV : {GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_IQ4_NL}) {
        test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 512, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 2, 1, 3}, false));
        test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 1024, 512, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 2, 1, 3}, false));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 1024, 512, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 2, 1, 3}, false));
    }
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_1, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));

    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {8, 1}, 1024, 320, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(96, 96, 8, {4, 1}, 512, 256, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {8, 1}, 512, 259, true, false, 8.0f, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {8, 1}, 512, 288, true, false, 0, 30.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {8, 1}, 1024, 320, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {8, 1}, 512, 259, true, false, 8.0f, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 2, 1, 3}, false));

    // FLASH_ATTN_EXT MMA: non-pow2 head size and MLA K/V view.
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 8, {8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));

    // FLASH_ATTN_EXT decode with more q heads per kv head than one workgroup's rows (MLA with 128 heads; large GQA)
    for (int kv : { 113, 512, 4096 }) {
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {128, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {64, 1}, kv, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {128, 1}, kv, 8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {128, 1}, kv, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {48, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 1, {64, 1}, kv, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {40, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    }

    test_cases.emplace_back(new test_flash_attn_ext(576, 64, 1, {32, 1}, 1024, 1, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 1, 2, 3}, false));

    // FLASH_ATTN_EXT MMA, swizzled K/V tiles, power-of-two stride: nbatch_K2 = 32, 64, 128, 256.
    test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 8, {8, 1}, 4096,  4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, 4096,  8, true,  true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {2, 1}, 1024, 32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 4, {2, 1}, 1024,  4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // BF16 K/V for the other head sizes of the Metal tensor API kernel
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {12, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 4, { 8, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 4, { 4, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 4, { 4, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 1, 2, 3}, true, true));

    // FLASH_ATTN_EXT: per-head mask (mask->ne[2] > 1) with sinks
    for (int hs : {64, 80, 128, 256}) {
        for (int nq : {1, 3, 35}) {
            for (int mh : {2, 8}) {
                for (ggml_type tv : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 2, {4, 2}, 512, nq, true, true, 0, 0, GGML_PREC_F32,
                        GGML_TYPE_F16, tv, {0, 2, 1, 3}, true, false, 0, 0, mh));
                }
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 1, {4, 1}, 512, 1024, true, true, 0, 0, GGML_PREC_F32,
        GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 0, 4));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {4, 1}, 512, 3, true, true, 8, 10, GGML_PREC_F32,
        GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 0, 4));

    // FLASH_ATTN_EXT: large logits
    test_cases.emplace_back(new test_flash_attn_ext_large_logits( 64,  64, 16, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(128, 128,  8, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(256, 256,  4, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(256, 256,  4, {4, 1}, 1024, 75, true, false, 0, 10.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(256, 256,  4, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(128, 128,  4, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(128, 128,  4, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(128, 128,  4, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));
    // lightning_indexer
    for (int kv : { 256 }) {
        for (int bs : { 1, 512 }) {
            for (int nh : { 4, 16, 32, 64 }) {
                for (auto [ns, nm] : { std::pair{1, 1}, std::pair{4, 4}, std::pair{4, 1} }) {
                    for (ggml_type type_K : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL}) {
                        test_cases.emplace_back(new test_lightning_indexer(128, nh, kv, bs, ns, nm, type_K));
                    }
                }
            }
        }
    }

    for (int kv : { 1, 7, 8, 63, 64, 65 }) {
        for (ggml_type type_K : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0}) {
            test_cases.emplace_back(new test_lightning_indexer(128, 64, kv, 32, 4, 1, type_K));
        }
    }

    // Compact I32 [2, nb] [lo, hi) range mask across tile (nh=4, nb>=8), vec (nb<8), and mma (nh=16/32/64) paths.
    for (int nh : { 4, 16, 32, 64 }) {
        for (int bs : { 1, 7, 8, 33 }) {
            for (ggml_type type_K : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
                test_cases.emplace_back(new test_lightning_indexer(128, nh, 255, bs, 2, 1, type_K, 0, true));
            }
        }
    }
    // compact range mask on the shape the CUDA lanes kernel takes (nh=4, kv >= 2048, nb below a token tile):
    // it has to stay on the vector kernel, the lanes kernel reads a dense F16 mask
    for (int bs : { 1, 3, 7 }) {
        for (ggml_type type_K : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
            test_cases.emplace_back(new test_lightning_indexer(128, 4, 4096, bs, 2, 1, type_K, 0, true));
        }
    }

    // Token and key tails of the vector (batch < 8) and XMX indexer kernels; 129 tokens span two work-groups.
    for (int kv : { 255, 4097 }) {
        for (int bs : { 1, 7, 8, 33, 129 }) {
            for (int ns : { 1, 2 }) {
                test_cases.emplace_back(new test_lightning_indexer(128, 4, kv, bs, ns, ns, GGML_TYPE_F32));
            }
        }
    }
    for (ggml_type type_K : { GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        test_cases.emplace_back(new test_lightning_indexer(128, 4, 1000, 33, 2, 1, type_K));
        test_cases.emplace_back(new test_lightning_indexer(128, 4, 4097, 33, 1, 1, type_K));
    }

    // Aligned strided views use the fast kernels; unaligned views use the fallback.
    test_cases.emplace_back(new test_lightning_indexer(128, 4, 65, 1, 2, 1, GGML_TYPE_F32, 16));
    for (ggml_type type_K : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        test_cases.emplace_back(new test_lightning_indexer(128, 4, 65, 33, 2, 1, type_K, 16));
    }
    test_cases.emplace_back(new test_lightning_indexer(128, 4, 65, 33, 2, 1, GGML_TYPE_F32, 1));
}
#ifdef _MSC_VER
#pragma optimize("", on)
#endif

void add_perf_cases_attention(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // 7 draft tokens and the last one, contiguous and mixed rows
    for (int kv : { 2304, 4096, 8192, 16384, 32768, }) {
        for (int run : { kv, 100, }) {
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 2, 16, kv, kv, 8, 1, GGML_TYPE_F16, false, false, false, run));
        }
    }
    // the same through K/V row lists, as llama-server runs it with a unified cache
    for (int kv : { 2048, 4096, 16384, }) {
        for (int nb : { 1, 2, 3, 4, }) {
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 2, 16, kv, kv, nb, 1, GGML_TYPE_F16, false, false, false, kv));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 4,  4, kv, kv, nb, 1, GGML_TYPE_F16, false, false, false, kv));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(512, 2,  8, kv, kv, nb, 1, GGML_TYPE_F16, false, false, false, kv));
        }
    }
    // decode and small verify batches with many query heads per K/V head, interleaved cache like llama_kv_cache
    for (int kv : { 1024, 4096, 16384, }) {
        for (int nb : { 1, 4, }) {
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {16, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}));
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, { 4, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}));
            test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, { 8, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}));
        }
    }

    // Inkling-2-Mini speculative verify (a few tokens): banded attention at small n_kv
    for (int64_t n_kv : {256, 1024, 4096}) {
        for (int64_t n_q : {1, 2, 3, 4, 8}) {
            test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, n_q, n_kv, 1024, 3, GGML_TYPE_F16, GGML_TYPE_F32, 1));
        }
    }

    // Inkling-2-Mini decode: banded over a padded n_kv vs flash attention with a dense bias mask
    {
        const char * env = std::getenv("GGML_TEST_BANDED_PERF_KV");
        const std::vector<int64_t> kvs = env ? std::vector<int64_t>{ atoll(env) } : std::vector<int64_t>{ 32768 };
        for (int64_t kv : kvs) {
            for (ggml_type kv_type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
                for (int64_t n_q : { 1, 2, 3, 4, 8, 16, 32 }) {
                    test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, n_q, kv, 1280, 3, kv_type, GGML_TYPE_F32, 2));
                    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {3, 1}, kv, n_q, true, true, 0, 0, GGML_PREC_F32, kv_type, kv_type));
                }
            }
        }
    }


    // Qwen3.8-Flash-Next pooled indexer prefill.
    test_cases.emplace_back(new test_lightning_indexer(128, 4, 1088, 1024, 1, 1, GGML_TYPE_F32));
    test_cases.emplace_back(new test_lightning_indexer(128, 4, 1088, 1024, 1, 1, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_lightning_indexer(128, 4, 1088, 1024, 1, 1, GGML_TYPE_F8_E4M3));

    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4096, 4096, 5, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {12888, 256, 5, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {77, 4096, 5, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {1024, 1024, 10, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {77, 1024, 10, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {256, 256, 20, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {64, 64, 20, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {77, 64, 20, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    // T5 self-attention soft_max: f16 mask (flash-attn on), no ALiBi (rel-pos bias via kq_b), d_kv=64 -> scale 1/sqrt(64)=0.125, n_head=16.
    // decode n_q=1; prefill n_q=512.
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, { 512,   1, 16, 1}, true, false, GGML_TYPE_F16, {1, 1}, 0.125f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, { 512, 512, 16, 1}, true, false, GGML_TYPE_F16, {1, 1}, 0.125f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 65537, 1, 1}));

    // Qwen3-VL-8B https://github.com/ggml-org/llama.cpp/issues/17012
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 16, {1, 1}, 5776, 5776, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // Same non-causal vision-encoder shape for the other head size padded in-kernel by the CUDA MMA kernels
    test_cases.emplace_back(new test_flash_attn_ext(40, 40, 16, {1, 1}, 5776, 5776, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // Same for the Qwen2.5-VL head size
    test_cases.emplace_back(new test_flash_attn_ext(80, 80, 16, {1, 1}, 4096, 4096, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // Image diffusion self-attention, FLUX.2 klein at 1024x1024 and smaller
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 24, {1, 1}, 4608, 4608, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 24, {1, 1}, 1152, 1152, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F32, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 8, {1, 1}, 1152, 1152, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F32, GGML_TYPE_F32));

    // GCN sparse attention break-even for multiple query tokens.
    for (int64_t kv : {16384, 32768, 65536}) {
        for (int64_t nq : {1, 2, 4, 8, 16, 32, 64}) {
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, nq, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
        }
    }

    // Sliding-window and dense causal masks at the same decode shapes, without the sparse hint.
    for (int64_t kv : {2560, 16384}) {
        for (int64_t nb : {1, 4}) {
            test_cases.emplace_back(new test_flash_attn_ext_swa(8, 6, kv, nb, 512));
            test_cases.emplace_back(new test_flash_attn_ext_swa(8, 6, kv, nb,  kv));
        }
    }

    // Sparse flash attention (n_kv_max hint) decode across KV depths.
    // Shapes: 576/512 DeepSeek MLA, 512/512 DeepSeek-V4/GLM-5.2, 256/256 gqa12 Qwen QSA.
    for (int64_t kv : {4096, 16384, 32768}) {
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,   512));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 1, 2, 3}, true, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 1, 2, 3}, true, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 0));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, false, 0));
    }

    // Decode with a quantized KV cache: one token and three (a draft), short to long context.
    for (ggml_type type_KV : { GGML_TYPE_Q8_0 }) {
        for (int64_t hs : { 128, 256 }) {
            for (int64_t kv : { 2048, 32768, 102400 }) {
                for (int64_t nb : { 1, 3 }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {hs == 256 ? 6 : 8, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 2, 1, 3}));
                    test_cases.emplace_back(new test_flash_attn_ext_kv_rows_runs(hs, 4, hs == 256 ? 6 : 8, kv + kv/32, kv, nb, 1, type_KV)); // a cache of several chats
                }
            }
        }
    }

    for (int kv : { 4096, 32768 }) {
        for (int nb : { 1, 2, 4, 8 }) {
            test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {128, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {128, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        }
    }

    // qwen4exp QSA flash attention over K/V row lists. A token's list holds 512 pools of 4 cells and a 3-cell tail,
    // padded to 2304 rows. A prompt shares one list per 8 tokens, 8 times as long.
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 33024, 2304, 1, 1));   // 32k decode
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {8, 1}, 2304, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16)); // dense, same length
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 33024, 18432, 8, 64)); // 32k prefill, 512 tokens
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 512, 6144, 8, 64));    // first prompt: 128 pools, mostly padding
    // the same with a quantized cache
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 33024, 2304, 1, 1, GGML_TYPE_Q8_0));   // 32k decode
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 8704, 18432, 8, 64, GGML_TYPE_Q8_0));  // 8k prefill
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 33024, 18432, 8, 64, GGML_TYPE_Q8_0)); // 32k prefill

    // prefill over a quantized K/V cache in the cache layout, which flash attention converts to f16 first
    for (int64_t kv : {8192, 32768}) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {8, 1}, kv, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {8, 1}, kv, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL, {0, 2, 1, 3}, false));
    }

    for (int64_t kv : {8192, 32768}) {
        for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
            test_cases.emplace_back(new test_flash_attn_ext_masked_kv(TEST_FA_MASK_SWA,    1024, 128, 8, { 4, 1}, kv, 1, type_KV));
            test_cases.emplace_back(new test_flash_attn_ext_masked_kv(TEST_FA_MASK_BLOCKS,   64, 256, 2, {12, 1}, kv, 1, type_KV));
        }
    }

    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));

    // sparse decode at long context
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,    0));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    // gemma-4-26b-a4b global-attn layers: head_count_kv=2, 16 query heads (gqa_ratio=8)
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, { 8, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,    0));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, { 8, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,     0));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,  2048));

    // GLM 4.7 Flash gqa20
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 8192, 32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 8192, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));

    test_cases.emplace_back(new test_flash_attn_ext(96, 96, 2, {8, 1}, 8192, 128, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    for (int64_t kv : {8192, 32768}) {
        for (int64_t nq : {128, 256, 512, 1024}) {
            test_cases.emplace_back(new test_flash_attn_ext(192, 192, 2, {8, 1}, kv, nq, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
        }
    }
    // MLA uses V as a view of the compressed K cache.
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 32768, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false, true));
    for (int64_t nq : {256, 512, 1024, 2048}) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {8, 1}, 32768, nq, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    }
    for (int64_t nq : {512, 1024}) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {16, 1}, 4096, nq, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    }

    // banded attention, Inkling-2-Mini prompt processing
    for (int64_t n_kv : { 4096, 32768 }) {
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, 512, n_kv, 1024, 1, GGML_TYPE_F16, GGML_TYPE_F32, 2));
        test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, 512, n_kv, 1024, 1, GGML_TYPE_Q8_0, GGML_TYPE_F32, 2));
    }
    // banded attention, Inkling-2-Mini decode
    for (int64_t n_kv : { 4096, 32768 }) {
        for (ggml_type kv_type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            test_cases.emplace_back(new test_flash_attn_ext_banded_sinks(128, 24, 8, 1, n_kv, 1024, 1, kv_type, GGML_TYPE_F32, 2));
        }
    }

    // q8_0 KV cases with long context (decode and prompt)
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},   128, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},   512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  2048, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    add_fa_q8_verify6_cases(test_cases);
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 16384, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 65536, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 131072, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 131072, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    for (int kv : { 4096, 8192, 16384,32768, 65536, }) {
        for (int hs : { 64, 128, 256, 512, 576, }) {
            const int  hsv    = hs == 576 ? 512 : hs;
            const bool v_view = hs == 576;
            for (int nr : { 1, 4, 8, }) {
                for (int nb : { 1, 4096, }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hsv, 8, {nr, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, v_view));
                }
            }
        }
    }

    // speculative decoding verify: a few query tokens against a long KV cache
    for (int hs : { 128, 256 }) {
        for (int nr2 : { 2, 4, 6, 8 }) {
            for (int nb : { 2, 5, 8 }) {
                test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {nr2, 1}, 32768, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
            }
        }
    }

    // Padded masks also exercise mask-opt with folded CM2 rows.
    for (int hs : {128, 256}) {
        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {3, 1}, 32768, 7, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {16, 1}, 32768, 5, true, false, 0, 0, GGML_PREC_UNDEFINED, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {4, 1}, 32768, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {4, 1}, 32768, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
    }

    // MLA decode (GLM-4.7-Flash / DeepSeek: 20 q heads on one latent kv head, head size 576/512)
    for (int kv : { 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 }) {
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    }
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {128, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    for (int hsv : { 128, 256 }) {
        test_cases.emplace_back(new test_flash_attn_ext(576, hsv, 1, {20, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
        test_cases.emplace_back(new test_flash_attn_ext(576, hsv, 1, {20, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    }
    // regular GQA decode: Qwen3-30B-A3B (4 kv heads x 8), Llama-3-8B (8 x 4), gpt-oss (8 x 8, head 64, sinks), Nemotron (2 x 16)
    for (int kv : { 256, 512, 1024, 4096, 16384 }) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {8, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 8, {8, 1}, kv, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {16, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }

    for (int col : {8192, 16384, 32768, 65536, 131072, 262144, 524288}) {
        for (int rows : {1, 4, 16}){
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {col, rows, 1, 1}, false,  false,  GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
        }
    }

    for (bool fw : {true, false}) { // fw == forward
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
            for (bool ff : {false, true}) { // freq_factors
                for (float v : { 0, 1 }) {
                    test_cases.emplace_back(new test_rope(type, {128,  32, 512, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // llama 7B
                    test_cases.emplace_back(new test_rope(type, {128,  64, 512, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // llama 65B
                    test_cases.emplace_back(new test_rope(type, { 80,  32, 512, 1},  20, GGML_ROPE_TYPE_NEOX, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // neox (stablelm)
                    test_cases.emplace_back(new test_rope(type, { 64,   8, 512, 1},  64, GGML_ROPE_TYPE_NEOX, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // neox (falcon 40B)
                    test_cases.emplace_back(new test_rope(type, {128,  12, 512, 1}, 128, GGML_ROPE_TYPE_MROPE,  512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // rope_multi,m-rope (qwen2vl 2B)
                    test_cases.emplace_back(new test_rope(type, {128,  12, 512, 1}, 128, GGML_ROPE_TYPE_IMROPE,  512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // rope_multi,imrope (qwen3vl 2B)
                    test_cases.emplace_back(new test_rope(type, { 80,  16, 2, 1},  80, GGML_ROPE_TYPE_VISION, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // rope_multi,m-rope (qwen2vl ViT)
                }
            }
        }
    }

    // Real-model RoPE: F32/F16 forward, packed Q, 512-token prefill.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_rope(type, {256,  8, 512, 1},  64, GGML_ROPE_TYPE_IMROPE, 512, 1.0f, 0.0f, 1.0f, false, 0, true)); // qwen3.5 0.8B
        test_cases.emplace_back(new test_rope(type, {256, 16, 512, 1},  64, GGML_ROPE_TYPE_IMROPE, 512, 1.0f, 0.0f, 1.0f, false, 0, true)); // qwen3.5 4B
        test_cases.emplace_back(new test_rope(type, {256,  8, 512, 1}, 256, GGML_ROPE_TYPE_NEOX,   512, 1.0f, 0.0f, 1.0f, false, 0, true)); // gemma4 E2B sliding
        test_cases.emplace_back(new test_rope(type, {512,  8, 512, 1}, 128, GGML_ROPE_TYPE_NEOX,   512, 1.0f, 0.0f, 1.0f, true,  0, true)); // gemma4 E4B global
    }

    // lightning_indexer
    for (int kv : { 256, 4096, 65536 }) {
        for (int bs : { 1, 512, 2048 }) {
            for (int nh : { 4, 16, 32, 64 }) {
                for (int ns : { 1, 4 }) {
                    for (ggml_type type_K : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL}) {
                        test_cases.emplace_back(new test_lightning_indexer(128, nh, kv, bs, ns, ns, type_K));
                    }
                }
            }
        }
    }

    for (int kv : { 512, 2048, 4096, 8192, 16384, 26112 }) {
        for (int bs : { 1, 512, 1024 }) {
            for (ggml_type type_K : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
                test_cases.emplace_back(new test_lightning_indexer(128, 4, kv, bs, 1, 1, type_K));
            }
        }
    }

    // top_k_mask, Flash-Next QSA shapes: 512 pools of 4 + a 3-cell tail, and DSA shapes: 2048 cells
    for (int64_t n_kv : { 18432, 131072 }) {
        for (int64_t nb : { 1, 2048 }) {
            test_cases.emplace_back(new test_top_k_mask(GGML_TYPE_F16, n_kv, 4, n_kv/4, 512, 3, true, nb, 1, 1, true));
            test_cases.emplace_back(new test_top_k_mask(GGML_TYPE_F16, n_kv, 0, 0, 2048, 0, false, nb, 1, 1, true));
        }
    }

    // top_k_rows, qwen4exp QSA shapes at 4k, 32k and 128k context. The model builds an I32 list and an F16 mask over it.
    // Decode lists one token: 512 pools of 4 cells and a 3-cell tail, padded to 2304 rows. Prefill lists groups of 8
    // tokens in 8*2304 rows.
    for (ggml_type type : { GGML_TYPE_I32, GGML_TYPE_F16 }) {
        for (int64_t n_kv : { 4352, 33024, 131328 }) {
            test_cases.emplace_back(new test_top_k_rows(type, n_kv, 4, n_kv/4, 512, 3, true, 1, 1, 253, true));
        }
        for (int64_t n_kv : { 33024, 131328 }) {
            test_cases.emplace_back(new test_top_k_rows(type, n_kv, 4, n_kv/4, 512, 3, true, 512, 1, 2024, true, 8));
        }
    }

    add_fa_hot_perf_cases(test_cases);
}
