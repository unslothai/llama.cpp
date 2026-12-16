// SPDX-License-Identifier: AGPL-3.0-only

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

ggml_tensor * build_unfused_dflash2_conv(
        ggml_context * ctx0,
        ggml_tensor  * hidden,
        ggml_tensor  * dynamic,
        ggml_tensor  * base,
        int64_t        n_blocks,
        int64_t        kernel_size,
        int64_t        group_size,
        int            side) {
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_groups    = hidden_size / group_size;
    const int64_t block_size  = n_tokens / n_blocks;

    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeffs_side = ggml_view_3d(ctx0, coeffs, n_groups, kernel_size, n_tokens,
            coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);

    ggml_tensor * coeff_all = ggml_cont(ctx0, coeffs_side);
    coeff_all = ggml_reshape_4d(ctx0, coeff_all, 1, n_groups, kernel_size, n_tokens);
    coeff_all = ggml_repeat_4d(ctx0, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    ggml_tensor * base_side = ggml_reshape_4d(ctx0,
            ggml_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);

    ggml_tensor * weight_all = ggml_add(ctx0, coeff_all, base_side);

    const int64_t n_taps = std::min(kernel_size, block_size);
    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx0, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx0, values, hidden_size, n_tokens);

        ggml_tensor * weight = ggml_reshape_2d(ctx0,
                ggml_cont(ctx0, ggml_view_4d(ctx0, weight_all, group_size, n_groups, 1, n_tokens,
                        weight_all->nb[1], weight_all->nb[2], weight_all->nb[3], tap * weight_all->nb[2])),
                hidden_size, n_tokens);

        ggml_tensor * term = ggml_mul(ctx0, weight, values);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

ggml_tensor * build_fused_dflash2_conv(
        ggml_context * ctx0,
        ggml_tensor  * hidden,
        ggml_tensor  * dynamic,
        ggml_tensor  * base,
        int64_t        n_blocks,
        int64_t        kernel_size,
        int64_t        group_size,
        int            side) {
    ggml_tensor * args[] = { hidden, dynamic, base };
    ggml_tensor * res = ggml_custom_4d(ctx0, GGML_TYPE_F32, hidden->ne[0], hidden->ne[1], 1, 1,
            args, 3, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_dflash2_conv"));
    const int32_t op_p[4] = {
        (int32_t) n_blocks,
        (int32_t) kernel_size,
        (int32_t) group_size,
        (int32_t) side,
    };
    std::memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], op_p, sizeof(op_p));
    return res;
}

struct test_case {
    const char * name;
    int64_t      hidden_size;
    int64_t      block_size;
    int64_t      n_blocks;
    int64_t      kernel_size;
    int64_t      group_size;
    int          side;
    uint32_t     seed;
};

bool run_case(ggml_backend_t backend, const char * bname, const test_case & tc, std::vector<float> & fused_out) {
    const int64_t n_tokens = tc.block_size * tc.n_blocks;
    const int64_t n_groups = tc.hidden_size / tc.group_size;
    const int64_t dyn_dim  = 2 * tc.kernel_size * n_groups;

    std::mt19937 rng(tc.seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> h_hidden ((size_t) tc.hidden_size * n_tokens);
    std::vector<float> h_dynamic((size_t) dyn_dim * n_tokens);
    std::vector<float> h_base   ((size_t) tc.hidden_size * tc.kernel_size * 2);
    for (float & v : h_hidden)  { v = dist(rng); }
    for (float & v : h_dynamic) { v = dist(rng); }
    for (float & v : h_base)    { v = dist(rng); }

    auto eval = [&](bool fused) -> std::vector<float> {
        const size_t ctx_size = ggml_tensor_overhead() * 128 + ggml_graph_overhead();
        std::vector<uint8_t> buf_meta(ctx_size);
        ggml_init_params p = { ctx_size, buf_meta.data(), true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * t_hid = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tc.hidden_size, n_tokens);
        ggml_tensor * t_dyn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dyn_dim, n_tokens);
        ggml_tensor * t_bas = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.hidden_size, tc.kernel_size, 2);

        ggml_tensor * out = fused
            ? build_fused_dflash2_conv  (ctx, t_hid, t_dyn, t_bas, tc.n_blocks, tc.kernel_size, tc.group_size, tc.side)
            : build_unfused_dflash2_conv(ctx, t_hid, t_dyn, t_bas, tc.n_blocks, tc.kernel_size, tc.group_size, tc.side);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ggml_gallocr_alloc_graph(allocr, gf);

        ggml_backend_tensor_set(t_hid, h_hidden.data(),  0, h_hidden.size()  * sizeof(float));
        ggml_backend_tensor_set(t_dyn, h_dynamic.data(), 0, h_dynamic.size() * sizeof(float));
        ggml_backend_tensor_set(t_bas, h_base.data(),    0, h_base.size()    * sizeof(float));

        ggml_backend_graph_compute(backend, gf);

        std::vector<float> res((size_t) tc.hidden_size * n_tokens);
        ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));

        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        return res;
    };

    const std::vector<float> ref = eval(false);
    const std::vector<float> got = eval(true);

    if (ref.size() != got.size()) {
        std::fprintf(stderr, "FAIL [%s]: size mismatch\n", tc.name);
        return false;
    }

    float max_abs = 0.0f;
    size_t n_diff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float d = std::fabs(ref[i] - got[i]);
        if (d > max_abs) {
            max_abs = d;
        }
        if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) {
            ++n_diff;
        }
    }

    fused_out = got;
    if (n_diff != 0) {
        std::fprintf(stderr, "FAIL [%s/%s]: fused differs from unfused, max_abs=%g n_diff=%zu\n", bname, tc.name, max_abs, n_diff);
        return false;
    }

    std::printf("PASS [%s/%s]: hidden=%lld blk=%lldx%lld k=%lld g=%lld side=%d memcmp==0\n",
            bname, tc.name, (long long) tc.hidden_size, (long long) tc.block_size, (long long) tc.n_blocks,
            (long long) tc.kernel_size, (long long) tc.group_size, tc.side);
    return true;
}

} // namespace

// fused op support on a backend, probed with a small graph node
static bool fused_supported(ggml_backend_t backend) {
    const size_t ctx_size = ggml_tensor_overhead() * 8;
    std::vector<uint8_t> buf(ctx_size);
    ggml_init_params p = { ctx_size, buf.data(), true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 4);
    ggml_tensor * d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * 2 * 4, 4);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 2, 2);
    ggml_tensor * out = build_fused_dflash2_conv(ctx, h, d, b, 1, 2, 16, 0);
    const bool ok = ggml_backend_supports_op(backend, out);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_load_all();

    std::vector<std::pair<ggml_backend_t, std::string>> backends;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            continue;
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            continue;
        }
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            ggml_backend_cpu_set_n_threads(backend, 2);
        } else if (!fused_supported(backend)) {
            std::printf("SKIP [%s]: fused op not supported\n", ggml_backend_dev_name(dev));
            ggml_backend_free(backend);
            continue;
        }
        backends.emplace_back(backend, ggml_backend_dev_name(dev));
    }
    if (backends.empty()) {
        std::fprintf(stderr, "no backend\n");
        return 1;
    }

    const test_case cases[] = {
        { "qwen4_dflash2_nmax3_s0", 2048, 4, 1, 2, 16, 0, 101 },
        { "qwen4_dflash2_nmax3_s1", 2048, 4, 1, 2, 16, 1, 102 },
        { "qwen4_dflash2_blk8_s0",  2048, 8, 1, 2, 16, 0, 103 },
        { "qwen4_dflash2_blk8_s1",  2048, 8, 1, 2, 16, 1, 104 },
        { "qwen4_dflash2_p2_s0",    2048, 4, 2, 2, 16, 0, 105 },
        { "qwen4_dflash2_p2_s1",    2048, 4, 2, 2, 16, 1, 106 },
        { "edge_blk1_lt_k2_s0",      256, 1, 3, 2, 16, 0, 107 },
        { "edge_blk1_lt_k2_s1",      256, 1, 3, 2, 16, 1, 108 },
        { "general_k3_g32_s0",       512, 6, 2, 3, 32, 0, 109 },
        { "general_k3_g32_s1",       512, 6, 2, 3, 32, 1, 110 },
    };

    bool ok = true;
    for (const auto & tc : cases) {
        std::vector<float> first;
        for (size_t ib = 0; ib < backends.size(); ++ib) {
            std::vector<float> got;
            ok &= run_case(backends[ib].first, backends[ib].second.c_str(), tc, got);
            if (ib == 0) {
                first = got;
            } else if (got.size() != first.size() || std::memcmp(got.data(), first.data(), got.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL [%s/%s]: fused result differs from %s\n",
                        backends[ib].second.c_str(), tc.name, backends[0].second.c_str());
                ok = false;
            }
        }
    }

    for (auto & b : backends) {
        ggml_backend_free(b.first);
    }
    if (!ok) {
        return 1;
    }
    std::printf("ALL %zu TESTS PASSED on %zu backend(s)\n", sizeof(cases) / sizeof(cases[0]), backends.size());
    return 0;
}
