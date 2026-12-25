// SPDX-License-Identifier: AGPL-3.0-only
// The MoE router (MUL_MAT) and the expert selection behind it run as one kernel on CUDA / HIP. The kernel writes ids and weights
// while it reads the router input, so they must not share memory. The allocator likes to put them exactly there: nothing reads the
// input after the router. ggml_cuda_fusion_add_alloc_deps keeps the input alive; without that the fusion is lost, depending on the
// layout. This test allocates such a graph on every GPU and checks the addresses, then compares the result with the CPU.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static constexpr int64_t N_EMBD   = 2816;
static constexpr int64_t N_EXPERT = 128;
static constexpr int64_t N_USED   = 8;

struct result {
    bool                 overlap = false;
    std::vector<int32_t> ids;
    std::vector<float>   weights;
};

static bool overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static bool run(ggml_backend_t backend, ggml_backend_t cpu, int64_t n_tokens, int64_t n_reserve, result & res) {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const auto random = [&](size_t n) {
        std::vector<float> v(n);
        for (float & x : v) {
            x = dist(rng);
        }
        return v;
    };

    ggml_init_params wp = { 4*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr wctx(ggml_init(wp));
    ggml_tensor * router = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, N_EMBD, N_EXPERT);
    ggml_tensor * scale  = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, N_EMBD);
    ggml_backend_buffer_ptr wbuf(ggml_backend_alloc_ctx_tensors(wctx.get(), backend));
    ggml_backend_buffer_set_usage(wbuf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(router, random(N_EMBD*N_EXPERT).data(), 0, ggml_nbytes(router));
    ggml_backend_tensor_set(scale,  random(N_EMBD).data(),          0, ggml_nbytes(scale));

    std::vector<ggml_backend_t> backends = { backend };
    if (backend != cpu) {
        backends.push_back(cpu);
    }
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), 256, false, true));

    ggml_context_ptr gctx;
    ggml_tensor * inp = nullptr, * x = nullptr, * ids = nullptr, * weights = nullptr, * out_ids = nullptr, * out_weights = nullptr;
    const auto build = [&](int64_t n) {
        ggml_init_params gp = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        gctx.reset(ggml_init(gp));
        ggml_context * ctx = gctx.get();
        ggml_cgraph * gf = ggml_new_graph(ctx);

        inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, n);
        ggml_set_input(inp);

        // the router reads a scaled copy of the activations, like in Gemma 4
        x = ggml_mul(ctx, inp, scale);
        ggml_tensor * logits = ggml_mul_mat(ctx, router, x);
        ggml_tensor * probs  = ggml_soft_max(ctx, logits);

        // the order of llm_graph_context::build_moe_ffn
        ggml_tensor * probs3 = ggml_reshape_3d(ctx, probs, 1, N_EXPERT, n);
        ggml_build_forward_expand(gf, probs3);
        ids = ggml_view_2d(ctx, ggml_argsort(ctx, probs, GGML_SORT_ORDER_DESC), N_USED, n, N_EXPERT*sizeof(int32_t), 0);
        weights = ggml_get_rows(ctx, probs3, ids);
        ggml_build_forward_expand(gf, weights);
        ggml_tensor * w2  = ggml_reshape_2d(ctx, weights, N_USED, n);
        ggml_tensor * sum = ggml_clamp(ctx, ggml_sum_rows(ctx, w2), 1e-12f, INFINITY);
        weights = ggml_reshape_3d(ctx, ggml_div(ctx, w2, sum), 1, N_USED, n);

        out_ids     = ggml_cont(ctx, ids);
        out_weights = ggml_scale(ctx, weights, 2.0f);
        ggml_set_output(out_ids);
        ggml_set_output(out_weights);
        ggml_build_forward_expand(gf, out_weights);
        ggml_build_forward_expand(gf, out_ids);
        return gf;
    };

    // llama.cpp reserves the plan with a large batch and runs one token inside it
    if (n_reserve > 0 && !ggml_backend_sched_reserve(sched.get(), build(n_reserve))) {
        return false;
    }
    ggml_cgraph * gf = build(n_tokens);
    if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
        return false;
    }
    res.overlap = overlaps(x, ids) || overlaps(x, weights);

    ggml_backend_tensor_set(inp, random(N_EMBD*n_tokens).data(), 0, ggml_nbytes(inp));
    if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
        return false;
    }
    res.ids.resize(N_USED*n_tokens);
    res.weights.resize(N_USED*n_tokens);
    ggml_backend_tensor_get(out_ids,     res.ids.data(),     0, ggml_nbytes(out_ids));
    ggml_backend_tensor_get(out_weights, res.weights.data(), 0, ggml_nbytes(out_weights));
    return true;
}

int main() {
    ggml_backend_load_all();

    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    int n_run = 0, n_fail = 0;

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || (strcmp(reg, "CUDA") != 0 && strcmp(reg, "ROCm") != 0)) {
            continue;
        }
        ggml_backend_ptr gpu(ggml_backend_dev_init(dev, nullptr));

        for (const auto & [n_tokens, n_reserve] : std::vector<std::pair<int64_t, int64_t>>{ {1, 0}, {1, 512}, {4, 0}, {512, 0} }) {
            result a, b;
            bool ok = run(gpu.get(), cpu.get(), n_tokens, n_reserve, a) && run(cpu.get(), cpu.get(), n_tokens, n_reserve, b);
            double err = 0.0;
            for (size_t k = 0; ok && k < a.weights.size(); ++k) {
                // experts with almost the same weight may come in another order, and the last one may be another expert
                const auto close = [&](size_t j) { return j / N_USED == k / N_USED && std::fabs(b.weights[j] - b.weights[k]) < 1e-3f; };
                ok  = a.ids[k] == b.ids[k] || k % N_USED == N_USED - 1 || close(k + 1) || (k > 0 && close(k - 1));
                err = std::max(err, (double) std::fabs(a.weights[k] - b.weights[k]));
            }
            ok = ok && err < 1e-3 && !a.overlap;
            printf("%s: %3d tokens, plan for %3d: router input %s, max weight error %.2e: %s\n", ggml_backend_dev_name(dev), (int) n_tokens,
                    (int) std::max(n_tokens, n_reserve), a.overlap ? "OVERLAPS the selection" : "apart", err, ok ? "OK" : "FAIL");
            n_run++;
            n_fail += !ok;
        }
    }
    if (n_run == 0) {
        printf("no CUDA or ROCm device, nothing to test\n");
    }
    return n_fail == 0 ? 0 : 1;
}
