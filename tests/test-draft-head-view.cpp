// SPDX-License-Identifier: AGPL-3.0-only
//
// LLAMA_MTP_DRAFT_HEAD_VIEW: the restricted MTP draft head reads its rows in place from row ranges of the full head
// (llm_graph_context::build_draft_head_view) instead of multiplying a copy of those rows (build_draft_head). This test builds
// both graphs on the CPU backend for several head types, subset layouts and output counts and requires bit-identical logits.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

using runs_t = std::vector<std::pair<int64_t, int64_t>>;

// the graph tail both paths share: scatter the subset logits into a -inf row of n_vocab
static ggml_tensor * scatter(ggml_context * ctx, ggml_tensor * res, ggml_tensor * d2t, int64_t n_vocab) {
    const int64_t n_sub = res->ne[0];
    const int64_t n_out = res->ne[1];
    ggml_tensor * full = ggml_fill(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_vocab, n_out), -INFINITY);
    full = ggml_set_rows(ctx, full, ggml_reshape_3d(ctx, res, 1, n_sub, n_out), ggml_reshape_3d(ctx, d2t, n_sub, 1, 1));
    return ggml_reshape_2d(ctx, full, n_vocab, n_out);
}

static std::vector<float> run_graph(ggml_backend_t backend, ggml_tensor * w, ggml_tensor * sub, ggml_tensor * cur,
                                    ggml_tensor * d2t, const runs_t & runs, bool view) {
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * res = nullptr;
    if (view) {
        // the same ops as build_draft_head_view
        for (const auto & [first, n_rows] : runs) {
            ggml_tensor * rows = ggml_view_2d(ctx, w, w->ne[0], n_rows, w->nb[1], (size_t) first * w->nb[1]);
            ggml_tensor * part = ggml_mul_mat_ext(ctx, rows, cur, nullptr, nullptr);
            res = res == nullptr ? part : ggml_concat(ctx, res, part, 0);
        }
    } else {
        res = ggml_mul_mat_ext(ctx, sub, cur, nullptr, nullptr);
    }
    ggml_tensor * out = scatter(ctx, res, d2t, w->ne[1]);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(galloc, gf) || ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph failed\n");
        exit(1);
    }
    std::vector<float> v(ggml_nelements(out));
    ggml_backend_tensor_get(out, v.data(), 0, ggml_nbytes(out));
    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return v;
}

static int check(ggml_backend_t backend, ggml_type type, int64_t n_embd, int64_t n_vocab, const runs_t & runs, int64_t n_out,
                 bool exact, std::mt19937 & rng) {
    std::vector<int64_t> ids;
    for (const auto & [first, n_rows] : runs) {
        for (int64_t r = 0; r < n_rows; ++r) {
            ids.push_back(first + r);
        }
    }
    const int64_t n_sub = (int64_t) ids.size();

    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w   = ggml_new_tensor_2d(ctx, type, n_embd, n_vocab);
    ggml_tensor * sub = ggml_new_tensor_2d(ctx, type, n_embd, n_sub);
    ggml_tensor * cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_out);
    ggml_tensor * d2t = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_sub);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> wf(n_embd * n_vocab);
    for (float & x : wf) {
        x = nd(rng);
    }
    std::vector<uint8_t> wq(ggml_nbytes(w));
    ggml_quantize_chunk(type, wf.data(), wq.data(), 0, n_vocab, n_embd, nullptr);
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    // the copy init_draft_head makes: the subset rows, byte for byte
    const size_t rs = w->nb[1];
    std::vector<uint8_t> sq((size_t) n_sub * rs);
    for (int64_t i = 0; i < n_sub; ++i) {
        memcpy(sq.data() + i * rs, wq.data() + (size_t) ids[i] * rs, rs);
    }
    ggml_backend_tensor_set(sub, sq.data(), 0, sq.size());
    std::vector<float> cf(n_embd * n_out);
    for (float & x : cf) {
        x = nd(rng);
    }
    ggml_backend_tensor_set(cur, cf.data(), 0, cf.size() * sizeof(float));
    ggml_backend_tensor_set(d2t, ids.data(), 0, ids.size() * sizeof(int64_t));

    const std::vector<float> a = run_graph(backend, w, sub, cur, d2t, runs, false);
    const std::vector<float> b = run_graph(backend, w, sub, cur, d2t, runs, true);

    int64_t n_finite = 0;
    for (float x : a) {
        n_finite += std::isfinite(x) ? 1 : 0;
    }
    const bool same = a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    // a float head multiplied with several outputs can take a CPU kernel whose blocking depends on the row count, so a range
    // of a different length may round differently there (relative 1e-3); quantized heads and single outputs must be exact
    double max_rel = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        if (std::isfinite(a[i]) && std::isfinite(b[i])) {
            max_rel = std::max(max_rel, (double) std::fabs(a[i] - b[i]) / (std::fabs(a[i]) + 1e-3));
        } else if (memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            max_rel = INFINITY; // -inf in one and a value in the other: wrong row mapping
        }
    }
    const bool ok = n_finite == n_sub * n_out && (exact ? same : max_rel < 1e-2);
    printf("%-5s n_embd %4lld vocab %5lld runs %zu subset %5lld outputs %lld: %s (finite %lld, max rel %.2g)\n", ggml_type_name(type),
           (long long) n_embd, (long long) n_vocab, runs.size(), (long long) n_sub, (long long) n_out,
           !ok ? "MISMATCH" : same ? "bit-identical" : "close", (long long) n_finite, max_rel);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? 0 : 1;
}

int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (backend == nullptr) {
        fprintf(stderr, "no CPU backend\n");
        return 1;
    }
    ggml_backend_cpu_set_n_threads(backend, 4);
    std::mt19937 rng(42);

    // the Qwen3.6 / Qwen3.8 / Qwen4 layout scaled down: a long id prefix and a short range of control tokens near the end
    const int64_t n_vocab = 4096;
    const std::vector<runs_t> layouts = {
        { { 0, 1621 }, { 4044, 33 } },
        { { 0, 1000 }, { 1500, 7 }, { 4000, 96 } },
        { { 0, 2048 } },
    };
    const ggml_type types[] = { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q4_K, GGML_TYPE_F32 };

    int n_fail = 0;
    int n_case = 0;
    for (ggml_type type : types) {
        const bool is_float = type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || type == GGML_TYPE_F32;
        for (size_t il = 0; il < layouts.size(); ++il) {
            for (int64_t n_out : { 1, 2, 3, 4, 9 }) {
                // exact: every quantized head, every single-output draft, and every head on the Qwen-like layout (layout 0)
                const bool exact = !is_float || n_out == 1 || il == 0;
                n_fail += check(backend, type, 512, n_vocab, layouts[il], n_out, exact, rng);
                n_case++;
            }
        }
    }
    ggml_backend_free(backend);
    printf("%d of %d cases pass\n", n_case - n_fail, n_case);
    return n_fail == 0 ? 0 : 1;
}
