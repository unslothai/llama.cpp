// SPDX-License-Identifier: AGPL-3.0-only
// The cells of a Qwen4 prompt: one list of cells per group of n tokens and a mask that says which of them each token reads
// ("ggml_internal_top_k_rows"). How many tokens share a list must not change what a token reads: for groups of 1, 2, 4, 8 and 32 tokens
// each token must read exactly the cells of its own picks and its own tail, each of them once, on every device.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

static constexpr int64_t KPOOL = 4;

struct tcase {
    int64_t n_kv, n_tokens, n_top;
    float   near;   // how much the scores of neighbouring tokens have in common
    float   hidden; // share of the blocks that a token must not read
};

static ggml_tensor * top_k_rows(ggml_context * c, ggml_tensor * top_k, ggml_tensor * score, ggml_tensor * blocks, ggml_tensor * extra,
        int64_t n_kv, int64_t n_res, int64_t n_group, ggml_type type) {
    ggml_tensor * args[] = { top_k, score, blocks, extra };
    const int64_t n_grp = (top_k->ne[1] + n_group - 1)/n_group;
    ggml_tensor * t = ggml_custom_4d(c, type, n_res, type == GGML_TYPE_I32 ? n_grp : n_grp*n_group, 1, 1, args, 4, nullptr, GGML_N_TASKS_MAX,
            const_cast<char *>("ggml_internal_top_k_rows"));
    const int32_t p[2] = { (int32_t) n_kv, (int32_t) n_group };
    memcpy(&t->op_params[GGML_INTERNAL_OP_PARAMS], p, sizeof(p));
    return t;
}

// the cells that each token reads, sorted; empty when the device does not have the op
static std::vector<std::vector<int32_t>> cells(ggml_backend_t be, const tcase & c, int64_t n_group, const std::vector<int32_t> & picks,
        const std::vector<float> & score, const std::vector<int32_t> & blocks, const std::vector<int32_t> & tail) {
    const int64_t n_pool = c.n_kv/KPOOL;
    const int64_t n_list = n_group == 1 ? c.n_top : std::min(n_pool, n_group*c.n_top);
    const int64_t n_res  = GGML_PAD(n_list*KPOOL + n_group*(KPOOL - 1), 256);
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_top, c.n_tokens);
    ggml_tensor * s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_pool, c.n_tokens);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, KPOOL, n_pool);
    ggml_tensor * e = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, KPOOL - 1, c.n_tokens);
    ggml_tensor * rows = top_k_rows(ctx, a, s, b, e, c.n_kv, n_res, n_group, GGML_TYPE_I32);
    ggml_tensor * mask = top_k_rows(ctx, a, s, b, e, c.n_kv, n_res, n_group, GGML_TYPE_F16);
    std::vector<std::vector<int32_t>> res;
    if (ggml_backend_supports_op(be, rows) && ggml_backend_supports_op(be, mask)) {
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, rows);
        ggml_build_forward_expand(g, mask);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        GGML_ASSERT(buf != nullptr);
        ggml_backend_tensor_set(a, picks.data(),  0, ggml_nbytes(a));
        ggml_backend_tensor_set(s, score.data(),  0, ggml_nbytes(s));
        ggml_backend_tensor_set(b, blocks.data(), 0, ggml_nbytes(b));
        ggml_backend_tensor_set(e, tail.data(),   0, ggml_nbytes(e));
        GGML_ASSERT(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
        std::vector<int32_t>     r(ggml_nelements(rows));
        std::vector<ggml_fp16_t> m(ggml_nelements(mask));
        ggml_backend_tensor_get(rows, r.data(), 0, ggml_nbytes(rows));
        ggml_backend_tensor_get(mask, m.data(), 0, ggml_nbytes(mask));
        res.resize(c.n_tokens);
        for (int64_t t = 0; t < c.n_tokens; ++t) {
            for (int64_t i = 0; i < n_res; ++i) {
                if (ggml_fp16_to_fp32(m[t*n_res + i]) == 0.0f) {
                    res[t].push_back(r[t/n_group*n_res + i]);
                }
            }
            std::sort(res[t].begin(), res[t].end());
        }
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    return res;
}

int main() {
    ggml_backend_load_all();
    const tcase cases[] = {
        { 8448, 512, 512, 0.8f, 0.0f }, { 40192, 512, 512, 0.8f, 0.0f }, { 40192, 512, 512, 0.0f, 0.0f }, { 2560, 511, 512, 0.9f, 0.3f }, { 12288, 33, 30, 0.5f, 0.1f },
    };
    int n_bad = 0;
    int n_run = 0;
    for (size_t d = 0; d < ggml_backend_dev_count(); ++d) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        for (const tcase & c : cases) {
            const int64_t n_pool = c.n_kv/KPOOL;
            std::mt19937 rng(7);
            std::normal_distribution<float> nd;
            std::vector<float> base(n_pool), score(n_pool*c.n_tokens);
            std::vector<int32_t> picks(c.n_top*c.n_tokens), blocks(n_pool*KPOOL), tail((KPOOL - 1)*c.n_tokens);
            std::iota(blocks.begin(), blocks.end(), 0);
            std::shuffle(blocks.begin(), blocks.end(), rng); // the cells of a block lie anywhere
            for (int64_t i = n_pool - n_pool/16; i < n_pool; ++i) {
                blocks[KPOOL*i + i % KPOOL] = (int32_t) c.n_kv; // no cell
            }
            for (float & v : base) { v = nd(rng); }
            std::vector<std::vector<int32_t>> want(c.n_tokens);
            for (int64_t t = 0; t < c.n_tokens; ++t) {
                float * s = score.data() + t*n_pool;
                std::vector<int32_t> p(n_pool);
                std::iota(p.begin(), p.end(), 0);
                for (int64_t i = 0; i < n_pool; ++i) {
                    s[i] = (float) (rng() % 1000)*0.001f < c.hidden ? -std::numeric_limits<float>::infinity() : c.near*base[i] + (1.0f - c.near)*nd(rng);
                }
                std::partial_sort(p.begin(), p.begin() + c.n_top, p.end(), [&](int32_t x, int32_t y) { return s[x] != s[y] ? s[x] > s[y] : x < y; });
                std::shuffle(p.begin(), p.begin() + c.n_top, rng);
                std::copy(p.begin(), p.begin() + c.n_top, picks.begin() + t*c.n_top);
                for (int64_t i = 0; i < c.n_top; ++i) {
                    for (int64_t k = 0; k < KPOOL && s[p[i]] > -std::numeric_limits<float>::infinity(); ++k) {
                        const int32_t v = blocks[p[i]*KPOOL + k];
                        if (v < c.n_kv) {
                            want[t].push_back(v);
                        }
                    }
                }
                for (int64_t i = 0; i < KPOOL - 1; ++i) { // the last cells of the chat, which are in no block yet
                    const int32_t v = blocks[(n_pool - 1 - (t % 3))*KPOOL + (i + 1 + (n_pool - 1 - (t % 3)) % KPOOL) % KPOOL];
                    tail[t*(KPOOL - 1) + i] = std::find(want[t].begin(), want[t].end(), v) == want[t].end() ? v : -1;
                    if (tail[t*(KPOOL - 1) + i] >= 0) {
                        want[t].push_back(v);
                    }
                }
                std::sort(want[t].begin(), want[t].end());
            }
            for (const int64_t n_group : { 8, 1, 2, 4, 32 }) {
                const auto got = cells(be, c, n_group, picks, score, blocks, tail);
                if (got.empty()) {
                    printf("%s: groups of %d tokens: not on this device\n", ggml_backend_dev_name(dev), (int) n_group);
                    continue;
                }
                int64_t n_diff = 0, n_cells = 0;
                for (int64_t t = 0; t < c.n_tokens; ++t) {
                    n_diff  += got[t] != want[t];
                    n_cells += (int64_t) want[t].size();
                }
                printf("%s: %d cells, %d tokens, %d picks, groups of %2d: %d cells read, tokens with other cells: %d %s\n", ggml_backend_dev_name(dev), (int) c.n_kv,
                        (int) c.n_tokens, (int) c.n_top, (int) n_group, (int) n_cells, (int) n_diff, n_diff ? "FAIL" : "OK");
                n_bad += n_diff != 0;
                n_run++;
            }
        }
        ggml_backend_free(be);
    }
    printf("%d runs, %d wrong\n", n_run, n_bad);
    return n_bad || !n_run ? 1 : 0;
}
