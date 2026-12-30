// SPDX-License-Identifier: AGPL-3.0-only
// The attention over the cells that top-k picks (QSA of Qwen4) rounds in the order of the picks, so a request repeats to the bit only if
// each run picks in the same order. ggml-cuda has several kernels for top-k, chosen by the size and by the node before it. This test
// repeats each path many times and compares the bytes: scores of the lightning indexer (1 row = one chat writes, 2 rows = two chats
// write, more rows = prompts), then plain scores. One or two plain rows are left out on CUDA: they go to cub::DeviceTopK, which does
// not promise an order.
// test-top-k-order [RUNS] : default 1000

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static bool run(ggml_backend_t backend, bool indexer, int64_t ncols, int64_t nrows, int k, bool ties, int runs) {
    const int64_t n_embd = 128; // the CUDA kernel of the indexer takes 128 x 4 only
    const int64_t n_head = 4;

    ggml_init_params params = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    std::vector<ggml_tensor *> inputs;
    ggml_tensor * mask   = nullptr;
    ggml_tensor * scores = nullptr;
    if (indexer) {
        inputs = {
            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_head, nrows),
            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, ncols),
            ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head, nrows),
        };
        mask   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, nrows);
        scores = ggml_lightning_indexer(ctx, inputs[0], inputs[1], inputs[2], mask);
    } else {
        scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, nrows);
        inputs = { scores };
    }
    ggml_tensor * out = ggml_top_k(ctx, scores, k);
    ggml_cgraph * gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);

    std::mt19937 rng(ncols*7 + nrows*3 + ties);
    std::normal_distribution<float> dist;
    for (ggml_tensor * t : inputs) {
        std::vector<float> data(ggml_nelements(t));
        for (float & v : data) {
            v = ties ? std::round(dist(rng)*4.0f)/4.0f : dist(rng);
        }
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }
    if (mask) {
        // with ties: fewer visible scores than picks, as for the second of two chats in one cache
        std::vector<int32_t> range(2*nrows);
        for (int64_t r = 0; r < nrows; ++r) {
            range[2*r + 0] = ties ? (int32_t) (ncols/2) : 0;
            range[2*r + 1] = ties ? (int32_t) (ncols/2 + std::min<int64_t>(ncols/2, k/2)) : (int32_t) ncols;
        }
        ggml_backend_tensor_set(mask, range.data(), 0, ggml_nbytes(mask));
    }

    std::vector<int32_t> first(k*nrows);
    std::vector<int32_t> cur(k*nrows);
    int changed = 0;
    for (int i = 0; i < runs; ++i) {
        std::vector<int32_t> fill(k*nrows, -1);
        ggml_backend_tensor_set(out, fill.data(), 0, ggml_nbytes(out));
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, cur.data(), 0, ggml_nbytes(out));
        if (i == 0) {
            first = cur;
        }
        changed += cur != first;
    }
    printf("%s: %s %6lld scores, %4lld rows, k %4d, ties %d: %d of %d runs in another order: %s\n", ggml_backend_name(backend), indexer ? "indexer" : "plain  ",
            (long long) ncols, (long long) nrows, k, ties, changed, runs, changed ? "FAIL" : "OK");
    fflush(stdout);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return changed == 0;
}

int main(int argc, char ** argv) {
    const int runs = argc > 1 ? atoi(argv[1]) : 1000;
    ggml_backend_load_all();

    bool ok = true;
    int  n_backends = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        if (strcmp(reg, "CUDA") != 0 && strcmp(reg, "ROCm") != 0) {
            continue; // only these pick for the attention of QSA in this order
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        GGML_ASSERT(backend);
        n_backends++;
        for (bool indexer : { true, false }) {
            for (bool ties : { false, true }) {
                for (int64_t nrows : { 1, 2, 3, 512 }) {
                    if (!indexer && nrows <= 2 && strcmp(reg, "CUDA") == 0) {
                        continue;
                    }
                    for (int64_t ncols : { 512, 600, 1500, 2048, 2049, 4096, 40000 }) {
                        ok = run(backend, indexer, ncols, nrows, 512, ties, nrows > 4 ? std::max(1, runs/10) : runs) && ok;
                    }
                }
            }
        }
        ggml_backend_free(backend);
    }
    if (n_backends == 0) {
        printf("no CUDA or ROCm device, nothing to test\n");
    }
    return ok ? 0 : 1;
}
