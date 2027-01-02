// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

// Repacked Q4_K experts: a prompt (many routed rows per expert, grouped kernel) gives the bytes of its tokens one by one.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static ggml_backend_buffer_type_t repack_buft() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto get = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    if (get != nullptr) {
        for (ggml_backend_buffer_type_t * b = get(dev); b != nullptr && *b != nullptr; ++b) {
            if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) {
                return *b;
            }
        }
    }
    return nullptr;
}

static std::vector<float> compute(ggml_backend_t cpu, ggml_tensor * w, const float * x, const int32_t * ids, int n_used, int nt) {
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*4 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], 1, nt);
    ggml_tensor * i = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, nt);
    ggml_tensor * y = ggml_mul_mat_id(ctx, w, b, i);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    GGML_ASSERT(ggml_backend_supports_op(cpu, y));
    memcpy(b->data, x,   ggml_nbytes(b));
    memcpy(i->data, ids, ggml_nbytes(i));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    GGML_ASSERT(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> res((const float *) y->data, (const float *) y->data + ggml_nelements(y));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_buffer_type_t rep = repack_buft();
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    int n_run = 0;
    const int64_t shapes[][2] = { { 2048, 512 }, { 512, 2048 }, { 256, 24 }, { 2816, 88 } };
    for (const auto & shape : shapes) {
        const int64_t k = shape[0], n = shape[1];
        const int n_expert = 8, n_used = 3;
        if (rep == nullptr) {
            break;
        }
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*2, nullptr, true });
        ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, k, n, n_expert);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, rep);
        if (w->extra == nullptr) {
            break; // not repacked on this CPU
        }
        std::vector<float> f(k*n*n_expert);
        for (float & v : f) {
            v = nd(rng);
        }
        std::vector<uint8_t> q(ggml_nbytes(w));
        ggml_quantize_chunk(GGML_TYPE_Q4_K, f.data(), q.data(), 0, n*n_expert, k, nullptr);
        ggml_backend_tensor_set(w, q.data(), 0, q.size());

        for (int nt : { 2, 7, 11, 12, 40, 150 }) {
            std::vector<float> x(k*nt);
            for (float & v : x) {
                v = nd(rng);
            }
            std::vector<int32_t> ids(n_used*nt);
            for (int t = 0; t < nt; ++t) {
                const int first = rng() % n_expert;
                for (int u = 0; u < n_used; ++u) {
                    ids[t*n_used + u] = (first + u*(1 + t % 2)) % n_expert;
                }
            }
            for (int threads : { 1, 3 }) {
                ggml_backend_cpu_set_n_threads(cpu, threads);
                const std::vector<float> all = compute(cpu, w, x.data(), ids.data(), n_used, nt);
                for (int t = 0; t < nt; ++t) {
                    const std::vector<float> one = compute(cpu, w, x.data() + t*k, ids.data() + t*n_used, n_used, 1);
                    if (memcmp(one.data(), all.data() + t*n_used*n, one.size()*sizeof(float)) != 0) {
                        printf("FAIL %dx%d, token %d of %d, %d threads\n", (int) k, (int) n, t, nt, threads);
                        return 1;
                    }
                }
                ++n_run;
            }
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    printf(n_run > 0 ? "%d cases OK\n" : "SKIP: no packed Q4_K layout for this CPU (%d)\n", n_run);
    ggml_backend_free(cpu);
    return 0;
}
