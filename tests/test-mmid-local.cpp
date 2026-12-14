// SPDX-License-Identifier: AGPL-3.0-only
#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    const bool check_dispatch = argc == 2 && std::strcmp(argv[1], "--expect-local") == 0;
    int hits = 0;
    ggml_log_set([](enum ggml_log_level, const char * text, void * data) {
        if (std::strncmp(text, "mmid-local ", 11) == 0) {
            ++*static_cast<int *>(data);
        }
        std::fputs(text, stderr);
    }, &hits);
    ggml_cpu_init();
    for (int i_case = 0; i_case < 4; ++i_case) {
        const bool down = i_case >= 2;
        const auto type = i_case == 0 ? GGML_TYPE_Q4_K : i_case == 3 ? GGML_TYPE_Q6_K : GGML_TYPE_Q5_K;
        const int k = down ? 512 : 2048;
        const int rows = down ? 2048 : 512;
        auto * ctx = ggml_init({ 16u << 20, nullptr, false });
        auto * w = ggml_new_tensor_3d(ctx, type, k, rows, 8);
        auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, down ? 8 : 1);
        auto * raw = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 9);
        auto * ids = ggml_view_1d(ctx, raw, 8, sizeof(int32_t));
        auto * out = ggml_mul_mat_id(ctx, w, x, ids);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        auto plan = ggml_graph_plan(graph, 2, nullptr);
        std::vector<unsigned char> work(plan.work_size), ref(ggml_nbytes(out));
        plan.work_data = work.data();
        std::vector<float> weights(ggml_nelements(w));
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = float(int(i % 257) - 128)/128;
        }
        ggml_quantize_chunk(type, weights.data(), w->data, 0, rows*8, k, nullptr);
        for (int i = 0; i < ggml_nelements(x); ++i) {
            static_cast<float *>(x->data)[i] = i < 256 ? 0 : float(i % 33 - 16);
        }
        for (int pass = 0; pass < 3; ++pass) {
            auto * p = static_cast<int32_t *>(ids->data);
            for (int i = 0; i < 8; ++i) {
                p[i] = (5*i + 1) % 8;
            }
            if (pass == 1) { p[3] = -1; }
            if (pass == 2) { p[7] = p[2]; }
            hits = 0;
            plan.use_ref = true;
            if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) { return 1; }
            if (hits != 0) { return 4; }
            std::memcpy(ref.data(), out->data, ref.size());
            std::memset(out->data, 0xff, ref.size());
            plan.use_ref = false;
            if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) { return 2; }
            if (check_dispatch && hits != (pass == 0 ? 1 : 0)) { return 5; }
            if (std::memcmp(ref.data(), out->data, ref.size()) != 0) { return 3; }
        }
        ggml_free(ctx);
    }
    ggml_log_set(nullptr, nullptr);
}
