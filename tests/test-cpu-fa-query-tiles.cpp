// SPDX-License-Identifier: AGPL-3.0-only
// Standalone. Compare files from separate GGML_CPU_FA_QUERY_TILES=0 and trace processes.
// Arguments: threads, query length, key length, head width, Q heads, KV heads, mode, file.
// Build with -DFA_TEST_ROWS on releases that provide ggml_flash_attn_ext_rows.
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char ** argv) {
    if (argc != 9) {
        return 2;
    }
    const int nth = std::atoi(argv[1]), n = std::atoi(argv[2]), kv = std::atoi(argv[3]);
    const int d = std::atoi(argv[4]), h = std::atoi(argv[5]), kh = std::atoi(argv[6]);
    const char * mode = argv[7];
    if (nth < 1 || nth > 64 || n < 1 || n > 2048 || kv < n || kv > 16384 ||
            d < 1 || d > 512 || h < 1 || h > 64 || kh < 1 || h%kh) {
        return 2;
    }
    ggml_cpu_init();
    const size_t bytes = 12*1024*1024 + size_t(nth)*1024*1024 +
            size_t(8)*n*d*h + size_t(4)*kv*d*kh + size_t(2)*kv*n;
    auto * ctx = ggml_init({bytes, nullptr, false});
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, h, n);
    auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, kh, kv);
    auto * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, kh, kv);
    auto * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv, n);
    uint32_t rng = 17;
    auto value = [&]() {
        rng = 1664525u*rng + 1013904223u;
        return (int(rng >> 23) - 256)/293.0f;
    };
    for (int64_t i = 0; i < ggml_nelements(q); ++i) {
        ((float *) q->data)[i] = value();
    }
    for (int64_t i = 0; i < ggml_nelements(k); ++i) {
        ((ggml_fp16_t *) k->data)[i] = ggml_fp32_to_fp16(value());
        ((ggml_fp16_t *) v->data)[i] = ggml_fp32_to_fp16(value());
    }
    const bool sparse = std::strcmp(mode, "sparse") == 0;
    const bool rows = std::strcmp(mode, "rows") == 0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < kv; ++j) {
            bool live = j <= kv - n + i;
            if (sparse) {
                live &= i%11 != 0 && (i/5 + j/64)%3 != 0;
            }
            if (rows && j%67 == 0) {
                live = false;
            }
            ((ggml_fp16_t *) m->data)[i*kv+j] = ggml_fp32_to_fp16(live ? 0.0f : -INFINITY);
        }
    }
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);
    ggml_tensor * out = nullptr;
    const float scale = 1.0f/std::sqrt(float(d));
    if (rows) {
#ifdef FA_TEST_ROWS
        auto * map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kv, 1);
        for (int j = 0; j < kv; ++j) {
            ((int32_t *) map->data)[j] = j%67 == 0 ? -1 : kv - 1 - j;
        }
        out = ggml_flash_attn_ext_rows(ctx, q, k, v, m, map, scale, 0.0f, 0.0f);
#else
        return 2;
#endif
    } else {
        out = ggml_flash_attn_ext(ctx, q, k, v, std::strcmp(mode, "none") == 0 ? nullptr : m,
                scale, sparse ? 8.0f : 0.0f, sparse ? 12.0f : 0.0f);
    }
    std::memset(out->data, 0xff, ggml_nbytes(out));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    if (ggml_graph_compute_with_ctx(ctx, graph, nth) != GGML_STATUS_SUCCESS) {
        return 2;
    }
    for (int64_t i = 0; i < ggml_nelements(out); ++i) {
        if (!std::isfinite(((float *) out->data)[i])) {
            return 1;
        }
    }
    auto * f = std::fopen(argv[8], "wb");
    if (!f || std::fwrite(out->data, 1, ggml_nbytes(out), f) != ggml_nbytes(out) || std::fclose(f)) {
        return 2;
    }
    ggml_free(ctx);
}
