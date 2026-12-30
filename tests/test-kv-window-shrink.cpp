// SPDX-License-Identifier: AGPL-3.0-only
// --kv-window with KV lending: the pool of recent rows goes along when the cache gets fewer cells, not only when it gets more. The rows of the
// blocks that stay are the same, the pool blocks of the others are free again. No model, CPU only.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "../src/llama-kv-cache-hot.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

static int n_fail = 0;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #x); n_fail++; } } while (0)

static constexpr int64_t N_EMBD = 64;

struct cache {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    std::unique_ptr<llama_kv_hot> hot;

    cache(uint32_t kv_size, uint32_t n_full) {
        ctx.reset(ggml_init({ 4*ggml_tensor_overhead(), nullptr, true }));
        ggml_tensor * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q4_0, N_EMBD, kv_size, 1);
        ggml_tensor * v = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q4_0, N_EMBD, kv_size, 1);
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        llama_kv_hot_params p = {};
        p.n_window  = 256;
        p.n_sinks   = 4;
        p.type      = GGML_TYPE_Q8_0;
        p.n_seq_max = 1;
        p.n_active  = 1;
        p.n_ubatch  = 64;
        p.n_full    = n_full;
        hot = std::make_unique<llama_kv_hot>(p, kv_size, 1, false);
        hot->add_layer(0, k, v);
        hot->alloc();
    }
};

int main() {
    const size_t n_row = 256*ggml_row_size(GGML_TYPE_Q8_0, N_EMBD);
    for (const uint32_t n_new : { 16384u, 4096u, 2048u }) {
        cache a(8192, 16384);
        cache b(n_new, 16384);
        const std::vector<int32_t> blocks = { 0, 5, 7, 20 }; // 20: behind the end of the smallest cache
        std::vector<std::vector<char>> want;
        for (const int32_t block : blocks) {
            CHECK(a.hot->acquire_host(block, false));
            want.emplace_back(n_row, (char) (block + 1));
            a.hot->rows_set(block, 0, false, 0, 256, want.back().data());
            a.hot->rows_set(block, 0, true,  0, 256, want.back().data());
        }
        const bool ok = b.hot->copy_from(*a.hot);
        printf("8192 -> %u cells: %s\n", n_new, ok ? "copied" : "refused, the server would end here");
        CHECK(ok);
        if (!ok) {
            continue;
        }
        int n_kept = 0;
        for (size_t i = 0; i < blocks.size(); ++i) {
            if (blocks[i] >= (int32_t) (n_new/256)) {
                continue;
            }
            n_kept++;
            CHECK(b.hot->alive(blocks[i]));
            for (const bool is_v : { false, true }) {
                std::vector<char> got(n_row);
                b.hot->rows_get(blocks[i], 0, is_v, 0, 256, got.data());
                CHECK(got == want[i]);
            }
        }
        int n_alive = 0;
        for (int32_t block = 0; block < (int32_t) b.hot->n_blocks; ++block) {
            n_alive += b.hot->alive(block);
        }
        CHECK(n_alive == n_kept);
        for (const int32_t o : b.hot->owner) {
            CHECK(o < (int32_t) b.hot->n_blocks);
        }
    }
    printf("test-kv-window-shrink: %s\n", n_fail ? "FAILED" : "OK");
    return n_fail ? 1 : 0;
}
