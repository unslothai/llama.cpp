// SPDX-License-Identifier: AGPL-3.0-only
// CPU test for the CUDA keep-alive prompt pause policy (ggml/src/ggml-cuda/keepalive-policy.h):
//   - which graphs count as prompt graphs (token count of the first MUL_MAT / MUL_MAT_ID / FLASH_ATTN_EXT)
//   - the pause / resume state machine
//   - env parsing (unset and invalid values keep the defaults, i.e. the stock keep-alive)
// No device is needed: the graphs are built in a no_alloc context and never computed.

#include "ggml.h"
#include "../ggml/src/ggml-cuda/keepalive-policy.h"

#include <cstdio>
#include <cstdlib>

static int n_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); n_fail++; } } while (0)

struct graph_ctx {
    ggml_context * ctx = nullptr;
    graph_ctx() {
        ggml_init_params params = { /*.mem_size =*/ 64*ggml_tensor_overhead() + ggml_graph_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ctx = ggml_init(params);
    }
    ~graph_ctx() { ggml_free(ctx); }
};

// rms_norm -> mul_mat, like the start of a transformer layer
static int64_t tokens_mul_mat(int64_t n_tokens, int64_t n_seq = 1) {
    graph_ctx g;
    ggml_tensor * w = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 256, 128);
    ggml_tensor * x = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 256, n_tokens, n_seq);
    ggml_tensor * y = ggml_mul_mat(g.ctx, w, ggml_rms_norm(g.ctx, x, 1e-6f));
    ggml_cgraph * gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(gf, y);
    return ggml_cuda_keepalive_graph_tokens(gf);
}

static int64_t tokens_mul_mat_id(int64_t n_tokens) {
    graph_ctx g;
    const int64_t n_expert = 8, n_used = 2;
    ggml_tensor * as  = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 64, 32, n_expert);
    ggml_tensor * b   = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 64, n_used, n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * y   = ggml_mul_mat_id(g.ctx, as, b, ids);
    ggml_cgraph * gf  = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(gf, y);
    return ggml_cuda_keepalive_graph_tokens(gf);
}

static int64_t tokens_flash_attn(int64_t n_tokens) {
    graph_ctx g;
    const int64_t d = 64, n_head = 4, n_kv = 1024;
    ggml_tensor * q = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, d, n_tokens, n_head, 1);
    ggml_tensor * k = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, d, n_kv, n_head, 1);
    ggml_tensor * v = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, d, n_kv, n_head, 1);
    ggml_tensor * y = ggml_flash_attn_ext(g.ctx, q, k, v, nullptr, 0.125f, 0.0f, 0.0f);
    ggml_cgraph * gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(gf, y);
    return ggml_cuda_keepalive_graph_tokens(gf);
}

static int64_t tokens_copy_only() {
    graph_ctx g;
    ggml_tensor * a = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 256, 512);
    ggml_tensor * b = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, 256, 512);
    ggml_tensor * y = ggml_cpy(g.ctx, a, b);
    ggml_cgraph * gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(gf, y);
    return ggml_cuda_keepalive_graph_tokens(gf);
}

int main() {
    // graph token counts
    CHECK(ggml_cuda_keepalive_graph_tokens(nullptr) == 0);
    CHECK(tokens_mul_mat(1) == 1);       // decode
    CHECK(tokens_mul_mat(16) == 16);     // 4 slots x MTP verify of 4
    CHECK(tokens_mul_mat(64) == 64);     // DSpark drafter ubatch (--spec-draft-n-ubatch 64)
    CHECK(tokens_mul_mat(512) == 512);   // prompt ubatch
    CHECK(tokens_mul_mat(4, 4) == 16);   // [n_embd, n_seq_tokens, n_seqs]
    CHECK(tokens_mul_mat_id(1) == 1);
    CHECK(tokens_mul_mat_id(512) == 512);
    CHECK(tokens_flash_attn(3) == 3);
    CHECK(tokens_flash_attn(512) == 512);
    CHECK(tokens_copy_only() == 0);

    // defaults
    const int64_t m = GGML_CUDA_KEEPALIVE_PROMPT_MIN_DEFAULT;
    CHECK(m == 128);
    CHECK(tokens_mul_mat(64) < m);
    CHECK(tokens_mul_mat(16) < m);
    CHECK(tokens_mul_mat(512) >= m);

    // state machine: prompt pauses once, a copy-only split keeps the pause, decode resumes once
    {
        ggml_cuda_keepalive_pause_state st;
        CHECK(st.on_graph(1, m) == 0 && !st.paused);          // decode while not paused: nothing
        CHECK(st.on_graph(512, m) == +1 && st.paused);        // first prompt ubatch pauses
        CHECK(st.on_graph(512, m) == 0 && st.paused);         // later ubatches keep it
        CHECK(st.on_graph(0, m) == 0 && st.paused);           // no matmul in the graph: unchanged
        CHECK(st.on_graph(37, m) == -1 && !st.paused);        // prompt tail below the min resumes
        CHECK(st.on_graph(1, m) == 0 && !st.paused);
        CHECK(st.on_graph(m, m) == +1 && st.paused);          // exactly min counts as prompt
        CHECK(st.on_graph(m - 1, m) == -1 && !st.paused);
        CHECK(st.pauses == 2 && st.resumes == 2);
        CHECK(st.on_graph(0, m) == 0 && !st.paused);          // copy-only while running: unchanged
    }

    // env parsing: unset / empty / invalid keep the defaults
    CHECK(!ggml_cuda_keepalive_env_flag(nullptr));
    CHECK(!ggml_cuda_keepalive_env_flag(""));
    CHECK(!ggml_cuda_keepalive_env_flag("0"));
    CHECK(ggml_cuda_keepalive_env_flag("1"));
    CHECK(ggml_cuda_keepalive_env_min_tokens(nullptr) == 128);
    CHECK(ggml_cuda_keepalive_env_min_tokens("") == 128);
    CHECK(ggml_cuda_keepalive_env_min_tokens("0") == 128);
    CHECK(ggml_cuda_keepalive_env_min_tokens("-5") == 128);
    CHECK(ggml_cuda_keepalive_env_min_tokens("256") == 256);

    if (n_fail == 0) {
        printf("test-cuda-keepalive-policy: OK\n");
        return 0;
    }
    fprintf(stderr, "test-cuda-keepalive-policy: %d failures\n", n_fail);
    return 1;
}
