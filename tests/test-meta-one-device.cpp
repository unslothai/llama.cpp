// SPDX-License-Identifier: AGPL-3.0-only
// A tensor split (--split-mode tensor) over one device: the state of a recurrent layer in front of its new input, as Qwen3.5 / 3.6 / 3.8
// build it, with one token and with several tokens per sequence. The result must be the one of the plain CPU backend.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

static const int64_t N_IN = 8, N_CH = 12, N_STATE = 3, N_SEQS = 4;

// weights: split by rows, the state: split by channels, as llama_meta_device_get_split_state does
static ggml_backend_meta_split_state split_state(const ggml_tensor * t, void * ud) {
    const int n_devs = *(const int *) ud;
    ggml_backend_meta_split_state ss = {};
    ss.axis       = strcmp(t->name, "w") == 0 ? GGML_BACKEND_SPLIT_AXIS_1 : GGML_BACKEND_SPLIT_AXIS_0;
    ss.nr[0]      = 1;
    ss.n_segments = 1;
    for (int i = 0; i < n_devs; i++) {
        ss.ne[i] = t->ne[ss.axis]/n_devs;
    }
    return ss;
}

static std::vector<float> run(ggml_backend_dev_t dev, int64_t n_tokens) {
    ggml_backend_ptr backend { ggml_backend_dev_init(dev, nullptr) };
    assert(backend);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

    const ggml_init_params params = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx_w { ggml_init(params) };
    ggml_context_ptr ctx_g { ggml_init(params) };

    ggml_tensor * w = ggml_set_name(ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_F32, N_IN, N_CH), "w");
    ggml_tensor * s = ggml_set_name(ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_F32, N_STATE*N_CH, N_SEQS), "s");
    ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), buft) };
    assert(buf);

    ggml_context * ctx = ctx_g.get();
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_IN, n_tokens*N_SEQS);
    ggml_set_input(x);
    ggml_tensor * cur = ggml_mul_mat(ctx, w, x);
    cur = ggml_reshape_3d(ctx, cur, N_CH, n_tokens, N_SEQS);
    cur = ggml_cont(ctx, ggml_permute(ctx, cur, 1, 0, 2, 3)); // {n_tokens, N_CH, N_SEQS}
    ggml_tensor * out = ggml_concat(ctx, ggml_reshape_3d(ctx, s, N_STATE, N_CH, N_SEQS), cur, 0);
    ggml_set_output(out);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_ptr galloc { ggml_gallocr_new(buft) };
    assert(ggml_gallocr_alloc_graph(galloc.get(), gf));

    float seed = 0.0f;
    for (ggml_tensor * t : { w, s, x }) {
        std::vector<float> data(ggml_nelements(t));
        for (float & v : data) {
            seed = seed*1.7f + 0.3f;
            seed -= (float) (int) seed;
            v = seed - 0.5f;
        }
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }
    assert(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);

    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    return res;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    assert(cpu != nullptr);

    int n_devs = 1;
    ggml_backend_dev_t meta = ggml_backend_meta_device(&cpu, 1, split_state, &n_devs);
    for (const int64_t n_tokens : { 2, 1 }) {
        const std::vector<float> want = run(cpu, n_tokens);
        const std::vector<float> have = run(meta, n_tokens);
        assert(want.size() == have.size() && memcmp(want.data(), have.data(), want.size()*sizeof(float)) == 0);
        printf("tensor split over one device, %d token(s) per sequence: OK\n", (int) n_tokens);
    }
    return 0;
}
