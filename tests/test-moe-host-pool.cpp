// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_MOE_CPU_POOL (llama-moe-host-pool.h), CPU only: the experts that a host part of the MoE cache leaves to the worker pool
//   1. gate, up, SwiGLU / GeGLU, down and the merged gate_up form are taken, bit-identical to the graph, for 1 to 8 tokens
//   2. chains with anything else (a scale, a clamped GLU, swapped halves, other ids) are refused, their graph stays
//   3. the rows of the experts that the device computes are not touched, and nothing happens without the switch
#include "llama-moe-host-pool.h"

#include "ggml-cpu.h"

#undef NDEBUG
#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <random>

// the header only logs, so the test does not need the library
void llama_log_internal(ggml_log_level /*level*/, const char * format, ...) {
    va_list args;
    va_start(args, format);
    vprintf(format, args);
    va_end(args);
}

static constexpr int N_EMBD = 256, N_FF = 128, N_EXPERT = 16, N_IDS = 4, N_TOK_MAX = 8;

enum chain { SWIGLU, GEGLU, GATE_UP, SCALED, CLAMPED, SWAPPED, OTHER_IDS };

struct model {
    ggml_context_ptr ctx;
    ggml_tensor * gate, * up, * gate_up, * down;

    model(ggml_type type, std::mt19937 & rng) {
        ctx.reset(ggml_init({ 64u*1024*1024, nullptr, false }));
        const auto make = [&](int64_t n0, int64_t n1) {
            ggml_tensor * t = ggml_new_tensor_3d(ctx.get(), type, n0, n1, N_EXPERT);
            std::normal_distribution<float> nd(0.0f, 0.3f);
            std::vector<float> f(ggml_nelements(t));
            for (float & v : f) {
                v = nd(rng);
            }
            ggml_quantize_chunk(type, f.data(), t->data, 0, n1*N_EXPERT, n0, nullptr);
            return t;
        };
        gate    = make(N_EMBD, N_FF);
        up      = make(N_EMBD, N_FF);
        gate_up = make(N_EMBD, 2*N_FF);
        down    = make(N_FF, N_EMBD);
    }
};

static bool run(llama_moe_host_pool & pool, const model & m, chain c, int n_tokens, std::mt19937 & rng) {
    ggml_context_ptr ctx_ptr(ggml_init({ 16u*1024*1024, nullptr, false }));
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_IDS, n_tokens);
    ggml_tensor * other = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_IDS, n_tokens);
    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_EMBD, 1, n_tokens);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < N_EMBD*n_tokens; ++i) {
        ((float *) input->data)[i] = nd(rng);
    }
    int32_t * sel = (int32_t *) ids->data;
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < N_IDS; ++k) {
            // distinct experts of a token, some of them computed by the device
            const int e = (t*3 + k*5) % N_EXPERT;
            sel[t*N_IDS + k] = (t + k) % 3 == 1 ? -1 : e;
            ((int32_t *) other->data)[t*N_IDS + k] = e;
        }
    }

    ggml_tensor * a;
    ggml_tensor * b;
    if (c == GATE_UP) {
        ggml_tensor * gu = ggml_mul_mat_id(ctx, m.gate_up, input, ids);
        a = ggml_view_3d(ctx, gu, N_FF, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
        b = ggml_view_3d(ctx, gu, N_FF, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], N_FF*gu->nb[0]);
    } else {
        a = ggml_mul_mat_id(ctx, m.gate, input, c == OTHER_IDS ? other : ids);
        b = ggml_mul_mat_id(ctx, m.up,   input, ids);
    }
    if (c == SCALED) {
        b = ggml_scale(ctx, b, 0.5f);
    }
    ggml_tensor * act = c == GEGLU ? ggml_geglu_split(ctx, a, b) : c == CLAMPED ? ggml_swiglu_clamp(ctx, a, b, 1.0f) : ggml_swiglu_split(ctx, a, b);
    if (c == SWAPPED) {
        act->op_params[1] = 1;
    }
    ggml_tensor * out = ggml_mul_mat_id(ctx, m.down, act, ids);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    const int32_t layer = pool.add(gf, out, ids, input);
    if (layer < 0) {
        return false;
    }
    assert(ggml_graph_compute_with_ctx(ctx, gf, 3) == GGML_STATUS_SUCCESS);
    std::vector<float> res(ggml_nelements(out), 7.0f);
    for (int rep = 0; rep < 3; ++rep) {
        pool.compute(layer, n_tokens, N_IDS, sel, (const float *) input->data, res.data());
    }
    for (int i = 0; i < N_IDS*n_tokens; ++i) {
        if (sel[i] >= 0) {
            assert(memcmp(res.data() + i*N_EMBD, (const float *) out->data + i*N_EMBD, N_EMBD*sizeof(float)) == 0);
        } else {
            for (int j = 0; j < N_EMBD; ++j) {
                assert(res[i*N_EMBD + j] == 7.0f);
            }
        }
    }
    return true;
}

static void set_switch(const char * v) {
#ifdef _WIN32
    _putenv_s("LLAMA_MOE_CPU_POOL", v);
#else
    setenv("LLAMA_MOE_CPU_POOL", v, 1);
#endif
}

int main() {
#ifdef _WIN32
    _putenv_s("LLAMA_MOE_CPU_LIMIT", "0");
#else
    setenv("LLAMA_MOE_CPU_LIMIT", "0", 0); // the pool does not start with a part of the CPUs, as in a container
#endif
    std::mt19937 rng(1);
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr) {
        ggml_backend_load_all();
        cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    assert(cpu != nullptr);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(cpu);
    {
        set_switch("0");
        llama_moe_host_pool pool;
        assert(!pool.init(reg, N_EMBD, N_IDS, N_TOK_MAX) && !llama_moe_host_pool::active());
        model m(GGML_TYPE_Q4_0, rng);
        assert(!run(pool, m, SWIGLU, 1, rng));
    }
    set_switch("1");
    int n_ok = 0;
    for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
        model m(type, rng); // outlives the pool, which reads its experts
        llama_moe_host_pool pool;
        assert(pool.init(reg, N_EMBD, N_IDS, N_TOK_MAX) && llama_moe_host_pool::active());
        for (int n_tokens = 1; n_tokens <= N_TOK_MAX; ++n_tokens) {
            for (chain c : { SWIGLU, GATE_UP }) {
                // a layer has one chain, so each gets a model and a channel of its own
                model own(type, rng);
                llama_moe_host_pool p;
                assert(p.init(reg, N_EMBD, N_IDS, N_TOK_MAX));
                assert(run(p, own, c, n_tokens, rng));
                n_ok++;
            }
        }
        for (chain c : { SCALED, CLAMPED, SWAPPED, OTHER_IDS }) {
            assert(!run(pool, m, c, 2, rng));
            assert(!llama_moe_host_pool::active()); // the threads of the context compute this layer
        }
        assert(run(pool, m, GEGLU, 2, rng));
        n_ok++;
    }
    assert(!llama_moe_host_pool::active());
    printf("test-moe-host-pool: OK, %d cases bit-identical to the graph\n", n_ok);
    return 0;
}
