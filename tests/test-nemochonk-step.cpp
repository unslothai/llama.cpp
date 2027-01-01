// SPDX-License-Identifier: AGPL-3.0-only
// The small operations of a NemoChonk step, built as src/models/nemochonk.cpp builds them: residual streams that are read, updated and mixed
// (GGML_CUDA_HC_STREAMS), the capped squared ReLU of the dense and the expert products (GGML_CUDA_SOFTCAP_RELU_SQR), and what stands before
// and behind the delta net (GGML_CUDA_GDP_INPUTS, GGML_CUDA_GDP_OUTPUT).
//
// test-nemochonk-step            every case on the device with the joined kernels and with the separate ones: equal bits. The separate ones run in the
//                                same process: a node between two parts is marked as an output, so no kernel may take both. Also checked: the
//                                separate form twice (its own differences), one changed weight must be found, and the counts in the log.
// test-nemochonk-step --streams N  value of GGML_CUDA_HC_STREAMS: 2 (default) also joins the norms behind the reads, 1 does not
// test-nemochonk-step --bench N  time of a step in both forms, N steps, three rounds in turn
// Without a CUDA or ROCm device, or with a library that has no such switch, nothing is tested and the program says so (exit code 0).
// Not reached here: on a Radeon RX 9070 class card (R9700) a step of one token can compute the two products before the delta net with different
// kernels, and a join that moves a bias from one to the other changes the order of its sums. These cases pass there with and without the handling of
// it (gdp-step.cu), so a pass on such a card says nothing about it: compare the replies of the real model after a prompt of 16K.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-ext.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static std::string g_log;

static void on_log(ggml_log_level level, const char * text, void * user) {
    (void) level;
    (void) user;
    if (strstr(text, "GGML_CUDA_HC_STREAMS=") != nullptr || strstr(text, "GGML_CUDA_SOFTCAP_RELU_SQR=1:") != nullptr ||
            strstr(text, "GGML_CUDA_GDP_") != nullptr) {
        g_log += text;
    }
}

struct tcase {
    int64_t n_embd, n_ff, n_stream, n_tokens;
    int     n_layer;
    bool    keep; // all results are outputs: the allocator reuses less memory
    bool    gdp = false; // layers of the delta net in place of the feed-forward ones
};

// the sizes of the delta net: heads, state, value, updates per token
static constexpr int64_t GDP_H = 24, GDP_D = 128, GDP_V = 64, GDP_R = 3;

enum form { JOINED, SEPARATE };

static constexpr int64_t N_EXPERT = 8;
static constexpr int64_t N_USED   = 4;

struct layer {
    ggml_tensor * mix_a, * w_a, * r_a, * r_m, * r_f, * mix_f, * w_f; // streams
    ggml_tensor * g_a, * g_m, * g_f;                                 // norms
    ggml_tensor * mixer, * up, * down, * up_exps, * down_exps;
};

struct gdp_layer {
    ggml_tensor * qkv, * alpha, * beta, * gate, * out, * dt, * a, * norm, * pre, * state;
};

struct counts {
    long long writes = 0, reads = 0, writes_separate = 0, reads_separate = 0, sums = 0, norms = 0;
    long long chains = 0, packed = 0, chains_separate = 0;
    long long inputs = 0, inputs_separate = 0, output = 0, output_packed = 0, output_separate = 0;
    int lines = 0;
};

static counts read_counts() {
    counts c;
    if (const char * p = strstr(g_log.c_str(), "GGML_CUDA_HC_STREAMS=")) {
        c.lines += sscanf(p, "GGML_CUDA_HC_STREAMS=%*d: %lld writes in one kernel with %lld reads, %lld writes and %lld reads separate, %lld updates summed and %lld reads normed in it",
            &c.writes, &c.reads, &c.writes_separate, &c.reads_separate, &c.sums, &c.norms) == 6;
    }
    if (const char * p = strstr(g_log.c_str(), "GGML_CUDA_SOFTCAP_RELU_SQR=1:")) {
        c.lines += sscanf(p, "GGML_CUDA_SOFTCAP_RELU_SQR=1: %lld chains in one kernel, %lld of them packed for their product, %lld separate",
            &c.chains, &c.packed, &c.chains_separate) == 3;
    }
    if (const char * p = strstr(g_log.c_str(), "GGML_CUDA_GDP_INPUTS=1:")) {
        c.lines += sscanf(p, "GGML_CUDA_GDP_INPUTS=1: the inputs of %lld delta nets in one kernel each, %lld separate", &c.inputs, &c.inputs_separate) == 2;
    }
    if (const char * p = strstr(g_log.c_str(), "GGML_CUDA_GDP_OUTPUT=1:")) {
        c.lines += sscanf(p, "GGML_CUDA_GDP_OUTPUT=1: the results of %lld delta nets in one kernel each, %lld of them packed for their product, %lld separate",
            &c.output, &c.output_packed, &c.output_separate) == 3;
    }
    return c;
}

// one result: the bytes of the outputs, the counts of the context, ms per step
struct outcome {
    std::vector<std::vector<uint8_t>> bytes;
    counts n;
    double ms = 0.0;
};

static void fill(ggml_tensor * t, std::mt19937 & rng, const float lo, const float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(ggml_nelements(t));
    for (float & x : v) {
        x = dist(rng);
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        return;
    }
    std::vector<uint8_t> q(ggml_nbytes(t));
    ggml_quantize_chunk(t->type, v.data(), q.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

static outcome run(ggml_backend_dev_t dev, ggml_backend_dev_t cpu_dev, const tcase & tc, const form f, const bool changed, const int n_steps) {
    outcome res;
    g_log.clear();

    ggml_backend_t backends[2] = { ggml_backend_dev_init(dev, nullptr), ggml_backend_dev_init(cpu_dev, nullptr) };
    GGML_ASSERT(backends[0] != nullptr && backends[1] != nullptr);

    const int64_t E = tc.n_embd, F = tc.n_ff, K = tc.n_stream, T = tc.n_tokens;

    ggml_init_params params = { ggml_tensor_overhead()*(size_t) (32*tc.n_layer + 16), nullptr, true };
    ggml_context * cw = ggml_init(params);
    ggml_tensor * s0  = ggml_new_tensor_2d(cw, GGML_TYPE_F32, K, E*T);
    ggml_tensor * ids = ggml_new_tensor_2d(cw, GGML_TYPE_I32, N_USED, T);
    std::vector<layer>     layers(tc.gdp ? 0 : tc.n_layer);
    std::vector<gdp_layer> gdp_layers(tc.gdp ? tc.n_layer : 0);
    ggml_tensor * x0 = ggml_new_tensor_2d(cw, GGML_TYPE_F32, E, T);
    for (gdp_layer & l : gdp_layers) {
        l.qkv   = ggml_new_tensor_2d(cw, GGML_TYPE_Q8_0, E, GDP_H*(GDP_D + GDP_R*(GDP_D + GDP_V)));
        l.alpha = ggml_new_tensor_2d(cw, GGML_TYPE_Q8_0, E, GDP_H);
        l.beta  = ggml_new_tensor_2d(cw, GGML_TYPE_Q8_0, E, GDP_H*GDP_R);
        l.gate  = ggml_new_tensor_2d(cw, GGML_TYPE_Q6_K, E, GDP_H*GDP_V);
        l.out   = ggml_new_tensor_2d(cw, GGML_TYPE_Q6_K, GDP_H*GDP_V, E);
        l.dt    = ggml_new_tensor_1d(cw, GGML_TYPE_F32, GDP_H);
        l.a     = ggml_new_tensor_1d(cw, GGML_TYPE_F32, GDP_H);
        l.norm  = ggml_new_tensor_1d(cw, GGML_TYPE_F32, GDP_H*GDP_V);
        l.pre   = ggml_new_tensor_1d(cw, GGML_TYPE_F32, E);
        l.state = ggml_new_tensor_4d(cw, GGML_TYPE_F32, GDP_D, GDP_D, GDP_H, 1);
    }
    for (layer & l : layers) {
        for (ggml_tensor ** t : { &l.mix_a, &l.mix_f }) {
            *t = ggml_new_tensor_2d(cw, GGML_TYPE_F32, K, K);
        }
        for (ggml_tensor ** t : { &l.w_a, &l.w_f }) {
            *t = ggml_new_tensor_1d(cw, GGML_TYPE_F32, K);
        }
        for (ggml_tensor ** t : { &l.r_a, &l.r_m, &l.r_f }) {
            *t = ggml_new_tensor_1d(cw, GGML_TYPE_F32, K);
        }
        for (ggml_tensor ** t : { &l.g_a, &l.g_m, &l.g_f }) {
            *t = ggml_new_tensor_1d(cw, GGML_TYPE_F32, E);
        }
        l.mixer     = ggml_new_tensor_2d(cw, GGML_TYPE_Q8_0, E, E);
        l.up        = ggml_new_tensor_2d(cw, GGML_TYPE_Q4_K, E, F);
        l.down      = ggml_new_tensor_2d(cw, GGML_TYPE_Q8_0, F, E);
        l.up_exps   = ggml_new_tensor_3d(cw, GGML_TYPE_Q4_K, E, F, N_EXPERT);
        l.down_exps = ggml_new_tensor_3d(cw, GGML_TYPE_Q6_K, F, E, N_EXPERT);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cw, backends[0]);
    GGML_ASSERT(buf != nullptr);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::mt19937 rng(1234 + (int) (E + 7*K + 31*T));
    fill(s0, rng, -1.0f, 1.0f);
    std::vector<int32_t> sel(N_USED*T);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t u = 0; u < N_USED; ++u) {
            sel[t*N_USED + u] = (int32_t) ((t + 3*u) % N_EXPERT);
        }
    }
    ggml_backend_tensor_set(ids, sel.data(), 0, ggml_nbytes(ids));
    for (layer & l : layers) {
        for (ggml_tensor * t : { l.mix_a, l.mix_f, l.w_a, l.w_f, l.r_a, l.r_m, l.r_f, l.g_a, l.g_m, l.g_f }) {
            fill(t, rng, -0.7f, 0.9f);
        }
        for (ggml_tensor * t : { l.mixer, l.up, l.down, l.up_exps, l.down_exps }) {
            fill(t, rng, -0.06f, 0.06f);
        }
    }
    fill(x0, rng, -1.0f, 1.0f);
    for (gdp_layer & l : gdp_layers) {
        for (ggml_tensor * t : { l.qkv, l.alpha, l.beta, l.gate, l.out }) {
            fill(t, rng, -0.06f, 0.06f);
        }
        for (ggml_tensor * t : { l.dt, l.norm, l.pre }) {
            fill(t, rng, -0.7f, 0.9f);
        }
        fill(l.a,     rng, -0.9f, -0.1f);
        fill(l.state, rng, -0.1f, 0.1f);
    }
    if (changed) { // the least change of one weight of the last write, a small one of the last gate and of the last norm
        for (ggml_tensor * t : { tc.gdp ? gdp_layers.back().dt : layers.back().w_f, tc.gdp ? gdp_layers.back().norm : nullptr }) {
            if (t == nullptr) {
                continue;
            }
            float v;
            ggml_backend_tensor_get(t, &v, 0, sizeof(v));
            v = std::nextafterf(v, 10.0f);
            v = std::nextafterf(v, 10.0f);
            v = tc.gdp ? v + 0.01f : v; // only the sum of all layers is read: the least change can be lost in it
            ggml_backend_tensor_set(t, &v, 0, sizeof(v));
        }
    }

    const size_t n_nodes = 128*(size_t) tc.n_layer + 64;
    ggml_init_params gparams = { ggml_tensor_overhead()*2*n_nodes + ggml_graph_overhead_custom(n_nodes, false), nullptr, true };
    ggml_context * ctx = ggml_init(gparams);
    ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, n_nodes, false);
    std::vector<ggml_tensor *> outs;

    const auto split = [&](ggml_tensor * t) { // no kernel may take t together with the node that reads it
        if (f == SEPARATE) {
            ggml_set_output(t);
        }
        return t;
    };
    const auto keep = [&](ggml_tensor * t) {
        if (tc.keep) {
            ggml_set_output(t);
            outs.push_back(t);
        }
        return t;
    };
    ggml_tensor * streams = ggml_scale(ctx, s0, 1.25f);
    const auto read = [&](ggml_tensor * r, ggml_tensor * g) {
        ggml_tensor * sum = keep(ggml_mul_mat(ctx, r, streams));
        return ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_2d(ctx, sum, E, T), 1e-6f), g);
    };
    const auto write = [&](ggml_tensor * mix, ggml_tensor * w, ggml_tensor * update) {
        ggml_tensor * mixed = split(ggml_mul_mat(ctx, mix, streams));
        ggml_build_forward_expand(gf, mixed); // stands before the update, as in the model
        ggml_tensor * add = split(ggml_mul_mat(ctx, ggml_reshape_2d(ctx, w, 1, K), ggml_reshape_2d(ctx, update, 1, E*T)));
        streams = keep(ggml_add(ctx, mixed, add));
    };
    const auto act = [&](ggml_tensor * x) {
        const float limit = 8.0f;
        x = split(ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f/limit)), limit));
        return keep(ggml_sqr(ctx, ggml_relu(ctx, x)));
    };
    for (const layer & l : layers) {
        ggml_tensor * cur      = read(l.r_a, l.g_a);
        ggml_tensor * shortcut = read(l.r_m, l.g_m);
        ggml_build_forward_expand(gf, cur);
        ggml_build_forward_expand(gf, shortcut);
        write(l.mix_a, l.w_a, ggml_mul_mat(ctx, l.mixer, cur));
        ggml_tensor * x = read(l.r_f, l.g_f);
        ggml_tensor * shared = ggml_mul_mat(ctx, l.down, act(ggml_mul_mat(ctx, l.up, x)));
        ggml_tensor * e = ggml_mul_mat_id(ctx, l.up_exps, ggml_reshape_3d(ctx, shortcut, E, 1, T), ids);
        e = ggml_mul_mat_id(ctx, l.down_exps, act(e), ids);
        e = ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, e, 1, 0, 2, 3)));
        write(l.mix_f, l.w_f, ggml_add(ctx, shared, ggml_reshape_2d(ctx, e, E, T)));
    }
    // build_gdp of the model, the convolution and the memory left out
    ggml_tensor * cur = ggml_scale(ctx, x0, 1.25f);
    for (const gdp_layer & l : gdp_layers) {
        const int64_t H = GDP_H, D = GDP_D, V = GDP_V, R = GDP_R;
        ggml_tensor * x     = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), l.pre);
        ggml_tensor * mixed = ggml_silu(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, l.qkv, x), 0.5f));
        const auto part = [&](const int64_t offset, const int64_t width, const int64_t steps) {
            return ggml_view_4d(ctx, mixed, width, H, steps, T, width*mixed->nb[0], width*H*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
        };
        const auto l2 = [&](ggml_tensor * t) { return split(ggml_scale(ctx, ggml_rms_norm(ctx, t, 1e-6f/(float) D), 1.0f/sqrtf((float) D))); };
        ggml_tensor * q     = l2(part(0,   D, 1));
        ggml_tensor * k     = l2(part(H*D, D, R));
        ggml_tensor * value = part(H*D*(1 + R), V, R);
        ggml_tensor * beta  = ggml_sigmoid(ctx, ggml_mul_mat(ctx, l.beta, x));
        ggml_tensor * g     = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, ggml_mul_mat(ctx, l.alpha, x), l.dt)), l.a);
        q     = ggml_pad_ext(ctx, q, 0, 0, 0, 0, R - 1, 0, 0, 0);
        g     = ggml_pad(ctx, ggml_reshape_3d(ctx, g, H, 1, T), 0, R - 1, 0, 0);
        value = ggml_pad(ctx, value, D - V, 0, 0, 0);
        ggml_tensor * gdn = keep(ggml_gated_delta_net_ext(ctx, ggml_reshape_4d(ctx, q, D, H, T*R, 1), ggml_reshape_4d(ctx, k, D, H, T*R, 1),
            ggml_reshape_4d(ctx, value, D, H, T*R, 1), ggml_reshape_4d(ctx, g, 1, H, T*R, 1), ggml_reshape_4d(ctx, beta, 1, H, T*R, 1), l.state,
            nullptr, nullptr, nullptr, nullptr, false));
        ggml_tensor * out = ggml_view_4d(ctx, gdn, D, H, T*R, 1, D*sizeof(float), D*H*sizeof(float), D*H*T*R*sizeof(float), 0);
        out = ggml_view_3d(ctx, out, V, H, T, out->nb[1], R*out->nb[2], (R - 1)*out->nb[2]);
        out = ggml_cont_2d(ctx, out, V*H, T);
        out = split(ggml_mul(ctx, out, ggml_silu(ctx, ggml_mul_mat(ctx, l.gate, x))));
        out = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, out, V, H, T), 1e-6f);
        out = keep(ggml_mul(ctx, ggml_reshape_2d(ctx, out, V*H, T), l.norm));
        cur = ggml_add(ctx, cur, ggml_mul_mat(ctx, l.out, out));
    }
    ggml_tensor * last = tc.gdp ? ggml_scale(ctx, cur, 2.0f) : read(layers[0].r_a, layers[0].g_a);
    if (tc.gdp) {
        streams = cur;
    }
    ggml_set_output(streams);
    ggml_set_output(last);
    outs.push_back(streams);
    outs.push_back(last);
    ggml_build_forward_expand(gf, streams);
    ggml_build_forward_expand(gf, last);

    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, n_nodes, false, true);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, ggml_graph_node(gf, i)) == backends[0] && "a node runs on the CPU");
    }
    // the third time a captured graph may run
    for (int i = 0; i < 3; ++i) {
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
    }
    if (n_steps > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_steps; ++i) {
            ggml_backend_sched_graph_compute_async(sched, gf);
        }
        ggml_backend_sched_synchronize(sched);
        res.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()/n_steps;
    }
    for (ggml_tensor * t : outs) {
        res.bytes.emplace_back(ggml_nbytes(t));
        ggml_backend_tensor_get(t, res.bytes.back().data(), 0, ggml_nbytes(t));
    }
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    ggml_free(cw);
    ggml_backend_free(backends[1]);
    ggml_backend_free(backends[0]);
    res.n = read_counts();
    return res;
}

static size_t differing(const outcome & a, const outcome & b) {
    GGML_ASSERT(a.bytes.size() == b.bytes.size());
    size_t n = 0;
    for (size_t i = 0; i < a.bytes.size(); ++i) {
        for (size_t k = 0; k < a.bytes[i].size(); k += sizeof(float)) {
            n += memcmp(&a.bytes[i][k], &b.bytes[i][k], sizeof(float)) != 0;
        }
    }
    return n;
}

static bool finite(const outcome & a) {
    double sum = 0.0;
    for (const auto & v : a.bytes) {
        for (size_t k = 0; k < v.size(); k += sizeof(float)) {
            float x;
            memcpy(&x, &v[k], sizeof(x));
            if (!std::isfinite(x)) {
                return false;
            }
            sum += std::fabs(x);
        }
    }
    return sum > 0.0;
}

static void set_env(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

int main(int argc, char ** argv) {
    int bench   = 0;
    int streams = 2;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) {
            bench = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--streams") == 0 && i + 1 < argc) {
            streams = atoi(argv[++i]);
        } else {
            fprintf(stderr, "usage: %s [--bench N] [--streams 1|2]\n", argv[0]);
            return 2;
        }
    }
    // read once by the library, so before it is loaded
    set_env("GGML_CUDA_HC_STREAMS", streams == 1 ? "1" : "2");
    set_env("GGML_CUDA_SOFTCAP_RELU_SQR", "1");
    set_env("GGML_CUDA_GDP_INPUTS", "1");
    set_env("GGML_CUDA_GDP_OUTPUT", "1");
    ggml_log_set(on_log, nullptr);
    ggml_backend_load_all();

    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && dev == nullptr; ++i) {
        const char * name = ggml_backend_dev_name(ggml_backend_dev_get(i));
        if (strncmp(name, "CUDA", 4) == 0 || strncmp(name, "ROCm", 4) == 0) {
            dev = ggml_backend_dev_get(i);
        }
    }
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (dev == nullptr || cpu == nullptr) {
        printf("no CUDA or ROCm device: nothing tested\n");
        return 0;
    }
    printf("device: %s (%s)\n", ggml_backend_dev_description(dev), ggml_backend_dev_name(dev));
    const bool rocm = strncmp(ggml_backend_dev_name(dev), "ROCm", 4) == 0;

    if (bench > 0) {
        for (const int64_t T : { 1, 3, -1, -3 }) { // negative: the delta net
            const tcase tc = { 1536, 768, 3, T < 0 ? -T : T, 8, false, T < 0 };
            for (int r = 0; r < 3; ++r) {
                const outcome s = run(dev, cpu, tc, SEPARATE, false, bench);
                const outcome j = run(dev, cpu, tc, JOINED,   false, bench);
                printf("bench: %d tokens, 8 layers: separate %.4f ms, joined %.4f ms, %.3fx (writes %lld, chains %lld, delta net inputs %lld, outputs %lld)\n", (int) tc.n_tokens, s.ms, j.ms, s.ms/j.ms,
                    j.n.writes, j.n.chains, j.n.inputs, j.n.output);
            }
        }
        return 0;
    }

    std::vector<tcase> cases;
    for (const int64_t T : { 1, 2, 3, 4, 5, 8, 9, 40, 600 }) {
        cases.push_back({ 1536, 768, 3, T, 3, false });
        cases.push_back({ 1536, 768, 3, T, 2, true });
        cases.push_back({ 1536, 768, 3, T, 2, false, true });
        cases.push_back({ 1536, 768, 3, T, 1, true, true });
    }
    for (const int64_t K : { 2, 5, 8 }) {
        cases.push_back({ 512, 256, K, 3, 2, false });
    }

    int n_fail = 0;
    for (const tcase & tc : cases) {
        const outcome s  = run(dev, cpu, tc, SEPARATE, false, 0);
        const outcome s2 = run(dev, cpu, tc, SEPARATE, false, 0);
        const outcome j  = run(dev, cpu, tc, JOINED,   false, 0);
        const outcome c  = run(dev, cpu, tc, JOINED,   true,  0);
        if (j.n.lines < 4) {
            printf("the library has no such switches: nothing tested\n");
            return 0;
        }
        const size_t d_self = differing(s, s2), d = differing(s, j), d_changed = differing(j, c);
        // a graph is counted once per capture or evaluation: whole multiples of the writes, reads and chains of one graph
        if (tc.gdp) {
            const bool small = tc.n_tokens*GDP_R <= 256; // larger batches keep the separate kernels
            const long long n = tc.n_layer, k = j.n.inputs/n;
            const bool counted = (k > 0) == small && j.n.inputs == k*n && j.n.output == k*n && j.n.inputs_separate == 0 && j.n.output_separate == 0;
            const bool apart   = s.n.inputs == 0 && s.n.output == 0 && (s.n.inputs_separate > 0) == small && (s.n.output_separate > 0) == small;
            const bool packed  = tc.n_tokens > 4 || j.n.output_packed > 0 || rocm;
            const bool ok = d_self == 0 && d == 0 && d_changed > 0 && counted && apart && packed && finite(s);
            n_fail += !ok;
            printf("%s: delta net, tokens %d, layers %d, keep %d: joined / separate %zu values differ, separate twice %zu, changed weight %zu; "
                   "inputs %lld (%lld), outputs %lld (%lld), packed %lld\n", ok ? "OK  " : "FAIL", (int) tc.n_tokens, tc.n_layer, (int) tc.keep, d, d_self, d_changed,
                j.n.inputs, j.n.inputs_separate, j.n.output, j.n.output_separate, j.n.output_packed);
            fflush(stdout);
            continue;
        }
        const bool small = 4*tc.n_stream*tc.n_embd*tc.n_tokens <= 4*1024*1024; // larger streams keep the separate kernels
        const long long writes = 2*tc.n_layer, reads = 3*tc.n_layer - 1, chains = 2*tc.n_layer;
        const long long k = j.n.chains/chains, ks = small ? k : 0;
        const bool counted = k > 0 && j.n.writes == ks*writes && j.n.reads == ks*reads && j.n.sums == ks*tc.n_layer && j.n.chains == k*chains && (!small || j.n.writes_separate == 0) &&
            j.n.reads_separate == 0 && j.n.chains_separate == 0;
        const bool apart  = s.n.writes == 0 && s.n.chains == 0;
        const bool normed = j.n.norms == (streams == 2 && !tc.keep && tc.n_tokens <= 8 ? j.n.reads : 0); // a read that is an output keeps its own norm
        const bool packed = tc.n_tokens > 4 || j.n.packed > 0 || rocm; // small steps take the mat-vecs, which read the packed rows. ROCm may choose other kernels
        const bool ok = d_self == 0 && d == 0 && d_changed > 0 && counted && apart && normed && packed && finite(s);
        n_fail += !ok;
        printf("%s: embd %d, ff %d, streams %d, tokens %d, layers %d, keep %d: joined / separate %zu values differ, separate twice %zu, changed weight %zu; "
               "writes %lld (%lld), sums %lld, reads %lld (%lld), normed %lld, chains %lld (%lld), packed %lld\n", ok ? "OK  " : "FAIL",
            (int) tc.n_embd, (int) tc.n_ff, (int) tc.n_stream, (int) tc.n_tokens, tc.n_layer, (int) tc.keep, d, d_self, d_changed,
            j.n.writes, j.n.writes_separate, j.n.sums, j.n.reads, j.n.reads_separate, j.n.norms, j.n.chains, j.n.chains_separate, j.n.packed);
        fflush(stdout);
    }
    printf("%d of %zu cases failed\n", n_fail, cases.size());
    return n_fail == 0 ? 0 : 1;
}
