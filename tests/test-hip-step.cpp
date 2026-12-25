// SPDX-License-Identifier: AGPL-3.0-only
// The small kernels of a step of Qwen4 with a few tokens: hyper-connection post step and mixer, router, experts, shared expert, and the gated units and norms
// of a delta-net layer. Prints one hash of all results per number of tokens, so that two runs with other switches can be compared bit by bit.
//
// test-hip-step [--lib DIR] [--layers N] [--tokens 1,2,3,4,5,8] [--steps N] [--poke 1]
//   --poke 1: one value of the input differs in its last bit, the hashes must differ (control)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

static std::mt19937 rng;

static std::vector<uint8_t> random_rows(const ggml_type type, const int64_t k, const int64_t rows, const float sigma) {
    std::normal_distribution<float> d(0.0f, sigma);
    std::vector<float> f((size_t) (k*rows)), im((size_t) k, 1.0f);
    for (float & v : f) {
        v = d(rng);
    }
    std::vector<uint8_t> q(ggml_row_size(type, k)*rows);
    if (type == GGML_TYPE_F32) {
        memcpy(q.data(), f.data(), q.size());
    } else {
        ggml_quantize_chunk(type, f.data(), q.data(), 0, rows, k, im.data());
    }
    return q;
}

// n matrices of rows rows: rows of 4 random ones in another order, so that no two are equal and the start is quick
static std::vector<uint8_t> random_experts(const ggml_type type, const int64_t k, const int64_t rows, const int64_t n) {
    const std::vector<uint8_t> base = random_rows(type, k, rows*4, 0.02f);
    const size_t row = ggml_row_size(type, k);
    std::vector<uint8_t> q(row*rows*n);
    for (int64_t e = 0; e < n; ++e) {
        for (int64_t r = 0; r < rows; ++r) {
            memcpy(q.data() + (e*rows + r)*row, base.data() + ((e % 4)*rows + (r + 7*e + 1) % rows)*row, row);
        }
    }
    return q;
}

static bool run(ggml_backend_t gpu, const int L, const int nt, const int steps, const bool poke) {
    constexpr int64_t E = 2048, HC = 4, LO = 256, FF = 512;
    constexpr int     n_expert = 256, n_used = 8;

    const ggml_init_params ip = { ggml_tensor_overhead()*(size_t) (L*160 + 64) + ggml_graph_overhead_custom(16384, false), nullptr, true };
    ggml_context * cw = ggml_init(ip);
    ggml_context * c  = ggml_init(ip);
    ggml_cgraph  * g  = ggml_new_graph_custom(c, 16384, false);

    std::map<std::string, std::vector<uint8_t>> pool; // equal shapes share their values, it is about the kernels only
    std::vector<std::pair<ggml_tensor *, std::string>> todo;
    rng.seed(5);
    const auto W = [&](const ggml_type type, const int64_t k, const int64_t r, const int64_t n = 1) {
        ggml_tensor * t = ggml_new_tensor_3d(cw, type, k, r, n);
        const std::string key = std::string(ggml_type_name(type)) + "_" + std::to_string(k) + "x" + std::to_string(r) + "x" + std::to_string(n);
        if (pool.count(key) == 0) {
            pool[key] = n > 4 ? random_experts(type, k, r, n) : random_rows(type, k, r*n, ggml_is_quantized(type) ? 0.02f : 1.0f);
        }
        todo.push_back({ t, key });
        return t;
    };
    const ggml_type types_ge[4] = { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_IQ3_XXS };
    const ggml_type types_do[4] = { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, GGML_TYPE_Q4_K };
    const ggml_type types_up[4] = { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q4_K };

    ggml_tensor * bias   = ggml_new_tensor_3d(cw, GGML_TYPE_F32, n_expert, nt, L); // picks the experts
    ggml_tensor * stream = W(GGML_TYPE_F32, E, HC, nt);
    ggml_tensor * blk    = W(GGML_TYPE_F32, E, nt);
    ggml_tensor * inj    = W(GGML_TYPE_F32, HC, nt);
    ggml_tensor * first  = blk;
    std::vector<ggml_tensor *> outs;

    const auto mix = [&](const int l) {
        stream = ggml_dsv4_hc_post(c, blk, stream, ggml_scale(c, ggml_sigmoid(c, inj), 2.0f), nullptr);
        ggml_tensor * xn   = ggml_reshape_2d(c, ggml_mul(c, ggml_rms_norm(c, stream, 1e-6f), W(GGML_TYPE_F32, E, HC)), HC*E, nt);
        ggml_tensor * li   = ggml_scale(c, ggml_mul_mat(c, W(GGML_TYPE_Q8_0, HC*E, LO + HC), xn), 1.0f/HC);
        ggml_tensor * lo   = ggml_view_2d(c, li, LO, nt, li->nb[1], 0);
        inj                = ggml_view_2d(c, li, HC, nt, li->nb[1], LO*sizeof(float));
        ggml_tensor * gate = ggml_mul_mat(c, W(types_up[l % 4], LO, HC*E), ggml_silu(c, lo));
        ggml_tensor * m    = ggml_dsv4_hc_pre_gated(c, ggml_reshape_3d(c, xn, E, HC, nt), ggml_reshape_3d(c, gate, E, HC, nt), 1.0f/HC);
        ggml_build_forward_expand(g, m);
        return m;
    };

    for (int l = 0; l < L; ++l) {
        // the shapes of a delta-net layer: gated norm over 128 columns, read by the output product
        {
            ggml_tensor * x = mix(l);
            ggml_tensor * v = ggml_reshape_3d(c, ggml_mul_mat(c, W(GGML_TYPE_Q8_0, E, E), x), 128, E/128, nt);
            ggml_tensor * z = ggml_reshape_3d(c, ggml_mul_mat(c, W(GGML_TYPE_Q8_0, E, E), x), 128, E/128, nt);
            ggml_tensor * n = ggml_mul(c, ggml_rms_norm(c, v, 1e-6f), W(GGML_TYPE_F32, 128, 1));
            ggml_tensor * o = ggml_mul(c, n, l % 2 == 0 ? ggml_silu(c, z) : ggml_sigmoid(c, z));
            blk = ggml_mul_mat(c, W(GGML_TYPE_Q8_0, E, E), ggml_reshape_2d(c, o, E, nt));
            ggml_build_forward_expand(g, blk);
        }
        // the gated output of an attention layer
        if (l % 3 == 2) {
            ggml_tensor * x = mix(l);
            ggml_tensor * z = ggml_mul_mat(c, W(GGML_TYPE_Q8_0, E, E), x);
            ggml_tensor * v = ggml_mul_mat(c, W(GGML_TYPE_Q8_0, E, E), x);
            blk = ggml_mul_mat(c, W(GGML_TYPE_Q8_0, E, E), ggml_mul(c, v, ggml_sigmoid(c, z)));
            ggml_build_forward_expand(g, blk);
        }
        // experts and shared expert
        {
            ggml_tensor * x        = mix(l + 1);
            ggml_tensor * router   = ggml_mul_mat(c, W(GGML_TYPE_F32, E, n_expert), x);
            ggml_tensor * logits   = ggml_add(c, ggml_scale(c, router, 1e-3f), ggml_view_2d(c, bias, n_expert, nt, bias->nb[1], l*bias->nb[2]));
            ggml_tensor * probs    = ggml_soft_max(c, logits);
            ggml_tensor * selected = ggml_argsort_top_k(c, probs, n_used);
            ggml_tensor * weights  = ggml_reshape_3d(c, ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, n_expert, nt), selected), 1, n_used, nt);
            ggml_build_forward_expand(g, weights);
            ggml_tensor * x3   = ggml_reshape_3d(c, x, E, 1, nt);
            ggml_tensor * up   = ggml_mul_mat_id(c, W(types_ge[l % 4], E, FF, n_expert), x3, selected);
            ggml_tensor * gate = ggml_mul_mat_id(c, W(types_ge[l % 4], E, FF, n_expert), x3, selected);
            ggml_tensor * out  = ggml_mul(c, ggml_mul_mat_id(c, W(types_do[l % 4], FF, E, n_expert), ggml_swiglu_split(c, gate, up), selected), weights);
            ggml_build_forward_expand(g, out);
            ggml_tensor * sum = nullptr;
            for (int e = 0; e < n_used; ++e) {
                ggml_tensor * v = ggml_view_2d(c, out, E, nt, out->nb[2], e*out->nb[1]);
                sum = sum == nullptr ? v : ggml_add(c, sum, v);
                ggml_build_forward_expand(g, sum);
            }
            ggml_tensor * sh_up = ggml_mul_mat(c, W(GGML_TYPE_Q8_0, E, FF), x);
            ggml_tensor * sh_ga = ggml_mul_mat(c, W(GGML_TYPE_Q8_0, E, FF), x);
            blk = ggml_add(c, sum, ggml_mul_mat(c, W(GGML_TYPE_Q8_0, FF, E), ggml_swiglu_split(c, sh_ga, sh_up)));
            ggml_build_forward_expand(g, blk);
            outs.push_back(router);
        }
    }
    outs.push_back(blk);
    outs.push_back(stream);
    outs.push_back(ggml_cont(c, inj));
    for (ggml_tensor *& o : outs) {
        o = ggml_scale(c, o, 1.0f);
        ggml_set_output(o);
        ggml_build_forward_expand(g, o);
    }

    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, gpu);
    if (bw == nullptr) {
        printf("no memory for the weights\n");
        return false;
    }
    ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const auto & [t, key] : todo) {
        ggml_backend_tensor_set(t, pool[key].data(), 0, ggml_nbytes(t));
    }
    if (poke) {
        uint32_t v = 0;
        ggml_backend_tensor_get(first, &v, 0, sizeof(v));
        v ^= 1u;
        ggml_backend_tensor_set(first, &v, 0, sizeof(v));
    }

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t bes[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(bes, nullptr, 2, 16384, false, false);
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(g, i), gpu);
    }
    if (!ggml_backend_sched_alloc_graph(sched, g)) {
        printf("no memory for the graph\n");
        return false;
    }

    std::vector<float>  b((size_t) n_expert*nt*L);
    std::vector<double> times;
    uint64_t h      = 1469598103934665603ull;
    bool     finite = true;
    for (int s = 0; s < steps; ++s) {
        for (int l = 0; l < L; ++l) {
            for (int t = 0; t < nt; ++t) {
                for (int e = 0; e < n_expert; ++e) { // 8 experts of 25 per token, tokens share some
                    b[((size_t) l*nt + t)*n_expert + e] = (e*7 + l*5 + t*(s % 5) + s) % 32 == 0 ? 12.0f + 0.01f*e : 0.0f;
                }
            }
        }
        ggml_backend_tensor_set(bias, b.data(), 0, ggml_nbytes(bias));
        ggml_backend_sched_synchronize(sched);
        const auto t0 = std::chrono::steady_clock::now();
        if (ggml_backend_sched_graph_compute_async(sched, g) != GGML_STATUS_SUCCESS) {
            printf("compute failed\n");
            return false;
        }
        ggml_backend_sched_synchronize(sched);
        times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        if (s < 6 || s + 2 >= steps) { // the first steps: before and after a graph is recorded
            for (ggml_tensor * o : outs) {
                std::vector<uint32_t> v((size_t) ggml_nelements(o));
                ggml_backend_tensor_get(o, v.data(), 0, ggml_nbytes(o));
                for (const uint32_t u : v) {
                    h = (h ^ u)*1099511628211ull;
                    finite &= (u & 0x7f800000u) != 0x7f800000u;
                }
            }
        }
    }
    std::sort(times.begin(), times.end());
    printf("tokens %d hash %016llx finite %d layers %d us %.1f min %.1f nodes %d\n", nt, (unsigned long long) h, finite ? 1 : 0, L, times[times.size()/2], times[0],
        ggml_graph_n_nodes(g));
    fflush(stdout);

    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    ggml_backend_buffer_free(bw);
    ggml_free(c);
    ggml_free(cw);
    return finite;
}

int main(int argc, char ** argv) {
    int         layers = 4, steps = 12;
    bool        poke   = false, allow_cpu = false;
    std::string tokens = "1,2,3,4,5,8", lib;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if      (a == "--lib")    { lib = v; }
        else if (a == "--layers") { layers = atoi(v.c_str()); }
        else if (a == "--steps")  { steps = atoi(v.c_str()); }
        else if (a == "--tokens") { tokens = v; }
        else if (a == "--poke")   { poke = atoi(v.c_str()) != 0; }
        else if (a == "--cpu")    { allow_cpu = atoi(v.c_str()) != 0; }
        else {
            printf("unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (lib.empty()) {
        ggml_backend_load_all();
    } else {
        ggml_backend_load_all_from_path(lib.c_str());
    }
    ggml_backend_t dev = ggml_backend_init_by_type(allow_cpu ? GGML_BACKEND_DEVICE_TYPE_CPU : GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (dev == nullptr) {
        printf("no GPU, nothing to test\n");
        return 0;
    }
    printf("device %s\n", ggml_backend_dev_description(ggml_backend_get_device(dev)));

    bool ok = true;
    for (size_t pos = 0; pos < tokens.size(); ) {
        const size_t end = std::min(tokens.find(',', pos), tokens.size());
        ok &= run(dev, layers, atoi(tokens.substr(pos, end - pos).c_str()), steps, poke);
        pos = end + 1;
    }
    ggml_backend_free(dev);
    return ok ? 0 : 1;
}
