// A CUDA graph is captured in chunks. When the device has no memory for the executable of a chunk, the chunk and the rest of the graph
// run without a capture (GGML_CUDA_GRAPH_OOM_FALLBACK, on by default). GGML_CUDA_GRAPH_OOM_TEST=N lets every N-th executable fail.
// Each layer adds to an accumulator in place, so a chunk that is skipped or runs twice changes the result.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static constexpr int N_EMBD  = 64;
static constexpr int N_LAYER = 330; // 5 nodes each, more than 3 chunks of 512 nodes

static int n_eager = 0;

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (strstr(text, "runs without a capture") != nullptr) {
        n_eager++;
    }
    if (level >= GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

static void set_fail(int n) {
    const std::string v = std::to_string(n);
#ifdef _WIN32
    _putenv_s("GGML_CUDA_GRAPH_OOM_TEST", v.c_str());
#else
    setenv("GGML_CUDA_GRAPH_OOM_TEST", v.c_str(), 1);
#endif
}

// the accumulator after every evaluation
static std::vector<std::vector<float>> run(ggml_backend_t backend, int n_rounds, bool pause) {
    ggml_init_params params = { ggml_tensor_overhead()*8, nullptr, true };
    ggml_context * ctx_w = ggml_init(params);
    ggml_tensor * w   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N_EMBD, N_EMBD);
    ggml_tensor * b   = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, N_EMBD);
    ggml_tensor * x0  = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, N_EMBD);
    ggml_tensor * acc = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, N_EMBD);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_w, backend);

    std::vector<float> dw(N_EMBD*N_EMBD), db(N_EMBD), dx(N_EMBD), da(N_EMBD, 0.0f);
    uint32_t seed = 1;
    const auto rnd = [&]() { seed = seed*1664525u + 1013904223u; return (float) (seed >> 8)/(1u << 24) - 0.5f; };
    for (float & v : dw) { v = rnd()*0.4f; }
    for (float & v : db) { v = rnd(); }
    for (float & v : dx) { v = rnd(); }
    ggml_backend_tensor_set(w,   dw.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(b,   db.data(), 0, ggml_nbytes(b));
    ggml_backend_tensor_set(x0,  dx.data(), 0, ggml_nbytes(x0));
    ggml_backend_tensor_set(acc, da.data(), 0, ggml_nbytes(acc));

    ggml_init_params params_g = { ggml_tensor_overhead()*(N_LAYER*6 + 16) + ggml_graph_overhead_custom(N_LAYER*6 + 16, false), nullptr, true };
    ggml_context * ctx = ggml_init(params_g);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, N_LAYER*6 + 16, false);
    ggml_tensor * x = x0;
    ggml_tensor * a = acc;
    for (int il = 0; il < N_LAYER; ++il) {
        ggml_tensor * y = ggml_tanh(ctx, ggml_add(ctx, ggml_mul_mat(ctx, w, x), b));
        a = ggml_add_inplace(ctx, a, y);
        x = ggml_scale(ctx, y, 0.25f); // a contraction: rounding errors do not grow with the layers
    }
    ggml_build_forward_expand(gf, ggml_add_inplace(ctx, a, x));
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));

    std::vector<std::vector<float>> res;
    for (int r = 0; r < n_rounds; ++r) {
        for (int k = 0; k < 4; ++k) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            std::vector<float> v(N_EMBD);
            ggml_backend_tensor_get(acc, v.data(), 0, ggml_nbytes(acc));
            res.push_back(v);
        }
        if (pause) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1100)); // the next round captures again
        }
    }

    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    return res;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && dev == nullptr; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (strncmp(ggml_backend_dev_name(d), "CUDA", 4) == 0) {
            dev = d;
        }
    }
    if (dev == nullptr) {
        printf("no CUDA device, skipped\n");
        return 0;
    }
    ggml_log_set(log_cb, nullptr);

    const int n_rounds = 4;
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    const auto expected = run(cpu, n_rounds, false);
    ggml_backend_free(cpu);

    bool ok = true;
    for (int fail : { 0, 1, 2, 3, 4, 5 }) { // 0: no failure; every 1st, 2nd, ... executable
        set_fail(fail);
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        const auto res = run(backend, n_rounds, fail != 0);
        ggml_backend_free(backend);
        double worst = 0.0;
        for (size_t e = 0; e < res.size(); ++e) {
            double d = 0.0, s = 0.0;
            for (int i = 0; i < N_EMBD; ++i) {
                d += std::pow(res[e][i] - expected[e][i], 2);
                s += std::pow(expected[e][i], 2);
            }
            worst = std::max(worst, d/s);
        }
        const bool good = worst < 1e-7;
        ok = ok && good;
        printf("every %d. executable fails: %zu evaluations, NMSE %.3g %s\n", fail, res.size(), worst, good ? "ok" : "FAIL");
        if (fail == 0 && n_eager != 0) {
            printf("a capture failed without the test switch\n");
            ok = false;
        }
    }
    if (n_eager == 0) {
        printf("no capture failed: the fallback did not run\n");
        ok = false;
    }
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
