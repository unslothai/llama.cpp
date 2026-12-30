// SPDX-License-Identifier: AGPL-3.0-only
// A CUDA graph is captured in chunks. When the device has no memory for the executable of a chunk, the chunk and the rest of the graph
// run without a capture (GGML_CUDA_GRAPH_OOM_FALLBACK, on by default). GGML_CUDA_GRAPH_OOM_TEST=N lets every N-th executable fail.
// CUDA does not report the memory of a destroyed executable as free, the next one gets it all the same: with GGML_CUDA_GRAPH_OOM_TEST_FREE=0
// (a full device) a graph must still be captured after unused ones were destroyed for it.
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

static int n_eager    = 0;
static int n_captured = 0; // after unused graphs were destroyed
static int n_tried    = 0; // although the device reported too little memory

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (strstr(text, "runs without a capture") != nullptr) {
        n_eager++;
    }
    if (strstr(text, "captured after that") != nullptr) {
        n_captured++;
    }
    if (strstr(text, "tried all the same") != nullptr) {
        n_tried++;
    }
    if (level >= GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

static void set_env(const char * name, const std::string & v) {
#ifdef _WIN32
    _putenv_s(name, v.c_str());
#else
    setenv(name, v.c_str(), 1);
#endif
}

// the accumulator after every evaluation; full: the device has no free memory from the second round on, and every round has another graph
// (one node more, so another shape), which needs the memory of the one before
static std::vector<std::vector<float>> run(ggml_backend_t backend, int n_rounds, int pause_ms, bool full = false) {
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
    std::vector<ggml_context *> ctxs;
    std::vector<ggml_gallocr_t> gallocs;
    std::vector<ggml_cgraph *>  graphs;
    for (int g = 0; g < (full ? 2 : 1); ++g) {
        ggml_context * ctx = ggml_init(params_g);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, N_LAYER*6 + 16, false);
        ggml_tensor * x = g == 0 ? x0 : ggml_scale(ctx, x0, 1.0f);
        ggml_tensor * a = acc;
        for (int il = 0; il < N_LAYER; ++il) {
            ggml_tensor * y = ggml_tanh(ctx, ggml_add(ctx, ggml_mul_mat(ctx, w, x), b));
            a = ggml_add_inplace(ctx, a, y);
            x = ggml_scale(ctx, y, 0.25f); // a contraction: rounding errors do not grow with the layers
        }
        ggml_build_forward_expand(gf, ggml_add_inplace(ctx, a, x));
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));
        ctxs.push_back(ctx);
        gallocs.push_back(galloc);
        graphs.push_back(gf);
    }

    std::vector<std::vector<float>> res;
    for (int r = 0; r < n_rounds; ++r) {
        ggml_cgraph * gf = graphs[r % graphs.size()];
        if (full) {
            set_env("GGML_CUDA_GRAPH_OOM_TEST_FREE", r == 0 ? "100000" : "0");
        }
        for (int k = 0; k < 4; ++k) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            std::vector<float> v(N_EMBD);
            ggml_backend_tensor_get(acc, v.data(), 0, ggml_nbytes(acc));
            res.push_back(v);
        }
        if (pause_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms)); // 1100: the next round captures again
        }
    }

    set_env("GGML_CUDA_GRAPH_OOM_TEST_FREE", "");
    for (size_t g = 0; g < graphs.size(); ++g) {
        ggml_gallocr_free(gallocs[g]);
        ggml_free(ctxs[g]);
    }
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
    set_env("GGML_CUDA_GRAPH_OOM_TRY", "0"); // Windows has it on by default

    const int n_rounds = 4;
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    const auto expected = run(cpu, n_rounds, 0);
    ggml_backend_free(cpu);

    const auto nmse = [&](const std::vector<std::vector<float>> & res) {
        double worst = 0.0;
        for (size_t e = 0; e < res.size(); ++e) {
            double d = 0.0, s = 0.0;
            for (int i = 0; i < N_EMBD; ++i) {
                d += std::pow(res[e][i] - expected[e][i], 2);
                s += std::pow(expected[e][i], 2);
            }
            worst = std::max(worst, d/s);
        }
        return worst;
    };

    bool ok = true;
    for (int fail : { 0, 1, 2, 3, 4, 5 }) { // 0: no failure; every 1st, 2nd, ... executable
        set_env("GGML_CUDA_GRAPH_OOM_TEST", std::to_string(fail));
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        const auto res = run(backend, n_rounds, fail != 0 ? 1100 : 0);
        ggml_backend_free(backend);
        const double worst = nmse(res);
        const bool   good  = worst < 1e-7;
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

    set_env("GGML_CUDA_GRAPH_OOM_TEST", "0");
    n_eager    = 0;
    n_captured = 0;
    {
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        const double worst = nmse(run(backend, n_rounds, 1100, true));
        ggml_backend_free(backend);
        // the first round has memory, every later one destroys the graph of the round before
        const bool good = worst < 1e-7 && n_eager == 0 && n_captured == n_rounds - 1;
        ok = ok && good;
        printf("full device: %d of %d graphs captured after others were destroyed, %d without a capture, NMSE %.3g %s\n",
            n_captured, n_rounds - 1, n_eager, worst, good ? "ok" : "FAIL");
    }

    // rounds 200 ms apart: the graph of the round before is too young to make room, unless GGML_CUDA_GRAPH_OOM_WAIT_MS says so
    for (int wait_ms : { 1000, 100 }) {
        n_eager    = 0;
        n_captured = 0;
        set_env("GGML_CUDA_GRAPH_OOM_WAIT_MS", wait_ms == 1000 ? "" : std::to_string(wait_ms));
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        const double worst = nmse(run(backend, n_rounds, 200, true));
        ggml_backend_free(backend);
        const bool good = worst < 1e-7 && (wait_ms == 1000 ? n_eager > 0 && n_captured == 0 : n_eager == 0 && n_captured == n_rounds - 1);
        ok = ok && good;
        printf("full device, a new graph every 200 ms, wait %d ms: %d captured after others were destroyed, %d without a capture, NMSE %.3g %s\n",
            wait_ms, n_captured, n_eager, worst, good ? "ok" : "FAIL");
    }
    set_env("GGML_CUDA_GRAPH_OOM_WAIT_MS", "");

    // the pool of temporary buffers is still empty here and needs its 128 MiB with the first large batch: no capture at 100 MiB free
    for (int free_mib : { 100, 200 }) {
        n_eager = 0;
        set_env("GGML_CUDA_GRAPH_OOM_TEST_FREE", std::to_string(free_mib));
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        const double worst = nmse(run(backend, 1, 0));
        ggml_backend_free(backend);
        const bool good = worst < 1e-7 && (n_eager > 0) == (free_mib < 128);
        ok = ok && good;
        printf("%d MiB free, empty pool: %s, NMSE %.3g %s\n", free_mib, n_eager > 0 ? "no capture" : "captured", worst, good ? "ok" : "FAIL");
    }

    // GGML_CUDA_GRAPH_OOM_TRY: CUDA reports nothing as free, but the driver does (Windows): every graph is captured. When CUDA refuses, too,
    // the graph runs without a capture
    set_env("GGML_CUDA_GRAPH_OOM_TEST_DRIVER_FREE", "400");
    set_env("GGML_CUDA_GRAPH_OOM_TRY", "1");
    for (int fail : { 0, 1, 2 }) {
        n_eager = 0;
        n_tried = 0;
        set_env("GGML_CUDA_GRAPH_OOM_TEST", std::to_string(fail));
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        const double worst = nmse(run(backend, n_rounds, 200, true));
        ggml_backend_free(backend);
        const bool good = worst < 1e-7 && n_tried > 0 && (n_eager > 0) == (fail != 0);
        ok = ok && good;
        printf("full device, captures tried all the same, every %d. executable fails: %d tried, %d without a capture, NMSE %.3g %s\n",
            fail, n_tried, n_eager, worst, good ? "ok" : "FAIL");
    }
    set_env("GGML_CUDA_GRAPH_OOM_TEST", "0");
    {
        n_eager = 0;
        n_tried = 0;
        set_env("GGML_CUDA_GRAPH_OOM_TEST_DRIVER_FREE", "256");
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        const double worst = nmse(run(backend, n_rounds, 200, true));
        ggml_backend_free(backend);
        const bool good = worst < 1e-7 && n_tried == 0 && n_eager > 0;
        ok = ok && good;
        printf("full device, 256 MiB free by the driver: %d tried, %d without a capture, NMSE %.3g %s\n", n_tried, n_eager, worst, good ? "ok" : "FAIL");
    }
    set_env("GGML_CUDA_GRAPH_OOM_TEST_DRIVER_FREE", "");
    set_env("GGML_CUDA_GRAPH_OOM_TRY",  "0");

    // memory that a prompt borrows looks free, but a graph captured into it would keep its part: no capture until it is given back
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const auto lend_alloc = (ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t, size_t, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_lendable_buffer_alloc");
    const auto lend_note  = (void (*)(ggml_backend_buffer_t, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_prompt_lent");
    if (ggml_backend_buffer_t buf = lend_alloc != nullptr && lend_note != nullptr ? lend_alloc(ggml_backend_dev_buffer_type(dev), 64u << 20, 0) : nullptr) {
        for (bool lent : { true, false }) {
            n_eager = 0;
            lend_note(buf, lent ? 32u << 20 : 0);
            set_env("GGML_CUDA_GRAPH_OOM_TEST_FREE", "0"); // a try to capture is refused and reported
            ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
            const double worst = nmse(run(backend, 1, 0));
            ggml_backend_free(backend);
            const bool good = worst < 1e-7 && (n_eager > 0) == !lent;
            ok = ok && good;
            printf("%s: %s, NMSE %.3g %s\n", lent ? "32 MiB lent to a prompt" : "given back", n_eager > 0 ? "a capture was tried" : "no try to capture", worst, good ? "ok" : "FAIL");
        }
        ggml_backend_buffer_free(buf);
    }
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
