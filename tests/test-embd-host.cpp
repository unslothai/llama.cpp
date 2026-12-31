// SPDX-License-Identifier: AGPL-3.0-only
// Rows of an encoded picture (llama_batch_ext_add_embd_tensor) go through host memory: the first picture needs no other compute buffers than the text
// before it. With LLAMA_BATCH_EMBD_DEV=1 they stay on the device and the first picture sets up the compute buffers again: the test must see that.
//
// Runs on the first GPU, else on an RPC server on the CPU that this process starts

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-rpc.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

static int g_n_reserve = 0;

static void log_cb(ggml_log_level level, const char * text, void *) {
    g_n_reserve += strstr(text, "sched_reserve: reserving") != nullptr;
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static ggml_backend_dev_t get_device() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev != nullptr) {
        return dev;
    }
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("RPC");
    if (reg == nullptr) {
        return nullptr;
    }
    auto start = (decltype(ggml_backend_rpc_start_server) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_start_server");
    auto add   = (decltype(ggml_backend_rpc_add_server) *)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_add_server");
    if (start == nullptr || add == nullptr) {
        return nullptr;
    }
    static ggml_backend_dev_t devs[1];
    devs[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    const unsigned int seed = std::random_device{}();
    for (int i = 0; i < 8; i++) { // a port can be taken
        const std::string endpoint = "127.0.0.1:" + std::to_string(20000 + (seed + i*1237) % 12000);
        std::thread([start, endpoint]() { start(endpoint.c_str(), nullptr, 2, 1, devs); }).detach();
        std::this_thread::sleep_for(std::chrono::seconds(1));
        ggml_backend_reg_t server = add(endpoint.c_str());
        if (server != nullptr && ggml_backend_reg_dev_count(server) > 0) {
            return ggml_backend_reg_dev_get(server, 0);
        }
    }
    return nullptr;
}

static void set_tensor(ggml_tensor * t, void *) {
    std::mt19937 gen(std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> data(ggml_nelements(t));
    for (auto & x : data) {
        x = dist(gen);
    }
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static const int n_embd  = 64;
static const int n_vocab = 32;

static llama_model_ptr make_model(ggml_backend_dev_t dev) {
    gguf_context_ptr g(gguf_init_empty());
    gguf_set_val_str(g.get(), "general.architecture",                   "llama");
    gguf_set_val_u32(g.get(), "llama.context_length",                   512);
    gguf_set_val_u32(g.get(), "llama.embedding_length",                 n_embd);
    gguf_set_val_u32(g.get(), "llama.feed_forward_length",              n_embd);
    gguf_set_val_u32(g.get(), "llama.block_count",                      2);
    gguf_set_val_u32(g.get(), "llama.attention.head_count",             2);
    gguf_set_val_f32(g.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(g.get(), "llama.vocab_size",                       n_vocab);
    gguf_set_val_str(g.get(), "tokenizer.ggml.model",                   "no_vocab");
    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devices[] = { dev, nullptr };
    mparams.devices      = devices;
    mparams.n_gpu_layers = -1;
    return llama_model_ptr(llama_model_init_from_user(g.get(), set_tensor, nullptr, mparams));
}

struct result {
    std::vector<std::vector<float>> logits;
    int    n_reserve = 0; // compute buffers set up after the start
    size_t grown     = 0; // bytes of the compute buffers on the device that the start did not have
};

static size_t compute_size(const llama_context * ctx, ggml_backend_dev_t dev) {
    size_t res = 0;
    for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx)) {
        res += ggml_backend_buft_get_device(buft) == dev ? mb.compute : 0;
    }
    return res;
}

static bool run(llama_model * model, ggml_backend_dev_t dev, const char * env, result & res) {
    set_env("LLAMA_BATCH_EMBD_DEV", env);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 512;
    cp.n_batch         = 128;
    cp.n_ubatch        = 32;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    if (!ctx) {
        return false;
    }

    // the output of an encoder on the device
    ggml_context_ptr src_ctx(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * src = ggml_new_tensor_2d(src_ctx.get(), GGML_TYPE_F32, n_embd, 100);
    ggml_backend_buffer_ptr src_buf(ggml_backend_alloc_ctx_tensors_from_buft(src_ctx.get(), ggml_backend_dev_buffer_type(dev)));
    if (!src_buf) {
        return false;
    }
    set_tensor(src, nullptr);

    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    llama_pos pos = 0;
    const auto decode = [&](int n) {
        for (int i = 0; i < n; i++, pos++) {
            llama_batch_ext_set_pos(batch.get(), i, &pos);
        }
        llama_batch_ext_set_output_logits(batch.get(), n - 1, true);
        const bool ok = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        const float * l = ok ? llama_get_logits_ith(ctx.get(), -1) : nullptr;
        if (l == nullptr) {
            return false;
        }
        res.logits.emplace_back(l, l + n_vocab);
        llama_batch_ext_clear(batch.get());
        return true;
    };
    const auto text = [&](int n) {
        for (int i = 0; i < n; i++) {
            llama_batch_ext_add_token(batch.get(), 0, (pos + i)*7 % n_vocab);
        }
        return decode(n);
    };
    const auto picture = [&](int first, int n) {
        return llama_batch_ext_add_embd_tensor(batch.get(), 0, src, first, n) == 0 && decode(n);
    };

    const int    n_reserve = g_n_reserve;
    const size_t compute   = compute_size(ctx.get(), dev);
    if (!text(20) || !text(1) || !picture(0, 100) || !text(5) || !text(1) || !picture(30, 9) || !text(1) || !text(60)) {
        return false;
    }
    res.n_reserve = g_n_reserve - n_reserve;
    res.grown     = compute_size(ctx.get(), dev) - compute;
    return true;
}

int main() {
    llama_log_set(log_cb, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    ggml_backend_dev_t dev = get_device();
    if (dev == nullptr && ggml_backend_reg_by_name("RPC") != nullptr) {
        printf("FAIL: no device from the RPC server\n");
        return 1;
    }
    if (dev == nullptr) {
        printf("skipped: no GPU and no RPC backend\n");
        return 0;
    }
    llama_model_ptr model = make_model(dev);
    result host, card;
    if (!model || !run(model.get(), dev, "", host) || !run(model.get(), dev, "1", card)) {
        printf("FAIL: a run failed\n");
        return 1;
    }
    double err = 0.0;
    double ref = 0.0;
    for (size_t i = 0; i < host.logits.size(); i++) {
        for (int j = 0; j < n_vocab; j++) {
            err += pow(host.logits[i][j] - card.logits[i][j], 2);
            ref += pow(host.logits[i][j], 2);
        }
    }
    const bool ok = host.n_reserve == 0 && host.grown == 0 && card.n_reserve > 0 && ref > 0.0 && err/ref < 1e-8;
    printf("%s on %s: through host memory %d new compute buffers (%zu bytes more), on the device %d (%zu bytes more), logits differ by %.1e\n", ok ? "OK" : "FAIL",
        ggml_backend_dev_name(dev), host.n_reserve, host.grown, card.n_reserve, card.grown, err/ref);
    return ok ? 0 : 1;
}
