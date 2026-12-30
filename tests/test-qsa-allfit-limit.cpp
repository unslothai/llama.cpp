// SPDX-License-Identifier: AGPL-3.0-only
//
// LLAMA_QSA_ALLFIT_MAX_TOKENS: the largest step of a qwen4exp model that may read one mask over all cells (the all-fit graph).
// Decodes steps of 8, 32, 33, 64, 65 and 100 tokens and looks for that mask in the graph of each. Without the variable the limit is
// 32 on ROCm, 64 on CUDA and none elsewhere; 0 is no limit. The variable is read once, so every value is a run of its own.
//
// usage: test-qsa-allfit-limit <directory with a qwen4exp-*.gguf of test-llama-archs -o>

#include "llama.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

static bool g_mask = false;

static bool look(ggml_tensor * t, bool ask, void *) {
    for (int i = 0; ask && i < GGML_MAX_SRC; ++i) {
        g_mask = g_mask || (t->src[i] != nullptr && strstr(t->src[i]->name, "qsa_allfit_mask") != nullptr);
    }
    return false;
}

int main(int argc, char ** argv) {
    std::string path;
    for (const auto & e : std::filesystem::directory_iterator(argc > 1 ? argv[1] : ".")) {
        const std::string name = e.path().filename().string();
        if (name.rfind("qwen4exp", 0) == 0 && e.path().extension() == ".gguf") {
            path = e.path().string();
        }
    }
    if (path.empty()) {
        fprintf(stderr, "FAIL: no qwen4exp model\n");
        return 1;
    }
    ggml_backend_load_all();
    llama_backend_init();

    int64_t limit = INT64_MAX;
    const char * env = getenv("LLAMA_QSA_ALLFIT_MAX_TOKENS");
    if (env != nullptr && *env != '\0') {
        limit = atoi(env) == 0 ? INT64_MAX : atoi(env);
    } else if (ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
        const std::string name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        limit = name == "ROCm" ? 32 : name == "CUDA" ? 64 : INT64_MAX;
    }

    llama_model * model = llama_model_load_from_file(path.c_str(), llama_model_default_params());
    if (model == nullptr) {
        fprintf(stderr, "FAIL: %s does not load\n", path.c_str());
        return 1;
    }
    int n_bad = 0;
    for (const int n : { 8, 32, 33, 64, 65, 100 }) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx   = 512;
        cp.cb_eval = look;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (ctx == nullptr) {
            fprintf(stderr, "FAIL: no context\n");
            return 1;
        }
        llama_batch batch = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) {
            batch.token[i]     = 1 + i % 50;
            batch.pos[i]       = i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = i + 1 == n;
        }
        batch.n_tokens = n;
        g_mask = false; // the graphs of the reserve do not count
        const int  rc = llama_decode(ctx, batch);
        const bool ok = rc == 0 && g_mask == (n <= limit);
        printf("step of %3d tokens: %s %s\n", n, g_mask ? "one mask over all cells" : "scored", ok ? "OK" : "FAIL");
        n_bad += !ok;
        llama_batch_free(batch);
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
    return n_bad != 0;
}
