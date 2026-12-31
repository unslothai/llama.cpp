// SPDX-License-Identifier: AGPL-3.0-only
//
// The sparse attention indexer of a qwen4exp model must stay on the device in writing steps, whatever the KV cache type is.
// Small ubatches read the pooled keys in place through a view of the cache (kpool_access::view_pooled). A device that cannot
// score that view (Vulkan with a quantized cache: its offset is not aligned) has to get the gathered keys instead, else the
// scheduler moves the op to the CPU in every sparse layer. LLAMA_QSA_VIEW_CHECK=0 shows that: this test then fails on Vulkan.
//
// Each case prints a hash of the logits of its writing steps: LLAMA_QSA_VIEW=0 must give the same ones.
//
// usage: test-qsa-view-device <qwen4exp model.gguf>
// The model needs an indexer key length the device supports (128 on Vulkan). A software driver works as well:
// GGML_VK_VISIBLE_DEVICES=0 with the lavapipe driver.

#include "llama.h"
#include "ggml-backend.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct op_count {
    int n_dev = 0;
    int n_cpu = 0;
};

static bool count_indexer(ggml_tensor * t, bool ask, void * user_data) {
    if (t->op != GGML_OP_LIGHTNING_INDEXER) {
        return false;
    }
    if (!ask) {
        auto * c = (op_count *) user_data;
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
        const bool cpu = ggml_backend_buffer_is_host(t->buffer) || dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
        (cpu ? c->n_cpu : c->n_dev)++;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <qwen4exp model.gguf>\n", argv[0]);
        return 2;
    }

    // slots, slots in use, one cache for all slots
    const struct { int n_slot; int n_seq; bool unified; } cases[] = {
        { 1, 1, true  },
        { 4, 1, true  }, // the keys of the one sequence can be read in place
        { 4, 4, true  },
        { 4, 4, false },
    };

    ggml_backend_load_all();
    llama_backend_init();

    // a top-k of 8 keys (2 blocks): else all blocks fit the selection and nothing is scored
    std::vector<llama_model_kv_override> kvo(2);
    snprintf(kvo[0].key, sizeof(kvo[0].key), "qwen4exp.attention.indexer.top_k");
    kvo[0].tag     = LLAMA_KV_OVERRIDE_TYPE_INT;
    kvo[0].val_i64 = 8;
    kvo[1].key[0]  = 0;

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.kv_overrides = kvo.data();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (model == nullptr) {
        fprintf(stderr, "FAIL: no model\n");
        return 1;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    int n_fail = 0;
    for (const ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0 }) {
    for (const auto & c : cases) {
        const int n_seq = c.n_seq;

        op_count prompt;
        op_count write;

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx             = 1024*c.n_slot;
        cp.n_batch           = 64;
        cp.n_ubatch          = 64;
        cp.n_seq_max         = c.n_slot;
        cp.kv_unified        = c.unified;
        cp.type_k            = type;
        cp.type_v            = type;
        cp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.cb_eval           = count_indexer;
        cp.cb_eval_user_data = &prompt;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (ctx == nullptr) {
            fprintf(stderr, "FAIL: no context with a %s cache\n", ggml_type_name(type));
            return 1;
        }

        llama_batch batch = llama_batch_init(64, 0, 1);
        llama_pos pos = 0;
        uint64_t hash = 1469598103934665603ull;
        auto feed = [&](int n) { // n tokens for every sequence
            batch.n_tokens = 0;
            for (int s = 0; s < n_seq; ++s) {
                for (int i = 0; i < n; ++i) {
                    const int j = batch.n_tokens++;
                    batch.token[j]     = (llama_token) ((100 + 7919*(pos + i) + s) % n_vocab);
                    batch.pos[j]       = pos + i;
                    batch.n_seq_id[j]  = 1;
                    batch.seq_id[j][0] = s;
                    batch.logits[j]    = i == n - 1;
                }
            }
            pos += n;
            if (llama_decode(ctx, batch) != 0) {
                return false;
            }
            for (int s = 0; s < n_seq; ++s) {
                const uint8_t * p = (const uint8_t *) llama_get_logits_ith(ctx, (s + 1)*n - 1);
                for (size_t i = 0; i < sizeof(float)*n_vocab; ++i) {
                    hash = (hash ^ p[i])*1099511628211ull;
                }
            }
            return true;
        };

        bool ok = feed(64/n_seq);
        // a context keeps the callback data it was made with, so the counts so far are set aside
        const op_count first = prompt;
        prompt = {};
        for (int n : { 1, 1, 1, 3, 1, 8/n_seq, 1 }) { // writing steps, some with drafts to check
            ok = ok && feed(n);
        }
        write  = prompt;
        prompt = first;

        const bool pass = ok && prompt.n_dev > 0 && prompt.n_cpu == 0 && write.n_dev > 0 && write.n_cpu == 0;
        printf("%-5s %d slots, %d used, %s: indexer ops prompt %d device %d CPU, writing %d device %d CPU, logits %016" PRIx64 ": %s\n",
                ggml_type_name(type), c.n_slot, n_seq, c.unified ? "one cache  " : "own streams",
                prompt.n_dev, prompt.n_cpu, write.n_dev, write.n_cpu, hash,
                pass ? "ok" : ok && prompt.n_dev == 0 ? "FAIL (this device never runs the indexer of this model)" : "FAIL");
        fflush(stdout);
        n_fail += !pass;

        llama_batch_free(batch);
        llama_free(ctx);
    }
    }
    llama_model_free(model);
    llama_backend_free();
    printf("%s\n", n_fail == 0 ? "PASS" : "FAIL");
    return n_fail == 0 ? 0 : 1;
}
