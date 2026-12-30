// SPDX-License-Identifier: AGPL-3.0-only
//
// llama_memory_seq_cp between separate caches (kv_unified = false) is only recorded, the cells are copied by the next decode.
// A state that is saved or loaded before that decode must still see the copy as done. Four orders, each with a buffer and with
// a file, compared with the same chat computed alone in a fresh context:
//   1. a load into the source of the copy        3. a save of the destination
//   2. a load into the destination of the copy   4. a save of the whole context
//
// usage: test-state-seq-cp <directory with models of test-llama-archs>

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

typedef std::vector<llama_token> tokens;

struct ctx_deleter { void operator()(llama_context * c) const { llama_free(c); } };
typedef std::unique_ptr<llama_context, ctx_deleter> ctx_ptr;

static llama_model * model   = nullptr;
static int32_t       n_vocab = 0;
static std::string   tmp_file;

static ctx_ptr make_ctx(bool unified) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 3*256;
    cp.n_batch         = 128;
    cp.n_ubatch        = 128;
    cp.n_seq_max       = 3;
    cp.kv_unified      = unified;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    return ctx_ptr(llama_init_from_model(model, cp));
}

static tokens make_chat(uint32_t seed, int n) {
    tokens res;
    for (int i = 0; i < n; ++i) {
        seed = seed*1664525u + 1013904223u;
        res.push_back((llama_token) ((seed >> 8) % (uint32_t) n_vocab));
    }
    return res;
}

// decodes toks at pos of the sequence, returns the logits of the last one, empty on a failure
static std::vector<float> feed(llama_context * ctx, llama_seq_id seq, llama_pos pos, const tokens & toks) {
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    batch.n_tokens = (int32_t) toks.size();
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        batch.token[i]     = toks[i];
        batch.pos[i]       = pos + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq;
        batch.logits[i]    = i + 1 == batch.n_tokens;
    }
    std::vector<float> res;
    if (llama_decode(ctx, batch) == 0) {
        const float * l = llama_get_logits_ith(ctx, batch.n_tokens - 1);
        res.assign(l, l + n_vocab);
    }
    llama_batch_free(batch);
    return res;
}

static double diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.empty() || a.size() != b.size()) {
        return INFINITY;
    }
    double d = 0.0;
    double m = 1e-30;
    for (size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, (double) std::fabs(a[i] - b[i]));
        m = std::max(m, (double) std::fabs(b[i]));
    }
    return std::isfinite(d) ? d/m : INFINITY;
}

struct saved { std::vector<uint8_t> data; bool file = false; };

static bool save(llama_context * ctx, llama_seq_id seq, saved & s) {
    if (s.file) {
        const llama_token t = 0;
        return llama_state_seq_save_file(ctx, tmp_file.c_str(), seq, &t, 1) > 0;
    }
    s.data.resize(llama_state_seq_get_size(ctx, seq));
    return llama_state_seq_get_data(ctx, s.data.data(), s.data.size(), seq) == s.data.size();
}

static bool load(llama_context * ctx, llama_seq_id seq, const saved & s) {
    if (s.file) {
        llama_token t = 0;
        size_t      n = 0;
        return llama_state_seq_load_file(ctx, tmp_file.c_str(), seq, &t, 1, &n) > 0;
    }
    return llama_state_seq_set_data(ctx, s.data.data(), s.data.size(), seq) == s.data.size();
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <directory with models>\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    ggml_backend_load_all();
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR) { fputs(text, stderr); } }, nullptr);

    tmp_file = (std::filesystem::path(argv[1])/"state-seq-cp.tmp").string();

    std::vector<std::string> paths;
    for (const auto & e : std::filesystem::directory_iterator(argv[1])) {
        if (e.path().extension() == ".gguf") {
            paths.push_back(e.path().string());
        }
    }
    std::sort(paths.begin(), paths.end());

    int n_run  = 0;
    int n_fail = 0;

    for (const auto & path : paths) {
        // the qwen4exp model of test-llama-archs carries pooling type -1, which the loader refuses
        std::vector<llama_model_kv_override> kvo(2);
        memset(kvo.data(), 0, kvo.size()*sizeof(kvo[0]));
        snprintf(kvo[0].key, sizeof(kvo[0].key), "qwen4exp.pooling_type");
        kvo[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.kv_overrides = kvo.data();
        model = llama_model_load_from_file(path.c_str(), mp);
        if (!model) {
            printf("%s: FAIL, cannot load\n", path.c_str());
            n_fail++;
            continue;
        }
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

        const tokens chat_a = make_chat(1, 60);
        const tokens chat_b = make_chat(2, 50);
        const tokens chat_c = make_chat(3, 70);
        const tokens next   = { 7 % n_vocab };

        for (const bool unified : { false, true }) {
            const auto alone = [&](const tokens & chat) {
                ctx_ptr ctx = make_ctx(unified);
                feed(ctx.get(), 0, 0, chat);
                return feed(ctx.get(), 0, (llama_pos) chat.size(), next);
            };
            const std::vector<float> want_a = alone(chat_a);
            const std::vector<float> want_b = alone(chat_b);

            const double tol = 1e-4;
            if (!(diff(want_a, want_b) > 20*tol)) {
                printf("%s: FAIL, the model cannot tell the chats apart (%g)\n", path.c_str(), diff(want_a, want_b));
                n_fail++;
                continue;
            }

            for (const bool file : { false, true }) {
                for (int order = 1; order <= 4; ++order) {
                    ctx_ptr        ctx = make_ctx(unified);
                    llama_memory_t mem = llama_get_memory(ctx.get());

                    saved s;
                    s.file = file;

                    bool   ok = !feed(ctx.get(), 0, 0, chat_a).empty();
                    double d  = INFINITY;

                    const llama_pos n_a = (llama_pos) chat_a.size();
                    const llama_pos n_b = (llama_pos) chat_b.size();

                    if (order <= 2) {
                        ok = ok && !feed(ctx.get(), 1, 0, chat_b).empty() && save(ctx.get(), 1, s);
                        llama_memory_seq_cp(mem, 0, 2, -1, -1);
                        if (order == 1) {
                            ok = ok && load(ctx.get(), 0, s);
                            d  = diff(feed(ctx.get(), 2, n_a, next), want_a);
                            d  = std::max(d, diff(feed(ctx.get(), 0, n_b, next), want_b));
                        } else {
                            llama_memory_seq_rm(mem, 2, -1, -1);
                            ok = ok && load(ctx.get(), 2, s);
                            d  = diff(feed(ctx.get(), 2, n_b, next), want_b);
                            d  = std::max(d, diff(feed(ctx.get(), 0, n_a, next), want_a));
                        }
                    } else {
                        ok = ok && !feed(ctx.get(), 2, 0, chat_c).empty();
                        llama_memory_seq_rm(mem, 2, -1, -1);
                        llama_memory_seq_cp(mem, 0, 2, -1, -1);
                        if (order == 3) {
                            ok = ok && save(ctx.get(), 2, s) && load(ctx.get(), 1, s);
                            d  = diff(feed(ctx.get(), 1, n_a, next), want_a);
                        } else {
                            ctx_ptr ctx2 = make_ctx(unified);
                            if (file) {
                                const llama_token t = 0;
                                llama_token t2 = 0;
                                size_t      n  = 0;
                                ok = ok && llama_state_save_file(ctx.get(), tmp_file.c_str(), &t, 1) &&
                                           llama_state_load_file(ctx2.get(), tmp_file.c_str(), &t2, 1, &n);
                            } else {
                                std::vector<uint8_t> all(llama_state_get_size(ctx.get()));
                                ok = ok && llama_state_get_data(ctx.get(),  all.data(), all.size()) == all.size() &&
                                           llama_state_set_data(ctx2.get(), all.data(), all.size()) == all.size();
                            }
                            d = diff(feed(ctx2.get(), 2, n_a, next), want_a);
                        }
                    }

                    ok = ok && d <= tol;
                    n_run++;
                    n_fail += ok ? 0 : 1;
                    static const char * names[] = { "", "load into the source", "load into the destination", "save of the destination", "save of the whole context" };
                    printf("%-28s %-8s %-6s %-26s diff %.6f %s\n", std::filesystem::path(path).filename().string().c_str(),
                            unified ? "unified" : "separate", file ? "file" : "buffer", names[order], d, ok ? "ok" : "FAIL");
                }
            }
        }
        llama_model_free(model);
    }

    std::error_code ec;
    std::filesystem::remove(tmp_file, ec);
    llama_backend_free();

    printf("%d cases, %d failed\n", n_run, n_fail);
    return n_run > 0 && n_fail == 0 ? 0 : 1;
}
