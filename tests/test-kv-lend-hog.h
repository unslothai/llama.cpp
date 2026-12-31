// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// KV lending while another program takes the memory that a growth (or the way back) sets free, before the KV can be made in it. The step may
// fail, but the server must go on: the next chats are decoded while the other program holds the memory, and once it is back the MoE cache
// has its size again and the KV grows. For test-kv-lend-keep: uses its mock device (g_hog).

struct hog_outcome {
    std::vector<float> logits;
    bool   ok       = true;  // no decode was refused, but the one of the step
    bool   ok_after = true;  // none after the memory was back
    long   n_hog    = 0;     // how often the other program took memory
    size_t n_failed = 0;     // growths that failed
    std::vector<size_t> used; // device bytes: at the start, before the step, after it, while the memory is gone, after it is back, at the end
    std::string where;
};

static hog_outcome run_hog(llama_model * model, size_t cache, bool set, bool back, long n_hog) {
    cache ? setenv("LLAMA_KV_LEND", "256", 1) : unsetenv("LLAMA_KV_LEND");
    for (const char * e : { "LLAMA_KV_LEND_GROW_ONCE", "LLAMA_KV_LEND_KEEP", "LLAMA_KV_LEND_SHRINK", "LLAMA_KV_LEND_STEP", "LLAMA_KV_LEND_CACHE_RETRY" }) {
        unsetenv(e);
    }
    setenv("LLAMA_KV_LEND_KEEP_VERIFY", "1", 1);
    if (set) {
        setenv("LLAMA_KV_LEND_KEEP",   "2",   1);
        setenv("LLAMA_KV_LEND_SHRINK", "1",   1);
        setenv("LLAMA_KV_LEND_STEP",   "256", 1);
    }
    setenv("LLAMA_KV_LEND_CACHE_RETRY_S", "0", 1);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 4096;
    cp.n_batch         = 192;
    cp.n_ubatch        = 64;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.kv_unified      = true;
    cp.swa_full        = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.moe_cache_size  = cache;
    g_cap   = SIZE_MAX;
    g_hog   = SIZE_MAX;
    g_n_hog = 0;
    g_log.clear();
    hog_outcome res;
    {
        llama_context_ptr ctx(llama_init_from_model(model, cp));
        GGML_ASSERT(ctx != nullptr);
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        std::mt19937 gen(42);
        llama_batch batch = llama_batch_init(cp.n_batch, 0, 1);
        int  pos  = 0;
        bool good = true; // of this request
        bool over = false;
        auto dec = [&](int n) {
            batch.n_tokens = 0;
            for (int i = 0; i < n; ++i) {
                batch_add(batch, (llama_token) (gen() % std::min(n_vocab, 128)), pos + i);
            }
            pos += n;
            if (!good || llama_decode(ctx.get(), batch) != 0) {
                good = res.ok = false;
                res.ok_after  = res.ok_after && !over;
                return;
            }
            for (int i = 0; i < n; ++i) {
                const float * l = llama_get_logits_ith(ctx.get(), i);
                res.logits.insert(res.logits.end(), l, l + n_vocab);
            }
        };
        auto request = [&](const char * what, int n_prompt, int n_reply) { // as the server
            const bool was = res.ok;
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1));
            pos  = 0;
            good = true;
            llama_kv_lend_trim(ctx.get(), n_prompt);
            for (int n = 0; n < n_prompt; n += 100) {
                llama_kv_lend_prepare(ctx.get(), n_prompt - n);
                dec(100);
            }
            for (int i = 0; i < n_reply; ++i) {
                dec(1);
            }
            if (was && !res.ok) {
                res.where = what;
            }
        };
        request("start", 100, 6);
        res.used.push_back(g_used);
        if (back) {
            request("growth", 700, 4);
            request("short", 100, 2); // the next one gives the cells back
        }
        res.used.push_back(g_used);
        if (cache > 0) {
            g_hog     = 64*1024;
            g_hog_n   = n_hog;
            g_hog_cap = g_cap = g_used + 64*1024; // the device is full, as on a card
        }
        if (!back && cache > 0) {
            llama_kv_lend_prepare(ctx.get(), 700);
            batch.n_tokens = 0;
            for (int i = 0; i < 192; ++i) {
                batch_add(batch, 1, pos + i);
            }
            llama_decode(ctx.get(), batch); // may be refused
        }
        res.used.push_back(g_used);
        for (int i = 0; i < 3; ++i) {
            request("memory gone", 100, 6);
        }
        res.used.push_back(g_used);
        g_cap = SIZE_MAX;
        g_hog = SIZE_MAX;
        over  = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(cache > 0 ? 1100 : 0)); // a failed growth is not tried again for a second
        request("memory back", 100, 6);
        request("memory back", 100, 6);
        res.used.push_back(g_used);
        request("growth after it", 700, 4);
        request("short", 100, 2);
        request("short", 100, 6);
        res.used.push_back(g_used);
        llama_batch_free(batch);
    }
    g_cap = SIZE_MAX;
    g_hog = SIZE_MAX;
    res.n_hog    = g_n_hog;
    res.n_failed = count(g_log, "KV lend: growth failed");
    for (const char * e : { "LLAMA_KV_LEND", "LLAMA_KV_LEND_CACHE_RETRY_S", "LLAMA_KV_LEND_KEEP", "LLAMA_KV_LEND_SHRINK", "LLAMA_KV_LEND_STEP" }) {
        unsetenv(e);
    }
    return res;
}

static void test_hog(const char * name, llama_model * model, size_t cache) {
    for (const bool back : { false, true }) {
        const hog_outcome ref = run_hog(model, 0, false, back, 0);
        std::map<long, bool> plain; // without LLAMA_KV_LEND_KEEP
        for (const bool set : { false, true }) {
            if (back && !set) {
                continue; // no way back without LLAMA_KV_LEND_SHRINK
            }
            for (const long n_hog : { 0L, 1L, 2L, 3L, 6L }) {
                const hog_outcome o = run_hog(model, cache, set, back, n_hog);
                const bool eq = o.logits.size() == ref.logits.size() && memcmp(o.logits.data(), ref.logits.data(), o.logits.size()*sizeof(float)) == 0;
                printf("  other program, %s%s, %s, takes the memory %ld of %ld times (0: half of it): %s%s, growths failed %zu, KiB in use", name, set ? " KEEP=2 SHRINK STEP" : "",
                    back ? "way back" : "growth", o.n_hog, n_hog, o.ok ? eq ? "same logits" : "OTHER LOGITS" : ("REFUSED: " + o.where).c_str(), o.ok_after ? "" : ", REFUSED AFTER IT", o.n_failed);
                for (const size_t u : o.used) {
                    printf(" %zu", u/1024);
                }
                printf("\n");
                expect(o.n_hog > 0, "other program: it took nothing");
                expect(o.ok_after, "other program: a chat was refused although the memory was back");
                // the compute buffers of these small models are half as large as the cache or larger: it cannot give their memory again and again
                if (!set) {
                    plain[n_hog] = o.ok;
                } else {
                    expect(o.ok || (!back && (n_hog > 3 || !plain[n_hog])), "other program: a chat was refused");
                }
                expect(!o.ok || eq, "other program: the logits differ");
                expect((o.used[4] + 512*1024 >= o.used[0] && o.used[5] + 512*1024 >= o.used[0]), "other program: the cache has its size again");
            }
        }
    }
}
