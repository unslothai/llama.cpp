// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <chrono>
#include <climits>
#include <thread>

// LLAMA_KV_LEND_CACHE_RETRY: a MoE cache that a failed KV growth left small gets its size back at the start of a request, once there is memory
// again. For test-kv-lend-locks (the cache is made again) and test-kv-lend-keep (chunk-mapped memory): uses their mock device (g_cap, g_used).

// a growth fails or leaves a small cache because another program took the memory, which comes back later, in one or in two parts
struct retry_outcome {
    std::vector<float> logits;
    std::vector<size_t> used;  // device memory: start, after the failed growth, next request, memory back (same reply), next request, last one
    size_t n_failed = 0, n_retry = 0, n_grow = 0;
    bool   no_memory = false; // a decode found no memory for its compute buffers: the run ended there
};

static retry_outcome run_retry(llama_model * model, size_t cache, const char * retry, long free_kib, bool parts, bool set, int n_refuse = 0) {
    cache ? setenv("LLAMA_KV_LEND", "256", 1) : unsetenv("LLAMA_KV_LEND");
    retry ? setenv("LLAMA_KV_LEND_CACHE_RETRY", retry, 1) : unsetenv("LLAMA_KV_LEND_CACHE_RETRY");
    for (const char * e : { "LLAMA_KV_LEND_KEEP_LOCKS", "LLAMA_KV_LEND_GROW_ONCE", "LLAMA_KV_LEND_KEEP", "LLAMA_KV_LEND_SHRINK", "LLAMA_KV_LEND_STEP" }) {
        unsetenv(e);
    }
    if (set) { // the cache is kept in a growth, the KV goes back to a smaller step
        setenv("LLAMA_KV_LEND_KEEP",   "2",   1);
        setenv("LLAMA_KV_LEND_SHRINK", "1",   1);
        setenv("LLAMA_KV_LEND_STEP",   "256", 1);
    }
    setenv("LLAMA_KV_LEND_CACHE_RETRY_S", "0", 1); // no pause after a try that got less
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
    g_log.clear();
    retry_outcome res;
    {
        llama_context_ptr ctx(llama_init_from_model(model, cp));
        GGML_ASSERT(ctx != nullptr);
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        std::mt19937 gen(42);
        llama_batch batch = llama_batch_init(cp.n_batch, 0, 1);
        int pos = 0;
        auto dec = [&](int n) {
            batch.n_tokens = 0;
            for (int i = 0; i < n; ++i) {
                batch_add(batch, (llama_token) (gen() % std::min(n_vocab, 128)), pos + i);
            }
            if (res.no_memory || llama_decode(ctx.get(), batch) != 0) {
                res.no_memory = true;
                return;
            }
            for (int i = 0; i < n; ++i) {
                const float * l = llama_get_logits_ith(ctx.get(), i);
                res.logits.insert(res.logits.end(), l, l + n_vocab);
            }
            pos += n;
        };
        auto request = [&](int n_prompt, int n_reply) { // as the server
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1));
            pos = 0;
            llama_kv_lend_trim(ctx.get(), n_prompt);
            for (int n = 0; n < n_prompt; n += 100) {
                llama_kv_lend_prepare(ctx.get(), n_prompt - n);
                dec(100);
            }
            for (int i = 0; i < n_reply; ++i) {
                dec(1);
            }
        };
        request(100, 20);
        res.used.push_back(g_used);
        g_cap = g_used + free_kib*1024;
        if (cache) {
            batch.n_tokens = 0;
            for (int i = 0; i < 192; ++i) {
                batch_add(batch, 1, pos + i);
            }
#ifdef KV_LEND_TEST_REFUSE
            g_alloc_n       = 0;
            g_alloc_fail_at = n_refuse > 0 ? 0 : -1;
            g_alloc_fail_n  = n_refuse;
#else
            GGML_UNUSED(n_refuse);
#endif
            llama_decode(ctx.get(), batch); // 120 + 192 cells: needs a growth
#ifdef KV_LEND_TEST_REFUSE
            g_alloc_fail_at = -1;
#endif
            llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos, -1);
        }
        res.used.push_back(g_used);
        g_cap = g_used + 256*1024; // the other program holds the rest
        request(100, 10);
        res.used.push_back(g_used);
        g_cap = parts ? (res.used[0] + res.used[1])/2 : res.used[0] + 8*1024*1024;
        for (int i = 0; i < 10; ++i) {
            dec(1);
        }
        res.used.push_back(g_used);
        request(100, 10);
        res.used.push_back(g_used);
        g_cap = SIZE_MAX;
        request(100, 10);
        res.used.push_back(g_used);
        if (g_log.find("KV lend: growth failed") != std::string::npos) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1100)); // a failed growth is not tried again for a second
        }
        request(700, 10); // two growths
        llama_batch_free(batch);
    }
    g_cap = SIZE_MAX;
    for (const char * e : { "LLAMA_KV_LEND_CACHE_RETRY", "LLAMA_KV_LEND_CACHE_RETRY_S", "LLAMA_KV_LEND_KEEP", "LLAMA_KV_LEND_SHRINK", "LLAMA_KV_LEND_STEP" }) {
        unsetenv(e);
    }
    res.n_failed = count(g_log, "KV lend: growth failed");
    res.n_grow   = count(g_log, "KV lend: growth ") - res.n_failed;
    res.n_retry  = count(g_log, "KV lend: there is device memory again");
    return res;
}

static void test_retry(llama_model * model, size_t cache, bool chunks) {
    const retry_outcome ref = run_retry(model, 0, nullptr, 0, false, false);
    const size_t near = (chunks ? 512 : 64)*1024; // a chunk per bank may be missing
    auto same = [&](const retry_outcome & o) {
        return o.logits.size() == ref.logits.size() && memcmp(o.logits.data(), ref.logits.data(), o.logits.size()*sizeof(float)) == 0;
    };
    auto show = [](const retry_outcome & o) {
        printf(" growths %zu (failed %zu), cache given back %zu times, KiB in use", o.n_grow, o.n_failed, o.n_retry);
        for (const size_t u : o.used) {
            printf(" %zu", u/1024);
        }
        printf("\n");
    };
    for (const bool set : { false, true }) {
        const char * name = set ? " KEEP=2 SHRINK STEP" : "";
        // less and less memory: the growth leaves a small cache, then it fails, then nothing can be decoded. A failed growth if there is one
        long free_kib = LONG_MAX;
        for (long k = 512; k >= -6144; k -= 256) {
            const retry_outcome o = run_retry(model, cache, "0", k, false, set);
            if (o.no_memory) {
                printf("  probe%s, %ld KiB more than in use: nothing can be decoded\n", name, k);
                break;
            }
            expect(same(o), "retry: less memory: the logits differ");
            if (o.n_failed > 0 || (free_kib == LONG_MAX && o.used[1] + near < o.used[0])) {
                printf("  probe%s, %ld KiB more than in use:", name, k);
                show(o);
                free_kib = k;
            }
            if (o.n_failed > 0 || (set && free_kib != LONG_MAX)) { // with small steps a growth fails only when nothing can be decoded
                break;
            }
        }
        expect(free_kib != LONG_MAX, "retry: no growth left a small cache");
        if (free_kib == LONG_MAX) {
            continue;
        }
        // the KV of a growth finds no memory, the small cache after it does: what a card showed with 99 MiB instead of 13 GiB
        int  n_refuse   = 0;
        long failed_kib = 0;
#ifdef KV_LEND_TEST_REFUSE
        for (long k = -512; k >= -6144 && n_refuse == 0; k -= 512) {
            for (int n = 1; n <= 3 && n_refuse == 0; ++n) {
                const retry_outcome o = run_retry(model, cache, "0", k, false, set, n);
                if (!o.no_memory && o.n_failed == 1 && o.used[1] + near < o.used[0]) {
                    n_refuse   = n;
                    failed_kib = k;
                }
            }
        }
        expect(n_refuse > 0, "retry: no failed growth left a small cache");
#endif
        for (const bool failed : { false, true }) {
            if (failed && n_refuse == 0) {
                continue;
            }
            for (const bool parts : { false, true }) {
                for (const char * retry : { (const char *) nullptr, "0" }) {
                    const retry_outcome o = run_retry(model, cache, retry, failed ? failed_kib : free_kib, parts, set, failed ? n_refuse : 0);
                    printf("  %s, memory back%s%s%s:", failed ? "failed growth, small cache" : "small cache", parts ? " in two parts" : "", retry ? ", CACHE_RETRY=0 (control)" : "", name);
                    show(o);
                    expect(!o.no_memory, "retry: a decode was refused");
                    expect(o.no_memory || same(o), "retry: the logits differ");
                    if (o.no_memory) {
                        continue;
                    }
                    const bool full4 = o.used[4] + near >= o.used[0], full5 = o.used[5] + near >= o.used[0];
                    expect(o.used[1] + near < o.used[0] && (!failed || o.n_failed == 1), "retry: the growth left the cache small");
                    expect(o.used[3] == o.used[2], "retry: nothing changes inside a reply");
                    expect(!parts || !full4, "retry: a part of the memory is not enough for the whole cache");
                    if (retry == nullptr) {
                        expect(full5 && (parts || full4), "retry: the cache has its size again at the next request");
                        expect(o.n_retry > 0 || (set && !parts && !failed), "retry: the way back or the retry did it");
                    } else {
                        // the way back makes the cache again too, with the memory of that moment
                        expect(o.n_retry == 0 && (set && !parts && !failed ? full5 : !full5), "retry: control: the cache stays small");
                    }
                }
            }
        }
    }
}
