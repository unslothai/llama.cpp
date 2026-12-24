// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// KV lending while another program takes device memory at any moment: every single allocation of a growth, of the way back and of the retry of
// a cache that a failed growth left small is refused, one at a time (or all of them from that one on until the step is over). No exception may
// leave the library, and the logits must be those without lending. A decode may fail while the memory is gone; the client then sends its chat
// again. For test-kv-lend-keep: uses its mock device (g_alloc_*).
// KV_LEND_R15: the same for a build without LLAMA_KV_LEND_KEEP / _SHRINK (growths only).

#include <chrono>
#include <climits>
#include <thread>

enum fault_step { FAULT_GROWTH, FAULT_WAY_BACK, FAULT_RETRY };

struct fault_outcome {
    std::vector<float> logits;
    long   n_alloc    = 0; // allocations of the step
    int    n_thrown   = 0; // exceptions that left the library
    int    n_refused  = 0; // decodes that returned an error during the step
    int    n_after    = 0; // decodes that returned an error after the step: the memory is back
    size_t n_lost     = 0;
    size_t n_failed   = 0; // growths that failed, and caches given back after that
    size_t n_retry    = 0; // in the step
    size_t n_kept     = 0; // growths and ways back that kept the cache, in the step
    size_t n_carry    = 0; // growths that carried experts into the new cache (LLAMA_KV_LEND_CARRY=1 in the environment: read once per process)
    size_t used_start = 0, used_end = 0;
    std::string what;
};

static fault_outcome run_fault(llama_model * model, llama_model * assistant, size_t cache, bool set, fault_step step, long fail_at, long fail_n, long free_kib = 0) {
    cache ? setenv("LLAMA_KV_LEND", "256", 1) : unsetenv("LLAMA_KV_LEND");
    for (const char * e : { "LLAMA_KV_LEND_KEEP_LOCKS", "LLAMA_KV_LEND_GROW_ONCE", "LLAMA_KV_LEND_KEEP", "LLAMA_KV_LEND_SHRINK", "LLAMA_KV_LEND_STEP", "LLAMA_KV_LEND_CACHE_RETRY" }) {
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
    g_cap = SIZE_MAX;
    g_alloc_fail_at = -1;
    g_log.clear();
    fault_outcome res;
    const bool own = assistant == model; // the MTP layer of the same model: a draft context with a KV of its own (LLAMA_KV_LEND_DRAFT)
    try {
        llama_context_ptr ctx(llama_init_from_model(model, cp));
        GGML_ASSERT(ctx != nullptr);
        llama_context_ptr draft;
        if (assistant != nullptr) {
            llama_context_params cp_d = cp;
            cp_d.moe_cache_size = 0;
            cp_d.ctx_type       = LLAMA_CONTEXT_TYPE_MTP;
            cp_d.ctx_other      = ctx.get();
            draft.reset(llama_init_from_model(assistant, cp_d));
            GGML_ASSERT(draft != nullptr);
        }
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        std::mt19937 gen(42);
        llama_batch batch = llama_batch_init(cp.n_batch, 0, 1);
        std::vector<std::vector<llama_token>> chat; // the batches of the chat, to send it again
        bool armed = false;
        size_t n_log = 0;

        auto guard = [&](auto && f) { // the return value of a call; an exception counts, and is an error like the other ones
            try {
                return f();
            } catch (const std::exception & err) {
                res.n_thrown++;
                res.what = err.what();
                return -99;
            }
        };
        auto disarm = [&]() {
            if (armed) {
                res.n_alloc = g_alloc_n;
                res.n_retry = count(g_log.substr(n_log), "KV lend: there is device memory again");
                res.n_kept  = count(g_log.substr(n_log), "MoE cache kept (LLAMA_KV_LEND_KEEP)");
                armed = false;
            }
            g_alloc_fail_at = -1;
        };
        auto put = [&](const std::vector<llama_token> & toks, int pos) {
            batch.n_tokens = 0;
            for (size_t i = 0; i < toks.size(); ++i) {
                batch_add(batch, toks[i], pos + (int) i);
            }
            return guard([&] { return (int) llama_decode(ctx.get(), batch); });
        };
        auto n_pos = [&]() {
            int n = 0;
            for (const auto & b : chat) {
                n += (int) b.size();
            }
            return n;
        };
        auto dec = [&](int n) {
            std::vector<llama_token> toks(n);
            for (llama_token & t : toks) {
                t = (llama_token) (gen() % std::min(n_vocab, 128));
            }
            int ret = put(toks, n_pos());
            for (int i = 0; ret != 0 && i < 3; ++i) { // the memory is back, the client sends the chat again
                (armed ? res.n_refused : res.n_after)++;
                disarm();
                std::this_thread::sleep_for(std::chrono::milliseconds(1100)); // a failed growth is not tried again for a second
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1));
                ret = 0;
                int pos = 0;
                for (const auto & b : chat) {
                    ret = ret == 0 ? put(b, pos) : ret;
                    pos += (int) b.size();
                }
                ret = ret == 0 ? put(toks, pos) : ret;
            }
            if (ret != 0) {
                throw std::runtime_error("the chat does not work again");
            }
            for (int i = 0; i < n; ++i) {
                const float * l = llama_get_logits_ith(ctx.get(), i);
                res.logits.insert(res.logits.end(), l, l + n_vocab);
            }
            chat.push_back(toks);
        };
        auto dft = [&]() { // one drafted token on the cells of the target
            if (!draft) {
                return;
            }
            llama_batch_ext_ptr drafted(llama_batch_ext_init(draft.get()));
            const std::vector<float> h(own ? llama_model_n_embd_nextn(model) : 64, 0.5f);
            const llama_pos p = n_pos();
            int idx = 0;
            auto once = [&]() {
                if (own) {
                    llama_memory_seq_rm(llama_get_memory(draft.get()), 0, p, -1);
                }
                llama_batch_ext_clear(drafted.get());
                idx = llama_batch_ext_add_token(drafted.get(), 0, p % 64);
                GGML_ASSERT(idx >= 0 && llama_batch_ext_set_pos(drafted.get(), idx, &p) && llama_batch_ext_set_output_logits(drafted.get(), idx, true) &&
                    llama_batch_ext_set_embd_state(drafted.get(), idx, { h.data(), 1, h.size() }));
                return guard([&] { return (int) llama_process(draft.get(), LLAMA_PROCESS_TYPE_DECODE, drafted.get()); });
            };
            int ret = once();
            for (int i = 0; ret != 0 && i < 3; ++i) {
                (armed ? res.n_refused : res.n_after)++;
                disarm();
                ret = once();
            }
            if (ret != 0) {
                throw std::runtime_error("the draft does not work again");
            }
            const float * l = llama_get_logits_ith(draft.get(), idx);
            GGML_ASSERT(l != nullptr);
            res.logits.insert(res.logits.end(), l, l + (own ? n_vocab : 64));
        };
        auto arm = [&]() {
            armed = true;
            n_log = g_log.size();
            g_alloc_n       = 0;
            g_alloc_fail_at = fail_at;
            g_alloc_fail_n  = fail_n;
        };
        auto trim = [&](int n) {
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1));
            if (own && draft) {
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(draft.get()), 0, -1, -1));
            }
            chat.clear();
            const int ret = guard([&] { llama_kv_lend_trim(ctx.get(), n); return 0; });
            (armed ? res.n_refused : res.n_after) += ret != 0;
        };
        auto request = [&](int n_prompt, int n_reply) { // as the server
            trim(n_prompt);
            for (int n = 0; n < n_prompt; n += 100) {
                (armed ? res.n_refused : res.n_after) += guard([&] { llama_kv_lend_prepare(ctx.get(), n_prompt - n); return 0; }) != 0;
                dec(100);
            }
            for (int i = 0; i < n_reply; ++i) {
                dec(1);
                dft();
            }
        };

        request(100, 6);
        res.used_start = g_used;
        if (step == FAULT_RETRY) { // a growth that leaves a small cache, then a part of the memory is there again, then all of it
            if (cache > 0) {
                g_cap = g_used + free_kib*1024;
                batch.n_tokens = 0;
                for (int i = 0; i < 192; ++i) {
                    batch_add(batch, 1, n_pos() + i);
                }
                llama_decode(ctx.get(), batch);
            }
            const size_t used_low = g_used;
            g_cap = cache > 0 ? used_low + 256*1024 : SIZE_MAX;
            request(100, 2);
            g_cap = cache > 0 ? (res.used_start + used_low)/2 : SIZE_MAX;
            request(100, 2);
            g_cap = SIZE_MAX;
            arm();
            request(100, 2);
            disarm();
            request(100, 2);
        }
        if (step == FAULT_GROWTH) {
            arm();
        }
        guard([&] { llama_kv_lend_prepare(ctx.get(), 576); return 0; });
        dec(192); // 256 -> 1024 cells, in one growth or in more
        dft();
        dec(192);
        dec(192);
        dft();
        if (step == FAULT_GROWTH) {
            disarm();
        }
        for (int i = 0; i < 4; ++i) {
            dec(1);
            dft();
        }
        request(100, 2);
        if (step == FAULT_WAY_BACK) {
            arm();
        }
        request(100, 2);
        if (step == FAULT_WAY_BACK) {
            disarm();
        }
        request(100, 4);
        res.used_end = g_used;
        request(700, 4);
        llama_batch_free(batch);
    } catch (const std::exception & err) {
        res.what += std::string(res.what.empty() ? "" : ", then: ") + err.what();
        res.n_after += 100;
    }
    g_cap = SIZE_MAX;
    g_alloc_fail_at = -1;
    res.n_lost   = count(g_log, "llama_moe_cache: resize: failed to allocate");
    res.n_carry  = count(g_log, "carried into the new MoE cache");
    res.n_failed = count(g_log, "KV lend: growth failed");
    for (size_t p = g_log.find("keep check: "); p != std::string::npos; p = g_log.find("keep check: ", p + 1)) {
        size_t n = 0, bad = 0;
        GGML_ASSERT(sscanf(g_log.c_str() + p, "keep check: %zu experts, %zu slots", &n, &bad) == 2);
        if (bad > 0) {
            res.what += " wrong slots";
            res.n_after += 100;
        }
    }
    for (const char * e : { "LLAMA_KV_LEND", "LLAMA_KV_LEND_CACHE_RETRY_S", "LLAMA_KV_LEND_KEEP", "LLAMA_KV_LEND_SHRINK", "LLAMA_KV_LEND_STEP" }) {
        unsetenv(e);
    }
    return res;
}

static void test_fault(const char * name, llama_model * model, llama_model * assistant, size_t cache, bool in_graph) {
#ifdef KV_LEND_R15
    const bool sets[] = { false };
#else
    const bool sets[] = { false, true };
#endif
    size_t n_lost_all = 0;
    for (const bool set : sets) {
        for (const fault_step step : { FAULT_GROWTH, FAULT_WAY_BACK, FAULT_RETRY }) {
#ifdef KV_LEND_R15
            if (step != FAULT_GROWTH) {
                continue;
            }
#endif
            const char * what = step == FAULT_GROWTH ? "growth" : step == FAULT_WAY_BACK ? "way back" : "cache retry";
            const fault_outcome ref = run_fault(model, assistant, 0, false, step, -1, 0);
            fault_outcome one = run_fault(model, assistant, cache, set, step, -1, 0);
            long free_kib = 0; // cache retry: the most free memory with which the growth before it leaves a small cache
            for (free_kib = 512; step == FAULT_RETRY && free_kib >= -6144; free_kib -= 256) {
                one = run_fault(model, assistant, cache, set, step, -1, 0, free_kib);
                if (one.n_retry > 0 && one.n_after == 0) {
                    break;
                }
            }
            expect(step != FAULT_RETRY || one.n_retry == 1, "fault: no small cache got its size back");
            expect(!set || step == FAULT_RETRY || one.n_kept > 0, "fault: the cache was not kept");
            const bool same = one.logits.size() == ref.logits.size() && memcmp(one.logits.data(), ref.logits.data(), ref.logits.size()*sizeof(float)) == 0;
            expect(same && one.n_thrown == 0 && one.n_after == 0 && one.n_refused == 0, "fault: control without a fault");
            expect(getenv("LLAMA_KV_LEND_CARRY") == nullptr || set || one.n_carry > 0, "fault: no growth carried the experts over");
            expect(one.n_alloc > 0 || (step == FAULT_WAY_BACK && !set), "fault: the step allocates nothing");
            for (const long fail_n : { 1L, LONG_MAX/2 }) {
                int n_run = 0, n_refused = 0, n_thrown = 0, n_diff = 0, n_after = 0, n_small = 0;
                size_t n_lost = 0, n_carry = 0;
                std::string first;
                for (long i = 0; i < one.n_alloc; ++i) {
                    const fault_outcome o = run_fault(model, assistant, cache, set, step, i, fail_n, free_kib);
                    const bool eq = o.logits.size() == ref.logits.size() && memcmp(o.logits.data(), ref.logits.data(), ref.logits.size()*sizeof(float)) == 0;
                    n_run++;
                    n_refused += o.n_refused > 0;
                    n_thrown  += o.n_thrown > 0;
                    n_after   += o.n_after > 0;
                    n_diff    += !eq;
                    n_lost    += o.n_lost;
                    n_carry   += o.n_carry;
                    n_small   += o.used_end + one.used_end/8 < one.used_end;
                    if ((!eq || o.n_thrown > 0 || o.n_after > 0) && first.empty()) {
                        first = " | first: allocation " + std::to_string(i) + ": " + (o.what.empty() ? eq ? "a later decode failed" : "logits" : o.what);
                    }
                }
                printf("  fault, %s%s, %s, %s: %d allocations refused one by one: %d with other logits, %d exceptions out of the library, %d later errors, "
                    "%d decodes refused meanwhile, %d end with a smaller cache, %zu lookups lost, %zu caches carried%s\n", name, set ? " KEEP=2 SHRINK STEP" : "", what,
                    fail_n == 1 ? "one" : "all from there on", n_run, n_diff, n_thrown, n_after, n_refused, n_small, n_lost, n_carry, first.c_str());
                expect(n_diff == 0,   "fault: the logits differ");
                expect(n_thrown == 0, "fault: an exception left the library");
                expect(n_after == 0,  "fault: a decode fails although the memory is back");
                n_lost_all += n_lost;
            }
        }
    }
#ifndef KV_LEND_R15
    expect(!in_graph || n_lost_all > 0, "fault: the lookup of a kept cache was never without memory");
#else
    GGML_UNUSED(in_graph);
    GGML_UNUSED(n_lost_all);
#endif
}
