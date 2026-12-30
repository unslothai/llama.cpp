#include "ggml.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "sampling.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#if defined(__linux__) && defined(__GLIBC__)
#include <fenv.h>
#include <unistd.h>
#define TEST_DIST_FP_TRAPS 1
#endif

extern struct llama_sampler * llama_sampler_init_dry_testing(float dry_multiplier, float dry_base, int32_t dry_allowed_length, int32_t dry_penalty_last_n, const std::vector<std::vector<llama_token>>& seq_breakers);

static void dump(const llama_token_data_array * cur_p) {
    for (size_t i = 0; i < cur_p->size; i++) {
        printf("%d: %f (%f)\n", cur_p->data[i].id, cur_p->data[i].p, cur_p->data[i].logit);
    }
}

#define DUMP(__cur_p) do { printf("%s:%d (%s)\n", __FILE__, __LINE__, __func__); dump((__cur_p)); printf("-\n"); } while(0)

struct sampler_tester {
    sampler_tester(size_t n_vocab) {
        cur.reserve(n_vocab);
        for (llama_token token_id = 0; token_id < (llama_token)n_vocab; token_id++) {
            const float logit = logf(token_id);
            cur.emplace_back(llama_token_data{token_id, logit, 0.0f});
        }

        cur_p = llama_token_data_array { cur.data(), cur.size(), -1, false };
    }

    sampler_tester(const std::vector<float> & probs, const std::vector<float> & probs_expected) : probs_expected(probs_expected) {
        cur.reserve(probs.size());
        for (llama_token token_id = 0; token_id < (llama_token)probs.size(); token_id++) {
            const float logit = logf(probs[token_id]);
            cur.emplace_back(llama_token_data{token_id, logit, probs[token_id]});
        }

        cur_p = llama_token_data_array { cur.data(), cur.size(), -1, false };
    }

    void apply(llama_sampler * sampler) {
        llama_sampler_apply(sampler, &cur_p);
        llama_sampler_free(sampler);
    }

    void check() {
        GGML_ASSERT(cur_p.size == probs_expected.size());
        for (size_t i = 0; i < cur_p.size; i++) {
            GGML_ASSERT(fabs(cur_p.data[i].p - probs_expected[i]) < 1e-5);
        }
    }

    llama_token_data_array cur_p;

private:
    const std::vector<float> probs_expected;

    std::vector<llama_token_data> cur;
};

static llama_token sample_dist(llama_sampler * sampler, const std::vector<float> & logits) {
    std::vector<llama_token_data> cur;
    for (llama_token token_id = 0; token_id < (llama_token) logits.size(); ++token_id) {
        cur.push_back({ token_id, logits[token_id], 0.0f });
    }

    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(sampler, &cur_p);
    GGML_ASSERT(cur_p.selected >= 0);
    GGML_ASSERT((size_t) cur_p.selected < cur_p.size);
    return cur_p.data[cur_p.selected].id;
}

static void test_raw_draw() {
    const int n = 200058;
    auto * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(0));
    llama_sampler_chain_add(chain, llama_sampler_init_temp_ext(1.0f, 0.0f, 1.0f));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(17));
    auto * ref = llama_sampler_init_dist(17);
    std::vector<float> logits(n);
    std::vector<llama_token_data> data(n);
    GGML_ASSERT(llama_sampler_chain_draw_raw(chain, logits.data(), 0) == LLAMA_TOKEN_NULL);
    GGML_ASSERT(llama_sampler_chain_draw_raw(chain, logits.data(), 262145) == LLAMA_TOKEN_NULL);
    for (int t = 0; t < 12; ++t) {
        for (int i = 0; i < n; ++i) {
            logits[i] = t == 0 ? 0.0f : float((i*37 + t)%127 - 63);
        }
        if (t == 1) {
            std::fill(logits.begin(), logits.end(), -INFINITY);
            GGML_ASSERT(llama_sampler_chain_draw_raw(chain, logits.data(), n) == LLAMA_TOKEN_NULL);
            logits.back() = 1.0f;
        }
        if (t == 2) {
            logits[42] = NAN;
            GGML_ASSERT(llama_sampler_chain_draw_raw(chain, logits.data(), n) == LLAMA_TOKEN_NULL);
            logits[42] = -INFINITY;
        }
        for (int i = 0; i < n; ++i) {
            data[i] = { i, logits[i], 0.0f };
        }
        llama_token_data_array a = { data.data(), data.size(), -1, false };
        llama_sampler_apply(ref, &a);
        GGML_ASSERT(llama_sampler_chain_draw_raw(chain, logits.data(), n) == data[a.selected].id);
        // Simulate an invalid first draw. The full masked retry must use the
        // next RNG draw and leave all subsequent unmasked draws aligned.
        if (t == 0 || t == 7) {
            const auto rejected = a.selected;
            std::vector<llama_token_data> retry(n);
            for (int j = 0; j < n; ++j) {
                retry[j] = { j, (j == rejected || j % 31) ? -INFINITY : logits[j], 0.0f };
            }
            auto control = retry;
            llama_token_data_array b = { retry.data(), retry.size(), -1, false };
            llama_token_data_array c = { control.data(), control.size(), -1, false };
            llama_sampler_apply(chain, &b);
            llama_sampler_apply(ref, &c);
            GGML_ASSERT(b.selected == c.selected && b.selected != rejected);
        }
    }
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(20));
    GGML_ASSERT(llama_sampler_chain_draw_raw(chain, logits.data(), n) == LLAMA_TOKEN_NULL);
    llama_sampler_free(chain);
    llama_sampler_free(ref);
}

static void test_dist_singleton_rng() {
    llama_sampler * singleton = llama_sampler_init_dist(4242);
    llama_sampler * control   = llama_sampler_init_dist(4242);

    sample_dist(singleton, { 0.0f });
    sample_dist(control,   { 0.0f, 0.0f });

    const std::vector<float> logits(256, 0.0f);
    for (int i = 0; i < 4; ++i) {
        GGML_ASSERT(sample_dist(singleton, logits) == sample_dist(control, logits));
    }

    llama_sampler_free(singleton);
    llama_sampler_free(control);
}

// dist on logits with -inf (grammar masking, zero temperature), as hex of every probability and the selected tokens
static std::string dist_dump() {
    std::string out;
    llama_sampler * smpl = llama_sampler_init_dist(1234);
    for (size_t n : { 7, 64, 257, 1000 }) {
        for (int pass = 0; pass < 3; ++pass) {
            std::vector<float> logits(n);
            for (size_t i = 0; i < n; ++i) {
                const bool masked = pass == 2 ? i != n/2 : (i + pass) % 3 == 0;
                logits[i] = masked ? -INFINITY : 0.01f*(float) ((i*37 + pass) % 101) - 0.5f;
            }
            std::vector<llama_token_data> cur;
            for (llama_token id = 0; id < (llama_token) n; ++id) {
                cur.push_back({ id, logits[id], 0.0f });
            }
            llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
            llama_sampler_apply(smpl, &cur_p);
            GGML_ASSERT(cur_p.selected >= 0 && (size_t) cur_p.selected < cur_p.size);
            GGML_ASSERT(cur_p.data[cur_p.selected].logit != -INFINITY);
            char buf[16];
            snprintf(buf, sizeof(buf), "s%d\n", cur_p.data[cur_p.selected].id);
            out += buf;
            for (size_t i = 0; i < n; ++i) {
                uint32_t u;
                memcpy(&u, &cur_p.data[i].p, sizeof(u));
                snprintf(buf, sizeof(buf), "%08x\n", u);
                out += buf;
            }
        }
    }
    llama_sampler_free(smpl);
    return out;
}

#ifdef TEST_DIST_FP_TRAPS
static std::string run_self(const std::string & self, const char * env, const char * mode = "--dist-dump") {
    const std::string cmd = std::string(env) + " '" + self + "' " + mode;
    FILE * f = popen(cmd.c_str(), "r");
    GGML_ASSERT(f != nullptr);
    std::string out;
    char buf[4096];
    size_t k;
    while ((k = fread(buf, 1, sizeof(buf), f)) > 0) {
        out.append(buf, k);
    }
    const int status = pclose(f);
    if (status != 0) {
        fprintf(stderr, "%s: '%s' exited with status %d\n", __func__, cmd.c_str(), status);
    }
    GGML_ASSERT(status == 0);
    return out;
}
#endif

// -inf logits with FE_INVALID traps on must not raise SIGFPE in dist, and the fast dist path gives the bits of the reference path (each run in a child process, since the switch is read once per process)
static void test_dist_fp_traps() {
#ifdef TEST_DIST_FP_TRAPS
    feenableexcept(FE_INVALID);
    const std::string in_process = dist_dump();
    fedisableexcept(FE_INVALID);

    char self[4096];
    const ssize_t len = readlink("/proc/self/exe", self, sizeof(self) - 1);
    GGML_ASSERT(len > 0);
    self[len] = 0;
    const std::string fast = run_self(self, "env -u LLAMA_SAMPLER_DISABLE_FAST_DIST");
    const std::string ref  = run_self(self, "env LLAMA_SAMPLER_DISABLE_FAST_DIST=1");
    GGML_ASSERT(!fast.empty());
    GGML_ASSERT(fast == ref);
    if (getenv("LLAMA_SAMPLER_DISABLE_FAST_DIST") == nullptr) {
        GGML_ASSERT(in_process == fast);
    }

    // with FE_UNDERFLOW traps on, dist on logits whose expf does not underflow must not raise SIGFPE either
    const std::string uf_fast = run_self(self, "env -u LLAMA_SAMPLER_DISABLE_FAST_DIST", "--dist-underflow");
    const std::string uf_ref  = run_self(self, "env LLAMA_SAMPLER_DISABLE_FAST_DIST=1", "--dist-underflow");
    GGML_ASSERT(!uf_fast.empty());
    GGML_ASSERT(uf_fast == uf_ref);
    printf("%s: OK\n", __func__);
#endif
}

static void test_temp(const std::vector<float> & probs, const std::vector<float> & probs_expected, float temp) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_temp(temp));
    tester.apply(llama_sampler_init_dist(0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_temp_ext(const std::vector<float> & probs, const std::vector<float> & probs_expected, float temp, float delta, float exponent) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_temp_ext(temp, delta, exponent));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_top_k(const std::vector<float> & probs, const std::vector<float> & probs_expected, int k) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_top_k(k));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_top_p(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_top_p(p, 0));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_min_p(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_min_p(p, 0));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_xtc(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p, float t) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_xtc(p, t, 0, 0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_typical(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_typical(p, 0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_penalties(
    const std::vector<float> & probs, const std::vector<llama_token> & last_tokens,
    const std::vector<float> & probs_expected, float repeat_penalty, float alpha_frequency, float alpha_presence
) {
    GGML_ASSERT(probs.size() == probs_expected.size());

    sampler_tester tester(probs, probs_expected);

    auto * sampler = llama_sampler_init_penalties((int32_t) probs.size(), (int32_t) last_tokens.size(), repeat_penalty, alpha_frequency, alpha_presence);

    for (size_t i = 0; i < last_tokens.size(); i++) {
        llama_sampler_accept(sampler, last_tokens[i]);
    }

    DUMP(&tester.cur_p);
    tester.apply(sampler);
    tester.apply(llama_sampler_init_dist(0));
    DUMP(&tester.cur_p);

    tester.check();
}

// penalties indexes cur_p by token id when it can, so a reordered cur_p must still give the same logits
static void test_penalties_reordered(
    const std::vector<float> & probs, const std::vector<llama_token> & last_tokens,
    float repeat_penalty, float alpha_frequency, float alpha_presence
) {
    auto run = [&](bool reversed) {
        std::vector<llama_token_data> cur;
        cur.reserve(probs.size());
        for (llama_token token_id = 0; token_id < (llama_token) probs.size(); token_id++) {
            cur.emplace_back(llama_token_data{token_id, logf(probs[token_id]), probs[token_id]});
        }

        if (reversed) {
            std::reverse(cur.begin(), cur.end());
        }

        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };

        auto * sampler = llama_sampler_init_penalties((int32_t) probs.size(), (int32_t) last_tokens.size(), repeat_penalty, alpha_frequency, alpha_presence);
        for (size_t i = 0; i < last_tokens.size(); i++) {
            llama_sampler_accept(sampler, last_tokens[i]);
        }

        llama_sampler_apply(sampler, &cur_p);
        llama_sampler_free(sampler);

        std::vector<float> logits(probs.size());
        for (size_t i = 0; i < cur_p.size; i++) {
            logits[cur_p.data[i].id] = cur_p.data[i].logit;
        }

        return logits;
    };

    const std::vector<float> by_index = run(false);
    const std::vector<float> by_lookup = run(true);

    for (size_t i = 0; i < by_index.size(); i++) {
        GGML_ASSERT(by_index[i] == by_lookup[i]);
    }
}

// a cur_p that holds the same id twice must penalize both entries, so it cannot take the by-index path
static void test_penalties_duplicate_ids(
    const std::vector<float> & probs, const std::vector<llama_token> & last_tokens,
    float repeat_penalty, float alpha_frequency, float alpha_presence
) {
    GGML_ASSERT(probs.size() > 1);

    std::vector<llama_token_data> cur;
    cur.reserve(probs.size());
    for (llama_token token_id = 0; token_id < (llama_token) probs.size(); token_id++) {
        cur.emplace_back(llama_token_data{token_id, logf(probs[token_id]), probs[token_id]});
    }
    cur.back() = cur.front();

    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };

    auto * sampler = llama_sampler_init_penalties((int32_t) probs.size(), (int32_t) last_tokens.size(), repeat_penalty, alpha_frequency, alpha_presence);
    for (size_t i = 0; i < last_tokens.size(); i++) {
        llama_sampler_accept(sampler, last_tokens[i]);
    }

    llama_sampler_apply(sampler, &cur_p);
    llama_sampler_free(sampler);

    GGML_ASSERT(cur_p.data[0].id == cur_p.data[cur_p.size - 1].id);
    GGML_ASSERT(cur_p.data[0].logit == cur_p.data[cur_p.size - 1].logit);
}

// history ids outside [0, n_vocab) must not be used as indices into cur_p on the by-index path
// cur_p sits between two guard entries, so a write through data[-1] or data[n_vocab] shows up as a changed guard
static void test_penalties_out_of_range_history(size_t n_vocab) {
    auto run = [&](const std::vector<llama_token> & last_tokens) {
        const llama_token_data guard = { 12345, 7.0f, 0.5f };

        std::vector<llama_token_data> buf(n_vocab + 2, guard);
        for (size_t i = 0; i < n_vocab; i++) {
            buf[i + 1] = llama_token_data{ (llama_token) i, 0.5f, 0.0f };
        }

        llama_token_data_array cur_p = { buf.data() + 1, n_vocab, -1, false };

        auto * sampler = llama_sampler_init_penalties((int32_t) n_vocab, (int32_t) last_tokens.size(), 2.0f, 0.5f, 0.5f);
        for (llama_token token : last_tokens) {
            llama_sampler_accept(sampler, token);
        }

        llama_sampler_apply(sampler, &cur_p);
        llama_sampler_free(sampler);

        GGML_ASSERT(buf.front().id == guard.id && buf.front().logit == guard.logit && buf.front().p == guard.p);
        GGML_ASSERT(buf.back().id  == guard.id && buf.back().logit  == guard.logit && buf.back().p  == guard.p);

        std::vector<float> logits(n_vocab);
        for (size_t i = 0; i < n_vocab; i++) {
            logits[i] = cur_p.data[i].logit;
        }
        return logits;
    };

    const std::vector<float> with_junk = run({ LLAMA_TOKEN_NULL, (llama_token) n_vocab, 0, LLAMA_TOKEN_NULL });
    const std::vector<float> clean     = run({ 0 });

    GGML_ASSERT(with_junk == clean);
}

static void test_dry(
    const std::vector<float> & probs, const std::vector<llama_token> & last_tokens,
    const std::vector<float> & expected_probs, float dry_multiplier, float dry_base,
    int dry_allowed_length, int dry_penalty_last_n,
    const std::vector<std::vector<llama_token>> & seq_breakers
) {
    GGML_ASSERT(probs.size() == expected_probs.size());

    sampler_tester tester(probs, expected_probs);

    auto * sampler = llama_sampler_init_dry_testing(dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n, seq_breakers);

    for (size_t i = 0; i < last_tokens.size(); i++) {
        llama_sampler_accept(sampler, last_tokens[i]);
    }

    DUMP(&tester.cur_p);
    tester.apply(sampler);
    tester.apply(llama_sampler_init_dist(0));
    DUMP(&tester.cur_p);
    tester.check();
}

static void test_top_n_sigma(const std::vector<float> & probs, const std::vector<float> & probs_expected, int n) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_top_n_sigma(n));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_sampler_queue(const size_t n_vocab, const std::string & samplers_sequence, const int top_k, const float top_p, const float min_p
) {
    sampler_tester tester(n_vocab);

          llama_token min_token_id = 0;
    const llama_token max_token_id = n_vocab - 1;

    for (auto s : samplers_sequence) {
        switch (s) {
            case 'k': tester.apply(llama_sampler_init_top_k(top_k)); break;
            case 'y': GGML_ABORT("typical test not implemented");
            case 'p': tester.apply(llama_sampler_init_top_p(top_p, 1)); break;
            case 'm': tester.apply(llama_sampler_init_min_p(min_p, 1)); break;
            case 't': GGML_ABORT("temperature test not implemented");
            default : GGML_ABORT("Unknown sampler");
        }

        tester.apply(llama_sampler_init_dist(0));

        auto & cur_p = tester.cur_p;

        const int size = cur_p.size;

        if (s == 'k') {
            const int expected_size = std::min(size, top_k);
            min_token_id = std::max(min_token_id, (llama_token)(n_vocab - top_k));

            GGML_ASSERT(size == expected_size);
            GGML_ASSERT(cur_p.data[0].id == max_token_id);
            GGML_ASSERT(cur_p.data[expected_size-1].id == min_token_id);
        } else if (s == 'p') {
            const int softmax_divisor = n_vocab * (n_vocab-1) / 2 - min_token_id * (min_token_id-1) / 2;
            const int softmax_numerator_target = ceilf(top_p * softmax_divisor);

                min_token_id  = n_vocab;
            int expected_size = 0;
            int cumsum        = 0;
            do { // do-while because always at least one token is sampled
                min_token_id--;
                expected_size++;

                cumsum += min_token_id;
            } while (cumsum < softmax_numerator_target);

            // token 0 has p == 0, need special consideration for cumsum because top_p immediately returns
            if (min_token_id == 1) {
                min_token_id--;
                expected_size += 1;
            }

            GGML_ASSERT(size == expected_size);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[0].id == max_token_id);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[expected_size-1].id == min_token_id);
        } else if (s == 'm') {
            int expected_size = ceilf((1.0f - min_p) * n_vocab);
            expected_size = std::max(expected_size, 1);
            expected_size = std::min(expected_size, size);

            min_token_id = floorf(min_p * n_vocab);
            min_token_id = std::max(min_token_id, 1);
            min_token_id = std::max(min_token_id, (llama_token)(n_vocab - size));
            min_token_id = std::min(min_token_id, (llama_token)(n_vocab - 1));

            GGML_ASSERT(size == expected_size);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[0].id == max_token_id);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[expected_size-1].id == min_token_id);
        } else {
            GGML_ABORT("fatal error");
        }
    }

    printf("Sampler queue %3s OK with n_vocab=%05zu top_k=%5d top_p=%f min_p=%f\n",
           samplers_sequence.c_str(), n_vocab, top_k, top_p, min_p);
}

static std::vector<llama_token_data> apply_top_k(std::vector<llama_token_data> cur, int32_t k) {
    llama_token_data_array arr = { cur.data(), cur.size(), -1, false };

    llama_sampler * smpl = llama_sampler_init_top_k(k);
    llama_sampler_apply(smpl, &arr);
    llama_sampler_free(smpl);

    return std::vector<llama_token_data>(arr.data, arr.data + arr.size);
}

static bool same_token_data(const std::vector<llama_token_data> & a, const std::vector<llama_token_data> & b) {
    return a.size() == b.size() && (a.empty() || memcmp(a.data(), b.data(), a.size()*sizeof(llama_token_data)) == 0);
}

// the top k of the logits that common_sampler_top_k_logits keeps must be the top k of all logits
static void test_top_k_logits(const std::vector<float> & logits, int32_t k, bool expect_ok, size_t n_keep = 0) {
    std::vector<llama_token_data> out;
    const bool ok = common_sampler_top_k_logits(logits.data(), (int32_t) logits.size(), k, out);
    if (ok != expect_ok) {
        fprintf(stderr, "top-k logits n=%zu k=%d: got %d, want %d\n", logits.size(), k, ok, expect_ok);
        GGML_ASSERT(false);
    }
    if (ok) {
        std::vector<llama_token_data> all(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) {
            all[i] = { (llama_token) i, logits[i], 0.0f };
        }
        GGML_ASSERT(same_token_data(apply_top_k(out, k), apply_top_k(all, k)));
        GGML_ASSERT(n_keep == 0 || out.size() == n_keep);
    }
}

static void test_top_k_logits() {
    std::mt19937 rng(42);

    for (int32_t n : { 200, 4096 }) {
        std::normal_distribution<float> nd(0.0f, 3.0f);
        std::vector<float> logits(n);

        for (int rep = 0; rep < 16; ++rep) {
            for (auto & l : logits) {
                l = nd(rng);
                if (rep % 2 == 1) {
                    l = std::round(4.0f*l)/4.0f; // many ties
                }
            }
            for (int32_t k : { 1, 2, 20, 40, 127, 128 }) {
                test_top_k_logits(logits, k, true);
            }
        }

        // ascending ids: every logit is kept
        for (int32_t i = 0; i < n; ++i) {
            logits[i] = 1e-3f*i;
        }
        test_top_k_logits(logits, 20, true, n);

        // all equal: no logit after the first k is kept
        std::fill(logits.begin(), logits.end(), 0.5f);
        test_top_k_logits(logits, 20, true, 20);

        // fewer than k finite logits
        std::fill(logits.begin(), logits.end(), -INFINITY);
        for (int32_t i = 1; i < 20; ++i) {
            logits[(i*7919) % n] = (float) i;
        }
        test_top_k_logits(logits, 20, true);
    }

    // descending ids: no logit after the first k is kept
    const int32_t n = 4096;
    std::vector<float> logits(n);
    for (int32_t i = 0; i < n; ++i) {
        logits[i] = -1.0f - (float) i;
    }
    test_top_k_logits(logits, 20, true, 20);

    // +0 and -0 are equal, the result keeps the sign
    {
        std::vector<float> l(logits);
        l[5]     =  0.0f;
        l[9]     = -0.0f;
        l[n - 1] =  0.0f;
        test_top_k_logits(l, 20, true);
    }

    // NaN in the first k logits or after them, in blocks with no other logit above the threshold
    for (int32_t at : { 0, 5, 19, 20, 1000, n - 1 }) {
        std::vector<float> l(logits);
        l[at] = std::numeric_limits<float>::quiet_NaN();
        test_top_k_logits(l, 20, false);
    }

    // arguments the helper does not take
    test_top_k_logits(logits, 0, false);
    test_top_k_logits(logits, 128, true);
    test_top_k_logits(logits, 129, false);
    test_top_k_logits({ 1.0f, 2.0f, 3.0f }, 3, false);
    test_top_k_logits({ 1.0f, 2.0f, 3.0f }, 4, false);
}

static void bench(llama_sampler * cnstr, const char * cnstr_name, const std::vector<llama_token_data> & data, int n_iter) {
    std::vector<llama_token_data> cur(data.size());
    std::copy(data.begin(), data.end(), cur.begin());
    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(cnstr, &cur_p);
    llama_sampler_reset(cnstr);
    const int64_t t_start = ggml_time_us();
    for (int i = 0; i < n_iter; i++) {
        std::copy(data.begin(), data.end(), cur.begin());
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(cnstr, &cur_p);
        llama_sampler_reset(cnstr);
    }
    const int64_t t_end = ggml_time_us();
    llama_sampler_free(cnstr);
    printf("%-43s: %8.3f us/iter\n", cnstr_name, (t_end - t_start) / (float)n_iter);
}

#define BENCH(__cnstr, __data, __n_iter) bench((__cnstr), #__cnstr, (__data), (__n_iter))

static void test_perf() {
    const int n_vocab = 1 << 17;

    std::vector<llama_token_data> data;

    data.reserve(n_vocab);
    for (int i = 0; i < n_vocab; i++) {
        const float logit = 2.0f*((double)(rand())/RAND_MAX - 0.5);
        data.emplace_back(llama_token_data{i, logit, 0.0f});
    }

    BENCH(llama_sampler_init_top_k  (40),                     data, 32);
    BENCH(llama_sampler_init_top_p  (0.8f, 1),                data, 32);
    BENCH(llama_sampler_init_min_p  (0.2f, 1),                data, 32);
    BENCH(llama_sampler_init_typical(0.5f, 1),                data, 32);
    BENCH(llama_sampler_init_xtc    (1.0f, 0.1f, 1, 1),       data, 32);
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]) == "--dist-dump") {
#ifdef TEST_DIST_FP_TRAPS
        feenableexcept(FE_INVALID);
#endif
        fputs(dist_dump().c_str(), stdout);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--dist-underflow") {
#ifdef TEST_DIST_FP_TRAPS
        feenableexcept(FE_UNDERFLOW | FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
#endif
        llama_sampler * smpl = llama_sampler_init_dist(1234);
        std::vector<llama_token_data> cur = { { 0, 0.0f, 0.0f }, { 1, 0.0f, 0.0f } };
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(smpl, &cur_p);
        printf("s%d %a %a\n", cur_p.data[cur_p.selected].id, cur_p.data[0].p, cur_p.data[1].p);
        llama_sampler_free(smpl);
        return 0;
    }

    ggml_time_init();

    test_dist_fp_traps();

    test_dist_singleton_rng();
    test_raw_draw();

    test_temp({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 1.0f);
    test_temp({0.1f, 0.2f, 0.3f, 0.4f}, {0.0f, 0.0f, 0.0f, 1.0f}, 0.0f);

    test_temp_ext({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 1.0f, 0.0f, 1.0f);
    test_temp_ext({0.1f, 0.2f, 0.3f, 0.4f}, {0.0f, 0.0f, 0.0f, 1.0f}, 0.0f, 0.0f, 1.0f);

    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {1.0f}, 1);
    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {0.44444f, 0.33333f, 0.22222f}, 3);
    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f, 0.3f, 0.2f, 0.1f}, 4);
    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 0);

    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {1.0f}, 0);
    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.571429f, 0.428571f}, 0.7f);
    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.44444f, 0.33333f, 0.22222f}, 0.8f);
    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 1.0f);

    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f/1.0f, 0.2f/1.0f, 0.3f/1.0f, 0.4f/1.0f}, 0.00f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f/1.0f, 0.2f/1.0f, 0.3f/1.0f, 0.4f/1.0f}, 0.24f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.2f/0.9f, 0.3f/0.9f, 0.4f/0.9f},            0.26f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.2f/0.9f, 0.3f/0.9f, 0.4f/0.9f},            0.49f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.3f/0.7f, 0.4f/0.7f},                       0.51f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.3f/0.7f, 0.4f/0.7f},                       0.74f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f/0.4f},                                  0.76f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f/0.4f},                                  1.00f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f/0.4f},                                  1.05f);

    printf("XTC should:\n");
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.1f},                                0.99f, 0.09f);
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.2f, 0.1f},                          0.99f, 0.19f);
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.3f, 0.2f, 0.1f},                    0.99f, 0.29f);

    printf("XTC should not:\n");
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.4f, 0.3f, 0.2f, 0.1f},              0.99f, 0.39f);

    test_typical({0.97f, 0.01f, 0.01f, 0.01f}, {0.97f},            0.5f);
    test_typical({0.4f, 0.2f, 0.2f, 0.2f},     {0.2f, 0.2f, 0.2f}, 0.5f);

    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0}, {0, 0.25f, 0.25f, 0.25f, 0.25f},   50.0f, 0.0f, 0.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2}, {0, 0, 0, 0.5f, 0.5f},       50.0f, 0.0f, 0.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 0}, {0, 0, 0, 0.5f, 0.5f}, 50.0f, 0.0f, 0.0f);

    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0},             {0.000011f, 0.249997f, 0.249997f, 0.249997f, 0.249997f}, 1.0f, 5.0f, 5.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2},       {0.000023f, 0.000023f, 0.000023f, 0.499966f, 0.499966f}, 1.0f, 5.0f, 5.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 0}, {0.000000f, 0.000023f, 0.000023f, 0.499977f, 0.499977f}, 1.0f, 5.0f, 5.0f);
    // LLAMA_TOKEN_NULL and an id past the vocab in the history must be ignored, giving the same result as {0}
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {LLAMA_TOKEN_NULL, 5, 0}, {0.000011f, 0.249997f, 0.249997f, 0.249997f, 0.249997f}, 1.0f, 5.0f, 5.0f);

    test_penalties_reordered({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 0}, 50.0f, 0.0f, 0.0f);
    test_penalties_reordered({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 0}, 1.0f, 0.0f, 1.5f);
    test_penalties_reordered({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 0}, 1.1f, 5.0f, 5.0f);
    // history ids outside the vocab (LLAMA_TOKEN_NULL, n_vocab) are ignored on both paths
    test_penalties_reordered({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {LLAMA_TOKEN_NULL, 5, 0}, 1.0f, 0.0f, 1.5f);

    test_penalties_duplicate_ids({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 0}, 50.0f, 0.0f, 0.0f);
    test_penalties_duplicate_ids({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 0}, 1.0f, 0.0f, 1.5f);

    test_penalties_out_of_range_history(5);


    test_dry({0.25f, 0.25f, 0.25f, 0.25f}, {0, 1}, {0.25f, 0.25f, 0.25f, 0.25f}, 1.0f, 1.1f, 2, 4, {});
    test_dry({0.25f, 0.25f, 0.25f, 0.25f}, {0, 1, 2, 0, 1}, {0.296923f, 0.296923f, 0.109232f, 0.296923f}, 1.0f, 1.1f, 2, 5, {});
    test_dry({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 3, 4, 0, 1}, {0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, 1.0f, 1.1f, 2, 6, {{3}});
    test_dry({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 1}, {0.241818f, 0.241818f, 0.032727f, 0.241818f, 0.241818f}, 2.0f, 1.1f, 2, 5, {});
    test_dry({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 3, 4, 0, 1}, {0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, 1.0f, 1.1f, 4, 7, {});

    test_top_n_sigma({0.1f, 0.2f, 0.3f, 0.4f}, {0.0f, 0.0f, 0.428571f, 0.571429f}, 1.00f);
    test_top_n_sigma({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 0.00f); // top_n_sigma == 0 now represents a no-op rather than greedy decoding as of PR#13345
    test_top_n_sigma({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 3.00f);

    test_sampler_queue(10000, "k", 10000, 1.0f, 1.0f);
    test_sampler_queue(10000, "k",     1, 1.0f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 1.0f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 0.0f, 1.0f);
    test_sampler_queue(10000, "m", 10000, 1.0f, 1.0f);
    test_sampler_queue(10000, "m", 10000, 1.0f, 1e-12);

    test_sampler_queue(10000, "k",   100, 1.0000f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 0.0003f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 0.8000f, 1.0f);
    test_sampler_queue(10000, "m", 10000, 1.0000f, 9997.9f/9999.0f);
    test_sampler_queue(10000, "m", 10000, 1.0000f, 0.1f);

    test_sampler_queue(10000, "kp", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "km", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pk", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pm", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mk", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mp", 100, 0.8f, 9997.9f/9999.0f);
    test_sampler_queue(10000, "mp", 100, 0.8f, 0.1f);

    test_sampler_queue(10000, "kpm", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "kmp", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pkm", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pmk", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mkp", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mpk", 100, 0.8f, 0.1f);

    test_top_k_logits();

    printf("OK\n");

    test_perf();

    return 0;
}
