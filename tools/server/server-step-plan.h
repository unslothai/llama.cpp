// SPDX-License-Identifier: AGPL-3.0-only
//
// How several chats share the steps of the server. Host arithmetic only, all parts are off by default.
//
// LLAMA_SERVER_WRITE_SHARE=P (percent, 1..90): while the prompt of one chat is read in several batches, the other chats keep
//   writing with P percent of the time. Without it a writing chat gets one step per prompt batch (n_batch tokens), and its rows
//   in the batch also switch off what a prompt alone in the batch can use (prompt groups, checkpoints inside a call).
//   Steps are then either prompt only or writing only. Prompts that need at most one micro batch are batched as before.
//
// LLAMA_SPEC_DEPTH_LOAD=1: with two or more writing chats the length of the model drafts follows the measured time of a step:
//   the server times the step for a few lengths once per number of chats, keeps the acceptance per draft position, and uses the
//   length with the most tokens per millisecond. All chats of a step draft the same length, so their rows stay one micro batch.
//   A run of fully accepted drafts lets a shorter length try the hidden positions again without waiting for the next timing probe.
//   One chat alone and n-gram drafts keep their length. LLAMA_SPEC_DEPTH_LOAD=2:1,4:0 = fixed lengths from that many chats on.
//
// LLAMA_SERVER_PROMPT_SHARE=P (percent, 1..50): which prompts does the next step read when the prompts of several chats do not fit into
//   one batch? Without it the first slot fills whole batches until its prompt is done, and the later ones get nothing, not even the
//   response headers. With it the prompt that came first leads, and
//   - waiting prompts of at most one micro batch go ahead: between two steps of the leader they get up to one micro batch together, and
//     one that has begun goes on until it is read (its last tokens can need a step of their own),
//   - a longer waiting prompt gets one step in 100/P (P = 25: one in four), the one that waited longest first. Only while the KV cache can
//     hold the rest of all of them: one that does not fit would be read in part and then be paused or dropped.
//   Such a step holds no tokens of the leader. A slow machine needs minutes for a full batch, and a prompt group needs micro batches of
//   one chat.
//   Counted in steps and not in time, so the order depends on the requests only. One prompt alone, prompts that all fit into one batch
//   and prompts of at most one micro batch each are read as before.
//
// LLAMA_SERVER_PROMPT_GROUP_SHARED=N (tokens): a large n_batch reads a long prompt faster where the experts come from the host, but a chat
//   that writes waits for a whole batch. With it a batch holds at most N tokens (whole micro batches, at least one) while another chat
//   writes, and n_batch when none does. Decided before each batch: one that already runs is not cut short.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

enum server_step_kind {
    SERVER_STEP_MIXED  = 0, // as without the switches: the rows of the writing chats, then prompt tokens
    SERVER_STEP_PROMPT = 1, // prompt tokens only, the writing chats wait
    SERVER_STEP_WRITE  = 2, // writing chats only, the prompts wait
};

struct server_write_share {
    int32_t pct = 0; // 0: off

    static int32_t parse(const char * s) {
        const int32_t v = s ? atoi(s) : 0;
        return v <= 0 ? 0 : std::min(v, 90);
    }

    // the kind of the next step. n_writers: chats that write. n_pending: prompt tokens left to read that could share a batch with them.
    // The step before ends now: a prompt step returns before the device is done, so the first writing step after it also waits for the
    // prompt, and the two are timed together.
    server_step_kind next(int64_t t_now, int32_t n_writers, int64_t n_pending, int64_t n_ubatch) {
        const int64_t dt = t_last > 0 ? std::max<int64_t>(0, t_now - t_last) : 0;
        if (n_writers <= 0) {
            last   = SERVER_STEP_MIXED;
            plain  = false;
            t_last = t_now;
            return last;
        }
        if (last == SERVER_STEP_PROMPT) {
            // Only the writing steps right after this prompt step pay for it. A prompt can also end here or in a mixed step:
            // its time must not go to the writing chats of a later request. LLAMA_SERVER_WRITE_ISOLATE=0: as before, it adds up.
            static const bool isolate = [] {
                const char * v = getenv("LLAMA_SERVER_WRITE_ISOLATE");
                return v == nullptr || atoi(v) != 0;
            }();
            t_prompt = isolate ? dt : t_prompt + dt;
        } else if (last == SERVER_STEP_WRITE && first) {
            const int64_t t_w = t_write > 0 ? std::min(t_write, dt) : dt/2;
            owed     = std::max<int64_t>(0, t_prompt + dt - t_w)*pct/(100 - pct) - t_w;
            t_prompt = 0;
            first    = false;
        } else if (last == SERVER_STEP_WRITE || plain) {
            t_write = t_write == 0 ? dt : t_write + (std::min(dt, 4*t_write) - t_write)/4;
            owed   -= dt;
        }
        server_step_kind res = SERVER_STEP_MIXED;
        if (pct > 0 && n_pending > n_ubatch) {
            if (last == SERVER_STEP_PROMPT) {
                res   = SERVER_STEP_WRITE;
                first = true;
                n_run = 1;
            } else if (last == SERVER_STEP_WRITE && owed > 0 && n_run < n_run_max) {
                res = SERVER_STEP_WRITE;
                n_run++;
            } else {
                res  = SERVER_STEP_PROMPT;
                owed = 0;
            }
        }
        if (res != SERVER_STEP_MIXED) {
            n_steps[res]++;
        }
        last   = res;
        plain  = res == SERVER_STEP_MIXED && n_pending == 0;
        t_last = t_now;
        return res;
    }

    int64_t n_steps[3] = { 0, 0, 0 };
    int64_t t_write    = 0; // us of a writing step

private:
    static constexpr int32_t n_run_max = 256;

    server_step_kind last = SERVER_STEP_MIXED;
    bool    plain    = false; // the last step was a mixed one without a prompt
    bool    first    = false; // the last step is the first writing step after a prompt step
    int32_t n_run    = 0;
    int64_t t_last   = 0;
    int64_t t_prompt = 0;
    int64_t owed     = 0;     // us the writing chats still get before the next prompt step
};

struct server_prompt_group {
    int32_t n_shared = 0; // 0: off
    int32_t n_max    = 0; // tokens the batch of this step can hold, 0: n_batch

    static int32_t parse(const char * s, int32_t n_ubatch) {
        const int32_t v = s ? atoi(s) : 0;
        return v <= 0 ? 0 : std::max(v - v % n_ubatch, n_ubatch);
    }

    // n_writers: chats that write. can_cut: no waiting prompt has to be read in one batch. true: the size changed
    bool next(int32_t n_batch, int32_t n_writers, bool can_cut) {
        const int32_t n_prev = n_max;
        n_max = n_shared > 0 && n_shared < n_batch && n_writers > 0 && can_cut ? n_shared : 0;
        return n_max != n_prev;
    }

    int32_t size(int32_t n_batch) const {
        return n_max > 0 ? std::min(n_max, n_batch) : n_batch;
    }

    // the prompt tokens of a batch
    void count(int32_t n_tokens) {
        const int i = n_max > 0 ? 1 : 0;
        n_groups[i]++;
        n_largest[i] = std::max(n_largest[i], n_tokens);
    }

    // [0]: with n_batch, [1]: while another chat writes
    int64_t n_groups [2] = { 0, 0 };
    int32_t n_largest[2] = { 0, 0 };
};

struct server_depth_load {
    bool    on    = false;
    int32_t n_max = 0; // length of the model drafts without this switch

    void init(const char * s, int32_t n_draft_max) {
        n_max = std::max(0, n_draft_max);
        on    = false;
        fixed.clear();
        if (s == nullptr || *s == '\0' || strcmp(s, "0") == 0 || n_max == 0) {
            return;
        }
        on = true;
        if (strchr(s, ':') != nullptr) {
            for (const char * p = s; p != nullptr && *p != '\0';) {
                char * end = nullptr;
                const long c = strtol(p, &end, 10);
                if (end == p || *end != ':') {
                    break;
                }
                p = end + 1;
                const long d = strtol(p, &end, 10);
                if (end == p) {
                    break;
                }
                fixed[(int32_t) c] = (int32_t) std::min<long>(n_max, std::max<long>(0, d));
                p = *end == ',' ? end + 1 : nullptr;
            }
        }
        state.clear();
        writers = 0;
        num.assign(n_max, 0.0f);
        den.assign(n_max, 0.0f);
    }

    // the length for a step of n_chats writing chats, -1: no limit
    int32_t pick(int32_t n_chats) {
        writers = n_chats;
        if (!on || n_chats < 2) {
            return -1;
        }
        if (!fixed.empty()) {
            auto it = fixed.upper_bound(n_chats);
            return it == fixed.begin() ? -1 : std::prev(it)->second;
        }
        auto & st = state[n_chats];
        if (st.cost.empty()) {
            st.cost.resize(n_max + 1);
            st.cur = n_max;
            // the full length first (it also shows the acceptance of every position), then halves, then none
            for (int32_t d = n_max; d > 0; d /= 2) {
                st.todo.push_back(d);
            }
            st.todo.push_back(0);
        }
        st.n_picks++;
        if (!st.todo.empty()) {
            const int32_t d = st.todo.front();
            if (st.cost[d].n_new < n_probe && st.n_try < 4*n_probe) {
                st.n_try++;
                return d;
            }
            st.todo.erase(st.todo.begin());
            st.n_try = 0;
            if (!st.todo.empty()) {
                st.cost[st.todo.front()].n_new = 0;
                return st.todo.front();
            }
            choose(st, n_chats);
            st.n_next = st.n_picks + n_refresh;
        } else if (st.saved && !st.credit) {
            // Restore the ordinary length. Space out failed trials (first position easy, next one hard).
            st.delay = st.n_picks - st.start < n_review ? std::min(512, 2*st.delay) : 8;
            st.retry = st.n_picks + st.delay;
            changed  = changed || st.cur != st.saved;
            st.cur   = st.saved;
            st.saved = 0;
        } else if (!st.saved && st.credit == n_full && st.cur > 0 && st.n_picks >= st.retry &&
                   score(st, n_chats, st.cur) > 0.0f) {
            // A short draft hides every later position. Price the timed lengths once at full acceptance.
            st.saved  = st.cur;
            st.start  = st.n_picks;
            st.n_next = std::max(st.n_next, st.start + n_review + 1);
            choose(st, n_chats);
        } else if (st.n_picks >= st.n_next) {
            // the costs follow the length of the chats and the experts on the device: time the current length and a neighbour again
            // (a neighbour that was more than 15% behind only now and then)
            const int32_t d = std::min(n_max, std::max(0, st.cur + (st.up ? 1 : -1)));
            st.up     = !st.up;
            st.n_next = st.n_picks + n_refresh;
            const bool far = score(st, n_chats, d) > 0.0f && score(st, n_chats, d) < 0.85f*score(st, n_chats, st.cur);
            if (d != st.cur && (!far || ++st.n_far % 8 == 0)) {
                st.todo = { d };
                st.cost[d].n_new = 0;
                st.cost[d].n     = 0;
                return d;
            }
        } else if (st.saved ? st.n_picks == st.start + n_review
                            : n_max > 1 && st.cur != 1 && st.n_picks % n_review == 0) {
            // Check the trial once. Otherwise reconsider long or paused drafts, not a stale tail at length one.
            choose(st, n_chats, true);
        }
        return st.cur;
    }

    // a step of n_chats chats, all with drafts of n_draft tokens and no prompt tokens, took us microseconds
    void step(int32_t n_chats, int32_t n_draft, int64_t us) {
        if (!on || !fixed.empty() || n_draft < 0 || n_draft > n_max || us <= 0) {
            return;
        }
        // the first steps of a new shape build and capture their graphs
        if (n_chats != seen_chats || n_draft != seen_draft) {
            seen_chats = n_chats;
            seen_draft = n_draft;
            n_skip     = 2;
        }
        if (n_skip > 0) {
            n_skip--;
            return;
        }
        auto it = state.find(n_chats);
        if (it == state.end() || it->second.cost.empty()) {
            return;
        }
        auto & c = it->second.cost[n_draft];
        const float ms = us/1000.0f;
        if (c.n < n_probe) {
            c.first[c.n++] = ms;
            auto v = c.first;
            std::sort(v.begin(), v.begin() + c.n);
            c.ms = v[c.n/2];
        } else {
            c.ms += (std::min(ms, 1.5f*c.ms) - c.ms)/16;
        }
        c.n_new = std::min(c.n_new + 1, 1000000);
    }

    // a model draft of n_draft tokens had n_accepted accepted
    void accept(int32_t n_draft, int32_t n_accepted) {
        if (!on || n_draft <= 0 || n_draft > n_max) {
            return;
        }
        if (writers >= 2 && n_max > 1 && fixed.empty()) {
            auto & st = state.at(writers);
            if (st.todo.empty()) {
                // Count whole drafts across the writers. A missing last position costs six hits.
                const bool hit = n_draft == st.cur && n_accepted == n_draft;
                st.credit = std::max(0, std::min(n_full, st.credit + (hit ? 1 : -6)));
            }
            if (st.saved) {
                return; // do not teach the ordinary estimator that everything is a copy
            }
        }
        for (int32_t i = 0; i < n_draft && i <= n_accepted; ++i) {
            num[i] = num[i]*0.99f + (i < n_accepted ? 1.0f : 0.0f);
            den[i] = den[i]*0.99f + 1.0f;
        }
    }

    // tokens per chat and step with drafts of d tokens
    float expected(int32_t d) const {
        float e = 1.0f, p = 1.0f;
        for (int32_t i = 0; i < d; ++i) {
            p *= (num[i] + 1.4f)/(den[i] + 2.0f);
            e += p;
        }
        return e;
    }

    float cost_ms(int32_t n_chats, int32_t d) const {
        auto it = state.find(n_chats);
        return it == state.end() || d < 0 || d >= (int32_t) it->second.cost.size() ? 0.0f : it->second.cost[d].ms;
    }

    int32_t current(int32_t n_chats) const {
        auto it = state.find(n_chats);
        return it == state.end() ? -1 : it->second.cur;
    }

    std::string describe(int32_t n_chats) const {
        std::string s;
        for (int32_t d = 0; d <= n_max; ++d) {
            const float ms = cost_ms(n_chats, d);
            if (ms > 0.0f) {
                char buf[96];
                snprintf(buf, sizeof(buf), "%s%d: %.2f ms, %.2f tokens", s.empty() ? "" : " | ", d, ms, n_chats*expected(d));
                s += buf;
            }
        }
        const auto it = state.find(n_chats);
        if (it != state.end() && it->second.saved) {
            s += " | copy trial: scoring full drafts";
        }
        return s;
    }

    bool changed = false; // pick() chose another length, for the log

private:
    static constexpr int32_t n_full    = 24;
    static constexpr int32_t n_review  = 16;
    static constexpr int32_t n_probe   = 5;
    static constexpr int64_t n_refresh = 512;

    struct cost_t {
        std::array<float, n_probe> first{};
        float   ms    = 0.0f;
        int32_t n     = 0;
        int32_t n_new = 0; // samples since the last probe began
    };
    struct state_t {
        std::vector<cost_t>  cost;
        std::vector<int32_t> todo;
        int32_t cur     = 0;
        int32_t n_try   = 0;
        int32_t n_far   = 0;
        int64_t n_picks = 0;
        int64_t n_next  = 0;
        bool    up      = false;
        int32_t credit  = 0;
        int32_t saved   = 0; // ordinary length during a copy trial
        int32_t delay   = 8;
        int64_t start   = 0;
        int64_t retry   = 0;
    };

    // tokens per ms
    float score(const state_t & st, int32_t n_chats, int32_t d) const {
        const auto & c = st.cost[d];
        return c.n > 0 && c.ms > 0.0f ? n_chats*(st.saved ? d + 1.0f : expected(d))/c.ms : 0.0f;
    }

    void choose(state_t & st, int32_t n_chats, bool quick = false) {
        int32_t best = st.cur;
        for (int32_t d = (st.saved || quick) ? 1 : 0; d <= n_max; ++d) {
            if (score(st, n_chats, d) > score(st, n_chats, best)) {
                best = d;
            }
        }
        // Zero loses all feedback. Do not take it on a near tie with one in the first, short calibration.
        if (n_max > 1 && best == 0 && st.n_next == 0 && score(st, n_chats, 0) < 1.10f*score(st, n_chats, 1)) {
            best = 1;
        }
        const bool trial = st.saved && st.n_picks == st.start;
        const float margin = trial ? 0.90f : 1.03f;
        if (trial && score(st, n_chats, n_max) > margin*score(st, n_chats, best)) {
            best = n_max; // within timing noise, test the hidden positions
        }
        if (best != st.cur && score(st, n_chats, st.cur) > 0.0f && score(st, n_chats, best) > margin*score(st, n_chats, st.cur)) {
            st.cur  = best;
            changed = true;
        }
    }

    std::map<int32_t, int32_t> fixed;
    std::map<int32_t, state_t> state;
    std::vector<float> num, den;
    int32_t writers = 0;
    int32_t seen_chats = 0, seen_draft = -1, n_skip = 0;
};

struct server_prompt_share {
    struct prompt {
        int32_t id_slot   = -1;
        int32_t id_task   = -1; // requests are numbered as they arrive
        int64_t n_pending = 0;  // tokens left to read
    };

    int32_t pct = 0; // 0: off

    static int32_t parse(const char * s) {
        const int32_t v = s ? atoi(s) : 0;
        return v <= 0 ? 0 : std::min(v, 50);
    }

    // the slots whose prompts the next step reads, in this order. Empty: all of them in slot order, as without the switch.
    // n_room: tokens the batch can take. n_free: tokens the KV cache can still take
    std::vector<int32_t> next(std::vector<prompt> p, int64_t n_room, int64_t n_ubatch, int64_t n_free) {
        int64_t n_all = 0;
        int64_t n_max = 0;
        for (const auto & x : p) {
            n_all += x.n_pending;
            n_max  = std::max(n_max, x.n_pending);
        }
        if (pct <= 0 || p.size() < 2 || n_all <= n_room || n_max <= n_ubatch) {
            served.clear();
            begun.clear();
            n_ahead     = 0;
            n_lead_long = 0;
            return {};
        }
        std::sort(p.begin(), p.end(), [](const prompt & a, const prompt & b) { return a.id_task < b.id_task; });
        for (auto * m : { &served, &begun }) { // forget the prompts that are done
            for (auto it = m->begin(); it != m->end();) {
                const bool alive = std::any_of(p.begin(), p.end(), [&](const prompt & x) { return x.id_task == it->first; });
                it = alive ? std::next(it) : m->erase(it);
            }
        }

        std::vector<int32_t> res;
        n_step++;

        int64_t n = 0;
        for (size_t i = 1; i < p.size(); ++i) {
            const auto it      = begun.find(p[i].id_task);
            const bool goes_on = it != begun.end() && p[i].n_pending < it->second;
            // a step costs something even for a few tokens
            const int64_t n_cost = goes_on ? 0 : std::max(p[i].n_pending, n_ubatch/8);
            if (n + p[i].n_pending <= std::min(n_ubatch, n_room) && n_ahead + n_cost <= n_ubatch) {
                res.push_back(p[i].id_slot);
                begun[p[i].id_task] = p[i].n_pending;
                n       += p[i].n_pending;
                n_ahead += n_cost;
            }
        }
        if (!res.empty()) {
            n_short++;
        }
        if (res.empty() && n_all <= n_free && n_lead_long >= (100 + pct - 1)/pct - 1) {
            const prompt * best = nullptr;
            for (size_t i = 1; i < p.size(); ++i) {
                if (p[i].n_pending > n_ubatch && (best == nullptr || last_served(p[i]) < last_served(*best))) {
                    best = &p[i];
                }
            }
            if (best != nullptr) {
                res.push_back(best->id_slot);
                served[best->id_task] = n_step;
                n_lead_long = 0;
                n_long++;
            }
        }
        if (res.empty()) {
            n_ahead = 0;
            n_lead_long++;
            // the last tokens of the leader can leave room in the batch: the others fill it in the order they came
            for (const auto & x : p) {
                res.push_back(x.id_slot);
            }
        }
        return res;
    }

    int64_t n_short = 0; // steps for short waiting prompts
    int64_t n_long  = 0; // steps for longer ones

private:
    int64_t last_served(const prompt & x) const {
        const auto it = served.find(x.id_task);
        return it == served.end() ? -1 : it->second;
    }

    int64_t n_step      = 0;
    int64_t n_ahead     = 0; // tokens of short prompts since the last step of the leader
    int64_t n_lead_long = 0; // steps of the leader since the last step for a longer prompt
    std::map<int32_t, int64_t> served; // task -> its last step as a longer prompt
    std::map<int32_t, int64_t> begun;  // task -> what it had left before its last step as a short prompt
};
