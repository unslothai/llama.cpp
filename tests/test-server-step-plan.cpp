// SPDX-License-Identifier: AGPL-3.0-only
// The two schedulers of server-step-plan.h on a simulated device: no model, no backend.
#include "../tools/server/server-step-plan.h"

#include <cmath>
#include <cstdio>
#include <random>

#undef NDEBUG
#include <cassert>

struct sim_result { double t_prompt; int n_write; int n_prompt_steps; int max_gap_us; };

// one chat writes (t_w per step), another one brings n_prompt tokens read in batches of n_batch
static sim_result sim_share(int pct, int64_t n_prompt, int64_t n_batch, int64_t n_ubatch, int64_t t_w, double us_per_token, bool async) {
    server_write_share ws;
    ws.pct = pct;
    int64_t t = 1000000, left = 0, device = 0; // device: time at which the prompt work on the device ends
    for (int i = 0; i < 20; ++i) {             // the chat writes alone first
        assert(ws.next(t, 1, 0, n_ubatch) == SERVER_STEP_MIXED);
        t += t_w;
    }
    left = n_prompt;
    const int64_t t0 = t;
    sim_result r = { 0, 0, 0, 0 };
    int64_t t_last_write = t;
    while (left > 0) {
        const auto k = ws.next(t, 1, left, n_ubatch);
        if (k == SERVER_STEP_WRITE) {
            t = std::max(t, device) + t_w;
        } else {
            const int64_t n = std::min(left, n_batch);
            const int64_t d = (int64_t) (n*us_per_token);
            left -= n;
            r.n_prompt_steps++;
            if (k == SERVER_STEP_MIXED) {
                t += d + t_w;
            } else if (async) {
                device = std::max(t, device) + d;
                t += 300; // the call returns before the device is done
            } else {
                t += d;
            }
        }
        if (k != SERVER_STEP_PROMPT) {
            r.n_write++;
            r.max_gap_us = std::max<int>(r.max_gap_us, t - t_last_write);
            t_last_write = t;
        }
    }
    t = std::max(t, device);
    r.t_prompt = t - t0;
    return r;
}

static void test_share() {
    for (const bool async : { false, true }) {
        const auto off = sim_share(0, 16384, 2048, 512, 10000, 170.0, async);
        assert(off.n_write == 8 && off.n_prompt_steps == 8);
        for (const int pct : { 10, 20, 50 }) {
            const auto on = sim_share(pct, 16384, 2048, 512, 10000, 170.0, async);
            const double share = on.n_write*10000.0/on.t_prompt;
            printf("share %2d%% async %d: %3d writing steps instead of %d, prompt %.2f s instead of %.2f s, share %.3f, longest wait %d ms\n",
                    pct, async, on.n_write, off.n_write, on.t_prompt/1e6, off.t_prompt/1e6, share, on.max_gap_us/1000);
            assert(on.n_prompt_steps == 8);
            assert(std::fabs(share - pct/100.0) < 0.05);
        }
        // a prompt of one micro batch is not split off
        const auto s0 = sim_share(0, 500, 2048, 512, 10000, 170.0, async), s1 = sim_share(20, 500, 2048, 512, 10000, 170.0, async);
        assert(s0.n_write == s1.n_write && s0.t_prompt == s1.t_prompt);
    }
    // four prompts that end after one prompt step (or in a mixed step), then a longer one: only its own time counts
    for (int tail : { 0, 512 }) {
        server_write_share share;
        share.pct = 5;
        int64_t now = 1000000;
        auto step = [&](int writers, int pending, int elapsed) {
            const auto kind = share.next(now, writers, pending, 512);
            now += elapsed;
            return kind;
        };
        for (int i = 0; i < 4; ++i) {
            assert(step(1, 0, 10000) == SERVER_STEP_MIXED);
            assert(step(1, 2048 + tail, 190000) == SERVER_STEP_PROMPT);
            assert(step(1, tail, 10000) == SERVER_STEP_MIXED);
            assert(step(0, 0, 50000) == SERVER_STEP_MIXED); // nobody writes
        }
        assert(step(1, 0, 10000) == SERVER_STEP_MIXED);
        assert(step(1, 4096, 190000) == SERVER_STEP_PROMPT);
        int writes = 0;
        while (step(1, 2048, 10000) == SERVER_STEP_WRITE) {
            ++writes;
        }
        const char * v = getenv("LLAMA_SERVER_WRITE_ISOLATE");
        assert(writes == (v && atoi(v) == 0 ? 5 : 1));
    }

    // no writing chat: never anything but the usual step
    server_write_share ws;
    ws.pct = 20;
    for (int i = 0; i < 10; ++i) {
        assert(ws.next(1000*(i + 1), 0, 100000, 512) == SERVER_STEP_MIXED);
    }
    assert(server_write_share::parse(nullptr) == 0 && server_write_share::parse("0") == 0 && server_write_share::parse("-3") == 0);
    assert(server_write_share::parse("25") == 25 && server_write_share::parse("100") == 90);
}

// a device whose step costs base + row*rows, and cliff more past 8 rows; the drafts are accepted with probability p
static int sim_depth(int n_chats, int n_max, double base, double row, double cliff, double p, double * gain) {
    server_depth_load dl;
    dl.init("1", n_max);
    assert(dl.on && dl.pick(1) == -1);
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double t_on = 0, n_on = 0, t_off = 0, n_off = 0;
    int d = -1;
    for (int i = 0; i < 3000; ++i) {
        d = dl.pick(n_chats);
        assert(d >= 0 && d <= n_max);
        auto run = [&](int dd, double & t, double & n, bool rec) {
            const int rows = n_chats*(dd + 1);
            const double ms = (base + row*rows + (rows > 8 ? cliff : 0))*(1.0 + 0.05*(u(rng) - 0.5));
            t += ms;
            for (int c = 0; c < n_chats; ++c) {
                int a = 0;
                while (a < dd && u(rng) < p) { a++; }
                n += 1 + a;
                if (rec) { dl.accept(dd, a); }
            }
            if (rec) { dl.step(n_chats, dd, (int64_t) (ms*1000)); }
        };
        run(d, t_on, n_on, true);
        run(n_max, t_off, n_off, false);
    }
    *gain = (n_on/t_on)/(n_off/t_off);
    printf("depth: %d chats, full length %d, step %.1f + %.2f a row + %.1f past 8 rows, p %.2f -> %d tokens, speed x%.3f (%s)\n",
            n_chats, n_max, base, row, cliff, p, dl.current(n_chats), *gain, dl.describe(n_chats).c_str());
    return dl.current(n_chats);
}

static void test_depth() {
    double g = 0;
    assert(sim_depth(2, 2, 10.0, 0.5, 0.0, 0.70, &g) == 2 && g > 0.98); // rows are cheap: keep the full length, probing costs nothing
    assert(sim_depth(4, 2, 10.0, 1.0, 10.0, 0.60, &g) == 1 && g > 1.05); // a step past 8 rows is dear: 4 chats draft 1
    assert(sim_depth(4, 7, 5.0, 3.0, 0.0, 0.35, &g) == 0 && g > 1.3);    // rows cost nearly a pass: no drafts
    assert(sim_depth(4, 7, 20.0, 0.6, 0.0, 0.75, &g) >= 3 && g > 0.97);
    // Two writers. Only the first position usually pays; in the middle both copy.
    // A slow capture on the first two steps of each shape must not distort the choice.
    {
        server_depth_load load;
        load.init("1", 2);
        const int us[] = { 4030, 5380, 6620 };
        int prev = -1, skip = 0;
        for (int i = 0; i < 480; ++i) {
            const int d = load.pick(2);
            assert(d >= 0 && d <= 2);
            if (d != prev) {
                prev = d;
                skip = 2;
            }
            for (int j = 0; j < 2; ++j) {
                const int k = (2*i + j) % 5;
                const int hits = i >= 300 && i < 380 ? 2 : (k == 0) + (k < 3);
                load.accept(d, std::min(d, hits));
            }
            load.step(2, d, skip > 0 ? 100000 : us[d]);
            skip = std::max(0, skip - 1);
            if (i >= 100 && i < 300) { assert(d == 1); }
            if (i >= 320 && i < 380) { assert(d == 2); }
            if (i >= 410)            { assert(d == 1); }
        }
    }
    // fixed lengths
    server_depth_load dl;
    dl.init("2:2,3:1,5:0", 3);
    assert(dl.pick(1) == -1 && dl.pick(2) == 2 && dl.pick(3) == 1 && dl.pick(4) == 1 && dl.pick(5) == 0 && dl.pick(8) == 0);
    dl.init("3:9", 2);
    assert(dl.pick(2) == -1 && dl.pick(3) == 2);
    for (const char * s : { (const char *) nullptr, "", "0" }) {
        dl.init(s, 3);
        assert(!dl.on && dl.pick(4) == -1);
    }
    dl.init("1", 0); // no model drafter
    assert(!dl.on);
    // steps that are never timed (n-gram drafts in the batch) end the first round of lengths all the same
    dl.init("1", 2);
    for (int i = 0; i < 200; ++i) { dl.pick(3); }
    assert(dl.pick(3) == 2);
}

struct sim_prompt {
    int32_t id_task;
    int32_t id_slot;
    int64_t n;       // tokens
    int     at;      // the step in which it arrives
    int64_t tail  = 0; // tokens at its end that need a step of their own, after a context checkpoint
    int     first = -1;
    int     done  = -1;
    int64_t left  = 0;
    int64_t cost  = 0; // micro batches of all prompts until it is done
};

// reads the prompts step by step like the server; returns the number of steps
static int sim_prompts(std::vector<sim_prompt> & r, int32_t pct, int64_t n_batch, int64_t n_ubatch, bool * planned, int64_t n_kv = INT64_MAX) {
    server_prompt_share ps;
    ps.pct   = pct;
    *planned = false;
    for (auto & x : r) {
        x.left  = x.n;
        x.first = x.done = -1;
    }
    int     t      = 0;
    int64_t n_cost = 0;
    for (; t < 100000; ++t) {
        std::vector<sim_prompt *> by_slot(16, nullptr);
        bool any = false;
        for (auto & x : r) {
            any |= x.done < 0;
            if (x.done < 0 && x.at <= t) {
                assert(by_slot[x.id_slot] == nullptr);
                by_slot[x.id_slot] = &x;
            }
        }
        if (!any) {
            break;
        }
        std::vector<server_prompt_share::prompt> p;
        for (auto * x : by_slot) {
            if (x) {
                p.push_back({ x->id_slot, x->id_task, x->left });
            }
        }
        int64_t n_read = 0; // of the prompts that are not done, the others are idle and give their cells back
        for (auto * x : by_slot) {
            n_read += x ? x->n - x->left : 0;
        }
        std::vector<int32_t> order = ps.next(p, n_batch, n_ubatch, n_kv - n_read);
        *planned |= !order.empty();
        if (order.empty()) {
            for (const auto & x : p) {
                order.push_back(x.id_slot);
            }
        }
        int64_t room = n_batch;
        for (const int32_t id : order) {
            sim_prompt & x = *by_slot[id];
            const int64_t k = std::min(room, x.left > x.tail ? x.left - x.tail : x.left);
            if (k > 0) {
                x.first = x.first < 0 ? t : x.first;
                x.left -= k;
                room   -= k;
                x.done  = x.left == 0 ? t : -1;
            }
        }
        assert(p.empty() || room < n_batch); // a step always reads something
        n_cost += (n_batch - room + n_ubatch - 1)/n_ubatch;
        for (auto & x : r) {
            x.cost = x.done == t ? n_cost : x.cost;
        }
    }
    return t;
}

static void test_prompts() {
    bool planned = false;
    std::vector<sim_prompt> r;

    assert(server_prompt_share::parse(nullptr) == 0 && server_prompt_share::parse("0") == 0 && server_prompt_share::parse("-3") == 0);
    assert(server_prompt_share::parse("25") == 25 && server_prompt_share::parse("90") == 50);

    // one prompt alone, prompts that fit into one batch, and short prompts only: read as before
    r = {{ 0, 0, 100000, 0 }};
    assert(sim_prompts(r, 25, 2048, 512, &planned) == 49 && !planned);
    r = {{ 0, 0, 300, 0 }, { 1, 1, 1500, 0 }};
    sim_prompts(r, 25, 2048, 512, &planned);
    assert(!planned);
    r = {{ 0, 3, 512, 0 }, { 1, 1, 512, 0 }, { 2, 2, 512, 0 }};
    assert(sim_prompts(r, 25, 1024, 512, &planned) == 2 && !planned);

    // a short prompt behind a long one: off = after 48 steps, on = in the next step, and its last tokens right after
    r = {{ 0, 0, 100000, 0 }, { 1, 1, 60, 3, 4 }};
    sim_prompts(r, 0, 2048, 512, &planned);
    assert(!planned && r[1].first == 48);
    assert(sim_prompts(r, 25, 2048, 512, &planned) == 51 && r[1].first == 3 && r[1].done == 4 && r[0].done == 50);

    // more short ones go ahead until they have had one micro batch together, then the long one has a step
    r = {{ 0, 0, 100000, 0 }, { 1, 1, 200, 3 }, { 2, 2, 200, 4 }, { 3, 3, 200, 5 }};
    sim_prompts(r, 25, 2048, 512, &planned);
    assert(r[1].first == 3 && r[2].first == 4 && r[3].first == 6);

    // two long prompts: the newer one gets every fourth step, also from a lower slot
    r = {{ 5, 1, 100000, 0 }, { 6, 0, 100000, 5 }};
    sim_prompts(r, 25, 2048, 512, &planned);
    printf("prompts: two of 100000 tokens in steps %d..%d and %d..%d\n", r[0].first, r[0].done, r[1].first, r[1].done);
    assert(r[1].first <= 9 && r[0].done <= 48*4/3 + 3);

    // both do not fit into the KV cache: the newer one waits, a short one still goes ahead
    r = {{ 5, 1, 100000, 0 }, { 6, 0, 100000, 5 }, { 7, 2, 60, 9 }};
    sim_prompts(r, 25, 2048, 512, &planned, 131072);
    assert(r[1].first >= r[0].done && r[2].first <= 11);

    // short prompts without an end leave the long one every second step, very short ones too
    r = {{ 0, 0, 100000, 0 }};
    for (int i = 1; i < 200; ++i) {
        r.push_back({ i, 1 + i % 3, 500, i*2 });
    }
    sim_prompts(r, 25, 2048, 512, &planned);
    assert(r[0].done <= 100);

    // random mixes: every prompt is read, no short one waits long, the first long one keeps its share
    uint32_t seed = 3;
    auto rnd = [&](int n) { seed = seed*1664525u + 1013904223u; return (int) ((seed >> 8) % (uint32_t) n); };
    int    wait_max = 0;
    double lead_max = 0;
    for (int k = 0; k < 5000; ++k) {
        r.clear();
        const int n = 2 + rnd(3);
        for (int i = 0; i < n; ++i) {
            r.push_back({ i, (i*3 + k) % 4, rnd(3) ? 1 + rnd(512) : 1 + rnd(60000), i ? rnd(20) : 0, rnd(2)*4 });
        }
        const int64_t n_batch = rnd(2) ? 2048 : 4096;
        sim_prompts(r, 25, n_batch, 512, &planned);
        if (r[0].n > 12*n_batch) {
            lead_max = std::max(lead_max, (double) r[0].cost*512/r[0].n);
        }
        for (const auto & x : r) {
            assert(x.done >= 0);
            if (x.n <= 512) {
                wait_max = std::max(wait_max, x.first - x.at);
            }
        }
    }
    printf("prompts: 5000 mixes, a short prompt waits %d steps at most, the first long one is done after %.2f times its micro batches at most\n", wait_max, lead_max);
    assert(wait_max <= 6 && lead_max < 1.5);
}

static void test_group() {
    assert(server_prompt_group::parse(nullptr, 512) == 0 && server_prompt_group::parse("0", 512) == 0 && server_prompt_group::parse("-5", 512) == 0);
    assert(server_prompt_group::parse("4096", 512) == 4096 && server_prompt_group::parse("100", 512) == 512 && server_prompt_group::parse("3000", 1024) == 2048);

    // off: always the whole batch
    server_prompt_group g;
    assert(!g.next(8192, 3, true) && g.size(8192) == 8192 && g.n_max == 0);

    // alone, then another chat writes, then alone again
    g.n_shared = 4096;
    assert(!g.next(8192, 0, true) && g.size(8192) == 8192);
    g.count(8192);
    assert(g.next(8192, 1, true) && g.size(8192) == 4096 && g.size(2048) == 2048);
    g.count(4095);
    assert(!g.next(8192, 2, true) && g.size(8192) == 4096);
    g.count(300);
    assert(g.next(8192, 0, true) && g.size(8192) == 8192);
    assert(g.n_groups[0] == 1 && g.n_largest[0] == 8192 && g.n_groups[1] == 2 && g.n_largest[1] == 4095);

    // a prompt that has to be in one batch, and a batch that is not larger
    assert(!g.next(8192, 1, false) && g.size(8192) == 8192);
    assert(!g.next(4096, 1, true) && g.size(4096) == 4096 && g.n_max == 0);

    // with LLAMA_SERVER_WRITE_SHARE: the prompt steps are shorter, the writing chat keeps its part of the time
    for (const bool async : { false, true }) {
        const auto big   = sim_share(5, 65536, 12288, 1024, 20000, 170.0, async);
        const auto small = sim_share(5, 65536,  4096, 1024, 20000, 170.0, async);
        printf("group: longest gap %d us with 12288 tokens, %d us with 4096\n", big.max_gap_us, small.max_gap_us);
        assert(small.max_gap_us*2 < big.max_gap_us && small.t_prompt < 1.05*big.t_prompt);
    }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    test_share();
    test_depth();
    test_prompts();
    test_group();
    printf("OK\n");
    return 0;
}
