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

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    test_share();
    test_depth();
    printf("OK\n");
    return 0;
}
