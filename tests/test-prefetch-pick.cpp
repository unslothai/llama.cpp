// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

// llama_prefetch_pick: one warm-up, then routed, whole + whole (one span), routed timed; whole only when at least 3% faster per ubatch; forced modes; interrupted spans; re-check

#include "../src/llama-prefetch-pick.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

// runs n consecutive eligible ubatches with the given seconds per ubatch and mode, like llama_context::decode; returns the modes used
static std::vector<int> run(llama_prefetch_pick & p, int64_t n_ubatch, int n, double t_routed, double t_whole) {
    std::vector<int> modes;
    bool   open = false;
    int    mode = 0, cnt = 0;
    double t    = 0.0;
    for (int i = 0; i < n; ++i) {
        const auto s = p.next(n_ubatch);
        modes.push_back(s.mode);
        if (open && s.start) {
            p.abort(n_ubatch);
            open = false;
        }
        if (s.start) {
            open = true; mode = s.mode; cnt = 0; t = 0.0;
        }
        if (open) {
            t += s.mode == 1 ? t_whole : t_routed;
            cnt++;
            if (s.end) {
                p.report(n_ubatch, mode, t, cnt);
                open = false;
            }
        }
    }
    return modes;
}

int main() {
    // whole clearly faster: warm-up routed, probe R W W R, then whole
    {
        llama_prefetch_pick p;
        const auto m = run(p, 512, 8, 2.0, 1.0);
        CHECK((m == std::vector<int>{ 0, 0, 1, 1, 0, 1, 1, 1 }));
        CHECK(p.current(512) == 1);
        CHECK(p.current(2048) == 0); // another size is undecided: routed
    }
    // the steps: R starts and ends, W1 starts only, W2 ends only, R starts and ends
    {
        llama_prefetch_pick p;
        auto s = p.next(512); CHECK(!s.start && !s.end && s.mode == 0); // warm-up, untimed
        s = p.next(512); CHECK(s.mode == 0 && s.start && s.end);
        s = p.next(512); CHECK(s.mode == 1 && s.start && !s.end);
        s = p.next(512); CHECK(s.mode == 1 && !s.start && s.end);
        s = p.next(512); CHECK(s.mode == 0 && s.start && s.end);
    }
    // routed faster: stays routed
    {
        llama_prefetch_pick p;
        const auto m = run(p, 512, 8, 1.0, 1.4);
        CHECK((m == std::vector<int>{ 0, 0, 1, 1, 0, 0, 0, 0 }));
        CHECK(p.current(512) == 0);
    }
    // whole faster by less than the margin: routed; by more: whole
    {
        llama_prefetch_pick p;
        run(p, 512, 8, 1.0, 0.98);
        CHECK(p.current(512) == 0);
        llama_prefetch_pick q;
        run(q, 512, 8, 1.0, 0.96);
        CHECK(q.current(512) == 1);
    }
    // before the measurement ends nothing is decided
    {
        llama_prefetch_pick p;
        run(p, 512, 4, 2.0, 1.0);
        CHECK(p.current(512) == 0);
        CHECK(p.buckets[512].choice == -1);
    }
    // sizes are measured independently
    {
        llama_prefetch_pick p;
        run(p, 512, 5, 1.0, 1.5);
        run(p, 2048, 5, 1.5, 1.0);
        CHECK(p.current(512) == 0 && p.current(2048) == 1);
    }
    // forced modes never time and never change
    for (int f = 0; f <= 1; ++f) {
        llama_prefetch_pick p;
        p.forced = f;
        for (int i = 0; i < 10; ++i) {
            const auto s = p.next(512);
            CHECK(s.mode == f && !s.start && !s.end);
        }
        CHECK(p.current(512) == f);
    }
    // the whole span is interrupted (another ubatch between W1 and W2): measured again from the first timed ubatch, no decision on partial data
    {
        llama_prefetch_pick p;
        p.next(512);                         // warm-up
        auto s = p.next(512);                // R
        p.report(512, 0, 2.0, 1);
        s = p.next(512);                     // W1, span open
        CHECK(s.mode == 1 && s.start && !s.end);
        p.abort(512);                        // an output ubatch ran in between
        CHECK(p.buckets[512].choice == -1 && p.buckets[512].n[0] == 0);
        const auto m = run(p, 512, 5, 2.0, 1.0);
        CHECK((m == std::vector<int>{ 0, 1, 1, 0, 1 }));
    }
    // one ubatch per decode call: the whole span is aborted at each call boundary, so after max_abort tries the size is decided routed and whole is not probed again
    {
        llama_prefetch_pick p;
        std::vector<int> m;
        for (int i = 0; i < 20; ++i) {
            const auto s = p.next(512);
            m.push_back(s.mode);
            if (s.start && s.end) {
                p.report(512, s.mode, 2.0, 1);
            } else if (s.start) {
                p.abort(512); // decode boundary with the whole span open
            }
        }
        CHECK((m == std::vector<int>{ 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }));
        CHECK(p.buckets[512].choice == 0);
        CHECK(p.current(512) == 0);
    }
    // a timed ubatch that is never reported: after the probe the measurement starts over
    {
        llama_prefetch_pick p;
        p.next(512);
        for (int k = 0; k < 4; ++k) {
            p.next(512);
        }
        CHECK(p.buckets[512].choice == -1);
        const auto m = run(p, 512, 5, 2.0, 1.0);
        CHECK((m == std::vector<int>{ 0, 1, 1, 0, 1 }));
    }
    // re-check after N decided ubatches, without a new warm-up
    {
        llama_prefetch_pick p;
        p.recheck = 3;
        run(p, 512, 5, 2.0, 1.0);            // whole
        CHECK(p.current(512) == 1);
        const auto m = run(p, 512, 8, 1.0, 2.0); // 3 more as whole, then measured again: routed now faster
        CHECK((m == std::vector<int>{ 1, 1, 1, 0, 1, 1, 0, 0 }));
        CHECK(p.current(512) == 0);
    }
    printf("OK\n");
    return 0;
}
