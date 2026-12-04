// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

// llama_prefetch_pick: one warm-up, then routed, whole, whole, routed timed; whole only when at least 5% faster; forced modes; re-check

#include "../src/llama-prefetch-pick.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

// runs n eligible ubatches with the given seconds per mode; returns the modes used
static std::vector<int> run(llama_prefetch_pick & p, int64_t n_ubatch, int n, double t_routed, double t_whole) {
    std::vector<int> modes;
    for (int i = 0; i < n; ++i) {
        bool timed = false;
        const int m = p.next(n_ubatch, &timed);
        modes.push_back(m);
        if (timed) {
            p.report(n_ubatch, m, m == 1 ? t_whole : t_routed);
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
    // routed faster: stays routed
    {
        llama_prefetch_pick p;
        const auto m = run(p, 512, 8, 1.0, 1.4);
        CHECK((m == std::vector<int>{ 0, 0, 1, 1, 0, 0, 0, 0 }));
        CHECK(p.current(512) == 0);
    }
    // whole faster by less than the margin: routed
    {
        llama_prefetch_pick p;
        run(p, 512, 8, 1.0, 0.97);
        CHECK(p.current(512) == 0);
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
        bool timed = true;
        for (int i = 0; i < 10; ++i) {
            CHECK(p.next(512, &timed) == f && !timed);
        }
        CHECK(p.current(512) == f);
    }
    // a timed ubatch that is never reported (it failed): the measurement starts over instead of deciding on partial data
    {
        llama_prefetch_pick p;
        bool timed = false;
        p.next(512, &timed);                               // warm-up
        for (int k = 0; k < 4; ++k) {
            const int m = p.next(512, &timed);
            CHECK(timed);
            if (k != 2) {
                p.report(512, m, m == 1 ? 1.0 : 2.0);
            }
        }
        CHECK(p.buckets[512].choice == -1);
        const auto m = run(p, 512, 5, 2.0, 1.0);
        CHECK((m == std::vector<int>{ 0, 1, 1, 0, 1 }));
    }
    // re-check after N decided ubatches, without a new warm-up
    {
        llama_prefetch_pick p;
        p.recheck = 3;
        run(p, 512, 5, 2.0, 1.0);                          // whole
        CHECK(p.current(512) == 1);
        const auto m = run(p, 512, 8, 1.0, 2.0);           // 3 more as whole, then measured again: routed now faster
        CHECK((m == std::vector<int>{ 1, 1, 1, 0, 1, 1, 0, 0 }));
        CHECK(p.current(512) == 0);
    }
    printf("OK\n");
    return 0;
}
