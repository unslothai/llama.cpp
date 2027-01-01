// SPDX-License-Identifier: AGPL-3.0-only
// src/llama-lm-lend-size.h (used by llama_context::decode_layer_major): the MoE cache prompt loan of a layer-major group sized from
// the growth the scheduler measures. The measured cases first (DeepSeek-V4.1 on an RTX 5090, a 32K prompt in groups of up to 32,
// the G32L and G32Lh arms: ubatches [0, 29) grew the compute buffers by 3569.33 MiB with 3164.56 MiB free, 1957.5 MiB of staging
// slots still to allocate, the merged graph cap 1024 MiB), then a sweep of the invariants.
#include "../src/llama-lm-lend-size.h"

#include <cstdio>
#include <utility>
#include <vector>

static int fails  = 0;
static int checks = 0;

static const size_t MiB = 1024*1024;

static void expect(bool ok, const char * what) {
    checks++;
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        fails++;
    }
}

static size_t mib(double v) {
    return (size_t) (v*MiB);
}

int main() {
    const size_t cap = 1024*MiB, margin = 32*MiB;
    const size_t over = mib(3569.33), staging = mib(1957.5), fm = mib(3164.56), headroom = mib(162.06);

    // the old rule: no second ask above the cap (the split of the G32L logs), the alloc limit stays at the cap
    expect(!llama_lm_topup_allowed(over, cap, false), "g32l: old rule skips the second ask above the cap");
    expect(llama_lm_topup_limit(over, cap, false) == cap, "g32l: old rule keeps the cap");
    // the new rule asks above the cap and lifts the limit to the measured growth
    expect(llama_lm_topup_allowed(over, cap, true), "g32l: new rule asks above the cap");
    expect(llama_lm_topup_limit(over, cap, true) == over, "g32l: limit raised to the growth");
    expect(llama_lm_topup_limit(mib(600), cap, true) == cap, "below the cap: the cap stays");
    expect(llama_lm_topup_allowed(mib(600), cap, false), "below the cap: the old rule asks too");
    // the ask covers growth + the staging slots still to allocate + headroom: 3569.33 + 1957.5 + 162.06 - 3164.56 + 32 MiB
    {
        const size_t ask = llama_lm_topup_ask(over, staging, headroom, fm, margin);
        const size_t want = over + staging + headroom - fm + margin;
        expect(ask == want, "g32l: ask");
        expect(ask > mib(2550) && ask < mib(2560), "g32l: about 2556 MiB more");
        // the 0.25 share of the 21297 MiB lendable leaves about 5324 - 2848 = 2476 MiB: G32L still splits, G32Lh (0.5) is covered
        expect(ask - margin > mib(5324.36 - 2848), "g32l share 0.25: not covered, split as before");
        expect(ask - margin <= mib(10648.7 - 2856), "g32lh share 0.5: covered, one graph");
        // without the staging the ask would leave the arena short (the G16L out-of-memory): the staging is part of it
        expect(llama_lm_topup_ask(over, 0, headroom, fm, margin) + staging == ask, "staging is asked for");
    }
    // the [14, 29) top-up of the same logs: 508.36 MiB growth, 652.56 MiB free, staging already allocated: fits the old ask
    expect(llama_lm_topup_ask(mib(508.36), 0, mib(512), mib(652.56), margin) == mib(508.36) + mib(512) - mib(652.56) + margin,
        "[14, 29): old headroom ask");
    expect(llama_lm_topup_ask(mib(100), mib(200), mib(162), mib(3000), margin) == 0, "fits: nothing asked");

    // member growth
    expect(llama_lm_member_growth(over, 29) == over/28, "g32l: 127.5 MiB per member past the first");
    expect(llama_lm_member_growth(over, 1) == 0 && llama_lm_member_growth(over, 0) == 0, "one member: nothing learned");

    // the up-front need with a learned growth: 31 members, 25 MiB estimated, 127 learned -> +30 x 102 MiB
    expect(llama_lm_lend_need(mib(3105), 31, 25*MiB, 127*MiB) == mib(3105) + 30*102*MiB, "learned growth raises the need");
    expect(llama_lm_lend_need(mib(3105), 31, 25*MiB, 20*MiB) == mib(3105), "a smaller learned growth leaves the estimate");
    expect(llama_lm_lend_need(mib(3105), 1, 25*MiB, 127*MiB) == mib(3105), "one member: no change");

    // learned growth per mode and position
    {
        llama_lm_growth_learned g;
        expect(g.at(true, 1 << 20) == 0, "nothing learned");
        g.add(false, 7118, mib(617.81)/6); // the 8K group ran in sync mode
        expect(g.at(true, 32768) == 0, "a sync growth is not used for a prefetch group");
        expect(g.at(false, 32768) == mib(617.81)/6, "sync growth used at a later position");
        expect(g.at(false, 4096) == 0, "not used before the position it was measured at");
        g.add(true, 29696, over/28);
        expect(g.at(true, 31744) == over/28, "prefetch growth used for the next 32K group");
        expect(g.at(true, 15478) == 0, "a 15K prompt does not take the growth measured at 29K");
        g.add(true, 29696, over/30);
        expect(g.at(true, 31744) == over/28, "the larger growth at a position stays");
        g.add(true, 8192, 10*MiB);
        expect(g.at(true, 31744) == over/28 && g.at(true, 9000) == 10*MiB, "largest at or before the position");
        g.add(true, 0, 0);
        expect(g.n[1] == 2, "zero growth is not kept");
        // full: the smallest growth goes
        for (int i = 0; i < 20; ++i) {
            g.add(true, 100000 + i, (size_t) (200 + i)*MiB);
        }
        expect(g.n[1] == llama_lm_growth_learned::N, "bounded");
        expect(g.at(true, 1 << 30) == 219*MiB, "the largest stays when full");
    }

    // refused graphs: each growth from its own position on
    {
        llama_lm_refused_steps r;
        expect(r.at(1 << 30) == 0, "refused: nothing learned");
        r.add(7168, 90*MiB);
        r.add(200704, 610*MiB); // a full context
        expect(r.at(7167) == 0 && r.at(7168) == 90*MiB && r.at(16384) == 90*MiB, "refused: a 16K prompt after a full context keeps its own growth");
        expect(r.at(200704) == 610*MiB && r.at(1 << 30) == 610*MiB, "refused: the large growth from its own position on");
        r.add(250000, 300*MiB);
        expect(r.n == 2, "refused: a smaller growth at a later position says nothing new");
        r.add(4096, 700*MiB);
        expect(r.n == 1 && r.at(4096) == 700*MiB && r.at(1 << 30) == 700*MiB, "refused: a larger growth at a lower position replaces the later ones");
    }
    // never below a growth that was measured at or before the position, never above the largest growth, both columns rise, at most N steps
    for (uint32_t seed = 1; seed <= 2000; ++seed) {
        llama_lm_refused_steps r;
        std::vector<std::pair<int64_t, size_t>> all;
        uint32_t x = seed*2654435761u;
        for (int i = 0; i < 40; ++i) {
            x = x*1664525u + 1013904223u;
            const int64_t p = (x >> 8) % 300000;
            x = x*1664525u + 1013904223u;
            const size_t g = 1 + (x >> 8) % 1000;
            r.add(p, g);
            all.push_back({ p, g });
        }
        bool ok = r.n >= 1 && r.n <= llama_lm_refused_steps::N;
        for (int i = 1; i < r.n; ++i) {
            ok = ok && r.pos[i - 1] < r.pos[i] && r.pm[i - 1] < r.pm[i];
        }
        size_t  top = 0;
        int64_t low = INT64_MAX;
        for (const auto & e : all) {
            ok  = ok && r.at(e.first) >= e.second;
            top = std::max(top, e.second);
            low = std::min(low, e.first);
        }
        ok = ok && r.at(300000) == top && r.at(low - 1) == 0;
        checks++;
        if (!ok) {
            fprintf(stderr, "FAIL: refused steps, seed %u\n", seed);
            fails++;
        }
    }

    // sweep: the ask is 0 exactly when the graph and its staging fit beside the headroom; otherwise the free memory plus the ask
    // (less the margin) covers them exactly; the retry limit is never below the cap nor below a growth it lets through
    for (size_t o = 0; o <= 6000*MiB; o += 97*MiB) {
        for (size_t p : { (size_t) 0, 1957*MiB, 2227*MiB }) {
            for (size_t f = 0; f <= 8000*MiB; f += 211*MiB) {
                const size_t ask = llama_lm_topup_ask(o, p, headroom, f, margin);
                const bool fits = o + p + headroom <= f;
                bool ok = fits ? ask == 0 : (ask > margin && f + ask - margin == o + p + headroom);
                const size_t lim = llama_lm_topup_limit(o, cap, true);
                ok = ok && lim >= cap && lim >= o && llama_lm_topup_limit(o, cap, false) == cap;
                ok = ok && llama_lm_topup_allowed(o, cap, true) && llama_lm_topup_allowed(o, cap, false) == (o <= cap);
                checks++;
                if (!ok) {
                    fprintf(stderr, "FAIL: sweep over %zu pending %zu free %zu: ask %zu\n", o/MiB, p/MiB, f/MiB, ask/MiB);
                    fails++;
                }
            }
        }
    }
    // recorded one-pass groups of Qwen4-35B-A3B on an RTX 5060 Ti held to a 12 and a 16 GB plan (LLAMA_PROMPT_ONE_PASS_MIN=auto, 12-22):
    // the members with in-call cuts, the ask before the group, and what the group left free
    {
        struct { int64_t ub, at, c0, c1, all; int k; } t[] = {
            { 1536,    0,  3068,  4604,  4608,  3 }, { 1536,    0,  3080,  4616,  4620,  2 }, { 1536,   13,  6662,  8198,  8202,  6 },
            { 1536,    0,  6235,  7771,  7775,  6 }, { 1536,   13,  4658,  6194,  6198,  5 }, { 1024,    0,  4092,  5116,  5120,  5 },
            { 1024,    0,  4112,  5136,  5140,  4 }, { 1024,   13,  5170,  6194,  6198,  7 }, { 1024,   13,  7174,  8198,  8202,  8 },
            { 1024,    0,  6747,  7771,  7775,  8 }, { 1024,   13, 14825, 15849, 15853, 16 }, { 1024, 2088,  7200,  8224,  8228,  6 },
        };
        for (const auto & r : t) {
            expect(llama_lm_cut_members({ 13, r.c0, r.c1 }, r.at, r.all, r.ub, 256, 32, 4) == r.k || (r.at == 0 && llama_lm_cut_members({ r.c0, r.c1 }, r.at, r.all, r.ub, 256, 32, 4) == r.k), "members of a recorded group");
        }
        expect(llama_lm_cut_members({ 13, 4658, 6194 }, 13, 6198, 1536, 256, 32, 0) == 3, "nothing may join: the group ends at the short remainder");
        expect(llama_lm_cut_members({}, 0, 8192, 1024, 256, 32, 4) == 8, "no cuts");
    }
    {
        // the ask before the group: staging slots, (k - 1) x per member, the pools' reserve, the margin, less the free memory
        const size_t stag = 840*MiB, pool = 128*MiB, m = 160*MiB, floor = 320*MiB, cuda = 86*MiB; // cuda: the most a group took beyond its measured growth
        auto ask = [&](int k, size_t pm, size_t fr) { return stag + (size_t) (k - 1)*pm + pool + m - fr; };
        auto near = [&](size_t a, double b) { return a > mib(b) ? a - mib(b) < MiB/2 : mib(b) - a < MiB/2; };
        llama_lm_learned windowed, one_pass;
        windowed.pm = std::max(windowed.pm, mib(777.04)/(2 - 1)); // the refused graph [0, 2) of the 2K prompt
        const size_t est = 15*MiB;
        expect(near(ask(6, std::max(est, windowed.pm), mib(788.75)), 4224.47), "recorded: a shared value asks for 4224 MiB");
        expect(near(ask(6, std::max(est, one_pass.pm), mib(266.75)), 936.25), "recorded: its own value asks for 936 MiB");
        expect(near(ask(4, est, mib(266.75)), 906.25), "recorded: the 6198-token group, one member short");
        struct { int k; double free1, over, pend, buf_kept, low; } g[] = { // free after the ask, growth, staging, second loan recorded (0: none), lowest free sampled
            { 3, 1166.75, 1450.86 - 520.15 - 840, 840,   0, 234.8 }, { 2, 1154.75, 1360.15 - 520.15 - 840, 840,   0, 314.8 },
            { 6, 1734.75,  893.56,                840, 300, 300.8 }, { 6, 1218.75,  783.47 + 60,           840, 700, 232.8 },
            { 5, 1180.75, 1523.58 - 520.15 - 840, 840,   0, 178.8 }, { 5, 1194.75,  738.90,                840, 626, 240.0 },
            { 2,  746.75, 616.92,                   0,   0, 130.8 }, // a windowed prompt, the pools' reserve alone kept free
            { 6, 1830.75,  893.56,                840,  72, 169.2 }, { 2, 1026.75,  415.56,                840, 384, 155.2 }, // margin 32
            { 8, 1690.75,  816.65,                840, 352, 386.1 }, { 8, 1208.75,  777.86,                840, 740, 330.9 }, // 16 GB plan
        };
        int below = 0, refused = 0;
        for (const auto & r : g) {
            const double low = r.free1 + r.buf_kept - r.over - r.pend;
            expect(low - r.low < 15 && r.low - low < 15, "free memory after a recorded group: before it, plus the loan, less the measured growth");
            below += low < 223;
            const double free_seen = r.free1 + r.buf_kept; // what the check at the allocation reads
            refused += mib(free_seen) < mib(r.over + r.pend) + floor;
            const size_t a = llama_lm_topup_ask(mib(r.over), mib(r.pend), floor, mib(r.free1), 64*MiB);
            expect(mib(r.free1) + a >= mib(r.over + r.pend) + floor, "the loan covers the measured growth and the floor");
            expect(mib(r.free1) + std::max(a, (size_t) 0) - mib(r.over + r.pend) - cuda >= 223*MiB, "every recorded group leaves today's plan minus 16 MiB (239 - 16), what CUDA takes on top included");
        }
        expect(below == 4, "recorded: four groups left less than 223 MiB");
        expect(refused == 9, "the check at the allocation refuses every recorded group that would leave less than the floor");
    }
    {
        // recorded groups whose loan share was spent: their slots were no longer counted, and the memory ran out
        const size_t floor = 400*MiB;
        struct { double fr, over, pend; int d; } g[] = {
            { 2144.69, 1356.35,  840.00, 1 }, // RTX 4090 held to 12 GB, 16K tokens: cudaMalloc failed
            { 2119.69, 1229.84,  840.00, 2 }, // RTX 5060 Ti held to 12 GB, 16K tokens: 198 MiB left free
            { 3549.31,  747.65, 2754.00, 3 }, // Inkling-2 on 16 GB, 8K tokens: aborted, 48 MiB would have been left
        };
        for (const auto & r : g) {
            expect(mib(r.fr) < mib(r.over + r.pend) + floor, "recorded: the graph and all slots together do not leave the floor");
            const int d = llama_lm_pipe_depth_fit(4, mib(r.over), mib(r.pend), floor, mib(r.fr));
            expect(d == r.d, "slots that fit");
            expect(mib(r.fr) >= mib(r.over) + (size_t) d*mib(r.pend/4) + floor, "what fits leaves the floor");
        }
        expect(llama_lm_pipe_depth_fit(4, mib(1356), mib(840), floor, mib(1500)) == 1, "nothing fits: one slot, the allocation check refuses it");
        expect(llama_lm_pipe_depth_fit(1, mib(1356), mib(210), floor, mib(1500)) == 1, "one slot already: no change, the group is split");
        expect(llama_lm_pipe_depth_fit(4, mib(1356), 0, floor, mib(1500)) == 4, "no slot left to allocate: no change");
    }
    printf("test-lm-lend-size: %d checks, %d failures\n", checks, fails);
    return fails == 0 ? 0 : 1;
}
