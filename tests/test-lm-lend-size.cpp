// SPDX-License-Identifier: AGPL-3.0-only
// src/llama-lm-lend-size.h (used by llama_context::decode_layer_major): the MoE cache prompt loan of a layer-major group sized from
// the growth the scheduler measures. The measured cases first (DeepSeek-V4.1 on an RTX 5090, a 32K prompt in groups of up to 32,
// the G32L and G32Lh arms: ubatches [0, 29) grew the compute buffers by 3569.33 MiB with 3164.56 MiB free, 1957.5 MiB of staging
// slots still to allocate, the merged graph cap 1024 MiB), then a sweep of the invariants.
#include "../src/llama-lm-lend-size.h"

#include <cstdio>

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
    printf("test-lm-lend-size: %d checks, %d failures\n", checks, fails);
    return fails == 0 ? 0 : 1;
}
