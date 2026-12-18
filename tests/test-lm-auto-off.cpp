// SPDX-License-Identifier: AGPL-3.0-only
// llama_lm_auto_off_update (src/llama-lm-auto-off.h, used by llama_context::decode_layer_major): when the auto layer-major prompts
// turn off after groups whose expert copies were uploaded whole. The measured cases first (DeepSeek-V4.1 on an RTX 5090, G16L: the
// first 16-member group of a 16384-token call copied 120 expert tensors whole after the scheduler dropped its prefetch on an
// allocation failure, every later group was clean once re-armed; Qwen4 on 16 GB: the staging slots never fit; Vulkan: no prefetch),
// then the old rule (trips 1), never (trips 0) and a sweep.
#include "../src/llama-lm-auto-off.h"

#include <cstdio>
#include <vector>

static int fails  = 0;
static int checks = 0;

static void expect(bool ok, const char * what) {
    checks++;
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        fails++;
    }
}

// runs the groups (whole copies per group; transient: the scheduler prefetch could be re-armed), returns the index of the group that
// turned layer-major off, -1 if none
static int run(int32_t trips_max, const std::vector<int64_t> & groups, bool transient) {
    llama_lm_auto_off st;
    st.trips_max = trips_max;
    int64_t total = 0;
    for (size_t i = 0; i < groups.size(); ++i) {
        total += groups[i];
        if (llama_lm_auto_off_update(st, groups[i], total, transient) == LLAMA_LM_AUTO_OFF_OFF) {
            return (int) i;
        }
    }
    return -1;
}

int main() {
    // env parsing
    expect(llama_lm_auto_off_trips_max(nullptr) == LLAMA_LM_AUTO_OFF_TRIPS_DEFAULT, "default trips");
    expect(LLAMA_LM_AUTO_OFF_TRIPS_DEFAULT == 2, "default is 2");
    expect(llama_lm_auto_off_trips_max("") == LLAMA_LM_AUTO_OFF_TRIPS_DEFAULT, "empty env: default");
    expect(llama_lm_auto_off_trips_max("1") == 1, "trips 1");
    expect(llama_lm_auto_off_trips_max("0") == 0, "trips 0");
    expect(llama_lm_auto_off_trips_max("-4") == 0, "negative: 0");
    expect(llama_lm_auto_off_trips_max("7") == 7, "trips 7");

    // DSV4 G16L: 8k prompt clean (sync mode, 0 whole), then 120 whole copies in the first group of the 32k call, then clean groups
    const std::vector<int64_t> dsv4 = { 0, 120, 0, 0, 0 };
    expect(run(1, dsv4, true) == 1, "dsv4, trips 1: off at the trip (2a096afe)");
    expect(run(LLAMA_LM_AUTO_OFF_TRIPS_DEFAULT, dsv4, true) == -1, "dsv4, default: stays on");
    expect(run(0, dsv4, true) == -1, "dsv4, trips 0: stays on");
    expect(run(LLAMA_LM_AUTO_OFF_TRIPS_DEFAULT, dsv4, false) == 1, "dsv4 without re-arm: off at the trip");
    // Qwen4 16 GB: the staging slots never fit, every group trips, each one re-armable
    const std::vector<int64_t> always = { 60, 60, 60, 60, 60 };
    expect(run(1, always, true) == 0, "always, trips 1: off at once");
    expect(run(LLAMA_LM_AUTO_OFF_TRIPS_DEFAULT, always, true) == 1, "always, default: off at the second group");
    expect(run(4, always, true) == 3, "always, trips 4: off at the fourth group");
    expect(run(0, always, true) == -1, "always, trips 0: never off");
    // Vulkan / GGML_SCHED_PREFETCH=0: nothing to re-arm, off at the first trip as in 2a096afe
    expect(run(LLAMA_LM_AUTO_OFF_TRIPS_DEFAULT, always, false) == 0, "no prefetch, default: off at once");
    expect(run(5, { 0, 0, 7 }, false) == 2, "no prefetch, trips 5: off at the first trip");
    expect(run(0, always, false) == -1, "no prefetch, trips 0: never off");
    // trips 1 reads the cumulative count: a whole copy before any later group keeps it off (identical to 2a096afe)
    {
        llama_lm_auto_off st;
        st.trips_max = 1;
        expect(llama_lm_auto_off_update(st, 0, 0, true) == LLAMA_LM_AUTO_OFF_CLEAN, "trips 1: clean group");
        expect(llama_lm_auto_off_update(st, 1, 1, true) == LLAMA_LM_AUTO_OFF_OFF, "trips 1: one whole copy turns it off");
        expect(llama_lm_auto_off_update(st, 0, 1, true) == LLAMA_LM_AUTO_OFF_OFF, "trips 1: stays off");
        expect(!llama_lm_auto_off_rearm(st, true), "trips 1: no re-arm");
    }
    {
        llama_lm_auto_off st;
        expect(llama_lm_auto_off_rearm(st, true), "default: re-arm");
        expect(!llama_lm_auto_off_rearm(st, false), "LLAMA_MOE_LAYER_MAJOR_PREFETCH_REARM=0: no re-arm");
        expect(llama_lm_auto_off_update(st, 5, 5, true) == LLAMA_LM_AUTO_OFF_TRIP, "default: first transient trip keeps it on");
        expect(st.streak == 1 && st.n_trips == 1, "default: counts the trip");
        expect(llama_lm_auto_off_update(st, 0, 5, true) == LLAMA_LM_AUTO_OFF_CLEAN && st.streak == 0, "default: a clean group resets the streak");
        expect(llama_lm_auto_off_update(st, 3, 8, true) == LLAMA_LM_AUTO_OFF_TRIP && st.n_trips == 2, "default: a later isolated trip too");
    }
    // alternating transient trips never reach a streak of 2
    expect(run(2, { 1, 0, 1, 0, 1, 0, 1, 0 }, true) == -1, "alternating, trips 2: on");
    expect(run(2, { 1, 0, 1, 1, 0 }, true) == 3, "trips 2: off at the second consecutive trip");

    // sweep: transient trips: off exactly at the first index where the last trips_max groups all tripped (trips_max >= 2), never for
    // 0, and for 1 at the first group with any whole copy so far; not transient: off at the first trip unless trips_max is 0
    for (int32_t t = 0; t <= 5; ++t) {
        for (bool transient : { true, false }) {
            for (uint32_t mask = 0; mask < (1u << 10); ++mask) {
                std::vector<int64_t> g;
                for (int i = 0; i < 10; ++i) {
                    g.push_back((mask >> i) & 1u ? 3 : 0);
                }
                int want = -1;
                int streak = 0;
                for (int i = 0; i < 10 && want < 0; ++i) {
                    streak = g[i] > 0 ? streak + 1 : 0;
                    if (t > 0 && streak >= (transient ? t : 1)) {
                        want = i;
                    }
                }
                checks++;
                const int got = run(t, g, transient);
                if (got != want) {
                    fprintf(stderr, "FAIL: sweep trips %d transient %d mask %03x: got %d, want %d\n", t, transient, mask, got, want);
                    fails++;
                }
            }
        }
    }
    printf("test-lm-auto-off: %d checks, %d failures\n", checks, fails);
    return fails == 0 ? 0 : 1;
}
