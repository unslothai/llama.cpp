// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdint>
#include <cstdlib>

// the auto layer-major off rule (llama_context::decode_layer_major). A group whose expert copies were uploaded whole by the copy
// callback (the scheduler did not prefetch them into its staging slots) is a trip. 2a096afe turned layer-major prompts off for good
// on the first trip of the process: meant for a backend the scheduler cannot prefetch on, where every group trips. A trip also
// follows a transient fallback: the scheduler drops its prefetch for good when a graph allocation fails with the staging slots
// allocated (DeepSeek-V4.1 on an RTX 5090: the 2227 MiB of staging slots and the grown compute buffer of the first 16-member group
// did not both fit, "graph allocation failed, host weight prefetch disabled"), and one such early group switched layer-major off
// for the life of a server (d16k 352 tok/s against 510 by default).
//
// Now: a group with whole copies re-arms the scheduler prefetch where only a lack of device memory disabled it (a transient trip),
// and layer-major turns off after trips_max consecutive transient trips (a clean group resets the streak): an isolated fallback is
// forgiven, a repeated one is not (a 16 GB Qwen4 box whose staging slots never fit costs one more group of whole copies than before).
// A trip with nothing to re-arm (no prefetch on that backend, e.g. Vulkan, or GGML_SCHED_PREFETCH=0) still turns it off at once.
// LLAMA_MOE_LAYER_MAJOR_AUTO_OFF_TRIPS: 1 = the rule of 2a096afe exactly (any whole copy so far, for good, no re-arm),
// 0 = never off, default 2. LLAMA_MOE_LAYER_MAJOR_PREFETCH_REARM=0: no re-arm, so every trip turns it off at once.

static const int32_t LLAMA_LM_AUTO_OFF_TRIPS_DEFAULT = 2;

struct llama_lm_auto_off {
    int32_t trips_max = LLAMA_LM_AUTO_OFF_TRIPS_DEFAULT;
    int32_t streak    = 0; // consecutive tripped groups
    int64_t n_trips   = 0; // tripped groups so far
    bool    off       = false;
};

enum llama_lm_auto_off_verdict {
    LLAMA_LM_AUTO_OFF_CLEAN = 0, // every copy of the group was prefetched (or none was needed)
    LLAMA_LM_AUTO_OFF_TRIP  = 1, // whole copies after a transient fallback, layer-major stays on
    LLAMA_LM_AUTO_OFF_OFF   = 2, // layer-major prompts off for good
};

// trips_max from LLAMA_MOE_LAYER_MAJOR_AUTO_OFF_TRIPS (nullptr: the default; negative values read as 0)
static inline int32_t llama_lm_auto_off_trips_max(const char * env) {
    if (env == nullptr || *env == '\0') {
        return LLAMA_LM_AUTO_OFF_TRIPS_DEFAULT;
    }
    const int v = atoi(env);
    return v < 0 ? 0 : (int32_t) v;
}

// re-arm the scheduler prefetch after a tripped group: never with trips_max == 1 (the rule of 2a096afe exactly)
static inline bool llama_lm_auto_off_rearm(const llama_lm_auto_off & st, bool rearm_env) {
    return rearm_env && st.trips_max != 1;
}

// the verdict after a group: n_whole_group whole copies in this group, n_whole_total in the process so far (trips_max == 1 reads
// the cumulative count like 2a096afe did); transient: the scheduler prefetch was re-armed after this group (it was dropped only for
// lack of device memory)
static inline llama_lm_auto_off_verdict llama_lm_auto_off_update(llama_lm_auto_off & st, int64_t n_whole_group, int64_t n_whole_total,
        bool transient) {
    if (st.off) {
        return LLAMA_LM_AUTO_OFF_OFF;
    }
    if (st.trips_max == 1) {
        if (n_whole_group > 0) {
            st.n_trips++;
            st.streak++;
        }
        if (n_whole_total > 0) {
            st.off = true;
            return LLAMA_LM_AUTO_OFF_OFF;
        }
        st.streak = 0;
        return LLAMA_LM_AUTO_OFF_CLEAN;
    }
    if (n_whole_group <= 0) {
        st.streak = 0;
        return LLAMA_LM_AUTO_OFF_CLEAN;
    }
    st.n_trips++;
    st.streak++;
    if (st.trips_max > 0 && (!transient || st.streak >= st.trips_max)) {
        st.off = true;
        return LLAMA_LM_AUTO_OFF_OFF;
    }
    return LLAMA_LM_AUTO_OFF_TRIP;
}
