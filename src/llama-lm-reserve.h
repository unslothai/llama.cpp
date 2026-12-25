// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// layer-major reserve auto v2: what device memory layer-major prompts keep free, sized from what a group needs instead of
// constants: the grow floor at each grouping decision and the MoE cache reserve at load.
//
// Grow floor. A group that grows the compute buffers had to leave a fixed lm_grow_floor (512 MiB on cards of 15 GiB and more)
// free on top of the growth. On a 24 GB Qwen4-35B-A3B plan that refused groups at about 196 MiB free that fit with the pools'
// lm_pool_reserve, and Studio's 448 MiB reserve to make room cost cache: pp8k 0.960x, d16k 0.963x against the release, 1.016x
// and 1.010x with the floor off. Now the guard fits a group to growth + lm_pool_reserve (what the group needs), and the floor
// is only the headroom of the group's allocations: what stays free after the planned growth, at least lm_pool_reserve and
// at most the floor (llama_lm_grow_headroom). Memory to spare is still kept free while a group grows, none is demanded.
//
// Reserve. Nothing was kept out of the MoE cache unless LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB was set. Now, after load, the
// guard's need of the smallest group it accepts is compared with the measured free memory: when it does not fit, the cache
// keeps need(group the batch allows) - free free, capped; when it fits, nothing is held back. The need is the guard's own,
// so the floor is never counted twice (with a forced floor it is counted once, as the guard does).
//
// LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB=<n> and LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB=<n> (or =auto) force the previous constants,
// each on its own. LLAMA_MOE_LAYER_MAJOR_RESERVE_AUTO=0 restores the previous behaviour of both exactly.

#define LLAMA_LM_RESERVE_AUTO_MARKER "layer-major reserve auto v2"

enum llama_lm_reserve_mode {
    LLAMA_LM_RESERVE_NONE,     // LLAMA_MOE_LAYER_MAJOR_RESERVE_AUTO=0 and no explicit reserve: nothing kept free (previous default)
    LLAMA_LM_RESERVE_EXPLICIT, // LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB=<n> or =auto: the previous fixed or estimated reserve
    LLAMA_LM_RESERVE_MEASURED, // default: sized after load from the measured free memory (llama_lm_reserve_auto)
};

// LLAMA_MOE_LAYER_MAJOR_RESERVE_AUTO: unset, "auto" or nonzero on; "0" off (the kill switch of the floor and the reserve)
static inline bool llama_lm_mem_auto_from_env(const char * mem_auto) {
    return mem_auto == nullptr || strcmp(mem_auto, "auto") == 0 || atoi(mem_auto) != 0;
}

static inline llama_lm_reserve_mode llama_lm_reserve_mode_from_env(const char * reserve_mib, const char * mem_auto) {
    if (reserve_mib != nullptr) {
        return LLAMA_LM_RESERVE_EXPLICIT;
    }
    return llama_lm_mem_auto_from_env(mem_auto) ? LLAMA_LM_RESERVE_MEASURED : LLAMA_LM_RESERVE_NONE;
}

// the grow floor is fitted to each group unless LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB forces it or the kill switch is set
static inline bool llama_lm_floor_adaptive_from_env(const char * floor_mib, const char * mem_auto) {
    return floor_mib == nullptr && llama_lm_mem_auto_from_env(mem_auto);
}

// the guard's need of a group whose compute buffers want `want` bytes while `buf_now` are allocated (decode_layer_major):
// a fixed floor is demanded on top of the growth; an adaptive one is not (the group needs its growth and the pools' reserve)
static inline size_t llama_lm_group_need(size_t want, size_t buf_now, size_t grow_floor, size_t pool_reserve, bool floor_adaptive) {
    const size_t growth = want > buf_now ? want - buf_now : 0;
    if (growth > 0 && grow_floor > pool_reserve && !floor_adaptive) {
        return growth + grow_floor;
    }
    return growth + pool_reserve;
}

// KV lending (LLAMA_KV_LEND): the usual graphs of a lent context hold smaller compute buffers than those of an unlent one, but a group
// with staging slots grows them to about the same size. Counted from the small buffers such a group seemed to fit, and its graph
// allocation failed with the slots allocated (NemoChonk on 24 GB after a growth: 1632 MiB of slots, 1278 -> 1725 MiB of compute
// buffers). It counts from the size at the logical context, so the guard decides as without lending
static inline size_t llama_lm_lent_base(size_t base, size_t compute_log, bool staging) {
    return staging && compute_log > base ? compute_log : base;
}

// the headroom a group's allocations keep free while it runs (ggml_backend_sched_set_alloc_headroom): a fixed floor as is,
// an adaptive one is what stays free after the planned growth, between lm_pool_reserve and the floor
static inline size_t llama_lm_grow_headroom(size_t free_dev, size_t growth, size_t grow_floor, size_t pool_reserve, bool floor_adaptive) {
    if (grow_floor <= pool_reserve) {
        return pool_reserve;
    }
    if (!floor_adaptive) {
        return grow_floor;
    }
    const size_t spare = free_dev > growth ? free_dev - growth : 0;
    return spare < pool_reserve ? pool_reserve : (spare > grow_floor ? grow_floor : spare);
}

struct llama_lm_reserve_in {
    size_t free_dev;      // smallest free memory of the model's GPU devices after load
    size_t buf_now;       // compute buffers allocated now (first reserve)
    size_t base;          // compute buffers of the usual graphs (lm_buf_normal)
    size_t staging;       // prefetch staging slots of a group (depth x the largest host expert tensor)
    size_t per_member;    // extra device memory of each further member (lm_per_member)
    size_t grow_floor;    // lm_grow_floor
    bool   floor_adaptive;// lm_floor_adaptive
    size_t pool_reserve;  // lm_pool_reserve
    int    k_want;        // the largest group the batch allows (lm_ub_max)
    bool   sync_ok;       // sync mode allowed (lm_sync_ok)
    int    k_sync_min;    // smallest sync group (2 with the routed union, else 3)
    size_t cap;           // most that may be kept free
};

struct llama_lm_reserve_out {
    size_t need_min;   // smallest group the guard accepts (a group of 2, or the smallest sync group)
    size_t need_want;  // the group the batch allows
    size_t reserve;    // bytes to keep free (MiB aligned), 0 when grouping already fits or cannot fit within the cap
};

static inline size_t llama_lm_reserve_need(const llama_lm_reserve_in & in, int k, bool pf) {
    const size_t want = in.base + (pf ? in.staging : 0) + (size_t) (k > 1 ? k - 1 : 0)*in.per_member;
    return llama_lm_group_need(want, in.buf_now, in.grow_floor, in.pool_reserve, in.floor_adaptive);
}

static inline llama_lm_reserve_out llama_lm_reserve_auto(const llama_lm_reserve_in & in) {
    llama_lm_reserve_out out = { 0, 0, 0 };
    if (in.k_want < 2) {
        return out;
    }
    // the guard forms a group when a prefetch group of 2 or a sync group of k_sync_min fits (decode_layer_major)
    const int k_sync_min = in.k_sync_min > 2 ? in.k_sync_min : 2;
    const bool sync_min_ok = in.sync_ok && k_sync_min <= in.k_want;
    out.need_min = llama_lm_reserve_need(in, 2, true);
    if (sync_min_ok) {
        const size_t n = llama_lm_reserve_need(in, k_sync_min, false);
        out.need_min = n < out.need_min ? n : out.need_min;
    }
    out.need_want = llama_lm_reserve_need(in, in.k_want, true);
    if (in.sync_ok) {
        const size_t n = llama_lm_reserve_need(in, in.k_want > k_sync_min ? in.k_want : k_sync_min, false);
        out.need_want = n < out.need_want ? n : out.need_want;
    }
    if (out.need_want < out.need_min) {
        out.need_want = out.need_min;
    }
    // grouping already fits: no cache held back
    if (out.need_min <= in.free_dev) {
        return out;
    }
    // even a group of 2 does not fit within the cap: holding cache back would only cost decode
    if (out.need_min - in.free_dev > in.cap) {
        return out;
    }
    size_t r = out.need_want - in.free_dev;
    r = r < in.cap ? r : in.cap;
    const size_t mib = (size_t) 1 << 20;
    r = (r + mib - 1)/mib*mib;
    if (r > in.cap) {
        r = in.cap/mib*mib;
    }
    out.reserve = r;
    return out;
}

// Headroom cap. With memory to spare, the adaptive headroom above kept everything left after the planned growth free, up to
// the floor, while a group runs, so the group's allocations could not grow past its plan without splitting the group. On a
// 24 GB Qwen4-35B-A3B DFlash plan (no Studio reserve) the measured need of a group of 2 was 208 MiB with 1275 MiB free after
// load, and the groups kept 339-467 MiB free (pp8k 0.989x, d16k 0.987x against the release, which kept lm_pool_reserve).
// The headroom is now capped near what the group needs: mult x (growth + lm_pool_reserve), so never below the pools'
// reserve and never above the adaptive headroom. The guard's need is unchanged, so a group that formed before still forms
// (a 32 GB DeepSeek-V4-Flash plan with 310 MiB free and a group of 2 needing 153 MiB keeps grouping).
// LLAMA_MOE_LAYER_MAJOR_GROW_HEADROOM_CAP=<mult>: unset 1, 0 the adaptive headroom above (up to the floor). It applies only
// to the adaptive floor, so LLAMA_MOE_LAYER_MAJOR_RESERVE_AUTO=0 and a forced LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB keep their
// behaviour exactly.
static inline int llama_lm_headroom_cap_from_env(const char * cap) {
    if (cap == nullptr) {
        return 1;
    }
    const int mult = atoi(cap);
    return mult > 0 ? mult : 0;
}

// the adaptive headroom of a group whose planned growth is `growth`, capped at mult x (growth + pool_reserve); mult 0 or a
// fixed floor: as is
static inline size_t llama_lm_grow_headroom_capped(size_t headroom, size_t growth, size_t pool_reserve, bool floor_adaptive, int mult) {
    if (!floor_adaptive || mult <= 0) {
        return headroom;
    }
    const size_t cap = (size_t) mult*(growth + pool_reserve);
    return headroom > cap ? cap : headroom;
}
