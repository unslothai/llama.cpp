// SPDX-License-Identifier: AGPL-3.0-only
// layer-major reserve auto v2: the adaptive grow floor and the measured MoE cache reserve of layer-major prompts
// (src/llama-lm-reserve.h)
#include "../src/llama-lm-reserve.h"

#include <cstdio>
#include <cstdlib>

static int fails = 0;

static const size_t MiB = (size_t) 1 << 20;

static void check(const char * what, size_t got, size_t want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: got %zu MiB (%zu bytes), want %zu MiB\n", what, got/MiB, got, want/MiB);
        fails++;
    }
}

// a single-device load: compute buffers at their first-reserve size, so a group grows them by its extra members
static llama_lm_reserve_in load(size_t free_mib, size_t per_member_mib, size_t floor_mib, bool adaptive, int k_want) {
    llama_lm_reserve_in in;
    in.free_dev       = free_mib*MiB;
    in.buf_now        = 2000*MiB;
    in.base           = 2000*MiB;
    in.staging        = 2*1200*MiB; // whole-tensor staging of a large host expert tensor: a prefetch group never fits here
    in.per_member     = per_member_mib*MiB;
    in.grow_floor     = floor_mib*MiB;
    in.floor_adaptive = adaptive;
    in.pool_reserve   = 128*MiB;
    in.k_want         = k_want;
    in.sync_ok        = true;
    in.k_sync_min     = 2;
    in.cap            = 1024*MiB;
    return in;
}

int main() {
    // the guard's need. Fixed floor (forced, or the kill switch): demanded on top of the growth, replacing the pool reserve,
    // never added to it. Adaptive floor: the growth and the pool reserve only.
    check("need, grows, fixed floor 512",    llama_lm_group_need(2025*MiB, 2000*MiB, 512*MiB, 128*MiB, false), 537*MiB);
    check("need, grows, adaptive floor 512", llama_lm_group_need(2025*MiB, 2000*MiB, 512*MiB, 128*MiB, true),  153*MiB);
    check("need, grows, no floor",           llama_lm_group_need(2025*MiB, 2000*MiB,   0,       128*MiB, false), 153*MiB);
    check("need, fits in buffers, fixed",    llama_lm_group_need(1990*MiB, 2000*MiB, 512*MiB, 128*MiB, false), 128*MiB);

    // the headroom a group keeps free while it grows: fixed = the floor; adaptive = what stays free after the growth, clamped
    check("headroom fixed",                  llama_lm_grow_headroom(310*MiB, 75*MiB, 512*MiB, 128*MiB, false), 512*MiB);
    check("headroom adaptive, tight",        llama_lm_grow_headroom(310*MiB, 75*MiB, 512*MiB, 128*MiB, true),  235*MiB);
    check("headroom adaptive, ample",        llama_lm_grow_headroom(4000*MiB, 75*MiB, 512*MiB, 128*MiB, true), 512*MiB);
    check("headroom adaptive, below pool",   llama_lm_grow_headroom(150*MiB, 75*MiB, 512*MiB, 128*MiB, true),  128*MiB);
    check("headroom floor 0 (small card)",   llama_lm_grow_headroom(150*MiB, 75*MiB,   0,       128*MiB, true),  128*MiB);
    check("headroom floor 0, fixed",         llama_lm_grow_headroom(150*MiB, 75*MiB,   0,       128*MiB, false), 128*MiB);

    // (a) DeepSeek-V4.1-Flash UD-IQ1_S, RTX 5090, 310 MiB free after load, 25 MiB growth per member, 512 MiB floor (>= 15 GiB)
    {
        // today (kill switch or a forced floor): a sync group of 2 needs 537 MiB and is refused; the reserve covers the shortfall
        // up to the group of 4 the batch allows: 587 - 310 = 277 MiB
        const llama_lm_reserve_out r = llama_lm_reserve_auto(load(310, 25, 512, false, 4));
        check("dsv4 5090 fixed floor need of 2", r.need_min, 537*MiB);
        check("dsv4 5090 fixed floor need of 4", r.need_want, 587*MiB);
        check("dsv4 5090 fixed floor reserve", r.reserve, 277*MiB);
        // free + reserve covers the group of 4 exactly: the floor is counted once
        check("dsv4 5090 fixed floor free + reserve", 310*MiB + r.reserve, r.need_want);
        // and with a 384 MiB floor (the 409 MiB group of 2 logged on that card): 459 - 310 = 149 MiB
        const llama_lm_reserve_out r2 = llama_lm_reserve_auto(load(310, 25, 384, false, 4));
        check("dsv4 5090 floor 384 need of 2", r2.need_min, 409*MiB);
        check("dsv4 5090 floor 384 reserve", r2.reserve, 149*MiB);
    }
    {
        // adaptive floor (default): a group of 4 needs 75 + 128 MiB, fits in 310: no cache held back, groups form, and the
        // group keeps the 235 MiB left after its growth free
        const llama_lm_reserve_out r = llama_lm_reserve_auto(load(310, 25, 512, true, 4));
        check("dsv4 5090 adaptive need of 2", r.need_min, 153*MiB);
        check("dsv4 5090 adaptive need of 4", r.need_want, 203*MiB);
        check("dsv4 5090 adaptive reserve", r.reserve, 0);
        check("dsv4 5090 adaptive headroom", llama_lm_grow_headroom(310*MiB, r.need_want - 128*MiB, 512*MiB, 128*MiB, true), 235*MiB);
    }
    {
        // adaptive floor, but less free than even growth + pools: the shortfall is reserved (group of 4: 203 - 100 = 103 MiB)
        const llama_lm_reserve_out r = llama_lm_reserve_auto(load(100, 25, 512, true, 4));
        check("adaptive short need of 2", r.need_min, 153*MiB);
        check("adaptive short reserve", r.reserve, 103*MiB);
    }
    // (b) Qwen4-35B-A3B UD-Q4_K_XL, RTX 4090 (24 GB: 512 MiB floor), 196 MiB free, 10 MiB growth per member
    {
        // today: the fixed floor refuses a group of 2 (522 MiB), which made Studio set 448 MiB; the old rule would reserve 542 - 196 = 346
        const llama_lm_reserve_out r = llama_lm_reserve_auto(load(196, 10, 512, false, 4));
        check("qwen4 4090 fixed floor need of 2", r.need_min, 522*MiB);
        check("qwen4 4090 fixed floor reserve", r.reserve, 346*MiB);
    }
    {
        // adaptive floor: a group of 2 needs 138 MiB, of 4 158 MiB, both fit in 196: nothing held back, the cache keeps it all
        const llama_lm_reserve_out r = llama_lm_reserve_auto(load(196, 10, 512, true, 4));
        check("qwen4 4090 adaptive need of 2", r.need_min, 138*MiB);
        check("qwen4 4090 adaptive need of 4", r.need_want, 158*MiB);
        check("qwen4 4090 adaptive reserve", r.reserve, 0);
        check("qwen4 4090 adaptive headroom", llama_lm_grow_headroom(196*MiB, 30*MiB, 512*MiB, 128*MiB, true), 166*MiB);
        // a deeper group whose learned growth is 60 MiB per member: 2 members need 188 MiB and fit in 196 (the fixed floor: 572)
        check("qwen4 4090 adaptive deep need of 2", llama_lm_group_need(2060*MiB, 2000*MiB, 512*MiB, 128*MiB, true), 188*MiB);
        check("qwen4 4090 fixed deep need of 2", llama_lm_group_need(2060*MiB, 2000*MiB, 512*MiB, 128*MiB, false), 572*MiB);
    }
    // (c) DeepSeek-V4.1-Flash UD-IQ1_S, RTX 3090 24 GB, Studio Auto: the r13g fit leaves 1562 MiB free, the release 829. A group
    // fits at either, fixed floor or adaptive, so neither the floor nor the reserve holds that memory: nothing is reserved and
    // the free memory after load is the fit's
    check("dsv4 3090 cand plan adaptive", llama_lm_reserve_auto(load(1562, 25, 512, true, 4)).reserve, 0);
    check("dsv4 3090 cand plan fixed",    llama_lm_reserve_auto(load(1562, 25, 512, false, 4)).reserve, 0);
    check("dsv4 3090 base plan adaptive", llama_lm_reserve_auto(load(829, 25, 512, true, 4)).reserve, 0);
    check("dsv4 3090 base plan fixed",    llama_lm_reserve_auto(load(829, 25, 512, false, 4)).reserve, 0);
    // and at the release's 829 MiB the adaptive floor keeps the full 512 MiB headroom while a group of 4 grows (829 - 75 > 512)
    check("dsv4 3090 base plan headroom", llama_lm_grow_headroom(829*MiB, 75*MiB, 512*MiB, 128*MiB, true), 512*MiB);
    // a small card (below 15 GiB, floor 0): adaptive and fixed agree
    check("small card adaptive", llama_lm_reserve_auto(load(196, 10, 0, true, 4)).reserve, 0);
    check("small card fixed", llama_lm_reserve_auto(load(196, 10, 0, false, 4)).reserve, 0);
    // plenty free: nothing
    check("fits", llama_lm_reserve_auto(load(4000, 25, 512, false, 4)).reserve, 0);
    // a group of 2 fits but the group of 4 does not: no cache held back (the guard forms a smaller group)
    check("group of 2 fits", llama_lm_reserve_auto(load(540, 25, 512, false, 4)).reserve, 0);
    // even a group of 2 needs more than the cap: holding cache back would only cost decode
    {
        llama_lm_reserve_in in = load(310, 25, 512, false, 4);
        in.cap = 200*MiB;
        check("beyond cap", llama_lm_reserve_auto(in).reserve, 0);
        // a group of 2 fits within the cap, the group of 4 does not: capped
        in.cap = 250*MiB;
        check("capped", llama_lm_reserve_auto(in).reserve, 250*MiB);
    }
    // no sync mode: only a prefetch group (with its staging slots) counts
    {
        llama_lm_reserve_in in = load(310, 25, 512, false, 4);
        in.sync_ok = false;
        const llama_lm_reserve_out r = llama_lm_reserve_auto(in);
        check("no sync need", r.need_min, (2400 + 25 + 512)*MiB);
        check("no sync reserve", r.reserve, 0);
    }
    // one ubatch per batch: no group at all
    check("k_want 1", llama_lm_reserve_auto(load(10, 25, 512, true, 1)).reserve, 0);

    // env: explicit LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB (a number or auto) and LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB force their
    // constants, each on its own; LLAMA_MOE_LAYER_MAJOR_RESERVE_AUTO=0 restores the previous behaviour of both
    check("reserve unset",            llama_lm_reserve_mode_from_env(nullptr, nullptr), LLAMA_LM_RESERVE_MEASURED);
    check("reserve auto=1",           llama_lm_reserve_mode_from_env(nullptr, "1"),     LLAMA_LM_RESERVE_MEASURED);
    check("reserve kill switch",      llama_lm_reserve_mode_from_env(nullptr, "0"),     LLAMA_LM_RESERVE_NONE);
    check("reserve explicit 448",     llama_lm_reserve_mode_from_env("448", nullptr),   LLAMA_LM_RESERVE_EXPLICIT);
    check("reserve explicit 0",       llama_lm_reserve_mode_from_env("0", nullptr),     LLAMA_LM_RESERVE_EXPLICIT);
    check("reserve explicit auto",    llama_lm_reserve_mode_from_env("auto", nullptr),  LLAMA_LM_RESERVE_EXPLICIT);
    check("reserve explicit + kill",  llama_lm_reserve_mode_from_env("448", "0"),       LLAMA_LM_RESERVE_EXPLICIT);
    check("floor unset",              llama_lm_floor_adaptive_from_env(nullptr, nullptr), 1);
    check("floor auto=1",             llama_lm_floor_adaptive_from_env(nullptr, "1"),     1);
    check("floor kill switch",        llama_lm_floor_adaptive_from_env(nullptr, "0"),     0);
    check("floor explicit 512",       llama_lm_floor_adaptive_from_env("512", nullptr),   0);
    check("floor explicit 0",         llama_lm_floor_adaptive_from_env("0", nullptr),     0);
    // Studio's 448 MiB reserve kept: the reserve is forced, the floor still adapts
    check("studio 448: reserve",      llama_lm_reserve_mode_from_env("448", nullptr),     LLAMA_LM_RESERVE_EXPLICIT);
    check("studio 448: floor",        llama_lm_floor_adaptive_from_env(nullptr, nullptr), 1);

    if (fails == 0) {
        printf("test-lm-reserve: OK (" LLAMA_LM_RESERVE_AUTO_MARKER ")\n");
    }
    return fails == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
