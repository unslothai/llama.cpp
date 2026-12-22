// SPDX-License-Identifier: AGPL-3.0-only
// the mlock budget (src/llama-mlock-budget.h): a lock larger than the memory left loads pageable instead of locking into
// an OOM kill; each platform reader's arithmetic with injected values
#include "../src/llama-mlock-budget.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

static int fails = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        fails++;
    }
}

int main() {
    const uint64_t MiB = UINT64_C(1) << 20;
    const uint64_t GiB = UINT64_C(1) << 30;

    // a DGX Spark (128 GB, 113 GB available) locking the 157 GB of non-lazy weights of a 280 GB GGUF
    check(!llama_mlock_budget_allows(157 * GiB, 113 * GiB, false), "a lock larger than the memory left is refused");
    check(llama_mlock_budget_allows(157 * GiB, 113 * GiB, true), "LLAMA_MLOCK_OVERCOMMIT=1 locks anyway");
    check(llama_mlock_budget_allows(60 * GiB, 113 * GiB, false), "a lock that fits is kept");
    check(llama_mlock_budget_allows(113 * GiB, 113 * GiB, false), "exactly the memory left is kept");
    check(llama_mlock_budget_allows(157 * GiB, 0, false), "unknown memory keeps the lock, as before");

    check(!llama_mlock_overcommit_env(nullptr), "unset: no overcommit");
    check(!llama_mlock_overcommit_env("0"), "0: no overcommit");
    check(llama_mlock_overcommit_env("1"), "1: overcommit");

    // cgroup v2: 400 MiB limit, 100 MiB charged of which 60 MiB is page cache (10 MiB shmem, 20 MiB already locked)
    check(llama_mlock_cgroup_left(400 * MiB, 100 * MiB, 60 * MiB, 10 * MiB, 20 * MiB) == 400 * MiB - 70 * MiB,
          "cgroup: reclaimable page cache counts as free, shmem and locked pages do not");
    check(llama_mlock_cgroup_left(UINT64_MAX, 100 * MiB, 0, 0, 0) == UINT64_MAX, "cgroup: no limit (max)");
    check(llama_mlock_cgroup_left(400 * MiB, 500 * MiB, 0, 0, 0) == 0, "cgroup: over the limit, never below zero");
    check(llama_mlock_cgroup_left(400 * MiB, 10 * MiB, 50 * MiB, 0, 0) == 400 * MiB, "cgroup: cache larger than the charge");

    // Windows: an RTX Spark with 64 GB visible, 50 GB available, 30 GB of commit charge left
    check(llama_mlock_avail_windows(50 * GiB, 30 * GiB) == 30 * GiB, "windows: the commit charge left bounds the lock");
    check(llama_mlock_avail_windows(50 * GiB, 80 * GiB) == 50 * GiB, "windows: the physical memory available bounds the lock");

    // macOS: 16 KiB pages, 1 M free + 2 M inactive + 0.5 M purgeable pages = 56 GiB
    check(llama_mlock_avail_apple(1 << 20, 2 << 20, 1 << 19, 16384) == 56 * GiB, "macOS: free + inactive + purgeable pages");
    check(!llama_mlock_budget_allows(100 * GiB, llama_mlock_avail_apple(1 << 20, 2 << 20, 1 << 19, 16384), false),
          "macOS: a 100 GiB wire on 56 GiB available is refused");

    // macOS wire limits, from a 128 GB M5 Max: vm.global_user_wire_limit = vm.user_wire_limit = 116823110451, 197251
    // wired 16 KiB pages, free + inactive + purgeable = 120222 MiB
    {
        const uint64_t lim   = UINT64_C(116823110451);
        const uint64_t wired = UINT64_C(197251) * 16384;
        const uint64_t avail = 120222 * MiB;
        const uint64_t left  = llama_mlock_wire_left_apple(lim, lim, wired);
        check(left == lim - wired, "macOS wire: the global limit less every wired page");
        check(std::min(left, avail) == left, "macOS wire: the wire limit is below the free-page reading on this Mac");
        check(llama_mlock_budget_allows(UINT64_C(117000000000), avail, false) &&
              !llama_mlock_budget_allows(UINT64_C(117000000000), std::min(left, avail), false),
              "macOS wire: a 117 GB lock passed the free-page reading alone and is refused under the wire limit");
        check(llama_mlock_budget_allows(100 * GiB, std::min(left, avail), false), "macOS wire: a 100 GiB lock is kept");
        check(llama_mlock_wire_left_apple(lim, 64 * GiB, wired) == 64 * GiB, "macOS wire: a lower per-task limit wins");
        check(llama_mlock_wire_left_apple(lim, 0, lim + 1) == 0, "macOS wire: past the global limit, never below zero");
        check(llama_mlock_wire_left_apple(0, 0, wired) == UINT64_MAX, "macOS wire: unknown limits leave the reading alone");
        check(llama_mlock_wire_left_apple(0, lim, wired) == lim, "macOS wire: only the per-task limit known");
    }

    // RLIMIT_MEMLOCK: the AMD Strix Halo runner (16 GiB soft limit, no CAP_IPC_LOCK) locking 100 GiB of host weights
    const uint64_t left16 = llama_mlock_rlimit_left(16 * GiB, false, false, 0);
    check(left16 == 16 * GiB, "rlimit: the soft limit, nothing locked yet");
    check(llama_mlock_rlimit_left(16 * GiB, false, false, 6 * GiB) == 10 * GiB, "rlimit: less what the process locked already");
    check(llama_mlock_rlimit_left(16 * GiB, false, false, 20 * GiB) == 0, "rlimit: past the limit, never below zero");
    check(llama_mlock_rlimit_left(16 * GiB, true, false, 0) == UINT64_MAX, "rlimit: RLIM_INFINITY does not limit");
    check(llama_mlock_rlimit_left(16 * GiB, false, true, 0) == UINT64_MAX, "rlimit: CAP_IPC_LOCK does not limit");
    check(!llama_mlock_rlimit_allows(100 * GiB, left16, false), "rlimit: a lock larger than the limit is refused");
    check(llama_mlock_rlimit_allows(100 * GiB, left16, true), "rlimit: LLAMA_MLOCK_OVERCOMMIT=1 locks up to the limit anyway");
    check(llama_mlock_rlimit_allows(8 * GiB, left16, false), "rlimit: a lock under the limit is kept");
    check(llama_mlock_rlimit_allows(16 * GiB, left16, false), "rlimit: exactly the limit is kept");
    check(llama_mlock_rlimit_allows(100 * GiB, UINT64_MAX, false), "rlimit: no limit keeps the lock");
    check(!llama_mlock_rlimit_allows(1, 0, false), "rlimit: a zero limit (ulimit -l 0) refuses any lock");

    // CapEff of root (all 41 capabilities) and of root in a default docker container (no CAP_IPC_LOCK)
    check(llama_mlock_capeff_ipc_lock(UINT64_C(0x000001ffffffffff)), "capeff: root holds CAP_IPC_LOCK");
    check(!llama_mlock_capeff_ipc_lock(UINT64_C(0x00000000a80425fb)), "capeff: docker's default set has no CAP_IPC_LOCK");
    check(llama_mlock_capeff_ipc_lock(UINT64_C(0x00000000a80465fb)), "capeff: docker --cap-add IPC_LOCK");

    if (fails == 0) {
        printf("test-mlock-budget: OK\n");
    }
    return fails == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
