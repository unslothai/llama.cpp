// SPDX-License-Identifier: AGPL-3.0-only
// whether a page-lock of the model fits in the memory left: locking more cannot succeed, and with an unlimited
// RLIMIT_MEMLOCK (root, DGX OS) mlock pins pages until the OOM killer ends the process. Pure helpers, so the platform
// arithmetic is testable with injected values (tests/test-mlock-budget.cpp); the readers live in llama-mmap.cpp
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

// lock unless the bytes to lock are more than the memory available; avail == 0 means unknown (keep the lock, as before)
// overcommit: LLAMA_MLOCK_OVERCOMMIT set to a non-zero value, which locks anyway
static inline bool llama_mlock_budget_allows(uint64_t need, uint64_t avail, bool overcommit) {
    return overcommit || avail == 0 || need <= avail;
}

static inline bool llama_mlock_overcommit_env(const char * value) {
    return value != nullptr && atoi(value) != 0;
}

// Linux, one cgroup v2 level: memory.max - memory.current, with the reclaimable page cache (file - shmem, less what is
// already locked: unevictable) counted as free; UINT64_MAX when the level has no limit
static inline uint64_t llama_mlock_cgroup_left(uint64_t max, uint64_t current, uint64_t file, uint64_t shmem, uint64_t unevictable) {
    if (max >= (UINT64_C(1) << 60)) {
        return UINT64_MAX;
    }
    const uint64_t cache = file > shmem ? file - shmem : 0;
    const uint64_t reclaim = cache > unevictable ? cache - unevictable : 0;
    const uint64_t used = current - std::min(current, reclaim);
    return max > used ? max - used : 0;
}

// Windows: the physical memory available, no more than the commit charge left (VirtualLock needs both: the pages must
// be committed and resident in the working set)
static inline uint64_t llama_mlock_avail_windows(uint64_t avail_phys, uint64_t avail_page_file) {
    return std::min(avail_phys, avail_page_file);
}

// macOS: free, inactive and purgeable pages, which the kernel can hand to a wiring request
static inline uint64_t llama_mlock_avail_apple(uint64_t free_pages, uint64_t inactive_pages, uint64_t purgeable_pages, uint64_t page_size) {
    return (free_pages + inactive_pages + purgeable_pages) * page_size;
}

// macOS: what the wire limits still let mlock take. XNU refuses a wire (vm_map_wire_nested) once it would pass
// vm.global_user_wire_limit counting every wired page in the system, or vm.user_wire_limit counting this task's wires
// (also capped by RLIMIT_MEMLOCK, see llama_mlock_rlimit_left). On a 128 GB Mac both are 116.8 GB, below the free +
// inactive + purgeable reading (about 120 GB), so a lock between them would pass the budget and fail in the kernel.
// A limit of 0 is unknown; UINT64_MAX when both are
static inline uint64_t llama_mlock_wire_left_apple(uint64_t global_limit, uint64_t task_limit, uint64_t wired_bytes) {
    uint64_t left = UINT64_MAX;
    if (global_limit != 0) {
        left = global_limit > wired_bytes ? global_limit - wired_bytes : 0;
    }
    if (task_limit != 0) {
        left = std::min(left, task_limit);
    }
    return left;
}

// RLIMIT_MEMLOCK: the bytes a lock can still take, the soft limit less what the process has locked already; UINT64_MAX
// when nothing limits it: RLIM_INFINITY, or exempt (Linux: CAP_IPC_LOCK, which root normally holds, but not as root in a
// container that drops it, where the kernel enforces the limit). Past it mlock fails part way and leaves an arbitrary
// prefix of the model locked
static inline uint64_t llama_mlock_rlimit_left(uint64_t soft, bool infinite, bool exempt, uint64_t locked) {
    if (infinite || exempt) {
        return UINT64_MAX;
    }
    return soft > locked ? soft - locked : 0;
}

// Linux /proc/self/status CapEff: CAP_IPC_LOCK is capability 14
static inline bool llama_mlock_capeff_ipc_lock(uint64_t capeff) {
    return ((capeff >> 14) & 1) != 0;
}

// lock unless this process would lock more than RLIMIT_MEMLOCK leaves; overcommit as in llama_mlock_budget_allows
static inline bool llama_mlock_rlimit_allows(uint64_t lock, uint64_t left, bool overcommit) {
    return overcommit || left == UINT64_MAX || lock <= left;
}
