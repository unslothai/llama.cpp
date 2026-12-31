// SPDX-License-Identifier: AGPL-3.0-only
// system memory budget of the fit's last rung: pure helpers, so the platform arithmetic is testable with injected values
// (tests/test-fit-host-budget.cpp). The platform readers are in fit.cpp (common_fit_host_free) and follow the mlock budget of
// src/llama-mlock-budget.h: Windows = min(available physical, commit left), macOS = free + inactive + purgeable pages
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

// the fit keeps at least this much system memory free
static constexpr int64_t COMMON_FIT_HOST_FLOOR = int64_t(1024) * 1024 * 1024;

// Windows: the pages must be both resident and committed, so the smaller of the two
static inline int64_t common_fit_host_avail_windows(uint64_t avail_phys, uint64_t avail_page_file) {
    return int64_t(std::min(avail_phys, avail_page_file));
}

// macOS: pages the kernel can hand out without paging
static inline int64_t common_fit_host_avail_apple(uint64_t free_pages, uint64_t inactive_pages, uint64_t purgeable_pages, uint64_t page_size) {
    return int64_t((free_pages + inactive_pages + purgeable_pages) * page_size);
}

// system memory left after a placement: host_need = KV cache and compute buffers in system memory (+ weights unless mapped),
// uma_used = what the placement puts on devices that share system memory (integrated GPUs: their buffers are system RAM)
static inline int64_t common_fit_host_left(int64_t host_free, int64_t host_need, int64_t uma_used) {
    return host_free - host_need - uma_used;
}

// the part of `used` bytes on an integrated GPU that comes out of system memory. A GPU that reports more memory (dev_total) than the
// host has (host_total) has a BIOS carve-out of at least the difference (Strix Halo with 96 of 128 GB given to the GPU in firmware:
// Windows sees 32 GB), dedicated VRAM the host never sees, which is filled first. Unknown totals (<= 0): all of it, as before
static inline int64_t common_fit_igpu_host_used(int64_t used, int64_t dev_total, int64_t host_total) {
    if (used <= 0) {
        return 0;
    }
    if (dev_total <= 0 || host_total <= 0) {
        return used;
    }
    // only a clear excess counts (the same rule as common_fit_uma_dedicated): max(4 GiB, host_total / 8)
    const int64_t excess    = dev_total - host_total;
    const int64_t dedicated = excess >= std::max<int64_t>(int64_t(4) << 30, host_total / 8) ? excess : 0;
    return used - std::min(used, dedicated);
}

// weights resident in system memory when they are not mapped: the host weights of the placement less the ones read lazily
// (TENSOR_READ_LAZY: read on demand from a mapping whatever --load-mode says, never resident; issue 24597)
static inline int64_t common_fit_host_resident_weights(int64_t host_model, int64_t lazy) {
    return std::max<int64_t>(0, host_model - std::max<int64_t>(0, lazy));
}

// whether the placement keeps the floor free; host_free < 0 means unknown (no check)
static inline bool common_fit_host_fits(int64_t host_free, int64_t host_need, int64_t uma_used) {
    return host_free < 0 || common_fit_host_left(host_free, host_need, uma_used) >= COMMON_FIT_HOST_FLOOR;
}

// weights repacked for the CPU are private copies (buffer type CPU_REPACK), also when the model file is mapped: the system cannot
// drop them like the pages of the file, so a mapped model larger than the RAM runs out of memory. Whether `repacked` bytes of them
// fit next to host_need and to what the devices sharing the RAM hold; if not, a mapped load keeps those weights in the file
static inline bool common_fit_repack_fits(int64_t host_free, int64_t host_need, int64_t shared_used, int64_t repacked) {
    return repacked <= 0 || common_fit_host_fits(host_free, host_need + repacked, shared_used);
}

// integrated GPU with weights mapped in system memory: the mapped weights the GPU does not hold are read from the same RAM its
// buffers take, so the GPU keeps a reserve for their working set: min(25% of those weights, max(4 GiB, 10% of system RAM)).
// override_mib >= 0 (LLAMA_FIT_IGPU_MAPPED_RESERVE_MIB) replaces it, 0 = no reserve
static inline int64_t common_fit_igpu_mapped_reserve(int64_t mapped_cpu, int64_t host_total, int64_t override_mib) {
    if (override_mib >= 0) {
        return override_mib * 1024 * 1024;
    }
    if (mapped_cpu <= 0) {
        return 0;
    }
    const int64_t cap = std::max<int64_t>(int64_t(4) * 1024 * 1024 * 1024, host_total / 10);
    return std::min(mapped_cpu / 4, cap);
}

// a fit that throws while measuring (a context the device cannot create, e.g. a KV cache write it cannot run) leaves the params
// unfitted: loading with them puts every layer on the device and can exhaust it. The reason to refuse that load, or "" to load
// anyway; env = LLAMA_FIT_ERROR_REFUSE (0 restores loading unfitted)
static inline std::string common_fit_error_refusal(const char * what, const char * env) {
    if (env != nullptr && atoi(env) == 0) {
        return "";
    }
    return std::string("the fit could not measure the model with these settings (") + (what ? what : "unknown error") +
        "), and loading it unfitted could exhaust device or system memory. Lower the context size (-c), use fewer parallel "
        "slots, or set the placement by hand with --fit off (LLAMA_FIT_ERROR_REFUSE=0 loads unfitted)";
}

// container (cgroup) memory left to this process, or -1 for no limit / no cgroup files. The kernel reclaims inactive file pages
// (page cache, the model's own mapped pages read once) before it OOM-kills the cgroup, so they count as free the way the kubelet's
// working set does: limit - (usage - inactive_file). reclaimable = false (LLAMA_FIT_HOST_RECLAIMABLE=0) is the plain
// limit - usage of cgroup v2 only. Active file pages are not counted: the weights being used sit there
static inline int64_t common_fit_cgroup_left(int64_t limit, int64_t usage, int64_t inactive_file) {
    if (limit <= 0 || limit >= INT64_MAX/2 || usage < 0) {
        return -1; // "max", the cgroup v1 unlimited value (~2^63 rounded to a page) or unreadable
    }
    const int64_t working_set = usage - std::min(std::max<int64_t>(inactive_file, 0), usage);
    return std::max<int64_t>(0, limit - working_set);
}

// root = the cgroup mount (/sys/fs/cgroup; tests pass a directory of fake files). cgroup v2: memory.max, memory.current and
// inactive_file of memory.stat; cgroup v1: memory/memory.limit_in_bytes, memory/memory.usage_in_bytes and total_inactive_file
static inline int64_t common_fit_cgroup_headroom(const std::string & root, bool reclaimable) {
    auto read_i64 = [](const std::string & path) -> int64_t {
        long long v = -1;
        if (FILE * f = fopen(path.c_str(), "r")) {
            if (fscanf(f, "%lld", &v) != 1) {
                v = -1; // "max": no limit
            }
            fclose(f);
        }
        return v;
    };
    auto read_stat = [](const std::string & path, const char * key) -> int64_t {
        int64_t v = -1;
        if (FILE * f = fopen(path.c_str(), "r")) {
            char line[256];
            const size_t n = strlen(key);
            while (fgets(line, sizeof(line), f) != nullptr) {
                if (strncmp(line, key, n) == 0 && line[n] == ' ') {
                    v = int64_t(strtoll(line + n + 1, nullptr, 10));
                    break;
                }
            }
            fclose(f);
        }
        return v;
    };
    const int64_t v2_max = read_i64(root + "/memory.max");
    const int64_t v2_cur = read_i64(root + "/memory.current");
    if (!reclaimable) {
        return v2_max > 0 && v2_cur >= 0 ? std::max<int64_t>(0, v2_max - v2_cur) : -1;
    }
    if (v2_cur >= 0) {
        return common_fit_cgroup_left(v2_max, v2_cur, read_stat(root + "/memory.stat", "inactive_file"));
    }
    const std::string v1 = root + "/memory";
    int64_t inactive = read_stat(v1 + "/memory.stat", "total_inactive_file");
    if (inactive < 0) {
        inactive = read_stat(v1 + "/memory.stat", "inactive_file");
    }
    return common_fit_cgroup_left(read_i64(v1 + "/memory.limit_in_bytes"), read_i64(v1 + "/memory.usage_in_bytes"), inactive);
}
