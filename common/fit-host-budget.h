// SPDX-License-Identifier: AGPL-3.0-only
// system memory budget of the fit's last rung: pure helpers, so the platform arithmetic is testable with injected values
// (tests/test-fit-host-budget.cpp). The platform readers are in fit.cpp (common_fit_host_free) and follow the mlock budget of
// src/llama-mlock-budget.h: Windows = min(available physical, commit left), macOS = free + inactive + purgeable pages
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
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

// whether the placement keeps the floor free; host_free < 0 means unknown (no check)
static inline bool common_fit_host_fits(int64_t host_free, int64_t host_need, int64_t uma_used) {
    return host_free < 0 || common_fit_host_left(host_free, host_need, uma_used) >= COMMON_FIT_HOST_FLOOR;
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
