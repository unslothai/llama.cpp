// SPDX-License-Identifier: AGPL-3.0-only
// system memory budget of the fit's last rung: pure helpers, so the platform arithmetic is testable with injected values
// (tests/test-fit-host-budget.cpp). The platform readers are in fit.cpp (common_fit_host_free) and follow the mlock budget of
// src/llama-mlock-budget.h: Windows = min(available physical, commit left), macOS = free + inactive + purgeable pages
#pragma once

#include <algorithm>
#include <cstdint>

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
