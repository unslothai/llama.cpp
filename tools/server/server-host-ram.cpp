// SPDX-License-Identifier: AGPL-3.0-only
#include "server-host-ram.h"

#include "server-common.h"

#include "../../src/llama-ext.h" // staging API: llama_moe_cache_available_memory, llama_moe_cache_locked_file_bytes

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>

#if defined(_WIN32)
#   define WIN32_LEAN_AND_MEAN
#   ifndef NOMINMAX
#       define NOMINMAX
#   endif
#   include <windows.h>
#   include <psapi.h>
#elif defined(__APPLE__) && defined(__MACH__)
#   include <mach/mach.h>
#   include <sys/sysctl.h>
#endif

#if defined(_WIN32)
// file pages in the working set of this process: Windows does not count them as available but takes them back when RAM runs short
static int64_t server_host_ram_file_pages() {
    // PROCESS_MEMORY_COUNTERS_EX2, older SDKs do not have it
    struct counters_ex2 {
        PROCESS_MEMORY_COUNTERS_EX ex;
        SIZE_T  private_working_set;
        ULONG64 shared_commit;
    } pmc = {};
    if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *) &pmc, sizeof(pmc))) {
        return std::max<int64_t>(0, (int64_t) pmc.ex.WorkingSetSize - (int64_t) pmc.private_working_set);
    }
    // before Windows 10 22H2: the private commit is at least the private part of the working set, so this is a lower bound
    if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *) &pmc.ex, sizeof(pmc.ex))) {
        return std::max<int64_t>(0, (int64_t) pmc.ex.WorkingSetSize - (int64_t) pmc.ex.PrivateUsage);
    }
    return 0;
}
#endif

int64_t server_host_ram_room_mac(int guard, int level, int64_t ready) {
    if (level >= (guard > 0 ? 2 : 4)) {
        return 0;
    }
    return guard > 1 ? ready : -1;
}

int64_t server_host_ram_room() {
#if defined(__APPLE__) && defined(__MACH__)
    int    level = 0; // 1 normal, 2 warning, 4 critical
    size_t len   = sizeof(level);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &len, nullptr, 0) != 0) {
        return -1;
    }
    static const int guard = [] {
        const char * env = getenv("LLAMA_SERVER_RAM_GUARD_MAC");
        return env == nullptr ? 0 : atoi(env);
    }();
    int64_t ready = -1;
    if (guard > 1) {
        static const mach_port_t host = mach_host_self();
        vm_statistics64_data_t vm = {};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        vm_size_t page = 0;
        if (host_page_size(host, &page) == KERN_SUCCESS &&
            host_statistics64(host, HOST_VM_INFO64, (host_info64_t) &vm, &count) == KERN_SUCCESS) {
            // read ahead pages are free pages and file pages at the same time
            const int64_t files = std::max<int64_t>(0, (int64_t) vm.external_page_count - (int64_t) vm.speculative_count);
            ready = ((int64_t) vm.free_count + files + (int64_t) vm.purgeable_count)*(int64_t) page;
        }
    }
    return server_host_ram_room_mac(guard, level, ready);
#else
    const uint64_t avail = llama_moe_cache_available_memory();
    if (avail == 0) {
        return -1;
    }
    const int64_t locked = (int64_t) llama_moe_cache_locked_file_bytes();
#   if defined(_WIN32)
    return (int64_t) avail + std::max<int64_t>(0, server_host_ram_file_pages() - locked);
#   else
    return std::max<int64_t>(0, (int64_t) avail - locked);
#   endif
#endif
}

// Windows: commit charge that is left, an allocation fails without it however much RAM is free. -1 elsewhere
static int64_t server_host_commit_left() {
#if defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        return (int64_t) status.ullAvailPageFile;
    }
#endif
    return -1;
}

int64_t (*server_host_commit_left_fn)() = server_host_commit_left;
int64_t (*server_host_drive_room_fn)(const char * drives) = server_host_drive_room;

int64_t server_host_drive_room(const char * drives) {
    int64_t res = 0;
    const std::string all = drives;
    for (size_t beg = 0; beg < all.size(); ) {
        const size_t end   = std::min(all.find(';', beg), all.size());
        const auto   entry = all.substr(beg, end - beg);
        beg = end + 1;
        if (entry.empty()) {
            continue;
        }
        const size_t eq = entry.rfind('=');
        if (eq == 0 || eq == std::string::npos || eq + 1 == entry.size() || eq + 12 < entry.size() ||
                entry.find_first_not_of("0123456789", eq + 1) != std::string::npos) {
            return -1;
        }
        std::error_code ec;
        const auto space = std::filesystem::space(std::filesystem::u8path(entry.substr(0, eq)), ec);
        if (!ec && space.available <= (uintmax_t) INT64_MAX) {
            res += std::max<int64_t>(0, (int64_t) space.available - atoll(entry.c_str() + eq + 1)*1024*1024);
        }
    }
    return res;
}

// commit that is still left when Windows makes the page file larger: a tenth of the limit before Windows 11 24H2 (measured on Server 2022,
// https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/introduction-to-the-page-file), about 256 MiB since (Server 2025)
static int64_t server_host_pagefile_ahead() {
    static const int64_t set = [] {
        const char * env = getenv("LLAMA_SERVER_PAGEFILE_AHEAD_MIB");
        return env == nullptr || *env == '\0' ? (int64_t) -1 : std::max<int64_t>(0, atoll(env))*1024*1024;
    }();
    if (set >= 0) {
        return set;
    }
    int64_t limit = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        limit = (int64_t) status.ullTotalPageFile; // the limit of the commit charge, not the page file
    }
#endif
    return std::max<int64_t>(INT64_C(1024)*1024*1024, limit/10);
}

int64_t server_host_drive_missing(size_t need) {
    static const std::string drives = [] {
        const char * env   = getenv("LLAMA_SERVER_PAGEFILE_DRIVES");
        const char * guard = getenv("LLAMA_SERVER_RAM_GUARD");
        return env == nullptr || (guard != nullptr && atoi(guard) == 0) ? std::string() : std::string(env);
    }();
    if (drives.empty() || need == 0) {
        return 0;
    }
    const int64_t commit = server_host_commit_left_fn();
    if (commit < 0) {
        return 0;
    }
    const int64_t grow = (int64_t) need + server_host_pagefile_ahead() - commit;
    if (grow <= 0) {
        return 0;
    }
    const int64_t room = server_host_drive_room_fn(drives.c_str());
    if (room < 0) {
        static const bool told = [] {
            SRV_WRN("LLAMA_SERVER_PAGEFILE_DRIVES is not in the form C:\\=20480;D:\\=10240: %s\n", "no drive is looked at");
            return true;
        }();
        (void) told;
        return 0;
    }
    return std::min<int64_t>(need, std::max<int64_t>(0, grow - room));
}

int64_t (*server_host_ram_room_fn)() = server_host_ram_room;
int64_t server_host_ram_margin = -1;

static int64_t server_host_ram_default_margin() {
    if (const char * env = getenv("LLAMA_SERVER_RAM_MARGIN_MIB"); env != nullptr && *env != '\0') {
        return std::max<int64_t>(0, atoll(env))*1024*1024;
    }
    const int64_t total = server_get_host_memory().total;
    const int64_t most  = INT64_C(1536)*1024*1024;
    return total > 0 ? std::min(most, total/8) : most;
}

int64_t server_host_ram_missing(size_t need, int64_t margin_max) {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_SERVER_RAM_GUARD");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled) {
        return 0;
    }
    const int64_t room = server_host_ram_room_fn();
    if (room < 0) {
        return 0;
    }
    static const int64_t margin_default = server_host_ram_default_margin();
    int64_t margin = server_host_ram_margin >= 0 ? server_host_ram_margin : margin_default;
    if (margin_max >= 0) {
        margin = std::min(margin, margin_max);
    }
    int64_t missing = std::max<int64_t>(0, (int64_t) need + margin - room);
    if (const int64_t commit = server_host_commit_left(); commit >= 0) {
        // only a small reserve: a page file that Windows manages grows long before this
        missing = std::max<int64_t>(missing, (int64_t) need + INT64_C(256)*1024*1024 - commit);
    }
    return missing;
}
