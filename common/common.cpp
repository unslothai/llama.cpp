// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include "build-info.h"
#include "common.h"

#include "../src/llama-ext.h"

#include <cstdlib>
#include <type_traits>

#include "fit.h"
#include "log.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#include "unicode.h"

#include <algorithm>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <chrono>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <new>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__APPLE__) && defined(__MACH__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <locale>
#include <windows.h>
#include <string.h>
#include <fcntl.h>
#include <io.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <atomic>
#include <cstdint>
#include <condition_variable>
#include <mutex>
#include <unordered_map>
#endif

#if !defined(_WIN32)
#include <sys/types.h>
#include <pwd.h>
#endif

#if defined(_AIX)
#include <sys/systemcfg.h>
#endif

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

common_time_meas::common_time_meas(int64_t & t_acc, bool disable) : t_start_us(disable ? -1 : ggml_time_us()), t_acc(t_acc) {}

common_time_meas::~common_time_meas() {
    if (t_start_us >= 0) {
        t_acc += ggml_time_us() - t_start_us;
    }
}

//
// CPU utils
//

#if defined(__linux__)
// The mask of the logical CPUs that share a core with this one, empty if unknown.
static std::string cpu_thread_siblings(const std::string & root, int cpu) {
    std::ifstream f(root + "/cpu" + std::to_string(cpu) + "/topology/thread_siblings");
    std::string line;
    std::getline(f, line);
    return line;
}

int32_t common_cpu_count_performance_cores(const std::string & root, const std::vector<int> & cpus, const std::function<int(int)> & is_efficiency) {
    std::unordered_set<std::string> cores;
    for (const int cpu : cpus) {
        const std::string siblings = cpu_thread_siblings(root, cpu);
        if (siblings.empty()) {
            return -1;
        }
        if (cores.count(siblings)) {
            continue; // hyperthreading isn't useful for linear algebra
        }
        const int efficiency = is_efficiency(cpu);
        if (efficiency < 0) {
            return -1;
        }
        if (efficiency == 0) { // efficiency cores harm lockstep threading
            cores.insert(siblings);
        }
    }
    return (int32_t) cores.size();
}
#endif

int32_t common_cpu_get_num_physical_cores() {
#if defined(_AIX)
    int32_t logical_cpus = _system_configuration.ncpus;
    int32_t smt_threads = _system_configuration.smt_threads;
    if (smt_threads > 0) {
        return static_cast<int32_t>(logical_cpus / smt_threads);
    }
    if (logical_cpus > 0) {
        return static_cast<int32_t>(logical_cpus);
    }
#elif defined(__linux__)
    // enumerate the set of thread siblings, num entries is num cores
    std::unordered_set<std::string> siblings;
    for (uint32_t cpu=0; cpu < UINT32_MAX; ++cpu) {
        std::ifstream thread_siblings("/sys/devices/system/cpu/cpu"
            + std::to_string(cpu) + "/topology/thread_siblings");
        if (!thread_siblings.is_open()) {
            break; // no more cpus
        }
        std::string line;
        if (std::getline(thread_siblings, line)) {
            siblings.insert(line);
        }
    }
    if (!siblings.empty()) {
        return static_cast<int32_t>(siblings.size());
    }
#elif defined(__APPLE__) && defined(__MACH__)
    int32_t num_physical_cores;
    size_t len = sizeof(num_physical_cores);
    int result = sysctlbyname("hw.perflevel0.physicalcpu", &num_physical_cores, &len, NULL, 0);
    if (result == 0) {
        return num_physical_cores;
    }
    result = sysctlbyname("hw.physicalcpu", &num_physical_cores, &len, NULL, 0);
    if (result == 0) {
        return num_physical_cores;
    }
#elif defined(_WIN32) && (_WIN32_WINNT >= 0x0601) && !defined(__MINGW64__) // windows 7 and later
    // TODO: windows + arm64 + mingw64
    unsigned int n_threads_win = std::thread::hardware_concurrency();
    unsigned int default_threads = n_threads_win > 0 ? (n_threads_win <= 4 ? n_threads_win : n_threads_win / 2) : 4;

    DWORD buffer_size = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &buffer_size)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
            return default_threads;
        }
    }

    std::vector<char> buffer(buffer_size);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &buffer_size)) {
        return default_threads;
    }

    int32_t num_physical_cores = 0;
    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
    while (buffer_size > 0) {
        if (info->Relationship == RelationProcessorCore) {
            num_physical_cores += info->Processor.GroupCount;
        }
        buffer_size -= info->Size;
        info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(reinterpret_cast<char*>(info) + info->Size);
    }

    return num_physical_cores > 0 ? num_physical_cores : default_threads;
#endif
    unsigned int n_threads = std::thread::hardware_concurrency();
    return n_threads > 0 ? (n_threads <= 4 ? n_threads : n_threads / 2) : 4;
}

#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
#include <pthread.h>

static void cpuid(unsigned leaf, unsigned subleaf,
                  unsigned *eax, unsigned *ebx, unsigned *ecx, unsigned *edx) {
    __asm__("movq\t%%rbx,%%rsi\n\t"
            "cpuid\n\t"
            "xchgq\t%%rbx,%%rsi"
            : "=a"(*eax), "=S"(*ebx), "=c"(*ecx), "=d"(*edx)
            : "0"(leaf), "2"(subleaf));
}

static int pin_cpu(int cpu) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    return pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
}

static bool is_hybrid_cpu(void) {
    unsigned eax, ebx, ecx, edx;
    cpuid(7, 0, &eax, &ebx, &ecx, &edx);
    return !!(edx & (1u << 15));
}

static bool is_running_on_efficiency_core(void) {
    unsigned eax, ebx, ecx, edx;
    cpuid(0x1a, 0, &eax, &ebx, &ecx, &edx);
    int intel_atom = 0x20;
    int core_type = (eax & 0xff000000u) >> 24;
    return core_type == intel_atom;
}

// Without a topology in sysfs: takes every performance core for two logical CPUs with numbers next to each other.
static int cpu_count_math_cpus(int n_cpu) {
    int result = 0;
    for (int cpu = 0; cpu < n_cpu; ++cpu) {
        if (pin_cpu(cpu)) {
            return -1;
        }
        if (is_running_on_efficiency_core()) {
            continue; // efficiency cores harm lockstep threading
        }
        ++cpu; // hyperthreading isn't useful for linear algebra
        ++result;
    }
    return result;
}

#endif // __x86_64__ && __linux__

static int32_t common_cpu_get_num_math_uncapped() {
#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
    int n_cpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_cpu < 1) {
        return common_cpu_get_num_physical_cores();
    }
    if (is_hybrid_cpu()) {
        cpu_set_t affinity;
        if (!pthread_getaffinity_np(pthread_self(), sizeof(affinity), &affinity)) {
            // Performance cores without hyper-threading (Core Ultra 200) were counted by halves; LLAMA_CPU_HYBRID_TOPOLOGY=0: as before.
            const char * env = getenv("LLAMA_CPU_HYBRID_TOPOLOGY");
            int result = -1;
            if (env == nullptr || atoi(env) != 0) {
                std::vector<int> cpus;
                for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
                    if (CPU_ISSET(cpu, &affinity)) {
                        cpus.push_back(cpu);
                    }
                }
                result = common_cpu_count_performance_cores("/sys/devices/system/cpu", cpus, [](int cpu) {
                    return pin_cpu(cpu) ? -1 : (int) is_running_on_efficiency_core();
                });
            }
            if (result < 0) {
                result = cpu_count_math_cpus(n_cpu);
            }
            pthread_setaffinity_np(pthread_self(), sizeof(affinity), &affinity);
            if (result > 0) {
                return result;
            }
        }
    }
#elif defined(__riscv) && defined(__linux__)
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    int32_t n_a100 = 0;
    while (std::getline(cpuinfo, line)) {
        std::istringstream fields(line);
        std::string key;
        std::string separator;
        uint64_t marchid;
        if (fields >> key >> separator >> std::hex >> marchid &&
            key == "marchid" && separator == ":" && marchid == UINT64_C(0x8000000041000002)) {
            ++n_a100;
        }
    }
    if (n_a100 > 0) {
        return n_a100;
    }
#elif defined(__powerpc64__) || defined(__powerpc__)
    int32_t smt_factor = 1;
    int phy_cpus = common_cpu_get_num_physical_cores();
    int logical_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (phy_cpus > 0 && logical_cpus > phy_cpus) {
        smt_factor = logical_cpus / phy_cpus;
    }
    return phy_cpus * std::min(smt_factor, 2);
#endif
    return common_cpu_get_num_physical_cores();
}

#if defined(__linux__)
#include <sched.h>
#include <cstdlib>

// CPUs allowed by the tightest cgroup CPU quota on the path from this process's cgroup up to its mount root, rounded down
// (a partly paid thread is the one CFS throttles); 0 = no quota. Mounts come from mountinfo: v1 "cpu" may be mounted only as
// "cpu,cpuacct", and a mount may expose a subtree of the hierarchy.
static int32_t common_cgroup_quota_cpus() {
    std::vector<std::pair<std::string, std::string>> mounts[2]; // (root, mount point); [0] = v1 cpu, [1] = v2
    std::ifstream mi("/proc/self/mountinfo");
    std::string line;
    while (std::getline(mi, line)) {
        std::istringstream ss(line);
        std::vector<std::string> t;
        for (std::string w; ss >> w;) {
            t.push_back(w);
        }
        const auto sep = std::find(t.begin(), t.end(), "-");
        if (t.size() < 5 || t.end() - sep < 4) {
            continue;
        }
        const std::string & fs = sep[1];
        const int v = fs == "cgroup2" ? 1 : fs == "cgroup" && ("," + sep[3] + ",").find(",cpu,") != std::string::npos ? 0 : -1;
        if (v >= 0) {
            mounts[v].emplace_back(t[3], t[4]);
        }
    }
    int32_t res = 0;
    std::ifstream f("/proc/self/cgroup");
    while (std::getline(f, line)) {
        const size_t a = line.find(':');
        const size_t b = a == std::string::npos ? a : line.find(':', a + 1);
        if (b == std::string::npos) {
            continue;
        }
        const std::string ctrl = line.substr(a + 1, b - a - 1);
        const int v = line.compare(0, a, "0") == 0 && ctrl.empty() ? 1 : ("," + ctrl + ",").find(",cpu,") != std::string::npos ? 0 : -1;
        if (v < 0) {
            continue;
        }
        const std::string full = line.substr(b + 1);
        const std::string * mnt = nullptr;
        std::string path;
        for (const auto & [r, m] : mounts[v]) {
            if (r == "/") {
                mnt = &m; path = full;
                break;
            }
            if (full.compare(0, r.size(), r) == 0 && (full.size() == r.size() || full[r.size()] == '/')) {
                mnt = &m; path = full.substr(r.size());
                break;
            }
        }
        if (mnt == nullptr) {
            continue;
        }
        while (true) {
            const std::string dir = *mnt + (path == "/" ? "" : path);
            long long quota  = -1;
            long long period = 0;
            if (v == 1) {
                std::ifstream fm(dir + "/cpu.max");
                std::string q;
                if (fm >> q >> period && q != "max") {
                    quota = std::atoll(q.c_str());
                }
            } else {
                std::ifstream fq(dir + "/cpu.cfs_quota_us");
                std::ifstream fp(dir + "/cpu.cfs_period_us");
                if (!(fq >> quota) || !(fp >> period)) {
                    quota = -1;
                }
            }
            if (quota > 0 && period > 0) {
                const int32_t n = (int32_t) std::max<long long>(1, quota / period);
                res = res == 0 ? n : std::min(res, n);
            }
            const size_t p = path.find_last_of('/');
            if (p == std::string::npos || path == "/") {
                break;
            }
            path = p == 0 ? "/" : path.substr(0, p);
        }
    }
    return res;
}
#endif

/**
 * Returns number of CPUs on system that are useful for math.
 */
// Linux: capped by the affinity mask and the cgroup CPU quota, since sysfs / cpuinfo show a container the host's cores.
// An explicit -t is unaffected; LLAMA_CPU_QUOTA_CAP=0 restores the uncapped default.
int32_t common_cpu_get_num_math() {
    const int32_t n = common_cpu_get_num_math_uncapped();
#if defined(__linux__)
    const char * e = getenv("LLAMA_CPU_QUOTA_CAP");
    if (e != nullptr && atoi(e) == 0) {
        return n;
    }
    int32_t usable = 0;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        usable = CPU_COUNT(&set);
    }
    const int32_t q = common_cgroup_quota_cpus();
    if (q > 0) {
        usable = usable > 0 ? std::min(usable, q) : q;
    }
    if (usable > 0 && usable < n) {
        return usable;
    }
#endif
    return n;
}

// Helper for setting process priority

#if defined(_WIN32)

bool set_process_priority(enum ggml_sched_priority prio) {
    if (prio == GGML_SCHED_PRIO_NORMAL) {
        return true;
    }

    DWORD p = NORMAL_PRIORITY_CLASS;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = BELOW_NORMAL_PRIORITY_CLASS; break;
        case GGML_SCHED_PRIO_NORMAL:   p = NORMAL_PRIORITY_CLASS;       break;
        case GGML_SCHED_PRIO_MEDIUM:   p = ABOVE_NORMAL_PRIORITY_CLASS; break;
        case GGML_SCHED_PRIO_HIGH:     p = HIGH_PRIORITY_CLASS;         break;
        case GGML_SCHED_PRIO_REALTIME: p = REALTIME_PRIORITY_CLASS;     break;
    }

    if (!SetPriorityClass(GetCurrentProcess(), p)) {
        COM_WRN("failed to set process priority class %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#else // MacOS and POSIX
#include <sys/types.h>
#include <sys/resource.h>

bool set_process_priority(enum ggml_sched_priority prio) {
    if (prio == GGML_SCHED_PRIO_NORMAL) {
        return true;
    }

    int p = 0;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p =  5;  break;
        case GGML_SCHED_PRIO_NORMAL:   p =  0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   p = -5;  break;
        case GGML_SCHED_PRIO_HIGH:     p = -10; break;
        case GGML_SCHED_PRIO_REALTIME: p = -20; break;
    }

    if (setpriority(PRIO_PROCESS, 0, p) != 0) {
        COM_WRN("failed to set process priority %d : %s (%d)\n", prio, strerror(errno), errno);
        return false;
    }
    return true;
}

#endif

//
// CLI argument parsing
//


void postprocess_cpu_params(common_cpu_params & cpuparams, const common_cpu_params * role_model) {
    int32_t n_set = 0;

    if (cpuparams.n_threads < 0) {
        // Assuming everything about cpuparams is invalid
        if (role_model != nullptr) {
            cpuparams = *role_model;
        } else {
            cpuparams.n_threads = common_cpu_get_num_math();
        }
    }

    for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (cpuparams.cpumask[i]) {
            n_set++;
        }
    }

    if (n_set && n_set < cpuparams.n_threads) {
        // Not enough set bits, may experience performance issues.
        COM_WRN("Not enough set bits in CPU mask (%d) to satisfy requested thread count: %d\n", n_set, cpuparams.n_threads);
    }
}

bool parse_cpu_range(const std::string & range, bool (&boolmask)[GGML_MAX_N_THREADS]) {
    size_t dash_loc = range.find('-');
    if (dash_loc == std::string::npos) {
        COM_ERR("%s", "Format of CPU range is invalid! Expected [<start>]-[<end>].\n");
        return false;
    }

    size_t start_i;
    size_t end_i;

    if (dash_loc == 0) {
        start_i = 0;
    } else {
        start_i = std::stoull(range.substr(0, dash_loc));
        if (start_i >= GGML_MAX_N_THREADS) {
            COM_ERR("%s", "Start index out of bounds!\n");
            return false;
        }
    }

    if (dash_loc == range.length() - 1) {
        end_i = GGML_MAX_N_THREADS - 1;
    } else {
        end_i = std::stoull(range.substr(dash_loc + 1));
        if (end_i >= GGML_MAX_N_THREADS) {
            COM_ERR("%s", "End index out of bounds!\n");
            return false;
        }
    }

    for (size_t i = start_i; i <= end_i; i++) {
        boolmask[i] = true;
    }

    return true;
}

bool parse_cpu_mask(const std::string & mask, bool (&boolmask)[GGML_MAX_N_THREADS]) {
    // Discard potential 0x prefix
    size_t start_i = 0;
    if (mask.length() >= 2 && mask.substr(0, 2) == "0x") {
        start_i = 2;
    }

    size_t num_digits = mask.length() - start_i;
    num_digits = std::min<size_t>(num_digits, 128);

    size_t end_i = num_digits + start_i;

    for (size_t i = start_i, n = (num_digits*4 - 1); i < end_i; i++, n-=4) {
        char c = mask.at(i);
        int8_t id = c;

        if ((c >= '0' && c <= '9')) {
            id -= '0';
        } else if (c >= 'a' && c <= 'f') {
            id -= 'a' - 10;
        } else if (c >= 'A' && c <= 'F') {
            id -= 'A' - 10;
        } else {
            COM_ERR("Invalid hex character '%c' at position %d\n", c, int32_t(i));
            return false;
        }

        boolmask[  n  ] = boolmask[  n  ] || ((id & 8) != 0);
        boolmask[n - 1] = boolmask[n - 1] || ((id & 4) != 0);
        boolmask[n - 2] = boolmask[n - 2] || ((id & 2) != 0);
        boolmask[n - 3] = boolmask[n - 3] || ((id & 1) != 0);
    }

    return true;
}

void common_init() {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    common_log_set_prefix(common_log_main(), true);
    common_log_set_timestamps(common_log_main(), true);

    llama_log_set(common_log_default_callback, NULL);
}

void common_params_print_info(const common_params & params, bool print_devices) {
#ifdef NDEBUG
    const char * build_type = "";
#else
    const char * build_type = " (debug)";
#endif
    COM_TRC("%s: build %d (%s) with %s for %s%s\n", __func__, llama_build_number(), llama_commit(), llama_compiler(), llama_build_target(), build_type);

    const int verbosity = common_log_get_verbosity_thold();
    COM_INF("%s: verbosity = %d (adjust with the `-lv N` CLI arg)\n", __func__, verbosity);

    // device enumeration creates a primary context on CUDA backends, skip it when the caller does not own any device
    if (print_devices && verbosity >= LOG_LEVEL_TRACE) {
        COM_TRC("%s", "device_info:\n");
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            size_t free, total;
            ggml_backend_dev_memory(dev, &free, &total);
            COM_TRC("  - %-8s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), total / 1024 / 1024, free / 1024 / 1024);
        }
    }
    COM_TRC("%s\n", common_params_get_system_info(params).c_str());
}

std::string common_params_get_system_info(const common_params & params) {
    std::ostringstream os;

    os << "system_info: n_threads = " << params.cpuparams.n_threads;
    if (params.cpuparams_batch.n_threads != -1) {
        os << " (n_threads_batch = " << params.cpuparams_batch.n_threads << ")";
    }
#if defined(_WIN32) && (_WIN32_WINNT >= 0x0601) && !defined(__MINGW64__) // windows 7 and later
    // TODO: windows + arm64 + mingw64
    DWORD logicalProcessorCount = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    os << " / " << logicalProcessorCount << " | " << llama_print_system_info();
#else
    os << " / " << std::thread::hardware_concurrency() << " | " << llama_print_system_info();
#endif

    return os.str();
}

//
// String utils
//

std::string string_format(const char * fmt, ...) {
    va_list ap;
    va_list ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int size = vsnprintf(NULL, 0, fmt, ap);
    GGML_ASSERT(size >= 0 && size < INT_MAX); // NOLINT
    std::vector<char> buf(size + 1);
    int size2 = vsnprintf(buf.data(), size + 1, fmt, ap2);
    GGML_ASSERT(size2 == size);
    va_end(ap2);
    va_end(ap);
    return std::string(buf.data(), size);
}

std::string string_strip(const std::string & str) {
    size_t start = 0;
    size_t end = str.size();
    while (start < end && std::isspace(str[start])) {
        start++;
    }
    while (end > start && std::isspace(str[end - 1])) {
        end--;
    }
    return str.substr(start, end - start);
}

std::string string_lcs(std::string_view a, std::string_view b) {
    if (a.empty() || b.empty()) return {};

    std::vector<std::vector<size_t>> dp(a.size() + 1, std::vector<size_t>(b.size() + 1, 0));
    size_t best_len = 0;
    size_t best_end_a = 0;

    for (size_t i = 1; i <= a.size(); ++i) {
        for (size_t j = 1; j <= b.size(); ++j) {
            if (a[i - 1] == b[j - 1]) {
                dp[i][j] = dp[i - 1][j - 1] + 1;
                if (dp[i][j] > best_len) {
                    best_len = dp[i][j];
                    best_end_a = i;
                }
            }
        }
    }
    return std::string(a.substr(best_end_a - best_len, best_len));
}

std::string string_get_sortable_timestamp() {
    using clock = std::chrono::system_clock;

    const clock::time_point current_time = clock::now();
    const time_t as_time_t = clock::to_time_t(current_time);
    char timestamp_no_ns[100];
    std::strftime(timestamp_no_ns, 100, "%Y_%m_%d-%H_%M_%S", std::localtime(&as_time_t));

    const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        current_time.time_since_epoch() % 1000000000).count();
    char timestamp_ns[11];
    snprintf(timestamp_ns, 11, "%09" PRId64, ns);

    return std::string(timestamp_no_ns) + "." + std::string(timestamp_ns);
}

void string_replace_all(std::string & s, const std::string & search, const std::string & replace) {
    if (search.empty()) {
        return;
    }
    std::string builder;
    builder.reserve(s.length());
    size_t pos = 0;
    size_t last_pos = 0;
    while ((pos = s.find(search, last_pos)) != std::string::npos) {
        builder.append(s, last_pos, pos - last_pos);
        builder.append(replace);
        last_pos = pos + search.length();
    }
    builder.append(s, last_pos, std::string::npos);
    s = std::move(builder);
}

std::string regex_escape(const std::string & s) {
    static const std::regex special_chars("[.^$|()*+?\\[\\]{}\\\\]");
    return std::regex_replace(s, special_chars, "\\$&");
}

std::string string_join(const std::vector<std::string> & values, const std::string & separator) {
    std::ostringstream result;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            result << separator;
        }
        result << values[i];
    }
    return result.str();
}

std::vector<std::string> string_split(const std::string & str, const std::string & delimiter) {
    std::vector<std::string> parts;
    size_t start = 0;
    size_t end = str.find(delimiter);

    while (end != std::string::npos) {
        parts.push_back(str.substr(start, end - start));
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }

    parts.push_back(str.substr(start));

    return parts;
}

std::string string_repeat(const std::string & str, size_t n) {
    if (n == 0) {
        return "";
    }

    std::string result;
    result.reserve(str.length() * n);

    for (size_t i = 0; i < n; ++i) {
        result += str;
    }

    return result;
}

std::string string_from(bool value) {
    return value ? "true" : "false";
}

std::string string_from(const std::vector<int> & values) {
    std::stringstream buf;

    buf << "[ ";
    bool first = true;
    for (auto e : values) {
        if (first) {
            first = false;
        } else {
            buf << ", ";
        }
        buf << std::to_string(e);
    }
    buf << " ]";

    return buf.str();
}

std::string string_from(const struct llama_context * ctx, const std::vector<llama_token> & tokens) {
    std::stringstream buf;

    buf << "[ ";

    bool first = true;
    for (const auto & token : tokens) {
        if (!first) {
            buf << ", ";
        } else {
            first = false;
        }

        auto detokenized = common_token_to_piece(ctx, token);

        buf << "'" << detokenized << "'"
            << ":" << std::to_string(token);
    }

    buf << " ]";

    return buf.str();
}

void string_process_escapes(std::string & input) {
    std::size_t input_len = input.length();
    std::size_t output_idx = 0;

    for (std::size_t input_idx = 0; input_idx < input_len; ++input_idx) {
        if (input[input_idx] == '\\' && input_idx + 1 < input_len) {
            switch (input[++input_idx]) {
                case 'n':  input[output_idx++] = '\n'; break;
                case 'r':  input[output_idx++] = '\r'; break;
                case 't':  input[output_idx++] = '\t'; break;
                case '\'': input[output_idx++] = '\''; break;
                case '\"': input[output_idx++] = '\"'; break;
                case '\\': input[output_idx++] = '\\'; break;
                case 'x':
                    // Handle \x12, etc
                    if (input_idx + 2 < input_len) {
                        const char x[3] = { input[input_idx + 1], input[input_idx + 2], 0 };
                        char *err_p = nullptr;
                        const long val = std::strtol(x, &err_p, 16);
                        if (err_p == x + 2) {
                            input_idx += 2;
                            input[output_idx++] = char(val);
                            break;
                        }
                    }
                    // fall through
                default:   input[output_idx++] = '\\';
                           input[output_idx++] = input[input_idx]; break;
            }
        } else {
            input[output_idx++] = input[input_idx];
        }
    }

    input.resize(output_idx);
}

bool string_parse_kv_override(const char * data, std::vector<llama_model_kv_override> & overrides) {
    const char * sep = strchr(data, '=');
    if (sep == nullptr || sep - data >= 128) {
        COM_ERR("%s: malformed KV override '%s'\n", __func__, data);
        return false;
    }
    llama_model_kv_override kvo;
    std::strncpy(kvo.key, data, sep - data);
    kvo.key[sep - data] = 0;
    sep++;
    if (strncmp(sep, "int:", 4) == 0) {
        sep += 4;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        kvo.val_i64 = std::atol(sep);
    } else if (strncmp(sep, "float:", 6) == 0) {
        sep += 6;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_FLOAT;
        kvo.val_f64 = std::atof(sep);
    } else if (strncmp(sep, "bool:", 5) == 0) {
        sep += 5;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;
        if (std::strcmp(sep, "true") == 0) {
            kvo.val_bool = true;
        } else if (std::strcmp(sep, "false") == 0) {
            kvo.val_bool = false;
        } else {
            COM_ERR("%s: invalid boolean value for KV override '%s'\n", __func__, data);
            return false;
        }
    } else if (strncmp(sep, "str:", 4) == 0) {
        sep += 4;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        if (strlen(sep) > 127) {
            COM_ERR("%s: malformed KV override '%s', value cannot exceed 127 chars\n", __func__, data);
            return false;
        }
        strncpy(kvo.val_str, sep, 127);
        kvo.val_str[127] = '\0';
    } else {
        COM_ERR("%s: invalid type for KV override '%s'\n", __func__, data);
        return false;
    }
    overrides.emplace_back(std::move(kvo));
    return true;
}

static inline bool glob_class_match(const char c, const char * pattern, const char * class_end) {
    const char * class_start = pattern;
    bool negated = false;

    if (*class_start == '!') {
        negated = true;
        class_start++;
    }

    // If first character after negation is ']' or '-', treat it as literal
    if (*class_start == ']' || *class_start == '-') {
        if (class_start < class_end && *class_start == c) {
            return !negated;
        }
        class_start++;
    }

    bool matched = false;

    while (class_start < class_end) {
        if (class_start + 2 < class_end && class_start[1] == '-' && class_start[2] != ']') {
            char start_char = *class_start;
            char end_char = class_start[2];
            if (c >= start_char && c <= end_char) {
                matched = true;
                break;
            }
            class_start += 3;
        } else {
            if (*class_start == c) {
                matched = true;
                break;
            }
            class_start++;
        }
    }

    return negated ? !matched : matched;
}

// simple glob: * matches non-/ chars, ** matches anything including /, [] matches character class
// only wildcards recurse, too many wildcards: no match
static bool glob_match(const char * pattern, const char * str, int depth = 0) {
    if (depth >= COMMON_RECURSIVE_LIMIT) {
        return false;
    }
    while (*pattern != '\0') {
        if (pattern[0] == '*' && pattern[1] == '*') {
            const char * p = pattern + 2;
            for (;; str++) {
                if (glob_match(p, str, depth + 1)) return true;
                if (*str == '\0') return false;
            }
        }
        if (*pattern == '*') {
            const char * p = pattern + 1;
            for (; *str != '\0' && *str != '/'; str++) {
                if (glob_match(p, str, depth + 1)) return true;
            }
            return glob_match(p, str, depth + 1);
        }
        if (*pattern == '?' && *str != '\0' && *str != '/') {
            pattern++;
            str++;
            continue;
        }
        if (*pattern == '[') {
            const char * class_end = pattern + 1;
            // If first character after '[' is ']' or '-', treat it as literal
            if (*class_end == ']' || *class_end == '-') {
                class_end++;
            }
            while (*class_end != '\0' && *class_end != ']') {
                class_end++;
            }
            if (*class_end == ']') {
                if (*str == '\0' || !glob_class_match(*str, pattern + 1, class_end)) return false;
                pattern = class_end + 1;
                str++;
                continue;
            }
            if (*str != '[') return false;
            pattern++;
            str++;
            continue;
        }
        if (*pattern != *str) return false;
        pattern++;
        str++;
    }
    return *str == '\0';
}

bool glob_match(const std::string & pattern, const std::string & str) {
    return glob_match(pattern.c_str(), str.c_str());
}

//
// Filesystem utils
//

// Validate if a filename is safe to use
// To validate a full path, split the path by the OS-specific path separator, and validate each part with this function
bool fs_validate_filename(const std::string & filename, bool allow_subdirs) {
    if (!filename.length()) {
        // Empty filename invalid
        return false;
    }
    if (filename.length() > 255) {
        // Limit at common largest possible filename on Linux filesystems
        // to avoid unnecessary further validation
        // (On systems with smaller limits it will be caught by the OS)
        return false;
    }

    size_t offset = 0;
    while (offset < filename.size()) {
        utf8_parse_result result = common_parse_utf8_codepoint(filename, offset);

        if (result.status != utf8_parse_result::SUCCESS) {
            return false;
        }
        uint32_t c = result.codepoint;

        if ((result.bytes_consumed == 2 && c < 0x80) ||
            (result.bytes_consumed == 3 && c < 0x800) ||
            (result.bytes_consumed == 4 && c < 0x10000)) {
            return false;
        }

        // Check for forbidden codepoints:
        // - Control characters
        // - Unicode equivalents of illegal characters
        // - UTF-16 surrogate pairs
        // - UTF-8 replacement character
        // - Byte order mark (BOM)
        // - Illegal characters: / \ : * ? " < > |
        if (c <= 0x1F // Control characters (C0)
            || c == 0x7F // Control characters (DEL)
            || (c >= 0x80 && c <= 0x9F) // Control characters (C1)
            || c == 0xFF0E // Fullwidth Full Stop (period equivalent)
            || c == 0x2215 // Division Slash (forward slash equivalent)
            || c == 0x2216 // Set Minus (backslash equivalent)
            || (c >= 0xD800 && c <= 0xDFFF) // UTF-16 surrogate pairs
            || c > 0x10FFFF // Max Unicode limit
            || c == 0xFFFD // Replacement Character (UTF-8)
            || c == 0xFEFF // Byte Order Mark (BOM)
            || c == ':' || c == '*' // Illegal characters
            || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
            return false;
        }
        if (!allow_subdirs && (c == '/' || c == '\\')) {
            // Subdirectories not allowed, reject path separators
            return false;
        }
        offset += result.bytes_consumed;
    }

    // Reject any leading or trailing ' ', or any trailing '.', these are stripped on Windows and will cause a different filename
    // Unicode and other whitespace is not affected, only 0x20 space
    if (filename.front() == ' ' || filename.back() == ' ' || filename.back() == '.') {
        return false;
    }

    // Reject any ".." (currently stricter than necessary, it should be fine to just check for == ".." instead)
    if (filename.find("..") != std::string::npos) {
        return false;
    }

    // Reject "."
    if (filename == ".") {
        return false;
    }

    return true;
}

#ifdef _WIN32
std::string wstring_to_utf8(const std::wstring & str) {
    if (str.empty()) {
        return std::string();
    }

    int size = WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int)str.size(), NULL, 0, NULL, NULL);

    if (size <= 0) {
        return std::string();
    }

    std::string utf8(size, 0);
    WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int)str.size(), &utf8[0], size, NULL, NULL);

    return utf8;
}
#endif

void fs_write_atomic(const std::filesystem::path & path, const std::string & data, bool owner_only) {
    // a random suffix gives every writer its own temporary file, across processes and containers
    std::random_device rd;
    const uint64_t id = ((uint64_t) rd() << 32) | rd();

    std::error_code ec;
    std::filesystem::path path_tmp = path;
    path_tmp += "." + std::to_string(id) + ".tmp";

    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    std::ofstream file(path_tmp, std::ios::binary);
#if !defined(_WIN32)
    if (owner_only && file.is_open()) {
        // before the data is written, the rename keeps the permissions
        std::filesystem::permissions(path_tmp, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write, ec);
        if (ec) {
            file.setstate(std::ios::failbit);
        }
    }
#else
    (void) owner_only;
#endif
    file << data;
    file.close();

    if (!file.fail()) {
        std::filesystem::rename(path_tmp, path, ec);
    }

    if (file.fail() || ec) {
        std::filesystem::remove(path_tmp, ec);
        throw std::runtime_error("failed to write file: " + path.string());
    }
}

bool fs_is_directory(const std::string & path) {
    std::filesystem::path dir(path);
    return std::filesystem::exists(dir) && std::filesystem::is_directory(dir);
}

std::string common_get_env(const std::string & name) {
    const char * value = std::getenv(name.c_str());
    return value == nullptr ? "" : value;
}

void common_set_env(const std::string & name, const std::string & value) {
#if defined(_WIN32)
    _putenv_s(name.c_str(), value.c_str());
#else
    if (value.empty()) {
        unsetenv(name.c_str());
    } else {
        setenv(name.c_str(), value.c_str(), 1);
    }
#endif
}

#if !defined(_WIN32)
static std::filesystem::path get_home_directory() {
    std::filesystem::path home = common_get_env("HOME");
    if (!home.empty()) {
        return home;
    }
    const struct passwd * pw = getpwuid(getuid());
    if (!pw || !pw->pw_dir || !*pw->pw_dir) {
        throw std::runtime_error("Failed to find $HOME directory");
    }
    return pw->pw_dir;
}
#endif

std::filesystem::path fs_get_cache_directory() {
    std::filesystem::path cache_directory = common_get_env("LLAMA_CACHE");
    if (!cache_directory.empty()) {
        return cache_directory;
    }
#if defined(_WIN32)
    cache_directory = common_get_env("LOCALAPPDATA");
    if (cache_directory.empty()) {
        throw std::runtime_error("Failed to find %LOCALAPPDATA% directory");
    }
#elif defined(__APPLE__)
    cache_directory = get_home_directory() / "Library/Caches";
#else
    cache_directory = common_get_env("XDG_CACHE_HOME");
    if (cache_directory.empty()) {
        cache_directory = get_home_directory() / ".cache";
    }
#endif
    return cache_directory / "llama.cpp";
}

static std::filesystem::path fs_get_config_root() {
    std::filesystem::path config_directory;
#if defined(_WIN32)
    config_directory = common_get_env("APPDATA");
    if (config_directory.empty()) {
        throw std::runtime_error("Failed to find %APPDATA% directory");
    }
#else
    config_directory = common_get_env("XDG_CONFIG_HOME");
    if (config_directory.empty()) {
        config_directory = get_home_directory() / ".config";
    }
#endif
    return config_directory;
}

std::filesystem::path fs_get_legacy_config_directory() {
    return fs_get_config_root() / "llama.cpp";
}

std::filesystem::path fs_get_config_directory() {
    return fs_get_config_root() / "llama";
}

std::filesystem::path fs_get_data_directory() {
    std::filesystem::path data_directory = common_get_env("LLAMA_HOME");
    if (!data_directory.empty()) {
        return data_directory;
    }
#if defined(_WIN32)
    data_directory = common_get_env("LOCALAPPDATA");
    if (data_directory.empty()) {
        throw std::runtime_error("Failed to find %LOCALAPPDATA% directory");
    }
    return data_directory / "llama";
#else
    return get_home_directory() / ".llama";
#endif
}

std::filesystem::path fs_get_cache_file(const std::string & filename) {
    GGML_ASSERT(filename.find(DIRECTORY_SEPARATOR) == std::string::npos);
    const std::filesystem::path cache_directory = fs_get_cache_directory();
    std::error_code ec;
    common_create_directories(cache_directory, ec);
    if (ec) {
        throw std::runtime_error("failed to create cache directory: " + cache_directory.string());
    }
    return cache_directory / filename;
}

//
// TTY utils
//

bool common_is_tty(FILE * file) {
#if defined(_WIN32)
    return _isatty(_fileno(file));
#else
    return isatty(fileno(file));
#endif
}

bool tty_can_use_colors() {
    // Check NO_COLOR environment variable (https://no-color.org/)
    if (const char * no_color = std::getenv("NO_COLOR")) {
        if (no_color[0] != '\0') {
            return false;
        }
    }

    // Check TERM environment variable
    if (const char * term = std::getenv("TERM")) {
        if (std::strcmp(term, "dumb") == 0) {
            return false;
        }
    }

    // Check if stdout and stderr are connected to a terminal
    // We check both because log messages can go to either
    return common_is_tty(stdout) || common_is_tty(stderr);
}

bool tty_enable_ansi() {
#if defined(_WIN32)
    // a Windows console renders ANSI sequences only in virtual terminal mode, pipes and files take them as is
    for (DWORD id : { STD_OUTPUT_HANDLE, STD_ERROR_HANDLE }) {
        HANDLE h    = GetStdHandle(id);
        DWORD  mode = 0;
        if (GetConsoleMode(h, &mode) && !SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) {
            return false;
        }
    }
#endif
    return true;
}

//
// Model utils
//

// TODO: move to common/sampling
static void common_init_sampler_from_model(
    const llama_model * model,
    common_params_sampling & sparams) {

    const uint64_t config = sparams.user_sampling_config;

    auto get_int32 = [&](const char * key, int32_t & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }

        char buf[64] = {0};
        if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            int32_t v = strtol(buf, &end, 10);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    auto get_float = [&](const char * key, float & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }

        char buf[128] = {0};
        if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            float v = strtof(buf, &end);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    // Sampling sequence
    if (!(config & common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_SAMPLERS)) {
        char buf[512] = {0};
        if (llama_model_meta_val_str(model, llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE), buf, sizeof(buf)) > 0) {
            const std::vector<std::string> sampler_names = string_split<std::string>(std::string(buf), ';');
            if (!sampler_names.empty()) {
                sparams.samplers = common_sampler_types_from_names(sampler_names);
            }
        }
    }

    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TOP_K),           sparams.top_k,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_K);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TOP_P),           sparams.top_p,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_P);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIN_P),           sparams.min_p,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIN_P);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY), sparams.xtc_probability, common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD),   sparams.xtc_threshold,   common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TEMP),            sparams.temp,            common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TEMP);
    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N),  sparams.penalty_last_n,  common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT),  sparams.penalty_repeat,  common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT);
    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT),        sparams.mirostat,        common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU),    sparams.mirostat_tau,    common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA),    sparams.mirostat_eta,    common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA);
}

struct common_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top

    common_threadpools threadpools;

    llama_model_ptr   model;
    llama_context_ptr context;

    std::vector<llama_adapter_lora_ptr> lora;

    std::vector<common_sampler_ptr> samplers;
    std::vector<llama_sampler_seq_config> samplers_seq_config;
};

static const std::map<common_decision_type, std::string> COMMON_DECISION_TYPE_NAMES = {
    { COMMON_DECISION_TYPE_OPENJEV,        "openjev"       },
    { COMMON_DECISION_TYPE_LEV,            "lev"           },
    { COMMON_DECISION_TYPE_KEV,            "kev"           },
    { COMMON_DECISION_TYPE_NIMBLE,         "nimble"        },
    { COMMON_DECISION_TYPE_LAYA,           "laya"          },
    { COMMON_DECISION_TYPE_CLEF,           "clef"          },
    { COMMON_DECISION_TYPE_PPLX_DECIDER,   "pplx-decider"  },
    { COMMON_DECISION_TYPE_VLLM_DECISION2, "vllm-decision2" },
    { COMMON_DECISION_TYPE_VLLM_D3,        "vllm-d3"        },
    { COMMON_DECISION_TYPE_LFM2_D1,        "lfm2-d1"       },
    { COMMON_DECISION_TYPE_LFM2_D1_OMNI,   "lfm2-d1-omni"  },
    { COMMON_DECISION_TYPE_GRANITE_SWITCH, "granite-switch"},
    { COMMON_DECISION_TYPE_H2O_LIGHTNING,  "h2o-lightning" },
    { COMMON_DECISION_TYPE_NEMOTRON_DECISION, "nvidia-nemotron-decision" },
    { COMMON_DECISION_TYPE_MINICPM_OCR_JEV, "openbmb-minicpm-ocr-jev" },
    { COMMON_DECISION_TYPE_LFM3_D1,        "lfm3-d1"       },
    { COMMON_DECISION_TYPE_LFM3_D1_OMNI,   "lfm3-d1-omni"  },
    { COMMON_DECISION_TYPE_CLEF_OMNI,      "cloudflare-clef-omni" },
    // for future models, ALWAYS add org name prefix to avoid name collisions, e.g. "orgname-modelname"
};

static common_decision_type common_decision_type_from_string(const std::string & str) {
    for (const auto & pair : COMMON_DECISION_TYPE_NAMES) {
        if (pair.second == str) {
            return pair.first;
        }
    }
    return COMMON_DECISION_TYPE_UNKNOWN;
}

common_decision_type common_get_decision_type(const struct llama_model * model) {
    char buf[64];
    if (llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) < 0) {
        return COMMON_DECISION_TYPE_NONE;
    }
    const std::string key = std::string(buf) + ".decision.type";
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) < 0) {
        return COMMON_DECISION_TYPE_NONE;
    }
    return common_decision_type_from_string(buf);
}

common_gguf_info common_get_gguf_info(const std::string & fname) {
    common_gguf_info info;

    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(fname.c_str(), gguf_params));
    if (!gguf_ctx) {
        return info; // missing or unreadable file
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return info; // no architecture in the metadata
    }
    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch.empty()) {
        return info;
    }

    const int64_t type_id = gguf_find_key(gguf_ctx.get(), (arch + ".decision.type").c_str());
    if (type_id < 0) {
        info.decision_type = COMMON_DECISION_TYPE_NONE;
    } else if (gguf_get_kv_type(gguf_ctx.get(), type_id) == GGUF_TYPE_STRING) {
        info.decision_type = common_decision_type_from_string(gguf_get_val_str(gguf_ctx.get(), type_id));
    }

    // same key and type as the model loader
    const int64_t ctx_id = gguf_find_key(gguf_ctx.get(), (arch + ".context_length").c_str());
    if (ctx_id >= 0 && gguf_get_kv_type(gguf_ctx.get(), ctx_id) == GGUF_TYPE_UINT32) {
        info.n_ctx_train = gguf_get_val_u32(gguf_ctx.get(), ctx_id);
    }

    // same key as llama_model_chat_template(model, nullptr)
    info.has_chat_tmpl = gguf_find_key(gguf_ctx.get(), "tokenizer.chat_template") >= 0;

    const int64_t exp_id = gguf_find_key(gguf_ctx.get(), (arch + ".expert_count").c_str());
    if (exp_id >= 0 && gguf_get_kv_type(gguf_ctx.get(), exp_id) == GGUF_TYPE_UINT32) {
        info.n_expert = gguf_get_val_u32(gguf_ctx.get(), exp_id);
    }

    info.is_enc_dec = gguf_find_key(gguf_ctx.get(), (arch + ".decoder_start_token_id").c_str()) >= 0;

    return info;
}

// bytes of system memory available to new allocations, -1 if unknown
static int64_t common_host_memory_available() {
#if defined(_WIN32)
    MEMORYSTATUSEX status = {};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        return (int64_t) status.ullAvailPhys;
    }
    return -1;
#elif defined(__linux__)
    int64_t avail = -1;
    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    int64_t value = 0;
    std::string unit;
    while (meminfo >> key >> value >> unit) {
        if (key == "MemAvailable:") {
            avail = value * 1024;
            break;
        }
    }

    // a memory-limited cgroup (e.g. a container) has less headroom than the host; lines are id:controllers:path
    std::ifstream self_cgroup("/proc/self/cgroup");
    std::string line;
    while (avail >= 0 && std::getline(self_cgroup, line)) {
        const size_t c1 = line.find(':');
        const size_t c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
        if (c2 == std::string::npos) {
            continue;
        }
        const std::string ctrl = "," + line.substr(c1 + 1, c2 - c1 - 1) + ",";
        const bool v2 = ctrl == ",,";
        if (!v2 && ctrl.find(",memory,") == std::string::npos) {
            continue;
        }
        const std::string root = v2 ? "/sys/fs/cgroup" : "/sys/fs/cgroup/memory";
        // the limit can sit on any ancestor, up to the mount root (the root of a namespaced container)
        for (std::string rel = line.substr(c2 + 1);; rel = rel.substr(0, rel.find_last_of('/'))) {
            std::ifstream max_file(root + rel + (v2 ? "/memory.max" : "/memory.limit_in_bytes"));
            std::ifstream cur_file(root + rel + (v2 ? "/memory.current" : "/memory.usage_in_bytes"));
            std::string max_str;
            int64_t cur = 0;
            if (max_file >> max_str && max_str != "max" && cur_file >> cur) {
                avail = std::min(avail, std::max<int64_t>(0, std::stoll(max_str) - cur));
            }
            if (rel.empty() || rel == "/") {
                break;
            }
        }
    }
    return avail;
#else
    return -1;
#endif
}

// MoE cache v2 (opt-in, LLAMA_MOE_CACHE_V2=1): with experts in host memory and a MoE cache that does not hold them all, each prompt
// ubatch uploads the experts the cache misses, so the ubatch grows (to LLAMA_MOE_CACHE_V2_UB_MAX, 2048) and the cache gives up the
// growth, at most LLAMA_MOE_CACHE_V2_UB_FRAC (0.15) of it. Single GPU only, not with a draft model or an MTP head.
// 4096 is opt-in: on an RTX 4090 (Qwen3.8-Flash-Next, 24 GB) the fitted -ub 4096 ran out of memory in the first prompt ubatch (the
// backend pools of a 4096-token MoE ubatch are not in the measured compute buffers), so above 2048 the cache also gives up the growth
// once more as headroom for them
static void common_fit_apply_moe_cache_ubatch(common_params & params, const llama_model_params & mparams, llama_context_params & cparams,
        bool has_spec_model, ggml_log_level log_level) {
    const char * env = getenv("LLAMA_MOE_CACHE_V2");
    if (env == nullptr || atoi(env) == 0) {
        return;
    }
    if (!params.fit_ubatch || params.n_ubatch_set || has_spec_model || cparams.moe_cache_size == 0) {
        return;
    }
    if (!params.lora_adapters.empty() || (!params.mmproj.path.empty() && !params.mmproj_use_gpu)) {
        return;
    }
    const uint32_t n_ubatch_def = common_params().n_ubatch;
    if ((uint32_t) params.n_ubatch != cparams.n_ubatch || (params.n_ubatch != (int32_t) n_ubatch_def && !params.n_ubatch_grown)) {
        return;
    }
    // n_batch grows with n_ubatch only from its default
    const bool batch_default = params.n_batch == common_params().n_batch;
    uint32_t n_ubatch_max = 2048;
    if (const char * e = getenv("LLAMA_MOE_CACHE_V2_UB_MAX")) {
        n_ubatch_max = (uint32_t) std::max(0, atoi(e));
    }
    if (!batch_default) {
        n_ubatch_max = std::min<uint32_t>(n_ubatch_max, (uint32_t) params.n_batch);
    }
    double frac = 0.15;
    if (const char * e = getenv("LLAMA_MOE_CACHE_V2_UB_FRAC")) {
        frac = std::max(0.0, atof(e));
    }
    if (n_ubatch_max <= cparams.n_ubatch) {
        return;
    }
    bool has_gpu = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        has_gpu = has_gpu || ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU;
    }
    const int64_t host_free = has_gpu ? common_host_memory_available() : -1;
    if (host_free < 0) {
        return;
    }
    const size_t * margins = params.fit_params_target.data();
    if (mparams.split_mode == LLAMA_SPLIT_MODE_NONE && mparams.main_gpu > 0 && size_t(mparams.main_gpu) < params.fit_params_target.size()) {
        margins += mparams.main_gpu;
    }
    const uint32_t n_ubatch_prev = cparams.n_ubatch;
    const size_t   cache_prev    = cparams.moe_cache_size;
    common_fit_n_ubatch_moe_cache(params.model.get_paths(), &mparams, &cparams, margins, n_ubatch_max, frac, host_free, log_level);
    if (cparams.n_ubatch != n_ubatch_prev) {
        params.n_ubatch       = cparams.n_ubatch;
        params.n_ubatch_grown = true;
        params.n_batch        = std::max<int32_t>(params.n_batch, (int32_t) cparams.n_batch);
        COM_INF("MoE cache v2: n_ubatch = %u, n_batch = %u, MoE cache %zu -> %zu MiB (LLAMA_MOE_CACHE_V2=0 or -ub to override)\n",
            cparams.n_ubatch, cparams.n_batch, cache_prev/(1024*1024), cparams.moe_cache_size/(1024*1024));
    }
}

// the draft ubatch a block drafter (DFlash / DSpark) will run with, as common_speculative_size_block_ubatch sizes it once the
// draft model is loaded: the fit measures the draft context at that ubatch, not at the target's, whose compute buffer is several
// times larger (Qwen4-35B-A3B DFlash at -ub 1024: about 1 GiB measured against 63 MiB used); 0 if the draft keeps the target's.
// LLAMA_FIT_DRAFT_UBATCH=0 measures the draft at the target's ubatch again
static uint32_t common_fit_block_draft_n_ubatch(const common_params & params) {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_FIT_DRAFT_UBATCH");
        return env == nullptr || atoi(env) != 0;
    }();
    const bool has_block_draft = std::any_of(params.speculative.types.begin(), params.speculative.types.end(), [](common_speculative_type t) {
        return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  || t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
               t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 || t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
    });
    if (!enabled || !has_block_draft || !params.speculative.has_dft() || params.speculative.draft.n_ubatch > 0) {
        return 0;
    }
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };
    gguf_context_ptr gguf_ctx(gguf_init_from_file(params.speculative.draft.mparams.path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return 0;
    }
    const int64_t id = gguf_find_key(gguf_ctx.get(), "dflash.block_size");
    if (id < 0) {
        return 0;
    }
    int64_t block = 0;
    switch (gguf_get_kv_type(gguf_ctx.get(), id)) {
        case GGUF_TYPE_UINT32: block = gguf_get_val_u32(gguf_ctx.get(), id); break;
        case GGUF_TYPE_INT32:  block = gguf_get_val_i32(gguf_ctx.get(), id); break;
        case GGUF_TYPE_UINT64: block = (int64_t) gguf_get_val_u64(gguf_ctx.get(), id); break;
        case GGUF_TYPE_INT64:  block = gguf_get_val_i64(gguf_ctx.get(), id); break;
        default: return 0;
    }
    if (block <= 0) {
        return 0;
    }
    return (uint32_t) std::max<int64_t>(64, (int64_t) std::max(1, params.n_parallel)*(block + 1));
}

// a MoE ubatch reads nearly every expert (and uploads the ones in host memory), so each ubatch costs a pass over all experts
// grow the default ubatch of a MoE model into the memory the fit left, never at the cost of weights or context
static void common_fit_apply_ubatch(common_params & params, const llama_model_params & mparams, llama_context_params & cparams,
        const common_fit_extra_model * extra, ggml_log_level log_level) {
    if (!params.fit_ubatch || params.n_ubatch_set || params.n_ubatch != common_params().n_ubatch || params.n_ubatch >= params.n_batch) {
        return; // -ub, a preset or a tool chose the ubatch
    }
    if (!params.lora_adapters.empty() || (!params.mmproj.path.empty() && !params.mmproj_use_gpu)) {
        return; // adapters and a CPU projector load into the memory the fit left, which the growth would take
    }

    bool has_gpu = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(ggml_backend_dev_get(i));
        has_gpu = has_gpu || type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
    }
    // without a host memory reading (e.g. macOS) the host buffers it adds cannot be budgeted
    const int64_t host_free = has_gpu ? common_host_memory_available() : -1;
    if (host_free < 0 || common_get_gguf_info(params.model.path).n_expert == 0) {
        return;
    }

    // -sm none (e.g. from common_fit_one_gpu) leaves only the main GPU in the model, which takes that GPU's margin
    const size_t * margins = params.fit_params_target.data();
    if (mparams.split_mode == LLAMA_SPLIT_MODE_NONE && mparams.main_gpu > 0 && size_t(mparams.main_gpu) < params.fit_params_target.size()) {
        margins += mparams.main_gpu;
    }
    if (common_fit_block_draft_n_ubatch(params) > 0) {
        // a block drafter runs at its own draft ubatch, so the draft context does not follow the target's (LLAMA_FIT_DRAFT_UBATCH=0 restores)
        common_fit_n_ubatch(params.model.get_paths(), &mparams, &cparams, margins, std::min(params.n_batch, 4096), extra,
            /* draft follows the target's ubatch */ false, host_free, log_level);
    } else {
        common_fit_n_ubatch(params.model.get_paths(), &mparams, &cparams,
            margins,
            std::min(params.n_batch, 4096),
            extra,
            params.speculative.draft.n_ubatch <= 0, // otherwise the draft keeps its own --spec-draft-n-ubatch
            host_free,
            log_level);
    }
    if ((int32_t) cparams.n_ubatch != params.n_ubatch) {
        params.n_ubatch       = cparams.n_ubatch; // the draft context follows params.n_ubatch
        params.n_ubatch_grown = true;
        COM_INF("MoE model, n_ubatch = %d fits in free memory (set -ub or -fitu off to override)\n", params.n_ubatch);
    }
}

static struct llama_model_params common_model_params_to_llama_impl(common_params & params, bool fit_deferred);
static enum llama_load_mode common_moe_cache_load_mode(const common_params & params, enum llama_load_mode load_mode, int32_t n_gpu_layers, bool experts_on_host);
static bool common_experts_on_offloaded_host(const common_params & params, const llama_model_tensor_buft_override * overrides, int32_t n_gpu_layers);

void common_moe_cache_fit(common_params & params) {
    if (!params.moe_cache_fit) {
        return;
    }
    // once: a second load with the same params (e.g. the server after a sleep) keeps what was picked
    params.moe_cache_fit = false;

    if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        LOG_WRN("%s: the MoE cache does not support tensor parallelism, nothing is changed\n", __func__);
        return;
    }

    constexpr int64_t MiB = 1024*1024;
    const ggml_log_level log_level = params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR;
    const std::vector<std::string> paths = params.model.get_paths();
    const auto & keep = params.moe_cache_fit_keep;

    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp  = std::find(params.speculative.types.begin(), params.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    // the memory that the model and its context need with the current params, without allocating it
    // mem has one entry per device, then the host
    struct measurement {
        std::vector<ggml_backend_dev_t> devs;
        common_device_memory_data_vec   mem;
        uint32_t n_expert = 0;
        // per device: what a draft context needs more if it cannot share the compute buffers of the main context, 0 if mem has it
        std::vector<int64_t> dft_own;
    };
    // a context size that is not given: --fit gives each sequence the context that the model was trained with, see common_fit_params
    // without --fit the sequences have it together, which is what a context of size 0 is measured with
    uint32_t n_ctx_fit = 0; // not known before the first measurement
    auto measure = [&](measurement & m) {
        uint32_t n_gpu_layers = 0;
        uint32_t n_skip       = 0;
        uint32_t n_ctx_train  = 0;
        try {
            auto mparams = common_model_params_to_llama(params);
            auto cparams = common_context_params_to_llama(params);
            const uint32_t n_streams  = cparams.kv_unified ? 1 : std::max<uint32_t>(1, cparams.n_seq_max);
            const bool     n_ctx_auto = params.fit_params && cparams.n_ctx == 0 && n_streams > 1;
            if (n_ctx_auto) {
                cparams.n_ctx = n_ctx_fit;
            }
            // a paired draft context is created with the main context as its ctx_other, which stays loaded for it
            common_fit_loaded loaded_main;
            common_fit_loaded * keep_main = (has_draft || spec_mtp) && params.speculative.draft.ctx_paired ? &loaded_main : nullptr;
            m.mem = common_get_device_memory_data(paths, &mparams, &cparams, m.devs, n_gpu_layers, n_skip, n_ctx_train, m.n_expert, keep_main, log_level);
            if (n_ctx_auto && n_ctx_fit == 0) {
                n_ctx_fit     = (uint32_t) std::min<uint64_t>((uint64_t) n_ctx_train*n_streams, UINT32_MAX);
                cparams.n_ctx = n_ctx_fit;
                m.mem = common_get_device_memory_data(paths, &mparams, &cparams, m.devs, n_gpu_layers, n_skip, n_ctx_train, m.n_expert, keep_main, log_level);
            }
            m.dft_own.assign(m.devs.size(), 0);

            // a draft model or an MTP context uses the same devices
            if (has_draft || spec_mtp) {
                common_params params_dft = common_base_params_to_speculative(params);
                auto mparams_dft = common_model_params_to_llama(params_dft);
                auto cparams_dft = common_context_params_to_llama(params_dft);
                if (spec_mtp) {
                    cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
                }
                cparams_dft.n_rs_seq  = 0;
                cparams_dft.n_ctx     = cparams.n_ctx != 0 ? cparams.n_ctx : n_ctx_train;
                // the context of some draft models (e.g. DFlash) cannot be created without it
                cparams_dft.ctx_other = loaded_main.ctx.get();

                std::vector<ggml_backend_dev_t> devs_dft;
                uint32_t n_expert_dft = 0;
                const auto mem_dft = common_get_device_memory_data(params_dft.model.get_paths(), &mparams_dft, &cparams_dft, devs_dft,
                    n_gpu_layers, n_skip, n_ctx_train, n_expert_dft, nullptr, log_level);
                // it allocates its graphs in the compute buffers of the main context if the program pairs the two contexts,
                // unless the cache keeps experts in them
                const bool shared = params.speculative.draft.ctx_paired && devs_dft == m.devs &&
                    m.mem.back().compute_shareable && mem_dft.back().compute_shareable;
                for (size_t j = 0; j < devs_dft.size(); j++) {
                    for (size_t i = 0; i < m.devs.size(); i++) {
                        if (devs_dft[j] == m.devs[i]) {
                            m.mem[i].model   += has_draft ? mem_dft[j].model : 0; // an MTP context runs on the weights of the main model
                            m.mem[i].context += mem_dft[j].context;
                            if (shared) {
                                m.dft_own[i]     = (int64_t) std::min(m.mem[i].compute, mem_dft[j].compute);
                                m.mem[i].compute = std::max(m.mem[i].compute, mem_dft[j].compute);
                            } else {
                                m.mem[i].compute += mem_dft[j].compute;
                            }
                        }
                    }
                }
            }
        } catch (const std::exception & e) {
            LOG_WRN("%s: failed to measure the memory use: %s\n", __func__, e.what());
            return false;
        }
        return true;
    };

    auto margin = [&](size_t i) {
        return (int64_t) params.fit_params_target[std::min(i, params.fit_params_target.size() - 1)];
    };
    auto used = [](const common_device_memory_data & d) {
        return (int64_t) (d.model + d.context + d.compute);
    };
    // the host weights that a load reads into the RAM: tensors that are read on demand stay in the mapped file
    auto host_weights = [](const measurement & m) {
        return (int64_t) m.mem.back().model - (int64_t) m.mem.back().model_lazy;
    };
    // the part of the cache that device i gets, as llama_moe_cache splits its size: by --tensor-split if it is given,
    // else by the memory that the device has free when the cache is created, after the model and the context
    auto weight = [&](const measurement & m, size_t i) {
        if (std::any_of(params.tensor_split, params.tensor_split + m.devs.size(), [](float x) { return x != 0.0f; })) {
            return (double) std::max(params.tensor_split[i], 0.0f);
        }
        return (double) std::max<int64_t>(m.mem[i].free - (int64_t) (m.mem[i].model + m.mem[i].context), 1);
    };
    // what device i has left after the margin, and 64 MiB less so that --fit still sees the margin when the free memory moves a little
    // the free memory of an integrated GPU is the RAM, which the host weights need too
    // dft_own: a draft context does not share the compute buffers of the main context
    auto room_dev = [&](const measurement & m, size_t i, bool dft_own = false) {
        const auto & host = m.mem.back();
        const int64_t shared = ggml_backend_dev_type(m.devs[i]) == GGML_BACKEND_DEVICE_TYPE_IGPU ? host_weights(m) + (int64_t) (host.context + host.compute) : 0;
        return m.mem[i].free - used(m.mem[i]) - margin(i) - 64*MiB - shared - (dft_own ? m.dft_own[i] : 0);
    };
    // the largest cache that leaves this on every device, an estimate: a size is checked with the cache in place, see fits
    auto room = [&](const measurement & m, bool dft_own = false) {
        double sum = 0.0;
        for (size_t i = 0; i < m.devs.size(); i++) {
            sum += weight(m, i);
        }
        int64_t res = INT64_MAX;
        for (size_t i = 0; i < m.devs.size(); i++) {
            const int64_t r = room_dev(m, i, dft_own);
            if (r <= 0) {
                return r;
            }
            const double w = weight(m, i);
            if (w > 0.0) {
                res = std::min(res, (int64_t) std::min((double) r*sum/w, 1e18));
            }
        }
        return res == INT64_MAX ? (int64_t) 0 : res;
    };
    // whether a measurement with the cache in place leaves the margin on every device
    // it has the cache of each device as llama_moe_cache splits it, and the compute buffers of a draft context that cannot share those of the cache
    auto fits = [&](const measurement & mc) {
        for (size_t i = 0; i < mc.devs.size(); i++) {
            if (room_dev(mc, i) < 0) {
                return false;
            }
        }
        return true;
    };

    auto & tbo = params.tensor_buft_overrides;
    const bool   placement_user = !tbo.empty() && tbo[0].pattern != nullptr;
    const size_t size_user      = params.moe_cache_size;

    // the params as given, if no cache can be set up
    const int32_t         n_ubatch_user     = params.n_ubatch;
    const int32_t         n_batch_user      = params.n_batch;
    const int32_t         n_ubatch_dft_user = params.speculative.draft.n_ubatch; // 0: the draft context has the ubatch of the main context
    const llama_load_mode load_mode_user    = params.load_mode;
    const float           cpu_share_user    = params.moe_cache_cpu_share;
    const int32_t         threads_user[]    = { params.cpuparams.n_threads, params.cpuparams_batch.n_threads };
    auto restore = [&]() {
        if (!placement_user && !tbo.empty()) {
            tbo[0] = { nullptr, nullptr };
        }
        params.moe_cache_size             = size_user;
        params.n_ubatch                   = n_ubatch_user;
        params.n_batch                    = n_batch_user;
        params.speculative.draft.n_ubatch = n_ubatch_dft_user;
        params.load_mode                  = load_mode_user;
        params.moe_cache_cpu_share        = cpu_share_user;
        params.cpuparams.n_threads        = threads_user[0];
        params.cpuparams_batch.n_threads  = threads_user[1];
    };

    // without the cache first: what the model needs as it is
    measurement m;
    params.moe_cache_size = 0;
    const bool measured = measure(m);
    params.moe_cache_size = size_user;
    if (!measured) {
        return;
    }
    if (m.devs.empty() || m.n_expert == 0) {
        LOG_WRN("%s: %s, nothing is changed\n", __func__, m.devs.empty() ? "no device to offload to" : "the model has no experts");
        return;
    }
    const int64_t host_before = host_weights(m);

    std::string line_placement = "kept as given";
    if (!placement_user) {
        bool fits = true;
        int64_t free_sum = 0;
        int64_t used_sum = 0;
        for (size_t i = 0; i < m.devs.size(); i++) {
            fits      = fits && room_dev(m, i) + 64*MiB >= 0;
            free_sum += m.mem[i].free;
            used_sum += used(m.mem[i]);
        }
        if (fits && size_user == 0) {
            LOG_INF("%s: the model fits in the device memory (%" PRId64 " of %" PRId64 " MiB free), no experts are kept in the CPU and the MoE cache is not used\n",
                __func__, used_sum/MiB, free_sum/MiB);
            return;
        }

        // all the experts in the CPU, as -cmoe
        if (tbo.size() < llama_max_tensor_buft_overrides()) {
            tbo.resize(llama_max_tensor_buft_overrides(), { nullptr, nullptr });
        }
        tbo[0] = llm_ffn_exps_cpu_override();
        params.moe_cache_size = 0;
        const bool ok = measure(m);
        params.moe_cache_size = size_user;
        if (!ok || (room(m) <= 0 && size_user == 0)) {
            restore();
            LOG_WRN("%s: the model does not fit in the device memory without its experts either, nothing is changed\n", __func__);
            return;
        }
        line_placement = string_format("all, as -cmoe (the model needs %" PRId64 " MiB, the devices have %" PRId64 " MiB free)", used_sum/MiB, free_sum/MiB);
    }
    const int64_t host_model   = host_weights(m);
    const int64_t host_experts = placement_user ? host_model : host_model - host_before;

    // ubatch: a prompt uploads the experts that it uses once per ubatch, so larger is faster, and the compute buffers of the devices grow with it
    // devices that lend their compute buffers to the cache while only small ubatches run (see llama_moe_cache::borrow) lose no cache to them during generation:
    // there the largest of 8192, 4096, 2048 and 1024 is taken that costs at most half of the room of the cache, and the batch size grows with it if it is not given
    // on other devices: the batch size (at most 2048) or 1024, when it costs at most a quarter of the room of the cache
    // a draft context has compute buffers of its own when the cache keeps experts in those of the main context, which is taken as given for the larger ubatches
    // its ubatch does not grow with the one of the main context, unless it is given: it has no MoE cache, so it uploads no experts per ubatch,
    // and its larger compute buffers would take memory from the cache of the main context
    // a preset can set the ubatch and the batch size too
    static const int32_t n_ubatch_default = common_params().n_ubatch;
    static const int32_t n_batch_default  = common_params().n_batch;
    // the ubatches of up to n_lent tokens keep experts in the compute buffers, 0 if a device does not lend its buffer or with more sequences than that
    uint32_t n_lent = m.devs.empty() ? 0 : UINT32_MAX;
    for (size_t i = 0; i < m.devs.size(); i++) {
        n_lent = std::min(n_lent, m.mem[i].moe_borrow_n_tokens);
    }
    if ((uint32_t) std::max(params.n_parallel, 1) > n_lent) {
        n_lent = 0;
    }
    // the size of the experts that the cache keeps in the compute buffers during generation with the current params
    // measured with the cache in place, at the size that it has if a draft context shares the compute buffers: a smaller cache keeps at least as many layers there
    measurement m_cache; // the last measurement with the cache in place, without one if there is none
    auto measure_lent = [&](const measurement & m) {
        m_cache = m;
        if (n_lent == 0 || params.n_ubatch <= (int32_t) n_lent) {
            return (int64_t) 0;
        }
        const int64_t size = size_user > 0 ? (int64_t) size_user : std::min(room(m) - 8*MiB, host_model);
        if (size <= 0) {
            return (int64_t) 0;
        }
        params.moe_cache_size = (size_t) size;
        measurement mc;
        const bool ok = measure(mc);
        params.moe_cache_size = size_user;
        if (!ok) {
            return (int64_t) 0;
        }
        int64_t res = 0;
        for (size_t i = 0; i < mc.devs.size(); i++) {
            res += (int64_t) mc.mem[i].moe_borrow;
        }
        m_cache = mc;
        return res;
    };
    int64_t lent = -1; // not measured
    const bool    ubatch_fit = !keep.n_ubatch && params.n_ubatch == n_ubatch_default;
    const int32_t b_base     = params.n_batch;
    if (ubatch_fit) {
        const int32_t ub_base   = params.n_ubatch;
        // the draft context keeps this ubatch while the one of the main context is raised
        // m is measured with it: a draft ubatch that is not given is the one of the main context
        if ((has_draft || spec_mtp) && n_ubatch_dft_user == 0) {
            params.speculative.draft.n_ubatch = ub_base;
        }
        if (std::any_of(m.dft_own.begin(), m.dft_own.end(), [](int64_t v) { return v > 0; })) {
            lent = measure_lent(m);
        }
        const int64_t room_base = room(m, lent > 0);
        // the batch size limits the ubatch, unless it can grow with it
        const bool    b_free = n_lent > 0 && !keep.n_batch && b_base == n_batch_default;
        const int32_t ub_max = b_free ? 8192 : n_lent > 0 ? b_base : std::min(b_base, (int32_t) 2048);
        int32_t ub_prev = 0;
        for (int32_t ub : { 8192, 4096, 2048, 1024 }) {
            ub = std::min(ub, ub_max);
            if (ub == ub_prev || ub <= ub_base || params.n_ubatch != ub_base || (params.n_ctx > 0 && ub > params.n_ctx)) {
                continue;
            }
            ub_prev = ub;
            params.n_ubatch       = ub;
            params.n_batch        = std::max(b_base, ub);
            params.moe_cache_size = 0;
            measurement m_ub;
            bool ok = measure(m_ub);
            params.moe_cache_size = size_user;
            if (ok && size_user > 0) {
                // a size that is given: the ubatch has to leave the margin on every device with that cache in place
                measurement mc_ub;
                ok = measure(mc_ub) && fits(mc_ub);
            } else if (ok) {
                // the size follows the ubatch, it is checked with the cache in place below
                const int64_t room_ub = room(m_ub, n_lent > 0);
                ok = room_base - room_ub <= room_base/(n_lent > 0 ? 2 : 4);
            }
            if (ok) {
                m    = m_ub;
                lent = -1;
            } else {
                params.n_ubatch = ub_base;
                params.n_batch  = b_base;
            }
        }
        if (params.n_ubatch == ub_base) {
            // not raised: the draft ubatch stays as given
            params.speculative.draft.n_ubatch = n_ubatch_dft_user;
        }
    }
    if (lent < 0) {
        lent = measure_lent(m);
    }

    // load mode: the lookup within the graph and the fastest uploads need the host experts in pinned memory of the device (CUDA only)
    bool cuda = true;
    bool igpu = false;
    for (ggml_backend_dev_t dev : m.devs) {
        cuda = cuda && strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0;
        igpu = igpu || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU;
    }
    const int64_t ram_avail = (int64_t) llama_get_memory_available();
    const int64_t ram_need  = host_model + (int64_t) (m.mem.back().context + m.mem.back().compute);
    std::string line_load = string_format("%s, kept as given", llama_load_mode_name(params.load_mode));
    if (!keep.load_mode) {
        if (cuda && !params.no_host && ram_avail > 0 && ram_need + 4096*MiB <= ram_avail) {
            // without direct I/O the file stays in the page cache and the next load is fast, if the RAM holds it next to the pinned copy
            params.load_mode = 2*ram_need + 4096*MiB <= ram_avail ? LLAMA_LOAD_MODE_NONE : LLAMA_LOAD_MODE_DIRECT_IO;
            line_load = string_format("%s (%" PRId64 " MiB of host weights in pinned memory, %" PRId64 " MiB of RAM available)",
                llama_load_mode_name(params.load_mode), host_model/MiB, ram_avail/MiB);
        } else {
            line_load = string_format("%s (%s)", llama_load_mode_name(params.load_mode),
                !cuda ? "pinned host experts only help the CUDA backend" :
                params.no_host ? "--no-host" : "the host weights + 4096 MiB do not fit in the available RAM");
        }
    }
    const bool pinned = cuda && !params.no_host && (params.load_mode == LLAMA_LOAD_MODE_NONE ||
        params.load_mode == LLAMA_LOAD_MODE_MLOCK || params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    // CPU share: not chosen here, it stays 0. Whether the CPU helps with the misses depends on the machine (its RAM against the
    // link to the device, what the calls of the host cost) and is not measured here: scripts/moe-cache-tune.py measures it
    // the script is named while the cache holds less than half of the experts: with most of them cached a share only costs
    // the compute buffers that are lent to the cache hold experts during generation too
    const int64_t size_first = size_user > 0 ? (int64_t) size_user : std::min(room(m, lent > 0) - 8*MiB, host_model);
    const double  cached     = host_experts > 0 ? std::min((double) (size_first + lent)/(double) host_experts, 1.0) : 1.0;
    std::string line_share = string_format("%.2f, kept as given", (double) params.moe_cache_cpu_share);
    bool tune_hint = false;
    if (!keep.cpu_share) {
        // not on an integrated GPU: the device copies the misses within the RAM, faster than the CPU computes them
        // not with host experts that the RAM cannot hold: the CPU would read them from the file
        tune_hint  = !igpu && cached < 0.5 && (pinned || (ram_avail > 0 && ram_need <= ram_avail));
        line_share = string_format("%.2f (not measured on this machine)", (double) params.moe_cache_cpu_share);
    }

    // threads: the CPU share runs within the graph only if the threads leave 2 CPUs free
    // decode runs on --threads; --threads-batch only matters for ubatches of 2 to 8 tokens
    const int32_t n_cpu = (int32_t) std::thread::hardware_concurrency();
    std::string line_threads = string_format("%d, batch %d (not changed)", params.cpuparams.n_threads, params.cpuparams_batch.n_threads);
    if (params.moe_cache_cpu_share > 0.0f && pinned && m.devs.size() == 1 && n_cpu > 2) {
        const int32_t limit = n_cpu - 2;
        if (params.cpuparams.n_threads > limit && keep.threads) {
            line_threads = string_format("%d, batch %d (kept as given, fewer than 2 of %d CPUs are free for a CPU share within the graph)",
                params.cpuparams.n_threads, params.cpuparams_batch.n_threads, n_cpu);
        } else {
            bool changed = false;
            if (params.cpuparams.n_threads > limit) {
                params.cpuparams.n_threads = limit;
                changed = true;
            }
            if (!keep.threads_batch && params.cpuparams_batch.n_threads > limit) {
                params.cpuparams_batch.n_threads = limit;
                changed = true;
            }
            line_threads = string_format("%d, batch %d (%s, 2 of %d CPUs stay free for the CPU share within the graph)",
                params.cpuparams.n_threads, params.cpuparams_batch.n_threads, changed ? "lowered" : "not changed", n_cpu);
        }
    }

    // cache size: what the devices have left, checked with the cache in place
    std::string line_size = string_format("%zu, kept as given", (size_t) (size_user/MiB));
    if (size_user == 0) {
        // size_first is 8 MiB under the room: the state of the cache on the device is not part of its size
        int64_t size = size_first;
        bool    ok   = false;
        bool    used_cache = true;
        for (int i = 0; i < 8 && size > 0 && !ok; i++) {
            params.moe_cache_size = (size_t) size;
            measurement mc;
            if (!measure(mc)) {
                break;
            }
            m_cache = mc;
            // the device that is short lowers the size by its part of the cache
            double scale = 1.0;
            int64_t cache = 0;
            for (size_t id = 0; id < mc.devs.size(); id++) {
                const int64_t cache_dev = (int64_t) mc.mem[id].context - (int64_t) m.mem[id].context;
                const int64_t deficit   = -room_dev(mc, id);
                cache += cache_dev;
                if (deficit > 0) {
                    scale = std::min(scale, cache_dev > deficit ? (double) (cache_dev - deficit)/(double) cache_dev : 0.0);
                }
            }
            used_cache = cache > 0;
            ok         = used_cache && scale == 1.0;
            if (!ok) {
                // reduce more on each retry until the cache fits: it has whole slots, only a sufficiently large reduction frees one
                size = used_cache ? (int64_t) ((double) size*scale) - ((8*MiB) << i) : 0;
            }
        }
        if (!ok) {
            restore();
            LOG_WRN("%s: %s, nothing is changed\n", __func__,
                used_cache ? "the devices have no room for a MoE cache" : "no layer keeps all of its experts in the CPU");
            return;
        }
        params.moe_cache_size = (size_t) size;
        if (m.devs.size() == 1) {
            const auto & d = m.mem[0];
            line_size = string_format("%" PRId64 " (%" PRId64 " free - %" PRId64 " model - %" PRId64 " context - %" PRId64 " compute - %" PRId64 " margin - 72, at most the %" PRId64 " MiB of host weights)",
                size/MiB, d.free/MiB, (int64_t) d.model/MiB, (int64_t) d.context/MiB, (int64_t) m_cache.mem[0].compute/MiB, margin(0)/MiB, host_model/MiB);
        } else {
            line_size = string_format("%" PRId64 " (what %zu devices have free after the model, the context, the compute buffers and the margins)", size/MiB, m.devs.size());
        }
    }

    const bool  ub_dft_kept = params.speculative.draft.n_ubatch != n_ubatch_dft_user;
    std::string line_ubatch = string_format("%d, kept as given", params.n_ubatch);
    if (ubatch_fit) {
        int64_t compute    = 0;
        int64_t experts    = 0;
        bool    dft_shared = false;
        for (size_t i = 0; i < m_cache.devs.size(); i++) {
            compute   += (int64_t) m_cache.mem[i].compute;
            experts   += (int64_t) m_cache.mem[i].moe_borrow;
            dft_shared = dft_shared || m_cache.dft_own[i] > 0;
        }
        line_ubatch = string_format("%d%s%s (%" PRId64 " MiB of compute buffers on the devices%s%s)", params.n_ubatch,
            params.n_batch != b_base ? string_format(", with --batch-size %d", params.n_batch).c_str() : "",
            ub_dft_kept ? string_format(", the draft context keeps %d", params.speculative.draft.n_ubatch).c_str() : "", compute/MiB,
            dft_shared ? ", shared with the draft context" : "",
            experts > 0 ? string_format(", the cache keeps %" PRId64 " MiB of experts in them during generation", experts/MiB).c_str() : "");
    }

    LOG_INF("%s: MoE cache arguments, %" PRId64 " MiB of %s in the CPU:\n", __func__, host_experts/MiB, placement_user ? "weights" : "experts");
    LOG_INF("%s:   experts in the CPU     : %s\n", __func__, line_placement.c_str());
    LOG_INF("%s:   --ubatch-size          : %s\n", __func__, line_ubatch.c_str());
    LOG_INF("%s:   --load-mode            : %s\n", __func__, line_load.c_str());
    LOG_INF("%s:   --moe-cache-cpu-share  : %s\n", __func__, line_share.c_str());
    LOG_INF("%s:   --threads              : %s\n", __func__, line_threads.c_str());
    LOG_INF("%s:   --moe-cache-mib        : %s\n", __func__, line_size.c_str());
    LOG_INF("%s: same as: %s--moe-cache-mib %zu --moe-cache-cpu-share %.2f -lm %s -t %d -tb %d -ub %d%s%s\n", __func__, placement_user ? "" : "-cmoe ",
        (size_t) (params.moe_cache_size/MiB), (double) params.moe_cache_cpu_share, llama_load_mode_name(params.load_mode),
        params.cpuparams.n_threads, params.cpuparams_batch.n_threads, params.n_ubatch,
        params.n_batch != n_batch_user ? string_format(" -b %d", params.n_batch).c_str() : "",
        ub_dft_kept ? string_format(" --spec-draft-n-ubatch %d", params.speculative.draft.n_ubatch).c_str() : "");
    if (tune_hint) {
        const double part = host_experts > 0 ? (double) ((int64_t) params.moe_cache_size + std::max<int64_t>(lent, 0))/(double) host_experts : 1.0;
        LOG_INF("%s: the cache holds %.0f%% of the %s in the CPU: --moe-cache-cpu-share may be faster on this machine, "
                "scripts/moe-cache-tune.py measures it (see docs/moe-cache.md)\n",
                __func__, 100.0*std::min(part, 1.0), placement_user ? "weights" : "experts");
    }
}

void common_fit_apply(common_params & params, llama_model_params & mparams, llama_context_params & cparams) {
    if (!params.fit_params) {
        return;
    }

    if (params.n_ubatch_grown) {
        // e.g. a server waking from sleep: fit at the default ubatch again, then grow into what is free now
        params.n_ubatch        = common_params().n_ubatch;
        params.n_ubatch_grown  = false;
        cparams.n_ubatch       = params.n_ubatch;
    }

    COM_TRC("%s", "fitting params to device memory ...\n");
    COM_TRC("%s", "(for bugs during this step try to reproduce them with -fit off, or provide --verbose logs if the bug only occurs with -fit on)\n");

    // the draft context is created from the same base params and follows the main context, fit both together
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp  = std::find(params.speculative.types.begin(), params.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    common_params params_dft = common_base_params_to_speculative(params);

    auto mparams_dft = common_model_params_to_llama(params_dft);
    auto cparams_dft = common_context_params_to_llama(params_dft);
    if (spec_mtp) {
        cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }
    cparams_dft.n_rs_seq = 0;
    if (const uint32_t n_ubatch_dft = common_fit_block_draft_n_ubatch(params); n_ubatch_dft > 0 && n_ubatch_dft < cparams_dft.n_ubatch) {
        COM_INF("fit: the block drafter is measured at its draft n_ubatch = %u, not the target's %u (LLAMA_FIT_DRAFT_UBATCH=0 to measure at the target's)\n",
            n_ubatch_dft, cparams_dft.n_ubatch);
        cparams_dft.n_ubatch = n_ubatch_dft;
    }

    const common_fit_extra_model extra = {
        /*.paths_model    =*/ params_dft.model.get_paths(),
        /*.mparams        =*/ &mparams_dft,
        /*.cparams        =*/ &cparams_dft,
        /*.shares_model   =*/ !has_draft, // an MTP context runs on the weights of the main model
        /*.shares_compute =*/ params.speculative.draft.ctx_paired,
    };

    const common_params_fit_status status = common_fit_params(params.model.get_paths(), &mparams, &cparams,
        params.tensor_split,
        params.tensor_buft_overrides.data(),
        params.fit_params_target.data(),
        params.fit_params_min_ctx,
        has_draft || spec_mtp ? &extra : nullptr,
        params.moe_cache_auto,
        params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR);

    if (status == COMMON_PARAMS_FIT_STATUS_SUCCESS) {
        const ggml_log_level log_level = params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR;
        common_fit_one_gpu(params, mparams, cparams, has_draft || spec_mtp ? &extra : nullptr, log_level);
        if (mparams.split_mode == LLAMA_SPLIT_MODE_NONE && params.speculative.draft.devices.empty()) {
            // the draft or MTP context inherits the placement from params, grow the ubatch with it on the same GPU
            mparams_dft.split_mode   = LLAMA_SPLIT_MODE_NONE;
            mparams_dft.main_gpu     = mparams.main_gpu;
            mparams_dft.tensor_split = nullptr;
        }
        // after the one-GPU placement, so the ubatch grows into what is left on the GPU the model loads on
        common_fit_apply_ubatch(params, mparams, cparams, has_draft || spec_mtp ? &extra : nullptr, log_level);
        common_fit_apply_moe_cache_ubatch(params, mparams, cparams, has_draft || spec_mtp, log_level);
    }
}

// The fit tries powers of two. If doubling failed, try the smallest 64-row
// multiple that removes one pass over the host experts in a full batch.
// Require the fit-ubatch API so an explicit -ub or -fitu off always wins.
static int64_t common_host_memory_available();

template<class Params, class Measure>
static void common_fit_one_less_pass(const Params & params, const llama_model * model,
                                     const llama_model_params & mp, llama_context_params & cp, Measure measure) {
    using devices = std::vector<ggml_backend_dev_t>;
    if constexpr (std::is_invocable_v<Measure, const std::vector<std::string> &, const llama_model_params *,
                  const llama_context_params *, devices &, uint32_t &, uint32_t &, uint32_t &, uint32_t &, ggml_log_level>) {
        static const bool enabled = [] {
            const char * s = std::getenv("LLAMA_FIT_FEWER_PASSES");
            return s && std::strcmp(s, "1") == 0;
        }();
        if (!enabled || !params.fit_params || !params.fit_ubatch || params.n_ubatch_set ||
                params.fit_params_target.empty() || mp.main_gpu != 0 || mp.no_alloc || !mp.tensor_buft_overrides ||
                !mp.tensor_buft_overrides->pattern || cp.moe_cache_size || cp.embeddings || !cp.offload_kqv ||
                cp.n_seq_max != 1 || cp.n_ubatch != 512 || cp.n_batch <= 2*cp.n_ubatch || cp.n_batch > 4096 ||
                !params.lora_adapters.empty() || !params.mmproj.path.empty() || params.speculative.has_dft() ||
                std::any_of(params.speculative.types.begin(), params.speculative.types.end(),
                            [](auto t) { return t != COMMON_SPECULATIVE_TYPE_NONE; }) ||
                llama_model_n_devices(model) != 1 || !llama_model_n_expert(model) || llama_model_n_swa(model)) {
            return;
        }
        const auto dev = llama_model_get_device(model, 0);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU ||
                std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") != 0) {
            return;
        }
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            const auto other = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(other);
            if (other != dev && (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
                return;
            }
        }

        const uint32_t passes = (cp.n_batch - 1)/cp.n_ubatch + 1;
        auto trial = cp;
        trial.n_ubatch = ((cp.n_batch - 1)/(passes - 1)/64 + 1)*64;
        if (trial.n_ubatch >= 2*cp.n_ubatch) {
            return;
        }

        // Probe the final placement, including any partially spilled layer.
        // Weights are already loaded and excluded from the live free readings.
        auto probe = mp;
        probe.progress_callback = nullptr;
        probe.progress_callback_user_data = nullptr;
        try {
            devices devs;
            uint32_t ngl = 0, skip = 0, ctx = 0, experts = 0;
            const auto mem = measure(params.model.get_paths(), &probe, &trial, devs,
                                     ngl, skip, ctx, experts, GGML_LOG_LEVEL_ERROR);
            if (devs.size() != 1 || devs[0] != dev || mem.size() != 2 || mem[0].free <= 0) {
                return;
            }
            const auto host_free = common_host_memory_available();
            if (host_free <= 0 || uint64_t(host_free) < (1ull << 30) + mem[1].context + mem[1].compute ||
                    uint64_t(mem[0].free) < params.fit_params_target[0] + mem[0].context + mem[0].compute) {
                return;
            }
            COM_INF("MoE fit: %u -> %u prompt passes at n_ubatch = %u (unset LLAMA_FIT_FEWER_PASSES to keep the fitted width)\n",
                    passes, passes - 1, trial.n_ubatch);
            cp.n_ubatch = trial.n_ubatch;
        } catch (const std::runtime_error & e) {
            COM_WRN("keeping n_ubatch = %u after prompt fit probe failed: %s\n", cp.n_ubatch, e.what());
        }
    }
}

// layer-major MoE cache prompts (llama_context::decode_layer_major) copy each host expert once per batch, so a batch of two
// ubatches (the default n_batch 2048 at -ub 1024, or Studio's -b 2 x ub next to an MTP drafter) still uploads the spilled experts
// of an 8K prompt four or more times. With a MoE cache, n_batch grows to the largest multiple of itself up to
// LLAMA_MOE_LAYER_MAJOR_BATCH (default 4096, 0 keeps n_batch) when n_ubatch divides it, so the outputs do not change; the context
// keeps the device memory a group needs out of the MoE cache. LLAMA_MOE_LAYER_MAJOR=0, LLAMA_MOE_LAYER_MAJOR_SERVER=0, embeddings, or a model split over
// several GPUs keep n_batch.
// LLAMA_MOE_LAYER_MAJOR_STRIDE: =1 engages for NemoChonk models only (general.architecture of the model file), =all for any model
static bool common_lm_stride_enabled(const common_params & params) {
    const char * e = getenv("LLAMA_MOE_LAYER_MAJOR_STRIDE");
    if (e == nullptr) {
        return false;
    }
    if (strcmp(e, "all") == 0) {
        return true;
    }
    if (strcmp(e, "1") != 0 || params.model.path.empty()) {
        return false;
    }
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * gctx = gguf_init_from_file(params.model.path.c_str(), gp);
    if (gctx == nullptr) {
        return false;
    }
    const int64_t kid = gguf_find_key(gctx, "general.architecture");
    const bool ok = kid >= 0 && gguf_get_kv_type(gctx, kid) == GGUF_TYPE_STRING && strcmp(gguf_get_val_str(gctx, kid), "nemochonk") == 0;
    gguf_free(gctx);
    if (!ok) {
        LOG_INF("%s: LLAMA_MOE_LAYER_MAJOR_STRIDE=1 applies to NemoChonk models only (=all for any model), kept off\n", __func__);
    }
    return ok;
}

static void common_fit_apply_lm_batch(common_params & params, const llama_model_params & mparams, llama_context_params & cparams) {
    if (cparams.moe_cache_size == 0 || params.embedding) {
        return;
    }
    if (mparams.split_mode != LLAMA_SPLIT_MODE_NONE) {
        int n_gpu = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            const auto type = ggml_backend_dev_type(ggml_backend_dev_get(i));
            n_gpu += type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
        }
        const char * srv = getenv("LLAMA_MOE_LAYER_MAJOR_SERVER");
        if (n_gpu > 1 && (srv == nullptr || atoi(srv) == 0)) {
            return;
        }
    }
    if (const char * e = getenv("LLAMA_MOE_LAYER_MAJOR"); e != nullptr && strcmp(e, "auto") != 0 && atoi(e) == 0) {
        return;
    }
    const char * srv = getenv("LLAMA_MOE_LAYER_MAJOR_SERVER");
    int32_t n_batch = srv != nullptr && atoi(srv) == 0 ? 0 : 4096;
    if (const char * e = getenv("LLAMA_MOE_LAYER_MAJOR_BATCH")) {
        n_batch = std::max(0, atoi(e));
    }
    if (cparams.n_ctx > 0) {
        n_batch = std::min<int32_t>(n_batch, (int32_t) cparams.n_ctx);
    }
    // a multiple of the old n_batch, which n_ubatch divides: the ubatch boundaries of a prompt stay where they were, so the
    // outputs stay bit-identical (e.g. -b 2048 -ub 1536 is kept, -b 1792 -ub 896 grows to 3584)
    const int32_t n_batch_old = params.n_batch;
    // already split by a stride (see below): keep it
    if (params.n_ubatch_stride > 0) {
        return;
    }
    // LLAMA_MOE_LAYER_MAJOR_STRIDE=1 (NemoChonk models only; =all for any model): when n_ubatch does not divide n_batch
    // (Studio's -b 2048 -ub 1536 NemoChonk plan) grow n_batch all the same and split each one-sequence batch in pieces of the old
    // n_batch (llama_batch_allocr::set_ubatch_stride), so the ubatches stay 1536, 512, 1536, 512, ... and the outputs bit-identical,
    // while a layer-major group spans several old batches (one expert sweep for up to LLAMA_MOE_LAYER_MAJOR_BATCH tokens instead of
    // two per 2048). Unset or 0: n_batch is kept, as before.
    if (n_batch_old > 0 && params.n_ubatch > 0 && n_batch_old % params.n_ubatch != 0 && common_lm_stride_enabled(params)) {
        const int32_t n_batch_s = n_batch - n_batch % n_batch_old;
        if (n_batch_s > n_batch_old && n_batch_s >= 2*params.n_ubatch) {
            params.n_batch          = n_batch_s;
            cparams.n_batch         = (uint32_t) n_batch_s;
            params.n_ubatch_stride  = n_batch_old;
            cparams.n_ubatch_stride = (uint32_t) n_batch_old;
            LOG_INF("%s: MoE cache: ubatches split as in batches of %d tokens (LLAMA_MOE_LAYER_MAJOR_STRIDE)\n", __func__, n_batch_old);
            LOG_INF("%s: MoE cache: n_batch = %d for layer-major prompts (LLAMA_MOE_LAYER_MAJOR_BATCH=0 keeps it)\n", __func__, n_batch_s);
        }
        return;
    }
    if (n_batch_old <= 0 || params.n_ubatch <= 0 || n_batch_old % params.n_ubatch != 0) {
        return;
    }
    n_batch -= n_batch % n_batch_old;
    if (n_batch <= n_batch_old || n_batch < 2*params.n_ubatch) {
        return;
    }
    params.n_batch  = n_batch;
    cparams.n_batch = (uint32_t) n_batch;
    LOG_INF("%s: MoE cache: n_batch = %d for layer-major prompts (LLAMA_MOE_LAYER_MAJOR_BATCH=0 keeps it)\n", __func__, n_batch);
}

common_init_result::common_init_result(common_params & params, bool model_only) :
    pimpl(new impl{}) {
    common_moe_cache_fit(params);

    // with --fit the MoE cache load mode is decided after the fit has placed the experts
    auto mparams = common_model_params_to_llama_impl(params, params.fit_params);
    auto cparams = common_context_params_to_llama(params);

    common_fit_apply(params, mparams, cparams);
    common_fit_apply_lm_batch(params, mparams, cparams);

    if (params.fit_params) {
        // the fit may have reduced the MoE cache (it gets the memory left after the layers, it never grows it), the load mode below follows the fitted size
        params.moe_cache_size = std::min(params.moe_cache_size, cparams.moe_cache_size);

        // decide on the params the model is loaded with, whatever the fit status: a failed or skipped fit leaves the user placement, which then decides like the path without --fit
        // the fitted overrides live in params.tensor_buft_overrides, which mparams points to
        mparams.load_mode = common_moe_cache_load_mode(params, mparams.load_mode, mparams.n_gpu_layers, common_experts_on_offloaded_host(params, mparams.tensor_buft_overrides, mparams.n_gpu_layers));
    }

    if (params.fit_params && params.moe_cache_auto) {
        // the fit writes its expert placement into params, keep the cache size it chose with it, so that a reload from params (e.g. the server waking from sleep) gets the same cache
        params.moe_cache_size = cparams.moe_cache_size;
        params.moe_cache_auto = false;
    } else if (params.moe_cache_auto) {
        LOG_WRN("%s: --moe-cache-mib auto needs --fit on, not using a MoE cache\n", __func__);
    }

    // the draft loads after the target model: without a split of its own it would follow the target's fitted split (or the
    // free memory left by the target), not the placement the fit priced
    if (params.fit_params && params.speculative.has_dft() && common_fit_extra_split(params.speculative.draft.tensor_split, 128)) {
        std::string ts;
        for (size_t i = 0; i < 128 && params.speculative.draft.tensor_split[i] > 0.0f; i++) {
            ts += (ts.empty() ? "" : ",") + std::to_string(int64_t(params.speculative.draft.tensor_split[i]));
        }
        COM_INF("fit: loading the draft model with the split it was measured with: %s (LLAMA_FIT_DRAFT_SPLIT=0 to inherit the target's)\n", ts.c_str());
    }

    llama_model * model = common_fit_refuses_load() ? nullptr : common_model_load(params.model.get_paths(), mparams);
    if (model == NULL) {
        return;
    }

    pimpl->model.reset(model);

    if (model_only) {
        return;
    }

    // common_fit_one_less_pass calls it without `loaded`, and compiles to nothing for a function it cannot call that way
    const auto common_get_device_memory_data = [](const std::vector<std::string> & paths, const llama_model_params * mp, const llama_context_params * cp,
            std::vector<ggml_backend_dev_t> & devs, uint32_t & ngl, uint32_t & ngl_skip, uint32_t & n_ctx_train, uint32_t & n_expert, ggml_log_level log_level) {
        return ::common_get_device_memory_data(paths, mp, cp, devs, ngl, ngl_skip, n_ctx_train, n_expert, nullptr, log_level);
    };
    common_fit_one_less_pass(params, model, mparams, cparams, common_get_device_memory_data);

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // these decision models return a score for each token via the embeddings output
    // TODO: maybe improve this in the future
    const auto decision_type = common_get_decision_type(model);
    // minicpm-ocr-jev reads its class scores from the pooled output, the pooling type is the one of the GGUF
    if (decision_type == COMMON_DECISION_TYPE_LAYA || decision_type == COMMON_DECISION_TYPE_KEV || decision_type == COMMON_DECISION_TYPE_CLEF ||
        decision_type == COMMON_DECISION_TYPE_CLEF_OMNI ||
        decision_type == COMMON_DECISION_TYPE_LFM2_D1_OMNI || decision_type == COMMON_DECISION_TYPE_VLLM_DECISION2 ||
        decision_type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV) {
        const auto pooling_type = decision_type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV ? LLAMA_POOLING_TYPE_UNSPECIFIED : LLAMA_POOLING_TYPE_NONE;

        params.embedding    = true;
        params.pooling_type = pooling_type;

        cparams.embeddings            = true;
        cparams.pooling_type          = pooling_type;
        cparams.n_outputs_max         = cparams.n_batch;
        cparams.n_outputs_max_per_seq = 1;

        LOG_INF("%s", "decision model reads the embeddings output, enabling embedding mode\n");
    }

    // 0 is n_batch
    if ((decision_type == COMMON_DECISION_TYPE_LFM3_D1 || decision_type == COMMON_DECISION_TYPE_LFM3_D1_OMNI) && cparams.n_outputs_max != 0) {
        cparams.n_outputs_max = std::max(cparams.n_outputs_max, (uint32_t) COMMON_DECISION_LFM3_D1_MAX_OUTPUTS);
    }

    if (llama_model_classifier_free_guidance(model)) {
        params.kv_unified   = true;
        cparams.kv_unified  = true;
        cparams.n_seq_max  *= 2;
    }

    // embeddings need the whole batch in one ubatch, so n_batch must not be larger than n_ubatch
    // (server.cpp does this check for --embedding, but before the model is loaded)
    if (cparams.embeddings && cparams.n_batch > cparams.n_ubatch) {
        LOG_WRN("embeddings enabled: setting n_batch = n_ubatch = %u\n", cparams.n_ubatch);
        cparams.n_batch = cparams.n_ubatch;
        params.n_batch  = params.n_ubatch;
    }

    // load and optionally apply lora adapters
    for (auto & la : params.lora_adapters) {
        llama_adapter_lora_ptr lora;
        lora.reset(llama_adapter_lora_init(model, la.path.c_str()));
        if (lora == nullptr) {
            COM_ERR("failed to load lora adapter '%s'\n", la.path.c_str());
            return;
        }

        char buf[1024];
        la.ptr = lora.get();
        llama_adapter_meta_val_str(la.ptr, "adapter.lora.task_name", buf, sizeof(buf));
        la.task_name = buf;
        llama_adapter_meta_val_str(la.ptr, "adapter.lora.prompt_prefix", buf, sizeof(buf));
        la.prompt_prefix = buf;
        pimpl->lora.emplace_back(std::move(lora)); // copy to list of loaded adapters
    }

    // updates params.sampling
    // TODO: fix naming
    common_init_sampler_from_model(model, params.sampling);

    if (params.sampling.ignore_eos && llama_vocab_eos(vocab) == LLAMA_TOKEN_NULL) {
        COM_WRN("%s", "vocab does not have an EOS token, ignoring --ignore-eos\n");
        params.sampling.ignore_eos = false;
    }

    // initialize once
    for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); i++) {
        if (llama_vocab_is_eog(vocab, i)) {
            COM_TRC("added %s logit bias = %f\n", common_token_to_piece(vocab, i).c_str(), -INFINITY);
            params.sampling.logit_bias_eog.push_back({i, -INFINITY});
        }
    }

    if (params.sampling.ignore_eos) {
        // add EOG biases to the active set of logit biases
        params.sampling.logit_bias.insert(
                params.sampling.logit_bias.end(),
                params.sampling.logit_bias_eog.begin(), params.sampling.logit_bias_eog.end());
    }

    // init the backend samplers as part of the context creation
    pimpl->samplers.resize(cparams.n_seq_max);
    pimpl->samplers_seq_config.resize(cparams.n_seq_max);

    for (int i = 0; i < (int) cparams.n_seq_max; ++i) {
        pimpl->samplers[i].reset(common_sampler_init(model, params.sampling));
        pimpl->samplers_seq_config[i] = { i, common_sampler_get(pimpl->samplers[i].get()) };
    }

    if (params.sampling.backend_sampling) {
        cparams.samplers   = pimpl->samplers_seq_config.data();
        cparams.n_samplers = pimpl->samplers_seq_config.size();
    }

    llama_context * lctx = llama_init_from_model(model, cparams);
    if (lctx == NULL) {
        COM_ERR("failed to create context with model '%s'\n", params.model.path.c_str());
        return;
    }

    pimpl->context.reset(lctx);

    set_process_priority(params.cpuparams.priority);

    pimpl->threadpools.init(lctx, params);
}

llama_model * common_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_init_result::context() {
    return pimpl->context.get();
}

common_sampler * common_init_result::sampler(llama_seq_id seq_id) {
    if (seq_id < 0 || seq_id >= (int) pimpl->samplers.size()) {
        return nullptr;
    }
    return pimpl->samplers[seq_id].get();
}

void common_init_result::reset_samplers() {
    for (int i = 0; i < (int) pimpl->samplers.size(); ++i) {
        // the history too: the greedy argmax of common_sampler_sample reads its penalties window from it
        common_sampler_reset(pimpl->samplers[i].get());
    }
}

std::vector<llama_adapter_lora_ptr> & common_init_result::lora() {
    return pimpl->lora;
}

// only for warmup and probe decodes, fill zeros as dummy input
static void common_batch_set_zero_state(common_batch & batch, const llama_model * model, std::vector<float> & zeros) {
    // the fused Inkling2 DSpark draft takes a 3*n_embd state that only drafting fills: its probe and warmup decodes run without one
    if (llama_model_dflash_variant(model) == LLAMA_DFLASH_VARIANT_DSPARK_INKLING2) {
        return;
    }
    zeros.assign(llama_model_n_embd_nextn(model), 0.0f);
    for (int32_t i = 0; i < batch.size(); ++i) {
        batch.set_embd_state(i, { zeros.data(), 1, zeros.size() });
    }
}

// The Vulkan backend builds a kernel when a step first needs it, and a step of one token has other kernels than one of 2 to 8:
// warm up with both, or the first answer waits for the ones that are missing (1 to 4 s when the driver does not know them).
static bool common_warmup_both_widths(const common_params & params) {
    const char * env = getenv("GGML_VK_PREPARE_KERNELS");
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("Vulkan");
    // devices that the user chose (a null entry ends the list, --device none has no other): one of them must be of Vulkan
    if (!params.devices.empty() && std::none_of(params.devices.begin(), params.devices.end(), [reg](ggml_backend_dev_t dev) {
                return dev != nullptr && ggml_backend_dev_backend_reg(dev) == reg; })) {
        return false;
    }
    return (env == nullptr || atoi(env) != 0) && params.n_gpu_layers != 0 && params.n_batch >= 2 && params.n_ubatch >= 2 &&
        reg != nullptr && ggml_backend_reg_dev_count(reg) > 0;
}

common_init_result_ptr common_init_from_params(common_params & params, bool model_only) {
    common_init_result_ptr res(new common_init_result(params, model_only));

    llama_model * model = res->model();
    if (model == NULL) {
        COM_ERR("failed to load model '%s'\n", params.model.path.c_str());
        return res;
    }

    if (model_only) {
        return res;
    }

    llama_context * lctx = res->context();
    if (lctx == NULL) {
        COM_ERR("failed to create context with model '%s'\n", params.model.path.c_str());
        return res;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    if (params.ctx_shift && !llama_memory_can_shift(llama_get_memory(lctx))) {
        COM_WRN("%s", "KV cache shifting is not supported for this context, disabling KV cache shifting\n");
        params.ctx_shift = false;
    }

    if (!params.control_vectors.empty()) {
        if (params.control_vector_layer_start <= 0) params.control_vector_layer_start = 1;
        if (params.control_vector_layer_end   <= 0) params.control_vector_layer_end   = llama_model_n_layer(model);

        const auto cvec = common_control_vector_load(params.control_vectors, llama_model_n_layer(model));
        if (cvec.n_embd == -1) {
            return res;
        }

        int err = llama_set_adapter_cvec(
                lctx,
                cvec.data.data(),
                cvec.data.size(),
                cvec.n_embd,
                params.control_vector_layer_start,
                params.control_vector_layer_end);
        if (err) {
            return res;
        }
    }

    if (llama_pooling_type(lctx) == LLAMA_POOLING_TYPE_RANK) {
        bool ok = true;

        if (llama_vocab_bos(vocab) == LLAMA_TOKEN_NULL) {
            COM_WRN("%s", "vocab does not have a  BOS token, reranking will not work\n");
            ok = false;
        }

        bool has_eos = llama_vocab_eos(vocab) != LLAMA_TOKEN_NULL;
        bool has_sep = llama_vocab_sep(vocab) != LLAMA_TOKEN_NULL;
        bool has_rerank_prompt = llama_model_chat_template(model, "rerank") != NULL;

        if (!has_eos && !has_sep && !has_rerank_prompt) {
            COM_WRN("%s", "vocab does not have an EOS token, SEP token, or rerank prompt. Reranking will not work\n");
            ok = false;
        } else if (!has_eos) {
            COM_WRN("%s", "vocab does not have an EOS token, using SEP token as fallback\n");
        }

        if (!ok) {
            return res;
        }
    }

    if (!params.lora_init_without_apply) {
        common_set_adapter_lora(lctx, params.lora_adapters);
    }

    if (params.warmup) {
        COM_TRC("%s", "warming up the model with an empty run - please wait ... (--no-warmup to disable)\n");

        std::vector<llama_token> tmp;
        llama_token bos = llama_vocab_bos(vocab);
        llama_token eos = llama_vocab_eos(vocab);

        // some models (e.g. T5) don't have a BOS token
        if (bos != LLAMA_TOKEN_NULL) {
            tmp.push_back(bos);
        }
        if (eos != LLAMA_TOKEN_NULL) {
            tmp.push_back(eos);
        }
        if (tmp.empty()) {
            tmp.push_back(0);
        }

        if (llama_model_has_encoder(model)) {
            common_batch batch = common_batch_get_one(lctx, tmp);
            llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get());
            llama_token decoder_start_token_id = llama_model_decoder_start_token(model);
            if (decoder_start_token_id == LLAMA_TOKEN_NULL) {
                decoder_start_token_id = bos;
            }
            tmp.clear();
            tmp.push_back(decoder_start_token_id);
        }
        if (llama_model_has_decoder(model)) {
            tmp.resize(std::min(tmp.size(), (size_t) params.n_batch));
            common_batch batch = common_batch_get_one(lctx, tmp);
            std::vector<float> zeros;
            common_batch_set_zero_state(batch, model, zeros);
            llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());

            if (common_warmup_both_widths(params) && tmp.size() <= 2) {
                tmp.resize(tmp.size() == 1 ? 2 : 1, tmp[0]);
                common_batch other = common_batch_get_one(lctx, tmp);
                common_batch_set_zero_state(other, model, zeros);
                llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, other.get());
            }
        }
        llama_memory_clear(llama_get_memory(lctx), true);
        llama_synchronize(lctx);
        llama_perf_context_reset(lctx);

        // reset samplers to reset RNG state after warmup to the seeded state
        res->reset_samplers();
    }

    return res;
}

common_init_result::~common_init_result() = default;

std::string common_get_model_endpoint() {
    std::string endpoint = common_get_env("MODEL_ENDPOINT");
    if (endpoint.empty()) {
        // the HF_ENDPOINT variable is respected for backward compatibility
        endpoint = common_get_env("HF_ENDPOINT");
    }
    if (endpoint.empty()) {
        return "https://huggingface.co/";
    }
    if (endpoint.back() != '/') {
        endpoint += '/';
    }
    return endpoint;
}

char * common_get_model_or_exit(int argc, char * argv[]) {
    if (argc > 1) {
        return argv[1];
    }

    char * path = getenv("LLAMACPP_TEST_MODELFILE");
    if (!path || strlen(path) == 0) {
        fprintf(stderr, "\033[33mWARNING: No model file provided. Skipping this test. Set LLAMACPP_TEST_MODELFILE=<gguf_model_path> to silence this warning and run this test.\n\033[0m");
        exit(EXIT_SUCCESS);
    }

    return path;
}

common_context_seq_rm_type common_context_can_seq_rm(llama_context * ctx) {
    auto * mem = llama_get_memory(ctx);
    if (mem == nullptr) {
        return COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    }

    if (llama_n_rs_seq(ctx) > 0) {
        COM_TRC("%s", "the context supports bounded partial sequence removal\n");
        return COMMON_CONTEXT_SEQ_RM_TYPE_RS;
    }

    common_context_seq_rm_type res = COMMON_CONTEXT_SEQ_RM_TYPE_PART;

    llama_memory_clear(mem, true);

    // eval 2 tokens to check if the context is compatible
    std::vector<llama_token> tmp;
    tmp.push_back(0);
    tmp.push_back(0);

    int ret;
    {
        common_batch batch = common_batch_get_one(ctx, tmp);
        std::vector<float> zeros;
        common_batch_set_zero_state(batch, llama_get_model(ctx), zeros);
        ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    }
    if (ret != 0) {
        COM_ERR("llama_process() failed: %d\n", ret);
        res = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
        goto done;
    }

    // try to remove the last tokens
    if (!llama_memory_seq_rm(mem, 0, 1, -1)) {
        COM_TRC("%s", "the context does not support partial sequence removal\n");
        res = COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        goto done;
    }

done:
    llama_memory_clear(mem, true);
    llama_synchronize(ctx);

    return res;
}

static void common_context_seq_rm(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    auto * mem = llama_get_memory(ctx);
    if (!llama_memory_seq_rm(mem, seq_id, p0, p1)) {
        GGML_ABORT("%s", string_format("failed to remove sequence %d with p0=%d, p1=%d\n", seq_id, p0, p1).c_str());
    }
}

static void common_context_seq_cp(llama_context * ctx, llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    auto * mem = llama_get_memory(ctx);
    llama_memory_seq_cp(mem, seq_id_src, seq_id_dst, p0, p1);
}

static void common_context_seq_add(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) {
    auto * mem = llama_get_memory(ctx);
    llama_memory_seq_add(mem, seq_id, p0, p1, delta);
}

void common_memory::init(llama_context * ctx_tgt, llama_context * ctx_dft) {
    this->ctx_tgt = ctx_tgt;
    this->ctx_dft = ctx_dft;
}

void common_memory::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    common_context_seq_rm(ctx_tgt, seq_id, p0, p1);
    if (ctx_dft) {
        common_context_seq_rm(ctx_dft, seq_id, p0, p1);
    }
}

bool common_memory::try_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    bool res = llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, p0, p1);
    if (ctx_dft) {
        res = llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, p0, p1) && res;
    }
    return res;
}

void common_memory::seq_wipe(llama_seq_id seq_id) const {
    for (llama_context * ctx : { ctx_tgt, ctx_dft }) {
        if (ctx) {
            llama_synchronize(ctx);
            llama_memory_seq_wipe(llama_get_memory(ctx), seq_id);
        }
    }
}

void common_memory::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) const {
    common_context_seq_cp(ctx_tgt, seq_id_src, seq_id_dst, p0, p1);
    if (ctx_dft) {
        common_context_seq_cp(ctx_dft, seq_id_src, seq_id_dst, p0, p1);
    }
}

void common_memory::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) const {
    common_context_seq_add(ctx_tgt, seq_id, p0, p1, delta);
    if (ctx_dft) {
        common_context_seq_add(ctx_dft, seq_id, p0, p1, delta);
    }
}

void common_memory::seq_keep_batch(llama_seq_id seq_id, const std::vector<int32_t> & idxs) const {
    for (auto * ctx : { ctx_tgt, ctx_dft }) {
        if (ctx && !llama_memory_seq_keep_batch(llama_get_memory(ctx), seq_id, idxs.data(), (int32_t) idxs.size())) {
            GGML_ABORT("%s: failed to commit a draft tree of sequence %d\n", __func__, seq_id);
        }
    }
}

void common_set_adapter_lora(struct llama_context * ctx, std::vector<common_adapter_lora_info> & lora) {
    std::vector<llama_adapter_lora *> loras;
    std::vector<float> scales;

    for (auto & la: lora) {
        loras.push_back(la.ptr);
        scales.push_back(la.scale);
    }

    llama_set_adapters_lora(ctx, loras.data(), loras.size(), scales.data());
}

// all the splits of a split model
static std::vector<std::string> common_model_files(const std::string & path) {
    std::vector<std::string> files = { path };
    static const std::regex re_split("-([0-9]{5})-of-([0-9]{5})\\.gguf$");
    std::smatch m;
    if (std::regex_search(path, m, re_split)) {
        const int n_split = std::stoi(m[2].str());
        const std::string prefix = path.substr(0, m.position(0));
        files.clear();
        for (int i = 1; i <= n_split; ++i) {
            char suffix[64];
            snprintf(suffix, sizeof(suffix), "-%05d-of-%05d.gguf", i, n_split);
            files.push_back(prefix + suffix);
        }
    }
    return files;
}

// size of the model files, 0 if unknown
static uint64_t common_model_file_bytes(const std::string & path) {
    uint64_t res = 0;
    for (const auto & f : common_model_files(path)) {
        std::error_code ec;
        const auto size = std::filesystem::file_size(f, ec);
        if (ec) {
            return 0;
        }
        res += size;
    }
    return res;
}

// system memory usable without swapping, 0 if unknown (the CPU backend reports total memory as free on Linux and macOS)
// the estimate of the MoE cache when it copies memory-mapped experts (src/llama-moe-cache.cpp), so that both decide on the same memory:
// on Linux MemAvailable capped by the cgroup limits (/proc/meminfo shows the memory of the host in a container), with reclaimable page cache
static uint64_t common_available_memory() {
    return llama_moe_cache_available_memory();
}

// the devices llama_model_load picks when none are given (src/llama.cpp): RPC servers, GPUs without a duplicate device id, integrated GPUs only without a discrete one
static std::vector<ggml_backend_dev_t> common_default_model_devices() {
    std::vector<ggml_backend_dev_t> rpc;
    std::vector<ggml_backend_dev_t> gpus;
    std::vector<ggml_backend_dev_t> igpus;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        switch (ggml_backend_dev_type(dev)) {
            case GGML_BACKEND_DEVICE_TYPE_GPU: {
                if (ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)) == std::string("RPC")) {
                    rpc.push_back(dev);
                    break;
                }
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                bool dup = false;
                for (ggml_backend_dev_t g : gpus) {
                    ggml_backend_dev_props g_props;
                    ggml_backend_dev_get_props(g, &g_props);
                    dup = dup || (props.device_id && g_props.device_id && strcmp(props.device_id, g_props.device_id) == 0);
                }
                if (!dup) {
                    gpus.push_back(dev);
                }
                break;
            }
            case GGML_BACKEND_DEVICE_TYPE_IGPU:
                if (igpus.empty() || ggml_backend_dev_backend_reg(dev) == ggml_backend_dev_backend_reg(igpus.back())) {
                    igpus.push_back(dev);
                }
                break;
            default:
                break;
        }
    }
    std::vector<ggml_backend_dev_t> devs = rpc;
    devs.insert(devs.end(), gpus.begin(), gpus.end());
    if (gpus.empty()) {
        devs.insert(devs.end(), igpus.begin(), igpus.end());
    }
    return devs;
}

// expert tensors a layer of the model has, from the tensor names of the GGUF
enum common_expert_tensor : uint8_t {
    COMMON_EXPERT_DOWN    = 1, // ffn_down_exps
    COMMON_EXPERT_GATE_UP = 2, // fused ffn_gate_up_exps
    COMMON_EXPERT_GATE    = 4, // ffn_gate_exps
    COMMON_EXPERT_UP      = 8, // ffn_up_exps
    COMMON_EXPERT_SCALED  = 16, // a weight or input scale of an expert tensor (<family>.scale or <family>.input_scale)
};

// number of repeating layers of the model (the <arch>.block_count key the loader reads into n_layer_all), -1 if unknown, and the expert tensors of each layer (common_expert_tensor bits)
// for a split model the metadata is read from the first split and the tensor names from every split, the expert tensors are left empty (unknown) if a split cannot be read
static int64_t common_model_n_layer(const std::string & path, std::vector<uint8_t> & experts) {
    experts.clear();
    std::string fname = path;
    std::string prefix;
    int n_split = 1;
    static const std::regex re_split("-([0-9]{5})-of-([0-9]{5})\\.gguf$");
    std::smatch m;
    if (std::regex_search(path, m, re_split)) {
        prefix  = path.substr(0, m.position(0));
        n_split = std::stoi(m[2].str());
        fname   = prefix + "-00001-of-" + m[2].str() + ".gguf";
    }
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };
    gguf_context_ptr gguf_ctx(gguf_init_from_file(fname.c_str(), gguf_params));
    if (!gguf_ctx) {
        return -1;
    }
    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return -1;
    }
    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    const int64_t id = gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str());
    if (id < 0) {
        return -1;
    }
    int64_t n_layer = -1;
    switch (gguf_get_kv_type(gguf_ctx.get(), id)) {
        case GGUF_TYPE_UINT32: n_layer = gguf_get_val_u32(gguf_ctx.get(), id); break;
        case GGUF_TYPE_INT32:  n_layer = gguf_get_val_i32(gguf_ctx.get(), id); break;
        default: break;
    }
    // the loader rejects more than LLAMA_MAX_LAYERS (512) layers, so a larger count is malformed: treat it as unknown rather than scan it
    if (n_layer <= 0 || n_layer > 512) {
        return -1;
    }
    std::vector<uint8_t> found(n_layer, 0);
    const auto scan = [&found, n_layer](const gguf_context * ctx) {
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx); ++i) {
            const char * name = gguf_get_tensor_name(ctx, i);
            if (strncmp(name, "blk.", 4) != 0) {
                continue;
            }
            char * end = nullptr;
            const long il = strtol(name + 4, &end, 10);
            if (end == name + 4 || *end != '.' || il < 0 || il >= n_layer) {
                continue;
            }
            const size_t len = strlen(end);
            const bool is_scale = (len > 6 && strcmp(end + len - 6, ".scale") == 0) || (len > 12 && strcmp(end + len - 12, ".input_scale") == 0);
            if (is_scale && (strstr(end, ".ffn_down_exps.") != nullptr || strstr(end, ".ffn_gate_up_exps.") != nullptr ||
                    strstr(end, ".ffn_gate_exps.") != nullptr || strstr(end, ".ffn_up_exps.") != nullptr)) {
                // the MoE cache keeps the host lookup for a layer whose experts have scales, which mmap serves as well
                found[il] |= COMMON_EXPERT_SCALED;
                continue;
            }
            if (strstr(end, ".ffn_down_exps.") != nullptr) {
                found[il] |= COMMON_EXPERT_DOWN;
            } else if (strstr(end, ".ffn_gate_up_exps.") != nullptr) {
                found[il] |= COMMON_EXPERT_GATE_UP;
            } else if (strstr(end, ".ffn_gate_exps.") != nullptr) {
                found[il] |= COMMON_EXPERT_GATE;
            } else if (strstr(end, ".ffn_up_exps.") != nullptr) {
                found[il] |= COMMON_EXPERT_UP;
            }
        }
    };
    scan(gguf_ctx.get());
    // only the metadata of the other splits is read
    for (int i = 1; i < n_split; ++i) {
        std::vector<char> split_path(prefix.size() + 32);
        llama_split_path(split_path.data(), split_path.size(), prefix.c_str(), i, n_split);
        gguf_context_ptr split_ctx(gguf_init_from_file(split_path.data(), gguf_params));
        if (!split_ctx) {
            return n_layer;
        }
        scan(split_ctx.get());
    }
    experts = std::move(found);
    return n_layer;
}

// whether the tensor overrides (terminated by a null pattern, nullptr for none) put every routed expert of some layer in [il_begin, il_end) served by the MoE cache in a host buffer
// the MoE cache only serves a layer whose expert tensors are all host-resident, so an override of a single expert family is not enough
// the loader applies the first override whose pattern matches the tensor name (std::regex_search), so try representative expert names
static bool common_overrides_put_experts_on_host(const llama_model_tensor_buft_override * overrides, int64_t il_begin, int64_t il_end, const std::vector<uint8_t> & experts) {
    std::vector<std::regex> patterns;
    std::vector<bool> valid;
    bool any_host = false;
    for (size_t i = 0; overrides != nullptr && overrides[i].pattern != nullptr; ++i) {
        const llama_model_tensor_buft_override & ovr = overrides[i];
        // the loader rejects an invalid pattern anyway, here it matches nothing
        std::regex re;
        bool ok = true;
        try {
            re = std::regex(ovr.pattern);
        } catch (const std::regex_error &) {
            ok = false;
        }
        patterns.push_back(std::move(re));
        valid.push_back(ok);
        any_host = any_host || (ovr.buft != nullptr && ggml_backend_buft_is_host(ovr.buft));
    }
    if (!any_host) {
        return false;
    }
    // whether the first override matching the tensor name puts it in a host buffer
    const auto is_host = [&](int il, const char * family) {
        const std::string name = "blk." + std::to_string(il) + "." + family + ".weight";
        for (size_t i = 0; i < patterns.size(); ++i) {
            if (valid[i] && std::regex_search(name, patterns[i])) {
                return overrides[i].buft != nullptr && ggml_backend_buft_is_host(overrides[i].buft);
            }
        }
        return false;
    };
    // the expert tensors the MoE cache serves (ffn_*_exps of llama-arch.cpp): a layer has either separate gate/up/down experts or fused gate_up/down experts
    // only the tensors the GGUF has for a layer are checked, so a layer without experts (e.g. the leading dense layers of DeepSeek2) never counts
    // unknown expert tensors count a layer if either complete set is on the host
    // the layer index matters for per-layer patterns such as --n-cpu-moe
    il_end = std::min<int64_t>(il_end, 512);
    for (int64_t il = std::max<int64_t>(il_begin, 0); il < il_end; ++il) {
        const uint8_t has = experts.empty() ? (COMMON_EXPERT_DOWN | COMMON_EXPERT_GATE_UP | COMMON_EXPERT_GATE | COMMON_EXPERT_UP) :
                            il < (int64_t) experts.size() ? experts[il] : 0;
        // a layer whose experts have scales keeps the host lookup of the MoE cache, so it never needs the device lookup that loading without mmap is for
        if ((has & COMMON_EXPERT_SCALED) || !(has & COMMON_EXPERT_DOWN) || !is_host((int) il, "ffn_down_exps")) {
            continue;
        }
        const bool fused    = (has & COMMON_EXPERT_GATE_UP) && is_host((int) il, "ffn_gate_up_exps");
        const bool separate = (has & COMMON_EXPERT_GATE) && (has & COMMON_EXPERT_UP) && is_host((int) il, "ffn_gate_exps") && is_host((int) il, "ffn_up_exps");
        // ungated experts (e.g. Nemotron-H) have only up/down, which the cache serves as well; only when the GGUF says so
        const bool ungated  = !experts.empty() && (has & COMMON_EXPERT_UP) && !(has & (COMMON_EXPERT_GATE | COMMON_EXPERT_GATE_UP)) &&
                              is_host((int) il, "ffn_up_exps");
        if (fused || separate || ungated) {
            return true;
        }
    }
    return false;
}

// whether the overrides put a complete host expert set on a layer the model offloads to a device: the MoE cache rejects layers assigned to the CPU
// the placement of llama-model.cpp offloads the last n_gpu_layers of the n_layer repeating layers plus the output layer (all of them when n_gpu_layers < 0), so layers [max(n_layer + 1 - n_gpu_layers, 0), n_layer) are on a device
// the device list and split mode only choose which device serves an offloaded layer, not whether it is offloaded; an empty device list keeps every layer on the CPU but then no device can do the lookup either
// if the layer count cannot be read, every layer index up to 512 counts as before
static bool common_experts_on_offloaded_host(const common_params & params, const llama_model_tensor_buft_override * overrides, int32_t n_gpu_layers) {
    if (params.moe_cache_size <= 0 || !(n_gpu_layers < 0 || n_gpu_layers > 1)) {
        return false;
    }
    std::vector<uint8_t> experts;
    const int64_t n_layer = common_model_n_layer(params.model.path, experts);
    if (n_layer < 0) {
        return common_overrides_put_experts_on_host(overrides, 0, 512, experts);
    }
    const int64_t n_gpu = n_gpu_layers < 0 ? n_layer + 1 : n_gpu_layers;
    return common_overrides_put_experts_on_host(overrides, std::max<int64_t>(n_layer + 1 - n_gpu, 0), n_layer, experts);
}

// the load mode for the MoE cache once the expert placement is known: n_gpu_layers and the tensor overrides are the ones the model is loaded with
// n_gpu_layers: -1 is auto, <= -2 is all, 0 keeps every layer on the CPU and 1 offloads only the output layer: the MoE cache then has no repeating layer to serve, keep mmap
// the MoE cache only serves experts kept in host memory, which the placement does not do by itself: they get there through a tensor override to a host buffer (-ot, --cpu-moe, --n-cpu-moe or the overrides written by --fit), otherwise keep mmap
static enum llama_load_mode common_moe_cache_load_mode(const common_params & params, enum llama_load_mode load_mode, int32_t n_gpu_layers, bool experts_on_host) {
    if (params.moe_cache_size <= 0 || !experts_on_host || load_mode != LLAMA_LOAD_MODE_AUTO || !(n_gpu_layers < 0 || n_gpu_layers > 1)) {
        return load_mode;
    }
    // the device lookup of the MoE cache needs pinned host experts and mmap'ed files usually cannot be pinned: load without mmap if the model fits in system memory and a device that will be used can do the lookup (the other backends keep the host lookup, mmap costs them nothing)
    // every device that gets layers must do the lookup: which device serves the host-expert layers is only known after placement, and a device without it keeps the host lookup that mmap serves as well
    std::vector<ggml_backend_dev_t> devs;
    for (ggml_backend_dev_t dev : params.devices) {
        if (dev != nullptr) {
            devs.push_back(dev);
        }
    }
    // only an unset list means the default devices: an explicit --device none ({nullptr}) uses none
    if (params.devices.empty()) {
        devs = common_default_model_devices();
    }
    if (params.split_mode == LLAMA_SPLIT_MODE_NONE && !devs.empty()) {
        devs = params.main_gpu >= 0 && params.main_gpu < (int) devs.size() ? std::vector<ggml_backend_dev_t>{ devs[params.main_gpu] } : std::vector<ggml_backend_dev_t>{};
    }
    bool dev_lookup = !devs.empty();
    for (ggml_backend_dev_t dev : devs) {
        dev_lookup = dev_lookup && llama_moe_cache_device_lookup_supported(dev);
    }
    // CPU misses (cpu_share > 0) and LLAMA_MOE_CACHE_TRACE keep every lookup on the host
    const char * env   = getenv("LLAMA_MOE_CACHE_DEVICE");
    const char * trace = getenv("LLAMA_MOE_CACHE_TRACE");
    dev_lookup = dev_lookup && params.moe_cache_cpu_share <= 0.0f && (trace == nullptr || *trace == '\0');
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (dev_lookup && (env == nullptr || atoi(env) != 0) && cpu != nullptr) {
        size_t mem_free  = 0;
        size_t mem_total = 0;
        ggml_backend_dev_memory(cpu, &mem_free, &mem_total);
        uint64_t mem_avail = std::min(mem_free, mem_total);
        const uint64_t mem_sys = common_available_memory();
        if (mem_sys > 0) {
            mem_avail = std::min(mem_avail, mem_sys);
        }
        const uint64_t model_bytes = common_model_file_bytes(params.model.path);
        const bool fits = model_bytes > 0 && model_bytes <= 0.8*mem_avail;
        LOG_INF("%s: MoE cache: %.0f MiB of model files, %.0f MiB of system memory available: load %s\n", __func__,
            model_bytes/1048576.0, mem_avail/1048576.0, fits ? "without mmap" : "with mmap (the device lookup copies the experts it cannot map)");
        if (fits) {
            return LLAMA_LOAD_MODE_NONE;
        }
    }
    return load_mode;
}

// fit_deferred: the caller runs common_fit_params() and decides the MoE cache load mode afterwards with common_moe_cache_load_mode() on the fitted params
static struct llama_model_params common_model_params_to_llama_impl(common_params & params, bool fit_deferred) {
    auto mparams = llama_model_default_params();

    if (!params.devices.empty()) {
        mparams.devices = params.devices.data();
    }

    mparams.n_gpu_layers    = params.n_gpu_layers;
    mparams.main_gpu        = params.main_gpu;
    mparams.split_mode      = params.split_mode;
    mparams.load_mode       = params.load_mode;
    // without a deferred fit decide from the overrides as they are now: a caller that never runs common_fit_params() has no fitted placement, so --fit alone is no proof of host experts
    if (!fit_deferred) {
        const bool experts_on_host = common_experts_on_offloaded_host(params, params.tensor_buft_overrides.empty() ? nullptr : params.tensor_buft_overrides.data(), params.n_gpu_layers);
        mparams.load_mode = common_moe_cache_load_mode(params, mparams.load_mode, params.n_gpu_layers, experts_on_host);
    }
    mparams.lazy_mode = params.lazy_mode;
    mparams.tensor_split    = params.tensor_split;
    mparams.check_tensors   = params.check_tensors;
    mparams.use_extra_bufts = !params.no_extra_bufts;
    mparams.no_host         = params.no_host;
    mparams.cpu_host_buffer = params.cpu_host_buffer ? LLAMA_CPU_HOST_BUFFER_ON : LLAMA_CPU_HOST_BUFFER_AUTO;

    if (params.kv_overrides.empty()) {
        mparams.kv_overrides = NULL;
    } else {
        GGML_ASSERT(params.kv_overrides.back().key[0] == 0 && "KV overrides not terminated with empty key");
        mparams.kv_overrides = params.kv_overrides.data();
    }

    if (params.tensor_buft_overrides.empty()) {
        mparams.tensor_buft_overrides = NULL;
    } else {
        GGML_ASSERT(params.tensor_buft_overrides.back().pattern == nullptr && "Tensor buffer overrides not terminated with empty pattern");
        mparams.tensor_buft_overrides = params.tensor_buft_overrides.data();
    }

    mparams.progress_callback           = params.load_progress_callback;
    mparams.progress_callback_user_data = params.load_progress_callback_user_data;
    mparams.no_alloc                    = params.no_alloc;
    mparams.load_mtp                    = params.load_mtp || std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    return mparams;
}

struct llama_model * common_model_load(const std::vector<std::string> & paths, const struct llama_model_params & mparams) {
    if (paths.size() == 1) {
        return llama_model_load_from_file(paths[0].c_str(), mparams);
    }

    std::vector<const char *> c_paths;
    c_paths.reserve(paths.size());
    for (const auto & path : paths) {
        c_paths.push_back(path.c_str());
    }
    return llama_model_load_from_splits(c_paths.data(), c_paths.size(), mparams);
}

struct llama_model_params common_model_params_to_llama(common_params & params) {
    return common_model_params_to_llama_impl(params, false);
}

struct llama_context_params common_context_params_to_llama(const common_params & params) {
    auto cparams = llama_context_default_params();

    cparams.n_ctx             = params.n_ctx;
    cparams.n_seq_max         = params.n_parallel;
    cparams.n_rs_seq          = params.speculative.need_n_rs_seq();
    cparams.n_outputs_max     = std::max(params.n_outputs_max, 0);
    cparams.n_outputs_max_per_seq = std::max(params.n_outputs_max_per_seq, 0);
    cparams.n_batch           = params.n_batch;
    cparams.n_ubatch          = params.n_ubatch;
    cparams.n_threads         = params.cpuparams.n_threads;
    cparams.n_threads_batch   = params.cpuparams_batch.n_threads == -1 ?
                                params.cpuparams.n_threads : params.cpuparams_batch.n_threads;
    cparams.embeddings        = params.embedding;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.rope_freq_base    = params.rope_freq_base;
    cparams.rope_freq_scale   = params.rope_freq_scale;
    cparams.yarn_ext_factor   = params.yarn_ext_factor;
    cparams.yarn_attn_factor  = params.yarn_attn_factor;
    cparams.yarn_beta_fast    = params.yarn_beta_fast;
    cparams.yarn_beta_slow    = params.yarn_beta_slow;
    cparams.yarn_orig_ctx     = params.yarn_orig_ctx;
    cparams.pooling_type      = params.pooling_type;
    cparams.attention_type    = params.attention_type;
    cparams.flash_attn_type   = params.flash_attn_type;
    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;
    cparams.offload_kqv       = !params.no_kv_offload;
    cparams.no_perf           = params.no_perf;
    cparams.op_offload        = !params.no_op_offload;
    cparams.swa_full          = params.swa_full;
    cparams.kv_unified        = params.kv_unified;

    cparams.type_k   = params.cache_type_k;
    cparams.type_v   = params.cache_type_v;
    cparams.type_act = params.act_type;

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;
    cparams.n_ubatch_stride     = (uint32_t) std::max(0, params.n_ubatch_stride);
    cparams.kv_resident         = (uint32_t) params.kv_resident;
    // [TAG_KVU_RESIDENT] only llama-server with --preempt-ram keeps the other sequences out of the cache
    cparams.n_seq_resident      = params.kv_unified && params.preempt_ram_mib != 0 ? (uint32_t) std::max(0, params.n_seq_resident) : 0;

    cparams.kv_offload_dir = params.kv_offload_dir.empty() ? nullptr : params.kv_offload_dir.c_str();
    cparams.kv_window           = params.kv_window;
    cparams.kv_sinks            = (uint32_t) params.kv_sinks;
    cparams.kv_window_slots     = (uint32_t) params.kv_window_slots;
    cparams.type_kv_window      = params.type_kv_window;

    return cparams;
}

//
// Threadpool utils
//

struct ggml_threadpool_params ggml_threadpool_params_from_cpu_params(const common_cpu_params & params) {
    struct ggml_threadpool_params tpp;

    ggml_threadpool_params_init(&tpp, params.n_threads); // setup the defaults

    if (params.mask_valid) {
        std::memcpy(&tpp.cpumask, &params.cpumask, GGML_MAX_N_THREADS);
    }

    tpp.prio       = params.priority;
    tpp.poll       = params.poll;
    tpp.strict_cpu = params.strict_cpu;

    return tpp;
}

common_threadpools::~common_threadpools() {
    if (!free_fn) {
        return;
    }
    free_fn(threadpool);
    free_fn(threadpool_batch);
}

void common_threadpools::init(llama_context * ctx, const common_params & params) {
    GGML_ASSERT(!threadpool);
    GGML_ASSERT(!threadpool_batch);

    COM_INF("llama threadpool init, n_threads = %d\n", (int) params.cpuparams.n_threads);

    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        COM_WRN("%s", "no CPU backend found\n");
        return;
    }
    auto * reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto * ggml_threadpool_new_fn = (decltype(ggml_threadpool_new) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
    free_fn = (decltype(ggml_threadpool_free) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");

    struct ggml_threadpool_params tpp_batch =
            ggml_threadpool_params_from_cpu_params(params.cpuparams_batch);
    struct ggml_threadpool_params tpp =
            ggml_threadpool_params_from_cpu_params(params.cpuparams);

    // each pool needs to match the respective n_threads exactly
    // see: https://github.com/ggml-org/llama.cpp/pull/27138#issuecomment-5332307332
    if (!ggml_threadpool_params_match(&tpp, &tpp_batch)) {
        threadpool_batch = ggml_threadpool_new_fn(&tpp_batch);
        if (!threadpool_batch) {
            COM_WRN("batch threadpool create failed : n_threads %d\n", tpp_batch.n_threads);
            return;
        }

        // start the non-batch threadpool in the paused state
        tpp.paused = true;
    }

    threadpool = ggml_threadpool_new_fn(&tpp);
    if (!threadpool) {
        COM_WRN("threadpool create failed : n_threads %d\n", tpp.n_threads);
        free_fn(threadpool_batch);
        threadpool_batch = nullptr;
        return;
    }

    llama_attach_threadpool(ctx, threadpool, threadpool_batch);
}

//
// Vocab utils
//

std::vector<llama_token> common_tokenize(
  const struct llama_context * ctx,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_tokenize(vocab, text, add_special, parse_special);
}

std::vector<llama_token> common_tokenize(
    const struct llama_vocab * vocab,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special) {
    // upper limit for the number of tokens
    int n_tokens = text.length() + 2 * add_special;
    std::vector<llama_token> result(n_tokens);
    n_tokens = llama_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
    if (n_tokens == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("Tokenization failed: input text too large, tokenization result exceeds int32_t limit");
    }
    if (n_tokens < 0) {
        result.resize(-n_tokens);
        int check = llama_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
        GGML_ASSERT(check == -n_tokens);
    } else {
        result.resize(n_tokens);
    }
    return result;
}

std::string common_token_to_piece(const struct llama_context * ctx, llama_token token, bool special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_token_to_piece(vocab, token, special);
}

std::string common_token_to_piece(const struct llama_vocab * vocab, llama_token token, bool special) {
    std::string piece;
    piece.resize(piece.capacity());  // using string internal cache, 15 bytes + '\n'
    const int n_chars = llama_token_to_piece(vocab, token, &piece[0], piece.size(), 0, special);
    if (n_chars < 0) {
        piece.resize(-n_chars);
        int check = llama_token_to_piece(vocab, token, &piece[0], piece.size(), 0, special);
        GGML_ASSERT(check == -n_chars);
    }
    else {
        piece.resize(n_chars);
    }

    return piece;
}

std::string common_detokenize(const struct llama_context * ctx, const std::vector<llama_token> & tokens, bool special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_detokenize(vocab, tokens, special);
}

std::string common_detokenize(const struct llama_vocab * vocab, const std::vector<llama_token> & tokens, bool special) {
    std::string text;
    text.resize(std::max(text.capacity(), tokens.size()));
    int32_t n_chars = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(), &text[0], (int32_t)text.size(), false, special);
    if (n_chars == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("Detokenization failed: output text too large, detokenization result exceeds int32_t limit");
    }
    if (n_chars < 0) {
        text.resize(-n_chars);
        n_chars = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(), &text[0], (int32_t)text.size(), false, special);
        GGML_ASSERT(n_chars <= (int32_t)text.size());  // whitespace trimming is performed after per-token detokenization
    }

    text.resize(n_chars);

    // NOTE: the original tokenizer decodes bytes after collecting the pieces.
    return text;
}

//
// Embedding utils
//

void common_embd_normalize(const float * inp, float * out, int n, int embd_norm) {
    double sum = 0.0;

    switch (embd_norm) {
        case -1: // no normalisation
            sum = 1.0;
            break;
        case 0: // max absolute
            for (int i = 0; i < n; i++) {
                if (sum < std::abs(inp[i])) {
                    sum = std::abs(inp[i]);
                }
            }
            sum /= 32760.0; // make an int16 range
            break;
        case 2: // euclidean
            for (int i = 0; i < n; i++) {
                sum += inp[i] * inp[i];
            }
            sum = std::sqrt(sum);
            break;
        default: // p-norm (euclidean is p-norm p=2)
            for (int i = 0; i < n; i++) {
                sum += std::pow(std::abs(inp[i]), embd_norm);
            }
            sum = std::pow(sum, 1.0 / embd_norm);
            break;
    }

    const float norm = sum > 0.0 ? 1.0 / sum : 0.0f;

    for (int i = 0; i < n; i++) {
        out[i] = inp[i] * norm;
    }
}

float common_embd_similarity_cos(const float * embd1, const float * embd2, int n){
    double sum  = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;

    for (int i = 0; i < n; i++) {
        sum  += embd1[i] * embd2[i];
        sum1 += embd1[i] * embd1[i];
        sum2 += embd2[i] * embd2[i];
    }

    // Handle the case where one or both vectors are zero vectors
    if (sum1 == 0.0 || sum2 == 0.0) {
        if (sum1 == 0.0 && sum2 == 0.0) {
            return 1.0f; // two zero vectors are similar
        }
        return 0.0f;
    }

    return sum / (sqrt(sum1) * sqrt(sum2));
}

//
// Control vector utils
//

static common_control_vector_data common_control_vector_load_one(const common_control_vector_load_info & load_info, int32_t n_layer) {
    common_control_vector_data result = { -1, {} };

    ggml_context * ctx = nullptr;
    struct gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ false,
        /* .ctx      = */ &ctx,
    };
    struct gguf_context * ctx_gguf = gguf_init_from_file(load_info.fname.c_str(), meta_gguf_params);
    if (!ctx_gguf) {
        COM_ERR("failed to load control vector file from %s\n", load_info.fname.c_str());
        return result;
    }

    int32_t n_tensors = gguf_get_n_tensors(ctx_gguf);
    if (n_tensors == 0) {
        COM_WRN("no direction tensors found in %s\n", load_info.fname.c_str());
    }

    for (int i = 0; i < n_tensors; i++) {
        std::string name = gguf_get_tensor_name(ctx_gguf, i);

        int layer_idx = -1;

        // split on '.'
        size_t dotpos = name.find('.');
        if (dotpos != std::string::npos && name.substr(0, dotpos) == "direction") {
            try {
                layer_idx = std::stoi(name.substr(dotpos + 1));
            } catch (...) {
                layer_idx = -1;
            }
        }
        if (layer_idx < 0) {
            COM_ERR("invalid/unparsable direction tensor layer index in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        } else if (layer_idx == 0) {
            COM_ERR("invalid (zero) direction tensor layer index in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        } else if (layer_idx > n_layer) {
            COM_ERR("direction tensor layer index %d exceeds the model layer count %d in %s\n", layer_idx, n_layer, load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        struct ggml_tensor * tensor = ggml_get_tensor(ctx, name.c_str());
        if (tensor->type != GGML_TYPE_F32) {
            COM_ERR("invalid (non-F32) direction tensor type in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }
        if (ggml_n_dims(tensor) != 1) {
            COM_ERR("invalid (non-1D) direction tensor shape in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        if (result.n_embd == -1) {
            result.n_embd = ggml_nelements(tensor);
        } else if (ggml_nelements(tensor) != result.n_embd) {
            COM_ERR("direction tensor in %s does not match previous dimensions\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        // extend if necessary - do not store data for layer 0 (it's not used)
        result.data.resize(std::max(result.data.size(), (size_t) result.n_embd * layer_idx), 0.0f);

        const float * src = (const float *) tensor->data;
        float * dst = result.data.data() + (size_t) result.n_embd * (layer_idx - 1);  // layer 1 at [0]
        for (int j = 0; j < result.n_embd; j++) {
            dst[j] += src[j] * load_info.strength;  // allows multiple directions for same layer in same file
        }

    }

    if (result.n_embd == -1) {
        COM_WRN("skipping %s due to invalid direction tensors\n", load_info.fname.c_str());
        result.data.clear();
    }

    gguf_free(ctx_gguf);
    ggml_free(ctx);

    return result;
}

common_control_vector_data common_control_vector_load(const std::vector<common_control_vector_load_info> & load_infos, int32_t n_layer) {
    common_control_vector_data result = { -1, {} };

    for (const auto & info : load_infos) {
        auto cur = common_control_vector_load_one(info, n_layer);

        if (cur.n_embd == -1) {
            result.n_embd = -1;
            break;
        }
        if (result.n_embd != -1 && result.n_embd != cur.n_embd) {
            COM_ERR("control vectors in %s does not match previous dimensions\n", info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        if (result.n_embd == -1) {
            result = std::move(cur);
        } else {
            result.data.resize(std::max(result.data.size(), cur.data.size()), 0.0f);  // extend if necessary
            for (size_t i = 0; i < cur.data.size(); i++) {
                result.data[i] += cur.data[i];
            }
        }
    }

    if (result.n_embd == -1) {
        COM_ERR("%s", "no valid control vector files passed\n");
        result.data.clear();
    }

    return result;
}

ggml_opt_dataset_t common_opt_dataset_init(struct llama_context * ctx, const std::vector<llama_token> & tokens, int64_t stride) {
    const int64_t ne_datapoint = llama_n_ctx(ctx);
    const int64_t ndata        = (tokens.size() - ne_datapoint - 1) / stride;
    ggml_opt_dataset_t result = ggml_opt_dataset_init(
        GGML_TYPE_I32, GGML_TYPE_I32, ne_datapoint, ne_datapoint, ndata, /*ndata_shard =*/ 1);

    llama_token * data   = (llama_token *) ggml_opt_dataset_data(result)->data;
    llama_token * labels = (llama_token *) ggml_opt_dataset_labels(result)->data;

    for (int64_t idata = 0; idata < ndata; ++idata) {
        memcpy(data   + idata*ne_datapoint, tokens.data() + idata*stride + 0, ne_datapoint*sizeof(llama_token));
        memcpy(labels + idata*ne_datapoint, tokens.data() + idata*stride + 1, ne_datapoint*sizeof(llama_token));
    }

    return result;
}

ggml_opt_optimizer_params common_opt_lr_pars(void * userdata) {
    ggml_opt_optimizer_params result = ggml_opt_get_default_optimizer_params(nullptr);
    const lr_opt &            d      = *(lr_opt *) userdata;
    result.adamw.alpha = result.sgd.alpha = d.get_lr(d.epoch);
    result.sgd.wd = result.adamw.wd = d.wd;
    return result;
}

// TODO make all command line args case-insensitive
static inline bool eq_case_insensitive(char const* a, char const* b) {
    return !
#if defined(_MSC_VER)
        _stricmp
#else
        strcasecmp
#endif // defined(_MSC_VER)
        (a, b);
}

enum ggml_opt_optimizer_type common_opt_get_optimizer(const char * n) {
    if (eq_case_insensitive("adamw", n)) {
        return GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    }
    if (eq_case_insensitive("sgd", n)) {
        return GGML_OPT_OPTIMIZER_TYPE_SGD;
    }
    return GGML_OPT_OPTIMIZER_TYPE_COUNT;
}

// TODO simplify to use just log and exp
static float const k_log_2 = std::log(2.f);

void lr_opt::init() {
    if (lr_min > 0 && lr_min < lr0) {
        float nhalf = std::log(lr0 / lr_min) / k_log_2;
        float e     = epochs;
        if (decay_epochs > 0 && decay_epochs < e) {
            e = decay_epochs;
        } else {
            decay_epochs = e;
        }
        scale_epoch = nhalf / e;
    }
}

float lr_opt::get_lr(float epoch) const {
    float r = lr_min <= 0 ? lr0 :
        epoch >= decay_epochs ? lr_min :
        lr0 * std::pow(0.5f, epoch * scale_epoch);
    LOG_INF("epoch %.2g lr=%.2g\n", epoch, r);
    return r;
}

bool common_replay_last_token(struct llama_context * ctx, llama_token last_token, int32_t pos) {
    common_batch batch(ctx);
    batch.add(last_token, pos, 0, true);

    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("%s: failed to replay last token\n", __func__);
        return false;
    }
    return true;
}

common_batch::common_batch(llama_context * ctx) : batch(llama_batch_ext_init(ctx)) {
    const auto rope_type = llama_model_rope_type(llama_get_model(ctx));
    n_pos = rope_type == LLAMA_ROPE_TYPE_MROPE || rope_type == LLAMA_ROPE_TYPE_IMROPE ? GGML_MROPE_SECTIONS : 1;
}

void common_batch::clear() {
    tokens.clear();
}

int32_t common_batch::add(llama_token id, llama_pos pos, llama_seq_id seq_id, bool output) {
    tokens.push_back({ id, { pos, 0, 0, 0 }, seq_id, output, { nullptr, 0, 0 }, { nullptr, 0, 0 }, {} });
    return size() - 1;
}

int32_t common_batch::add(llama_token id, llama_pos pos, const std::vector<llama_seq_id> & seq_ids, bool output) {
    GGML_ASSERT(!seq_ids.empty());

    const int32_t idx = add(id, pos, seq_ids[0], output);
    for (size_t s = 1; s < seq_ids.size(); ++s) {
        add_seq(idx, seq_ids[s]);
    }
    return idx;
}

bool common_batch::add_seq(int32_t idx, llama_seq_id seq_id) {
    if (idx < 0 || idx >= size()) {
        return false;
    }
    tokens[idx].seq_ids_extra.push_back(seq_id);
    return true;
}

bool common_batch::set_output(int32_t idx, bool value) {
    if (idx < 0 || idx >= size()) {
        return false;
    }
    tokens[idx].output = value;
    return true;
}

bool common_batch::set_embd(int32_t idx, llama_embd embd) {
    if (idx < 0 || idx >= size() || tokens[idx].embd.data != nullptr || tokens[idx].source) {
        return false;
    }
    tokens[idx].embd = embd;
    return true;
}

bool common_batch::set_embd_state(int32_t idx, llama_embd state) {
    if (idx < 0 || idx >= size() || tokens[idx].state.data != nullptr) {
        return false;
    }
    tokens[idx].state = state;
    return true;
}

bool common_batch::set_embd_state_row(int32_t idx, int32_t row) {
    if (idx < 0 || idx >= size() || row < 0 || tokens[idx].state.data != nullptr || tokens[idx].state_row >= 0) {
        return false;
    }
    tokens[idx].state_row = row;
    return true;
}

int32_t common_batch::add_embd(llama_embd embd, const llama_pos * pos, llama_seq_id seq_id, bool output) {
    token t = { LLAMA_TOKEN_NULL, { 0, 0, 0, 0 }, seq_id, output, embd, { nullptr, 0, 0 }, {} };
    for (int32_t j = 0; j < n_pos; ++j) {
        t.pos[j] = pos[j];
    }
    tokens.push_back(t);
    return size() - 1;
}

int32_t common_batch::add_embd(const embd_source & source, int32_t row, size_t width, const llama_pos * pos, llama_seq_id seq_id, bool output) {
    const int32_t idx = add_embd({ nullptr, 1, width }, pos, seq_id, output);
    tokens[idx].source = &source;
    tokens[idx].source_row = row;
    return idx;
}

int32_t common_batch::add_embd_row(int32_t row, const llama_pos * pos, llama_seq_id seq_id, bool output) {
    token t = { LLAMA_TOKEN_NULL, { 0, 0, 0, 0 }, seq_id, output, { nullptr, 0, 0 }, { nullptr, 0, 0 }, {} };
    t.embd_row = row;
    for (int32_t j = 0; j < n_pos; ++j) {
        t.pos[j] = pos[j];
    }
    tokens.push_back(t);
    return size() - 1;
}

llama_batch_ext * common_batch::get_sub_batch(int32_t off, int32_t n) {
    GGML_ASSERT(batch && "common_batch was not initialized with a context");
    GGML_ASSERT(off >= 0 && n >= 0 && off + n <= size());

    llama_batch_ext * res = batch.get();
    llama_batch_ext_clear(res);

    int32_t transferred = off;
    for (int32_t i = off; i < off + n; ++i) {
        const token & t = tokens[i];

        int32_t idx;
        if (t.id != LLAMA_TOKEN_NULL) {
            idx = llama_batch_ext_add_token(res, t.seq_id, t.id);
            if (idx < 0) {
                GGML_ABORT("%s: failed to add token %d at index %d (error %d, n = %d)\n", __func__, t.id, i, idx, n);
            }
            llama_batch_ext_set_pos(res, idx, t.pos.data());
            if (t.embd.data && !llama_batch_ext_set_embd_token(res, idx, t.embd)) {
                GGML_ABORT("%s: failed to set the embedding of token %d at index %d\n", __func__, t.id, i);
            }
        } else if (t.source) {
            idx = i - off;
            if (i >= transferred) {
                transferred = i + 1;
                while (transferred < off + n && tokens[transferred].source == t.source &&
                        tokens[transferred].seq_id == t.seq_id && tokens[transferred].source_row == t.source_row + (transferred - i)) {
                    ++transferred;
                }
                if (t.source->transfer(res, t.seq_id, t.source_row, transferred - i) != idx) {
                    throw std::runtime_error("failed to transfer embedding rows");
                }
            }
        } else if (t.embd_row >= 0) {
            idx = llama_batch_ext_add_embd_row(res, t.seq_id, t.embd_row);
            if (idx < 0) {
                GGML_ABORT("%s: failed to add embd row %d at index %d (error %d, n = %d)\n", __func__, t.embd_row, i, idx, n);
            }
            llama_batch_ext_set_pos(res, idx, t.pos.data());
        } else {
            idx = llama_batch_ext_add_embd(res, t.seq_id, t.embd);
            if (idx < 0) {
                GGML_ABORT("%s: failed to add embedding at index %d (error %d, n = %d)\n", __func__, i, idx, n);
            }
            llama_batch_ext_set_pos(res, idx, t.pos.data());
        }
        GGML_ASSERT(idx == i - off);

        for (const llama_seq_id seq_id : t.seq_ids_extra) {
            if (!llama_batch_ext_add_seq(res, idx, seq_id)) {
                GGML_ABORT("%s: failed to add seq %d to the entry at index %d\n", __func__, seq_id, i);
            }
        }
        if (t.output) {
            llama_batch_ext_set_output_logits(res, idx, true);
        }
        if (t.state.data) {
            llama_batch_ext_set_embd_state(res, idx, t.state); // contexts without a state input ignore it
        }
        if (t.state_row >= 0 && !llama_batch_ext_set_embd_state_row(res, idx, t.state_row)) {
            GGML_ABORT("%s: failed to set the state row of the entry at index %d\n", __func__, i);
        }
        if (t.span != 0 && !(llama_batch_ext_set_pool_span(res, idx, t.span) && llama_batch_ext_set_pool_span_type(res, t.span, (llama_pool_span_type) t.span_type))) {
            GGML_ABORT("%s: failed to set the span of the entry at index %d\n", __func__, i);
        }
        if (t.attn_scope != 0 && !llama_batch_ext_set_attn_scope(res, idx, t.attn_scope)) {
            GGML_ABORT("%s: failed to set the attention scope of the entry at index %d\n", __func__, i);
        }
        if (t.tree_parent >= 0 && !(t.tree_parent >= off && llama_batch_ext_set_tree_parent(res, idx, t.tree_parent - off))) {
            GGML_ABORT("%s: failed to set the tree parent of the entry at index %d\n", __func__, i);
        }
    }

    return res;
}

common_batch common_batch_get_one(llama_context * ctx, const llama_token * tokens, int32_t n_tokens) {
    common_batch batch(ctx);

    auto mem = llama_get_memory(ctx);
    llama_pos pos = llama_memory_seq_pos_max(mem, 0) + 1; // -1 + 1 == 0 when the memory is empty

    for (int32_t i = 0; i < n_tokens; ++i) {
        const bool output = i == n_tokens - 1;
        batch.add(tokens[i], pos, 0, output);
        pos++;
    }

    return batch;
}

common_batch common_batch_get_one(llama_context * ctx, const llama_tokens & tokens) {
    return common_batch_get_one(ctx, tokens.data(), (int32_t) tokens.size());
}

bool common_prompt_batch_decode(
              struct llama_context * ctx,
                const llama_tokens & all_tokens,
                               int   n_new,
                               int & n_past,
                               int   n_batch,
                  std::string_view   state_path,
                              bool   save_state) {
    if (n_new == 0) {
        return true;
    }
    const int offset = all_tokens.size() - n_new;

    if (save_state && n_new > 1) {
        const int n_tokens_before_last = n_new - 1;

        GGML_ASSERT(n_new <= n_batch);

        // Decode all but the last token so we can save the memory state before decoding the last token.
        // This is done so we can restore the session state later and replay the last token.
        // Memory implementations in recurrent/hybrid models don't support removing tokens from their
        // memory, so we can't just remove the last token from the memory and replay the last token which
        // is the reason for this logic.
        llama_tokens prefix_tokens(all_tokens.begin() + offset, all_tokens.begin() + offset + n_tokens_before_last);
        common_batch batch_prefix = common_batch_get_one(ctx, prefix_tokens);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_prefix.get())) {
            COM_ERR("%s", "failed to eval\n");
            return false;
        }
        n_past += n_tokens_before_last;

        llama_state_save_file(ctx, state_path.data(), all_tokens.data(), all_tokens.size());
        COM_INF("saved session before last token to %s, n_new = %zu\n", state_path.data(), all_tokens.size());

        common_batch batch_last(ctx);
        batch_last.add(all_tokens.back(), n_past, 0, true);

        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_last.get())) {
            COM_ERR("%s", "failed to eval last token\n");
            return false;
        }
        n_past++;
    } else {
        llama_tokens new_tokens(all_tokens.begin() + offset, all_tokens.begin() + offset + n_new);
        common_batch batch = common_batch_get_one(ctx, new_tokens);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            COM_ERR("%s", "failed to eval\n");
            return false;
        }
        n_past += n_new;
    }

    return true;
}

// checkpoints and cached prompts get a fresh state buffer of tens of MiB: with 4 KiB pages its first touch costs more than the copy
static bool common_state_use_huge_pages(size_t size) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_STATE_HUGEPAGE");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled && size >= (size_t(4) << 20);
#else
    GGML_UNUSED(size);
    return false;
#endif
}

#if defined(__linux__) && defined(MADV_HUGEPAGE)
static constexpr size_t COMMON_STATE_HUGE_ALIGN = size_t(2) << 20;

// a fault in a MADV_HUGEPAGE range reclaims and compacts memory inline when THP defrag is "always", "madvise" or
// "defer+madvise"; on a host whose RAM is mostly page cache that stalls each new buffer for up to seconds
static const std::string & common_state_thp_defrag() {
    static const std::string mode = [] {
        const char * env = getenv("LLAMA_STATE_THP_DEFRAG"); // another file instead of it, for tests
        std::ifstream f(env ? env : "/sys/kernel/mm/transparent_hugepage/defrag");
        std::string line;
        if (!f || !std::getline(f, line)) {
            return std::string();
        }
        const size_t l = line.find('[');
        const size_t r = line.find(']', l);
        return l == std::string::npos || r == std::string::npos ? std::string() : line.substr(l + 1, r - l - 1);
    }();
    return mode;
}

static bool common_state_thp_defrag_inline() {
    return common_state_thp_defrag() != "defer" && common_state_thp_defrag() != "never";
}

// here also a buffer that did not ask for huge pages waits for them
static bool common_state_thp_defrag_always() {
    return common_state_thp_defrag() == "always";
}

// LLAMA_STATE_HUGE_STALL=0: huge pages of an unfinished buffer are left to the copy, and one fault over 1 ms is enough to go back to 4 KiB pages, as before
static bool common_state_stall_rule() {
    static const bool res = [] {
        const char * env = getenv("LLAMA_STATE_HUGE_STALL");
        return env == nullptr || atoi(env) != 0;
    }();
    return res;
}

// a buffer that did not ask for huge pages waits for them, or may: the setting cannot be read
static bool common_state_thp_may_wait_unasked() {
    return common_state_thp_defrag_always() || (common_state_stall_rule() && common_state_thp_defrag().empty());
}

// LLAMA_STATE_BUDDYINFO: another file instead of it, for tests
static const char * common_state_buddyinfo_path() {
    const char * env = getenv("LLAMA_STATE_BUDDYINFO");
    return env ? env : "/proc/buddyinfo";
}

// threads that make the pages of a fresh state buffer before the copy (default: up to 4)
// 0: the copy faults them in, and huge pages are asked for also where nobody knows if there are free ones, because /proc/buddyinfo cannot be read, as in
// many containers. One huge page then took up to 3.4 s on a PC with 5 GiB free, small pages never. LLAMA_STATE_HUGE_STALL=0: that is the default there, as before
static int common_state_populate_threads() {
    static const int n = [] {
        const char * env = getenv("LLAMA_STATE_POPULATE");
        if (env == nullptr && !common_state_stall_rule()) {
            std::ifstream f(common_state_buddyinfo_path());
            if (!f || f.peek() == std::ifstream::traits_type::eof()) {
                return 0;
            }
        }
        return env ? std::max(0, atoi(env)) : std::max(1, std::min(4, (int) std::thread::hardware_concurrency() / 2));
    }();
    return n;
}

// bytes free in blocks of 2 MiB or more, i.e. huge pages the kernel can hand out without reclaim or compaction
// Of the memory node that has the least: a thread takes memory from the node of its processor first, and the kernel compacts that node before it asks
// another one. LLAMA_STATE_HUGE_STALL=0: the sum of all nodes. SIZE_MAX if /proc/buddyinfo cannot be read (containers often deny it)
static size_t common_state_free_huge_bytes() {
    std::ifstream f(common_state_buddyinfo_path());
    std::string line;
    if (!f || f.peek() == std::ifstream::traits_type::eof()) {
        return SIZE_MAX;
    }
    std::map<int, size_t> nodes;
    while (std::getline(f, line)) {
        // "Node 0, zone   Normal   <count of order 0> <order 1> ..."
        const size_t z = line.find("zone");
        if (z == std::string::npos) {
            continue;
        }
        std::istringstream is(line.substr(z + 4));
        std::string zone;
        is >> zone;
        int node = 0;
        sscanf(line.c_str(), "Node %d", &node);
        size_t & total = nodes[common_state_stall_rule() ? node : 0];
        size_t count = 0;
        for (int order = 0; is >> count; ++order) {
            if (order >= 9) {
                total += count << (order + 12);
            }
        }
    }
    size_t res = nodes.empty() ? 0 : SIZE_MAX;
    for (const auto & [node, total] : nodes) {
        res = std::min(res, total);
    }
    return res;
}

// a line of /proc/meminfo in bytes, e.g. "MemAvailable:", SIZE_MAX if it cannot be read
// LLAMA_STATE_MEMINFO: another file instead of it, for tests
static size_t common_state_meminfo(const std::string & key) {
    const char * env = getenv("LLAMA_STATE_MEMINFO");
    std::ifstream f(env ? env : "/proc/meminfo");
    std::string line;
    while (f && std::getline(f, line)) {
        if (line.rfind(key, 0) == 0) {
            return (size_t) std::strtoull(line.c_str() + key.size(), nullptr, 10) << 10;
        }
    }
    return SIZE_MAX;
}

static int64_t common_state_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// see common_state_set_files
struct common_state_files {
    std::mutex mutex;
    std::vector<std::string> paths;
    size_t  i_file   = 0;
    off_t   offset   = 0; // all before it was given back
    int64_t t_end_us = 0; // when the last file was done
};

static common_state_files & common_state_get_files() {
    static common_state_files files;
    return files;
}

// a mapped file is still in use: llama.cpp reads the weights from it
static bool common_state_is_mapped(const struct stat & st) {
    std::ifstream f("/proc/self/maps");
    std::string line;
    while (f && std::getline(f, line)) {
        unsigned int  dev_major = 0;
        unsigned int  dev_minor = 0;
        unsigned long inode     = 0;
        // the device can differ from st_dev on overlayfs, so the number of the file is enough: at worst the file stays
        if (sscanf(line.c_str(), "%*x-%*x %*s %*x %x:%x %lu", &dev_major, &dev_minor, &inode) == 3 && inode != 0 && inode == (unsigned long) st.st_ino) {
            return true;
        }
    }
    return false;
}

// Called when the pages of a buffer come slowly, size: what is still missing. With little free RAM the kernel sometimes looks for memory for seconds while the
// next request waits: it moves programs to swap, compacts, and searches the memory that is pinned for the GPU. The cached model file is given back in a few ms
// for each GiB instead. Mostly the kernel does the same by itself and fast, and then the file stays in the cache for the next load
static void common_state_make_room(size_t size) {
    static const bool is_off = [] {
        const char * env = getenv("LLAMA_STATE_DROP_CACHE");
        return env != nullptr && atoi(env) == 0;
    }();
    if (is_off) {
        return;
    }
    size_t mem_free = common_state_meminfo("MemFree:");
    const size_t mem_total = common_state_meminfo("MemTotal:");
    const size_t want = size + std::min(size_t(4) << 30, mem_total/16);
    if (mem_free == SIZE_MAX || mem_total == SIZE_MAX || mem_free >= want) {
        return;
    }
    auto & files = common_state_get_files();
    std::lock_guard<std::mutex> lock(files.mutex);
    if (files.i_file >= files.paths.size()) {
        if (files.paths.empty() || common_state_now_us() - files.t_end_us < 60*1000*1000) {
            return;
        }
        files.i_file = 0; // something may have read them again
        files.offset = 0;
    }
    const size_t before = mem_free;
    while (files.i_file < files.paths.size() && mem_free < want) {
        const int fd = open(files.paths[files.i_file].c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st;
        const bool ok = fd >= 0 && fstat(fd, &st) == 0 && files.offset < st.st_size && !common_state_is_mapped(st);
        const off_t step = off_t(256) << 20;
        if (ok) {
            posix_fadvise(fd, files.offset, step, POSIX_FADV_DONTNEED);
        }
        if (fd >= 0) {
            close(fd);
        }
        files.offset += step;
        if (!ok || files.offset >= st.st_size) {
            files.offset = 0;
            if (++files.i_file == files.paths.size()) {
                files.t_end_us = common_state_now_us();
            }
        }
        mem_free = common_state_meminfo("MemFree:");
    }
    if (mem_free > before) {
        LOG_INF("%s: slow memory, %.0f MiB missing for a saved state, free RAM %.0f -> %.0f MiB: the cached model file made room\n", __func__,
                size/1024.0/1024.0, before/1024.0/1024.0, mem_free/1024.0/1024.0);
    }
}

// LLAMA_STATE_TEST_SLOW: all new memory counts as slow, for tests
static bool common_state_test_slow() {
    static const bool res = getenv("LLAMA_STATE_TEST_SLOW") != nullptr;
    return res;
}
// SPDX-SnippetEnd

// after a slow huge page fault, fresh buffers keep 4 KiB pages for a while
static std::atomic<int64_t> common_state_thp_backoff_until_us{0};

// advise huge pages only if they come without an inline compaction stall: either the kernel defers defrag, or enough
// memory is free in 2 MiB blocks (with headroom, the kernel also keeps its watermarks free) and no recent fault was slow
static bool common_state_advise_huge(size_t size) {
    if (!common_state_thp_defrag_inline()) {
        return true;
    }
    if (common_state_now_us() < common_state_thp_backoff_until_us.load(std::memory_order_relaxed)) {
        return false;
    }
    const size_t free_huge = common_state_free_huge_bytes();
    if (free_huge == SIZE_MAX) {
        // a container that hides /proc/buddyinfo: one 2 MiB fault can compact for seconds (13.9 s seen in a 73 MiB buffer), also with 23 % of the
        // RAM free, and stopping after the first slow one is too late then. Small pages made by several threads take as long as huge pages that are free
        if (common_state_stall_rule()) {
            return common_state_populate_threads() == 0;
        }
        const size_t mem_free  = common_state_meminfo("MemFree:");
        const size_t mem_total = common_state_meminfo("MemTotal:");
        return common_state_populate_threads() == 0 || (mem_free != SIZE_MAX && mem_total != SIZE_MAX && mem_free >= 2*size + mem_total/8);
    }
    return free_huge >= 2*size + (size_t(1) << 30);
}

// LLAMA_STATE_TEST_STALL=n,us: every n-th huge page counts as taking so long and the others as fast, for tests: what the machine really needs does not
// count then, it can be busy. -1: not set
static int64_t common_state_test_stall() {
    static const std::pair<int, int> cfg = [] {
        const char * env = getenv("LLAMA_STATE_TEST_STALL");
        const char * sep = env ? strchr(env, ',') : nullptr;
        return sep ? std::make_pair(atoi(env), atoi(sep + 1)) : std::make_pair(0, 0);
    }();
    static std::atomic<int> n{0};
    if (cfg.first <= 0) {
        return -1;
    }
    return ++n % cfg.first == 0 ? cfg.second : 0;
}

// the slow faults of one buffer
struct common_state_stall {
    int64_t t_us  = 0;
    int     n_row = 0; // one after the other

    // true: go back to 4 KiB pages. These cost a buffer about 0.2 ms more for each 2 MiB, so a few slow faults of a large buffer are cheaper than that:
    // the thread was not running, or one page had to be freed. Several in a row or more time than the small pages would take: the kernel is
    // reclaiming or compacting for each page
    bool add(int64_t t, size_t cap) {
        t_us += t;
        n_row++;
        const int64_t t_max = std::max<int64_t>(4000, 200 * (int64_t) (cap / COMMON_STATE_HUGE_ALIGN));
        return !common_state_stall_rule() || n_row >= 3 || t_us > t_max;
    }
};

// fault a MADV_HUGEPAGE buffer in now, one huge page at a time (each fault zeroes 2 MiB, well under a millisecond);
// a slower fault means the kernel is reclaiming or compacting inline. When that costs more than small pages (common_state_stall), the rest of the
// buffer and the next fresh buffers for 30 s keep 4 KiB pages: the stall is one fault, which is short only where 2 MiB blocks are free
// (common_state_advise_huge)
// n: how much of it now, the rest is only told about a slow fault. cap: the whole buffer. true: these pages are all there
static bool common_state_fault_huge(void * ptr, size_t size, size_t n, size_t cap, common_state_stall & stall) {
    const size_t step = COMMON_STATE_HUGE_ALIGN;
    for (size_t off = 0; off < n; off += step) {
        const int64_t t0 = common_state_now_us();
        static_cast<volatile char *>(ptr)[off] = 0;
        const int64_t t_test = common_state_test_stall();
        const int64_t t      = t_test >= 0 ? t_test : common_state_now_us() - t0;
        if (t <= 1000 && !common_state_test_slow()) {
            stall.n_row = 0;
        } else if (stall.add(t, cap) || common_state_test_slow()) {
            if (off + step < size) {
                madvise(static_cast<char *>(ptr) + off + step, size - off - step, MADV_NOHUGEPAGE);
            }
            common_state_thp_backoff_until_us.store(common_state_now_us() + 30*1000*1000, std::memory_order_relaxed);
            return false;
        }
    }
    return true;
}

// a buffer that was begun with huge pages gets the rest as small pages, if there are not enough free ones any more
static bool common_state_still_huge(void * ptr, size_t size) {
    if (!common_state_stall_rule() || common_state_advise_huge(size)) {
        return true;
    }
    madvise(ptr, size, MADV_NOHUGEPAGE);
    return false;
}

// make the pages that are still missing: 4 KiB faults during the copy cost several times the copy. The kernel makes them here in one call per
// thread; where it does not know this call (before 5.14) or memory is short, the copy faults them in as before
static void common_state_populate(void * ptr, size_t size) {
#ifndef MADV_POPULATE_WRITE
    constexpr int MADV_POPULATE_WRITE = 23;
#endif
    const int n_max = common_state_populate_threads();
    if (n_max == 0) {
        return;
    }
    const auto populate = [ptr, size](size_t beg, size_t end) {
        return madvise(static_cast<char *>(ptr) + beg, std::min(end, size) - beg, MADV_POPULATE_WRITE) == 0;
    };
    // the first huge page's worth tells whether the call is known, before any thread is started
    const size_t head = std::min(size, COMMON_STATE_HUGE_ALIGN);
    if (!populate(0, head) || head == size) {
        return;
    }
    const size_t n_thr = std::min<size_t>(n_max, std::max<size_t>(1, (size - head) >> 24)); // 16 MiB or more for each
    const size_t part  = GGML_PAD((size - head) / n_thr + 1, COMMON_STATE_HUGE_ALIGN);
    std::vector<std::thread> workers;
    for (size_t beg = head + part; beg < size; beg += part) {
        try {
            workers.emplace_back(populate, beg, beg + part);
        } catch (const std::exception &) {
            break; // no thread to be had (std::system_error, std::bad_alloc): the copy makes these pages
        }
    }
    populate(head, head + part);
    for (auto & w : workers) {
        w.join();
    }
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// 3 ms for each MiB: small pages take about 0.3 ms, 1 to 3 ms on virtual machines that get their memory from the host first
static bool common_state_is_slow(int64_t t_us, size_t size) {
    return common_state_test_slow() || t_us > (int64_t) (3000*(size >> 20));
}

// Threads make the small pages of a buffer from its begin on, while the copy into it already runs: it waits only where it is faster than they are.
// Without them the time to make the pages comes on top of the copy. Where the kernel does not know the call (before 5.14) or memory is short, the copy makes them
struct common_state_fill {
    char * const ptr;
    const size_t size;
    std::atomic<size_t> next{0};

    // the threads are detached, so a saved chat that stays for hours keeps no stacks of finished ones. They begin when all are there: a new thread needs a
    // stack, and the kernel lets it wait for the pages that the others are making
    std::mutex              mutex;
    std::condition_variable cv;
    bool                    is_go = false;
    int                     n_run = 0;

    common_state_fill(char * ptr, size_t size) : ptr(ptr), size(size) {}

    void run() {
#ifndef MADV_POPULATE_WRITE
        constexpr int MADV_POPULATE_WRITE = 23;
#endif
        constexpr size_t step = size_t(4) << 20;
        int64_t t_sum = 0;
        size_t  n_sum = 0;
        for (size_t off = next.fetch_add(step); off < size; off = next.fetch_add(step)) {
            const size_t  n  = std::min(step, size - off);
            const int64_t t0 = common_state_now_us();
            if (madvise(ptr + off, n, MADV_POPULATE_WRITE) != 0) {
                next.store(size);
                return;
            }
            // A thread can wait a few ms for its processor, the copy and others need it, too: only a tenth of a second or more tells that the memory is slow
            t_sum += common_state_now_us() - t0;
            n_sum += n;
            if ((t_sum >= 100*1000 || common_state_test_slow()) && common_state_is_slow(t_sum, n_sum)) {
                common_state_make_room(size - std::min(size, next.load()));
                t_sum = 0;
                n_sum = 0;
            } else if (n_sum >= size_t(32) << 20) {
                t_sum = 0;
                n_sum = 0;
            }
        }
    }

    static void start(const std::shared_ptr<common_state_fill> & fill, size_t n_thr) {
        for (size_t i = 0; i < n_thr; i++) {
            {
                std::lock_guard<std::mutex> lock(fill->mutex);
                fill->n_run++;
            }
            try {
                std::thread([fill] {
                    {
                        std::unique_lock<std::mutex> lock(fill->mutex);
                        fill->cv.wait(lock, [&] { return fill->is_go; });
                    }
                    fill->run();
                    std::lock_guard<std::mutex> lock(fill->mutex);
                    fill->n_run--;
                    fill->cv.notify_all();
                }).detach();
            } catch (const std::exception &) {
                std::lock_guard<std::mutex> lock(fill->mutex);
                fill->n_run--;
                break; // no thread to be had (std::system_error, std::bad_alloc): the copy makes these pages
            }
        }
        std::lock_guard<std::mutex> lock(fill->mutex);
        fill->is_go = true;
        fill->cv.notify_all();
    }

    // what is missing is not needed any more
    void stop() {
        next.store(size);
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [this] { return n_run == 0; });
    }
};

// the same step by step by the caller, for LLAMA_STATE_POPULATE=0
static void common_state_populate_watched(char * ptr, size_t size) {
#ifndef MADV_POPULATE_WRITE
    constexpr int MADV_POPULATE_WRITE = 23;
#endif
    const size_t step = size_t(8) << 20;
    for (size_t off = 0; off < size; off += step) {
        const size_t  n  = std::min(step, size - off);
        const int64_t t0 = common_state_now_us();
        if (madvise(ptr + off, n, MADV_POPULATE_WRITE) != 0) {
            for (size_t i = 0; i < n; i += 4096) {
                static_cast<volatile char *>(ptr)[off + i] = 0;
            }
        }
        if (common_state_is_slow(common_state_now_us() - t0, n)) {
            common_state_make_room(size - off - n);
        }
    }
}

// the pages of a new buffer that are still missing. A result has threads that go on: common_state_free waits for them
static std::shared_ptr<common_state_fill> common_state_make_pages(char * ptr, size_t size) {
    const int n_max = common_state_populate_threads();
    if (!common_state_stall_rule()) {
        common_state_populate(ptr, size);
        return nullptr;
    }
    if (n_max == 0) {
        common_state_populate_watched(ptr, size);
        return nullptr;
    }
    auto fill = std::make_shared<common_state_fill>(ptr, size);
    common_state_fill::start(fill, std::min<size_t>(n_max, std::max<size_t>(1, size >> 24))); // 16 MiB or more for each
    return fill;
}
// SPDX-SnippetEnd

// freed large state buffers are kept for reuse: a server makes new checkpoints of the same size for every prompt, and a
// buffer that is already faulted in costs neither page faults nor compaction again
struct common_state_pool {
    std::mutex mutex;
    std::unordered_map<void *, size_t> capacity; // every live or pooled buffer -> its allocated size
    std::unordered_map<void *, std::shared_ptr<common_state_fill>> fills; // buffers in use whose pages may still be in the making
    std::vector<std::pair<void *, size_t>> free_list; // oldest first
    size_t free_bytes = 0;
    size_t limit;
    bool   limit_env; // the user set it

    // see common_state_set_extra
    size_t used  = 0;
    size_t more  = 0;
    size_t bytes = 0; // all buffers, in use and kept
    size_t peak  = 0; // most of them at once in common_state_set_extra, without `more`
    bool   tight = false; // `more` was there once
    std::unordered_set<const void *> no_keep; // see common_state_no_keep

    size_t max_free() const {
        return limit - std::min(limit, used);
    }

    // gives kept buffers back that are too much, the oldest first. n_new: bytes of a buffer that comes next
    void shrink(size_t n_new, std::vector<void *> & release) {
        // the rest of the process grows slowly. Without `more` the buffers reach their peak once, with it they come back to it later, next to more of
        // that rest. So they stay a little below it from then on
        const size_t n_max = tight ? peak - peak / 32 : SIZE_MAX;
        while (!free_list.empty() && (free_bytes > max_free() || bytes + n_new > n_max)) {
            const auto oldest = free_list.front();
            free_bytes -= oldest.second;
            bytes      -= oldest.second;
            capacity.erase(oldest.first);
            release.push_back(oldest.first);
            free_list.erase(free_list.begin());
        }
    }

    // the buffer that common_state_prepare is working on: the pages of the first part_done bytes exist
    void * part_ptr  = nullptr;
    size_t part_cap  = 0;
    size_t part_done = 0;
    bool   part_huge = false;
    common_state_stall part_stall;

    bool exact = false; // see common_state_set_limit

    // a buffer serves a size that it holds and that is at least half of it
    bool fits(size_t cap, size_t size) const {
        return exact ? cap == GGML_PAD(size, COMMON_STATE_HUGE_ALIGN) : cap >= size && cap / 2 <= size;
    }

    bool fits_any(size_t cap, const std::vector<size_t> & sizes) const {
        return std::any_of(sizes.begin(), sizes.end(), [this, cap](size_t size) { return fits(cap, size); });
    }

    // the new buffers that `sizes` take beside the pooled ones; used: the pooled ones that serve the others
    std::vector<size_t> missing(const std::vector<size_t> & sizes, std::vector<bool> & used) const {
        std::vector<size_t> res;
        used.assign(free_list.size(), false);
        for (const size_t size : sizes) {
            if (!common_state_use_huge_pages(size)) {
                continue;
            }
            size_t i = 0;
            while (i < used.size() && (used[i] || !fits(free_list[i].second, size))) {
                i++;
            }
            if (i < used.size()) {
                used[i] = true;
            } else {
                res.push_back(GGML_PAD(size, COMMON_STATE_HUGE_ALIGN));
            }
        }
        return res;
    }

    // takes pooled buffers that are not used out, oldest first, until at most n_max bytes are left
    void drop(std::vector<bool> & used, size_t n_max, std::vector<std::pair<void *, size_t>> & release) {
        for (size_t i = 0; i < free_list.size() && free_bytes > n_max; ) {
            if (used[i]) {
                i++;
                continue;
            }
            release.push_back(free_list[i]);
            free_bytes -= free_list[i].second;
            bytes      -= free_list[i].second;
            capacity.erase(free_list[i].first);
            free_list.erase(free_list.begin() + i);
            used.erase(used.begin() + i);
        }
    }

    // default: 1 GiB, at most 1/32 of physical memory (512 MiB on a 16 GiB machine); LLAMA_STATE_POOL_MIB overrides, 0 disables
    common_state_pool() {
        const char * env = getenv("LLAMA_STATE_POOL_MIB");
        limit_env = env != nullptr;
        if (env) {
            limit = (size_t) std::max(0, atoi(env)) << 20;
        } else {
            limit = size_t(1024) << 20;
            const long pages     = sysconf(_SC_PHYS_PAGES);
            const long page_size = sysconf(_SC_PAGESIZE);
            if (pages > 0 && page_size > 0) {
                limit = std::min(limit, (size_t) pages * (size_t) page_size / 32);
            }
        }
    }
};

static common_state_pool & common_state_get_pool() {
    // never destroyed: state buffers may be freed by other static destructors
    static common_state_pool * pool = new common_state_pool();
    return *pool;
}
#endif

// time this thread spent in getting state buffers, for common_state_trace
static thread_local int64_t common_state_alloc_us = 0;

static int64_t common_state_trace_min_ms() {
    static const int64_t ms = [] {
        const char * env = getenv("LLAMA_STATE_TRACE_MS");
        return env ? (int64_t) atoll(env) : (int64_t) 500;
    }();
    return ms;
}

static void common_state_trace_counters(int64_t usage[6], int64_t vmstat[4]) {
#if defined(__linux__)
    struct rusage ru;
    if (getrusage(RUSAGE_THREAD, &ru) == 0) {
        usage[0] = ru.ru_utime.tv_sec*INT64_C(1000000) + ru.ru_utime.tv_usec;
        usage[1] = ru.ru_stime.tv_sec*INT64_C(1000000) + ru.ru_stime.tv_usec;
        usage[2] = ru.ru_minflt;
        usage[3] = ru.ru_majflt;
        usage[4] = ru.ru_nvcsw;
        usage[5] = ru.ru_nivcsw;
    }
    std::ifstream f("/proc/vmstat");
    std::string key;
    int64_t value;
    std::fill_n(vmstat, 4, 0);
    while (f >> key >> value) {
        if (key.rfind("allocstall", 0) == 0) {
            vmstat[0] += value;
        } else if (key == "pgscan_direct") {
            vmstat[1] = value;
        } else if (key == "pgsteal_direct") {
            vmstat[2] = value;
        } else if (key == "compact_stall") {
            vmstat[3] = value;
        }
    }
#else
    GGML_UNUSED(usage);
    GGML_UNUSED(vmstat);
#endif
}

common_state_trace::common_state_trace() : t_start_us(ggml_time_us()), alloc_us(common_state_alloc_us) {
    if (common_state_trace_min_ms() >= 0) {
        common_state_trace_counters(usage, vmstat);
    }
}

void common_state_trace::device_ready() {
    t_device_us = ggml_time_us() - t_start_us - (common_state_alloc_us - alloc_us);
}

void common_state_trace::report(const char * what, size_t size) const {
    const int64_t t_us   = ggml_time_us() - t_start_us;
    const int64_t min_ms = common_state_trace_min_ms();
    if (min_ms < 0 || t_us < min_ms*1000) {
        return;
    }
    int64_t u[6] = {};
    int64_t v[4] = {};
    common_state_trace_counters(u, v);
    for (int i = 0; i < 6; i++) {
        u[i] -= usage[i];
    }
    for (int i = 0; i < 4; i++) {
        v[i] -= vmstat[i];
    }
    LOG_WRN("%s: slow state copy (%s, %.1f MiB): %.0f ms, of it new memory %.0f, waiting for the device %.0f | thread: user %.0f ms, kernel %.0f ms, "
            "page faults %" PRId64 " + %" PRId64 " from disk, switches %" PRId64 " + %" PRId64 " | system: direct reclaims %" PRId64 " (scanned %" PRId64 ", freed %" PRId64
            " pages), compaction stalls %" PRId64 "\n", __func__, what, size/1024.0/1024.0, t_us/1000.0, (common_state_alloc_us - alloc_us)/1000.0, t_device_us/1000.0,
            u[0]/1000.0, u[1]/1000.0, u[2], u[3], u[4], u[5], v[0], v[1], v[2], v[3]);
}

static void * common_state_alloc_impl(size_t size);

void * common_state_alloc(size_t size) {
    const int64_t t0 = ggml_time_us();
    void * ptr = common_state_alloc_impl(size);
    common_state_alloc_us += ggml_time_us() - t0;
    return ptr;
}

static void * common_state_alloc_impl(size_t size) {
    if (!common_state_use_huge_pages(size)) {
        return ::operator new(size);
    }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    auto & pool = common_state_get_pool();
    {
        std::unique_lock<std::mutex> lock(pool.mutex);
        // smallest pooled buffer that fits and wastes at most half of itself
        size_t best = pool.free_list.size();
        for (size_t i = 0; i < pool.free_list.size(); ++i) {
            const size_t cap = pool.free_list[i].second;
            if (pool.fits(cap, size) && (best == pool.free_list.size() || cap < pool.free_list[best].second)) {
                best = i;
            }
        }
        if (best != pool.free_list.size()) {
            void * ptr = pool.free_list[best].first;
            pool.free_bytes -= pool.free_list[best].second;
            pool.free_list.erase(pool.free_list.begin() + best);
            return ptr;
        }
        if (pool.part_ptr != nullptr && pool.fits(pool.part_cap, size)) {
            // a request came before this one was ready: only the rest of its pages is missing
            char * ptr = static_cast<char *>(std::exchange(pool.part_ptr, nullptr));
            const size_t done = pool.part_done;
            const size_t cap  = pool.part_cap;
            const bool   huge = pool.part_huge;
            common_state_stall stall = pool.part_stall;
            pool.capacity[ptr] = cap;
            pool.bytes += cap;
            lock.unlock();
            // the rest needs the same watch as a new buffer: without it each of its huge pages may wait for a compaction during the copy
            if (!(huge && common_state_stall_rule() && common_state_thp_defrag_inline() && common_state_still_huge(ptr + done, cap - done) &&
                  common_state_fault_huge(ptr + done, cap - done, cap - done, cap, stall))) {
                if (auto fill = common_state_make_pages(ptr + done, cap - done)) {
                    lock.lock();
                    pool.fills[ptr] = std::move(fill);
                }
            }
            return ptr;
        }
    }

    const size_t cap = GGML_PAD(size, COMMON_STATE_HUGE_ALIGN);
    std::vector<void *> release;
    {
        std::lock_guard<std::mutex> lock(pool.mutex);
        pool.shrink(cap, release);
    }
    for (void * p : release) {
        free(p);
    }
    void * ptr = nullptr;
    if (posix_memalign(&ptr, COMMON_STATE_HUGE_ALIGN, cap) != 0) {
        throw std::bad_alloc();
    }
    bool is_ready = false;
    if (common_state_advise_huge(cap) && madvise(ptr, cap, MADV_HUGEPAGE) == 0) {
        common_state_stall stall;
        is_ready = common_state_thp_defrag_inline() && common_state_fault_huge(ptr, cap, cap, cap, stall);
    } else if (common_state_thp_may_wait_unasked() && (common_state_stall_rule() || common_state_populate_threads() > 0)) {
        madvise(ptr, cap, MADV_NOHUGEPAGE); // the kernel would try huge pages all the same, and nobody would see that they are slow
    }
    std::shared_ptr<common_state_fill> fill;
    if (!is_ready) {
        fill = common_state_make_pages(static_cast<char *>(ptr), cap);
    }
    std::lock_guard<std::mutex> lock(pool.mutex);
    try {
        pool.capacity[ptr] = cap;
        if (fill) {
            pool.fills[ptr] = fill;
        }
        pool.bytes += cap;
    } catch (...) {
        pool.capacity.erase(ptr);
        if (fill) {
            fill->stop();
        }
        free(ptr);
        throw;
    }
    return ptr;
#else
    return nullptr;
#endif
}

void common_state_free(void * ptr, size_t size) {
    if (!common_state_use_huge_pages(size)) {
        ::operator delete(ptr);
        return;
    }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    auto & pool = common_state_get_pool();
    std::shared_ptr<common_state_fill> fill;
    {
        std::lock_guard<std::mutex> lock(pool.mutex);
        const auto it = pool.fills.find(ptr);
        if (it != pool.fills.end()) {
            fill = std::move(it->second);
            pool.fills.erase(it);
        }
    }
    if (fill) {
        fill->stop();
    }
    // keep nothing back when the system is short of memory
    const bool keep = pool.limit > 0 && common_state_meminfo("MemAvailable:") >= (size_t(2) << 30);
    std::vector<void *> release;
    {
        std::lock_guard<std::mutex> lock(pool.mutex);
        auto it = pool.capacity.find(ptr);
        GGML_ASSERT(it != pool.capacity.end());
        if (pool.no_keep.erase(ptr) > 0 || !keep) {
            pool.bytes -= it->second;
            pool.capacity.erase(it);
            release.push_back(ptr);
        } else {
            pool.free_list.emplace_back(ptr, it->second);
            pool.free_bytes += it->second;
        }
        pool.shrink(0, release);
    }
    for (void * p : release) {
        free(p);
    }
#else
    free(ptr);
#endif
}

void common_state_set_files(const std::vector<std::string> & paths) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    auto & files = common_state_get_files();
    std::lock_guard<std::mutex> lock(files.mutex);
    files.paths.clear();
    for (const auto & path : paths) {
        for (const auto & f : common_model_files(path)) {
            files.paths.push_back(f);
        }
    }
    files.i_file = 0;
    files.offset = 0;
#else
    GGML_UNUSED(paths);
#endif
}

void common_state_set_limit(size_t limit, bool exact) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    auto & pool = common_state_get_pool();
    std::lock_guard<std::mutex> lock(pool.mutex);
    pool.exact = exact;
    if (!pool.limit_env) {
        pool.limit = limit;
    }
#else
    GGML_UNUSED(limit);
    GGML_UNUSED(exact);
#endif
}

size_t common_state_set_extra(size_t used, size_t more) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    auto & pool = common_state_get_pool();
    std::vector<void *> release;
    size_t res;
    {
        std::lock_guard<std::mutex> lock(pool.mutex);
        pool.used = used;
        pool.more = more;
        pool.tight |= more > 0;
        pool.peak = std::max(pool.peak, pool.bytes - std::min(pool.bytes, more));
        pool.shrink(0, release);
        res = pool.free_bytes;
    }
    for (void * p : release) {
        free(p);
    }
    return res;
#else
    GGML_UNUSED(used);
    GGML_UNUSED(more);
    return 0;
#endif
}

void common_state_no_keep(const void * ptr) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    auto & pool = common_state_get_pool();
    std::lock_guard<std::mutex> lock(pool.mutex);
    if (pool.capacity.count(const_cast<void *>(ptr)) > 0) {
        pool.no_keep.insert(ptr);
    }
#else
    GGML_UNUSED(ptr);
#endif
}

size_t common_state_buffer_size(size_t size) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    return common_state_use_huge_pages(size) ? GGML_PAD(size, COMMON_STATE_HUGE_ALIGN) : size;
#else
    return size;
#endif
}

bool common_state_prepare(const std::vector<size_t> & sizes, size_t limit) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    auto & pool = common_state_get_pool();
    std::unique_lock<std::mutex> lock(pool.mutex);
    if (pool.limit == 0) {
        return false; // nothing is kept
    }
    if (pool.part_ptr != nullptr && !pool.fits_any(pool.part_cap, sizes)) {
        free(std::exchange(pool.part_ptr, nullptr)); // for sizes of an earlier call
    }
    if (pool.part_ptr == nullptr) {
        std::vector<bool> used;
        const auto sizes_new = pool.missing(sizes, used);
        size_t n_used = 0;
        for (size_t i = 0; i < used.size(); i++) {
            n_used += used[i] ? pool.free_list[i].second : 0;
        }
        const auto it = std::find_if(sizes_new.begin(), sizes_new.end(), [&](size_t cap) { return n_used <= limit && cap <= limit - n_used; });
        if (it == sizes_new.end()) {
            return false;
        }
        const size_t cap = *it;
        std::vector<std::pair<void *, size_t>> release;
        pool.drop(used, limit - cap, release);
        for (const auto & buf : release) {
            free(buf.first);
        }
        void * ptr = nullptr;
        if (posix_memalign(&ptr, COMMON_STATE_HUGE_ALIGN, cap) != 0) {
            return false;
        }
        pool.part_huge = common_state_advise_huge(cap) && madvise(ptr, cap, MADV_HUGEPAGE) == 0;
        if (!pool.part_huge && common_state_thp_may_wait_unasked()) {
            madvise(ptr, cap, MADV_NOHUGEPAGE);
        }
        pool.part_ptr  = ptr;
        pool.part_cap  = cap;
        pool.part_done = 0;
        pool.part_stall = {};
    }

    char * beg = static_cast<char *>(pool.part_ptr) + pool.part_done;
    const size_t left = pool.part_cap - pool.part_done;
    const size_t n    = std::min(left, size_t(8) << 20);
    const int64_t t0  = common_state_now_us();
    if (pool.part_huge && common_state_thp_defrag_inline()) {
        // false: the rest has small pages now
        pool.part_huge = common_state_still_huge(beg, left) && common_state_fault_huge(beg, left, n, pool.part_cap, pool.part_stall);
    }
    common_state_populate(beg, n);
    for (size_t off = 0; off < n; off += 4096) {
        static_cast<volatile char *>(beg)[off] = 0; // where the kernel does not know the call above
    }
    if (common_state_stall_rule() && common_state_is_slow(common_state_now_us() - t0, n)) {
        common_state_make_room(left - n);
    }
    pool.part_done += n;
    if (pool.part_done == pool.part_cap) {
        void * ptr = std::exchange(pool.part_ptr, nullptr);
        pool.capacity[ptr] = pool.part_cap;
        pool.bytes += pool.part_cap;
        pool.free_list.emplace_back(ptr, pool.part_cap);
        pool.free_bytes += pool.part_cap;
    }
    return true;
#else
    GGML_UNUSED(sizes);
    GGML_UNUSED(limit);
    return false;
#endif
}

size_t common_state_trim(size_t keep, const std::vector<size_t> & sizes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    auto & pool = common_state_get_pool();
    std::vector<std::pair<void *, size_t>> release;
    size_t res = 0;
    {
        std::lock_guard<std::mutex> lock(pool.mutex);
        std::vector<bool> used;
        size_t need = 0;
        for (const size_t cap : pool.missing(sizes, used)) {
            need += cap;
        }
        pool.drop(used, keep - std::min(keep, need), release);
        for (const auto & buf : release) {
            res += buf.second;
        }
        if (pool.part_ptr != nullptr && pool.free_bytes + pool.part_cap > keep && !pool.fits_any(pool.part_cap, sizes)) {
            res += pool.part_done;
            release.emplace_back(std::exchange(pool.part_ptr, nullptr), pool.part_cap);
        }
    }
    for (const auto & buf : release) {
        free(buf.first);
    }
    return res;
#else
    GGML_UNUSED(keep);
    GGML_UNUSED(sizes);
    return 0;
#endif
}

size_t common_prompt_checkpoint::size() const {
    return data_tgt.size() + data_dft.size() + data_spec.size();
}

bool common_prompt_checkpoint::empty() const {
    return data_tgt.empty();
}

void common_prompt_checkpoint::clear() {
    n_tokens = 0;

    pos_min = 0;
    pos_max = 0;

    data_tgt.clear();
    data_dft.clear();
    data_spec.clear();
}

void common_prompt_checkpoint::update_pos(
        int64_t n_tokens,
        llama_pos pos_min,
        llama_pos pos_max) {
    this->n_tokens = n_tokens;
    this->pos_min  = pos_min;
    this->pos_max  = pos_max;
}

void common_prompt_checkpoint::update_tgt(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) {
    if (ctx == nullptr) {
        return;
    }

    const size_t ckpt_size = llama_state_seq_get_size_ext(ctx, seq_id, flags);

    data_tgt.resize(ckpt_size);

    const size_t n = llama_state_seq_get_data_ext(ctx, data_tgt.data(), ckpt_size, seq_id, flags);
    if (n != ckpt_size) {
        GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", ckpt_size, n);
    }
}

void common_prompt_checkpoint::update_dft(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) {
    if (ctx == nullptr) {
        return;
    }

    const size_t ckpt_size = llama_state_seq_get_size_ext(ctx, seq_id, flags);

    data_dft.resize(ckpt_size);

    const size_t n = llama_state_seq_get_data_ext(ctx, data_dft.data(), ckpt_size, seq_id, flags);
    if (n != ckpt_size) {
        GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", ckpt_size, n);
    }
}

bool common_prompt_checkpoint::load_tgt(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) const {
    if (ctx == nullptr) {
        return true;
    }

    if (data_tgt.empty()) {
        return true;
    }

    const size_t n = llama_state_seq_set_data_ext(ctx, data_tgt.data(), data_tgt.size(), seq_id, flags);
    return n == data_tgt.size();
}

bool common_prompt_checkpoint::load_dft(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) const {
    if (ctx == nullptr) {
        return true;
    }

    if (data_dft.empty()) {
        return true;
    }

    const size_t n = llama_state_seq_set_data_ext(ctx, data_dft.data(), data_dft.size(), seq_id, flags);
    return n == data_dft.size();
}

void common_prompt_checkpoint::clear_tgt() {
    data_tgt.clear();
}

void common_prompt_checkpoint::clear_dft() {
    data_dft.clear();
    data_spec.clear();
}
