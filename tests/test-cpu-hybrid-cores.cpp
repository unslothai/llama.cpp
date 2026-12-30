// SPDX-License-Identifier: AGPL-3.0-only
// The default number of threads on processors with two kinds of cores: every performance core counts once, with or without
// hyper-threading and however the CPUs are numbered. The files of /sys/devices/system/cpu are made up from the layouts below, one is recorded.
#include "common.h"

#include <cstdio>

#if defined(__linux__)
#include <filesystem>
#include <fstream>
#include <map>
#include <unistd.h>

namespace fs = std::filesystem;

struct layout {
    const char * name;
    std::vector<std::vector<int>> performance; // logical CPUs of each core
    std::vector<std::vector<int>> efficiency;
    std::vector<int> allowed;                  // affinity mask, empty: all
    int32_t want;
};

// n cores from CPU first on, each with `threads` logical CPUs: next to each other, or `apart` numbers away
static std::vector<std::vector<int>> cores(int first, int n, int threads = 1, int apart = 0) {
    std::vector<std::vector<int>> res;
    for (int i = 0; i < n; ++i) {
        std::vector<int> c;
        for (int t = 0; t < threads; ++t) {
            c.push_back(apart ? first + i + t * apart : first + i * threads + t);
        }
        res.push_back(c);
    }
    return res;
}

static std::vector<std::vector<int>> join(std::vector<std::vector<int>> a, const std::vector<std::vector<int>> & b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// as the kernel prints it for 64 possible CPUs: two words of 32 bits
static std::string mask(const std::vector<int> & cpus) {
    unsigned w[2] = { 0, 0 };
    for (const int c : cpus) {
        w[c / 32] |= 1u << (c % 32);
    }
    char buf[32];
    snprintf(buf, sizeof(buf), "%08x,%08x\n", w[1], w[0]);
    return buf;
}

int main() {
    const std::vector<layout> layouts = {
        { "Core Ultra 9 285K, P first",         cores(0, 8), cores(8, 16), {}, 8 },
        { "Core Ultra 9 285K, P and E mixed",   join(join(cores(0, 2), cores(10, 4)), cores(22, 2)), join(cores(2, 8), cores(14, 8)), {}, 8 },
        { "Core Ultra 5 245K",                  cores(0, 6), cores(6, 8), {}, 6 },
        { "Core Ultra 7 258V",                  cores(0, 4), cores(4, 4), {}, 4 },
        { "Core i9-12900K",                     cores(0, 8, 2), cores(16, 8), {}, 8 },
        { "Core i9-14900K",                     cores(0, 8, 2), cores(16, 16), {}, 8 },
        { "Core i9-14900K, no hyper-threading", cores(0, 8), cores(8, 16), {}, 8 },
        { "Core i5-13600K, siblings far apart", cores(0, 6, 2, 6), cores(12, 8), {}, 6 },
        { "Core i7-1370P, E first",             cores(8, 6, 2), cores(0, 8), {}, 6 },
        { "one performance core",               cores(0, 1), cores(1, 4), {}, 1 },
        { "taskset -c 0-3,8-11 on a 285K",      cores(0, 8), cores(8, 16), { 0, 1, 2, 3, 8, 9, 10, 11 }, 4 },
        { "taskset to the second threads",      cores(0, 8, 2), cores(16, 8), { 1, 3, 5, 7 }, 4 },
        { "taskset to efficiency cores",        cores(0, 8), cores(8, 16), { 8, 9, 10, 11 }, 0 }, // then the caller counts all cores
        { "VM, 8 CPUs, one thread each",        cores(0, 8), {}, {}, 8 },
        { "VM, 8 CPUs, two threads each",       cores(0, 4, 2), {}, {}, 4 },
        { "Ryzen AI 9 HX 370, Zen 5 and 5c",    cores(0, 12, 2, 12), {}, {}, 12 },
        { "ARM, big and little cores",          cores(0, 8), {}, {}, 8 },
    };

    const fs::path dir = fs::temp_directory_path() / ("test-cpu-hybrid-cores-" + std::to_string(getpid()));
    int n_bad = 0;
    const auto check = [&](const char * name, int32_t got, int32_t want) {
        printf("%-40s %4d %s\n", name, got, got == want ? "OK" : "FAIL");
        n_bad += got != want;
    };

    for (const auto & l : layouts) {
        std::map<int, int> type;
        for (int e = 0; e < 2; ++e) {
            for (const auto & core : e ? l.efficiency : l.performance) {
                for (const int cpu : core) {
                    type[cpu] = e;
                    const fs::path p = dir / ("cpu" + std::to_string(cpu)) / "topology";
                    fs::create_directories(p);
                    std::ofstream(p / "thread_siblings") << mask(core);
                }
            }
        }
        std::vector<int> cpus = l.allowed;
        if (cpus.empty()) {
            for (const auto & t : type) {
                cpus.push_back(t.first);
            }
        }
        check(l.name, common_cpu_count_performance_cores(dir.string(), cpus, [&](int cpu) { return type.at(cpu); }), l.want);
        fs::remove_all(dir);
    }

    // Recorded on a Core Ultra 7 265 (Linux 6.17): masks 00001 to 80000, CPUs 0-7 in cpu_core/cpus, 8-19 in cpu_atom/cpus.
    std::vector<int> cpus;
    for (int cpu = 0; cpu < 20; ++cpu) {
        const fs::path p = dir / ("cpu" + std::to_string(cpu)) / "topology";
        fs::create_directories(p);
        char buf[16];
        snprintf(buf, sizeof(buf), "%05x\n", 1u << cpu);
        std::ofstream(p / "thread_siblings") << buf;
        cpus.push_back(cpu);
    }
    check("Core Ultra 7 265, recorded", common_cpu_count_performance_cores(dir.string(), cpus, [](int cpu) { return (int) (cpu >= 8); }), 8);
    fs::remove_all(dir);

    check("no topology files", common_cpu_count_performance_cores(dir.string(), { 0, 1 }, [](int) { return 0; }), -1);
    const std::string root = "/sys/devices/system/cpu";
    if (fs::exists(root + "/cpu0/topology/thread_siblings")) {
        check("kind of core not known", common_cpu_count_performance_cores(root, { 0 }, [](int) { return -1; }), -1);
        check("CPU 0 of this machine",  common_cpu_count_performance_cores(root, { 0 }, [](int) { return  0; }), 1);
    }
    return n_bad != 0;
}
#else
int main() {
    printf("only on Linux\n");
    return 0;
}
#endif
