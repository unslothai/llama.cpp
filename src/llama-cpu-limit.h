// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
// without these windows.h brings in rpcndr.h and its "small" macro, which breaks llama-moe-cache.cpp
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

// the limits on the CPUs that this process can use at the same time, 0 = no limit or not known
struct llama_cpu_limits {
    int32_t hardware = 0; // hardware threads
    int32_t affinity = 0; // affinity mask, which a cpuset narrows too
    int32_t quota    = 0; // cgroup CPU quota, rounded down: more running threads are all stopped for the rest of a period

    int32_t usable() const {
        int32_t res = 0;
        for (const int32_t n : { hardware, affinity, quota }) {
            res = n > 0 && (res == 0 || n < res) ? n : res;
        }
        return res;
    }
};

// the tightest CPU quota from the cgroup of this process up to the root of the mount, for cgroup v2 and v1
// mountinfo and cgroup are the files of /proc/self
inline int32_t llama_cpu_quota(const std::string & mountinfo, const std::string & cgroup) {
    std::vector<std::pair<std::string, std::string>> mounts[2]; // root in the hierarchy, mount point; [0] = v1 with cpu, [1] = v2
    std::string line;
    for (std::ifstream f(mountinfo); std::getline(f, line);) {
        std::istringstream ss(line);
        std::vector<std::string> t;
        for (std::string w; ss >> w;) {
            t.push_back(w);
        }
        const auto sep = std::find(t.begin(), t.end(), "-");
        if (t.size() < 5 || t.end() - sep < 4) {
            continue;
        }
        if (sep[1] == "cgroup2") {
            mounts[1].emplace_back(t[3], t[4]);
        } else if (sep[1] == "cgroup" && ("," + sep[3] + ",").find(",cpu,") != std::string::npos) {
            mounts[0].emplace_back(t[3], t[4]);
        }
    }

    int32_t res = 0;
    for (std::ifstream f(cgroup); std::getline(f, line);) {
        // hierarchy:controllers:path
        const size_t a = line.find(':');
        const size_t b = a == std::string::npos ? a : line.find(':', a + 1);
        if (b == std::string::npos) {
            continue;
        }
        const std::string ctrl = line.substr(a + 1, b - a - 1);
        const bool v2 = ctrl.empty();
        if (!v2 && ("," + ctrl + ",").find(",cpu,") == std::string::npos) {
            continue;
        }
        const std::string full = line.substr(b + 1);
        for (const auto & [root, point] : mounts[v2]) {
            std::string path;
            if (root == "/") {
                path = full == "/" ? "" : full;
            } else if (full.compare(0, root.size(), root) == 0 && (full.size() == root.size() || full[root.size()] == '/')) {
                path = full.substr(root.size());
            } else {
                path = ""; // the process is outside of what is mounted, as in some containers: the mount point is its own cgroup
            }
            while (true) {
                const std::string dir = point + path;
                long long quota  = -1;
                long long period = 0;
                if (v2) {
                    std::string q;
                    std::ifstream fm(dir + "/cpu.max");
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
                    const int32_t n = (int32_t) std::max<long long>(1, quota/period);
                    res = res == 0 ? n : std::min(res, n);
                }
                const size_t p = path.find_last_of('/');
                if (p == std::string::npos) {
                    break;
                }
                path.resize(p);
            }
            break;
        }
    }
    return res;
}

inline llama_cpu_limits llama_get_cpu_limits() {
    llama_cpu_limits res;
    res.hardware = (int32_t) std::thread::hardware_concurrency();
#if defined(_WIN32)
    DWORD_PTR mask = 0;
    DWORD_PTR mask_system = 0;
    if (GetActiveProcessorGroupCount() == 1 && GetProcessAffinityMask(GetCurrentProcess(), &mask, &mask_system)) {
        for (; mask != 0; mask &= mask - 1) {
            res.affinity++;
        }
    }
#elif defined(__linux__)
    // the mask can be larger than cpu_set_t on hosts with many CPUs
    for (int n = 1024; n <= 1024*64; n *= 4) {
        cpu_set_t * set = CPU_ALLOC(n);
        if (set == nullptr) {
            break;
        }
        const size_t size = CPU_ALLOC_SIZE(n);
        CPU_ZERO_S(size, set);
        const bool ok = sched_getaffinity(0, size, set) == 0;
        if (ok) {
            res.affinity = CPU_COUNT_S(size, set);
        }
        CPU_FREE(set);
        if (ok) {
            break;
        }
    }
    res.quota = llama_cpu_quota("/proc/self/mountinfo", "/proc/self/cgroup");
#endif
    return res;
}

// true if the process can use fewer CPUs than the host has; LLAMA_MOE_CPU_LIMIT=0: the MoE cache does not look at that
inline bool llama_moe_cpu_limited(const llama_cpu_limits & l) {
    const char * env = getenv("LLAMA_MOE_CPU_LIMIT");
    return (env == nullptr || atoi(env) != 0) && l.hardware > 0 && l.usable() < l.hardware;
}

// the threads that compute experts for the device when only n_cpus CPUs are usable: the thread that waits for the device spins on one more,
// and one stays free. With all CPUs taken the threads wait for each other's time slices, which was 40 times slower. Up to a quarter of the
// threads is given up; if that is not enough, the count stays and the caller has to leave the experts to the threads of the context
inline int32_t llama_moe_threads_fit(int32_t n_threads, int32_t n_cpus) {
    const int32_t n_fit = n_cpus - 2;
    return n_threads > n_fit && n_fit > 0 && 4*n_fit >= 3*n_threads ? n_fit : n_threads;
}
