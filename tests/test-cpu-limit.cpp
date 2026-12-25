// SPDX-License-Identifier: AGPL-3.0-only
// The CPU limits behind the MoE cache's choice of threads: hardware, affinity and cgroup quota (v1 and v2, nested, containers).
// With arguments "HARDWARE AFFINITY QUOTA" it checks the limits of this process instead ("-" = any), to run it under taskset or a quota.
#include "../src/llama-cpu-limit.h"

#include <cstdio>
#include <cstring>
#include <filesystem>

namespace fs = std::filesystem;

static int n_bad = 0;

static void check(const char * name, int32_t got, int32_t want) {
    printf("%-44s %4d %s\n", name, got, got == want ? "OK" : "FAIL");
    n_bad += got != want;
}

static void put(const fs::path & p, const std::string & text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text;
}

int main(int argc, char ** argv) {
    const llama_cpu_limits here = llama_get_cpu_limits();
    if (argc == 4) {
        const int32_t got[] = { here.hardware, here.affinity, here.quota };
        const char * names[] = { "hardware", "affinity", "quota" };
        for (int i = 0; i < 3; ++i) {
            check(names[i], got[i], strcmp(argv[i + 1], "-") == 0 ? got[i] : atoi(argv[i + 1]));
        }
        printf("usable %d\n", here.usable());
        return n_bad != 0;
    }

    check("smallest: hardware", llama_cpu_limits{ 4, 8, 16 }.usable(), 4);
    check("smallest: affinity", llama_cpu_limits{ 16, 4, 8 }.usable(), 4);
    check("smallest: quota",    llama_cpu_limits{ 16, 8, 4 }.usable(), 4);
    check("no quota",           llama_cpu_limits{ 16, 8, 0 }.usable(), 8);
    check("nothing known",      llama_cpu_limits{ 0, 0, 0 }.usable(), 0);

    const fs::path dir = fs::temp_directory_path() / ("test-cpu-limit-" + std::to_string(std::hash<std::thread::id>()(std::this_thread::get_id())));
    const std::string mi = (dir / "mountinfo").string();
    const std::string cg = (dir / "cgroup").string();
    const auto v2 = [&](const std::string & root) { return "30 24 0:26 " + root + " " + (dir / "v2").string() + " rw - cgroup2 cgroup2 rw\n"; };
    const auto v1 = [&](const std::string & opts) { return "31 24 0:27 / " + (dir / "v1").string() + " rw - cgroup cgroup rw," + opts + "\n"; };

    check("fit: 8 threads, 8 CPUs",   llama_moe_threads_fit(8, 8), 6);
    check("fit: 30 threads, 30 CPUs", llama_moe_threads_fit(30, 30), 28);
    check("fit: 6 threads, 8 CPUs",   llama_moe_threads_fit(6, 8), 6);
    check("fit: 16 threads, 8 CPUs",  llama_moe_threads_fit(16, 8), 16); // too many: not on the path within the graph
    check("fit: 4 threads, 4 CPUs",   llama_moe_threads_fit(4, 4), 4);
    check("fit: 1 thread, 1 CPU",     llama_moe_threads_fit(1, 1), 1);
    check("limited: affinity", llama_moe_cpu_limited(llama_cpu_limits{ 16, 8, 0 }), 1);
    check("limited: quota",    llama_moe_cpu_limited(llama_cpu_limits{ 32, 32, 30 }), 1);
    check("not limited",       llama_moe_cpu_limited(llama_cpu_limits{ 16, 16, 0 }), 0);

    check("no files", llama_cpu_quota(mi, cg), 0);
    put(mi, v2("/"));
    put(cg, "0::/a/b\n");
    put(dir / "v2/a/b/cpu.max", "max 100000\n");
    check("v2 max", llama_cpu_quota(mi, cg), 0);
    put(dir / "v2/a/cpu.max", "650000 100000\n");
    check("v2 quota of the parent, rounded down", llama_cpu_quota(mi, cg), 6);
    put(dir / "v2/a/b/cpu.max", "300000 100000\n");
    check("v2 the tighter of two", llama_cpu_quota(mi, cg), 3);
    put(dir / "v2/a/b/cpu.max", "50000 100000\n");
    check("v2 half a CPU", llama_cpu_quota(mi, cg), 1);
    put(dir / "v2/cpu.max", "2690000 100000\n");
    put(cg, "0::/\n");
    check("v2 container with its own namespace", llama_cpu_quota(mi, cg), 26);
    put(mi, v2("/docker/x"));
    put(cg, "0::/docker/x\n");
    check("v2 mount of a part of the hierarchy", llama_cpu_quota(mi, cg), 26);
    put(cg, "0::/../y\n");
    check("v2 process outside of the mount", llama_cpu_quota(mi, cg), 26);
    put(mi, v1("cpuset") + v1("cpu,cpuacct"));
    put(cg, "5:cpuset:/j\n4:cpu,cpuacct:/j\n");
    put(dir / "v1/j/cpu.cfs_quota_us", "-1\n");
    put(dir / "v1/j/cpu.cfs_period_us", "100000\n");
    check("v1 without a quota", llama_cpu_quota(mi, cg), 0);
    put(dir / "v1/j/cpu.cfs_quota_us", "800000\n");
    check("v1 quota", llama_cpu_quota(mi, cg), 8);
    fs::remove_all(dir);

#if defined(__linux__)
    cpu_set_t old;
    if (here.affinity >= 2 && sched_getaffinity(0, sizeof(old), &old) == 0) {
        cpu_set_t one;
        CPU_ZERO(&one);
        for (int c = 0, n = 0; c < CPU_SETSIZE && n < 2; ++c) {
            if (CPU_ISSET(c, &old)) {
                CPU_SET(c, &one);
                ++n;
            }
        }
        sched_setaffinity(0, sizeof(one), &one);
        check("affinity of two CPUs", llama_get_cpu_limits().affinity, 2);
        sched_setaffinity(0, sizeof(old), &old);
        check("affinity put back", llama_get_cpu_limits().affinity, here.affinity);
    }
#endif
    printf("%s\n", n_bad == 0 ? "all passed" : "FAILED");
    return n_bad != 0;
}
