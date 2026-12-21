// SPDX-License-Identifier: AGPL-3.0-only
// CPU expert pool, see ggml-cpu-experts.h
//
// One leader worker polls the mailboxes. When a device raises req_seq it reads the job, groups the CPU slots by expert and
// publishes the job to the other workers, which spin on a job counter in host memory of their own. All workers then take
// units of work from shared counters:
//   A: (expert, block of 16 gate/up rows): the gate and up dot products of every token routed to the expert
//   barrier
//   C: (expert, block of 32 down rows): the GLU of the expert's rows (each worker computes the GLU and quantizes it for
//      itself, so there is no second barrier) and the down dot products
// The last worker to finish raises done_seq. Each output value is computed by one worker with the vec_dot of the CPU
// backend, so the result does not depend on the number of workers or on which worker takes which unit.
//
// The workers spin for a while after each job or kick (GGML_CPU_EXPERT_SPIN_US, default 20000), then poll every 50 us,
// and after a second without work wait on a condition variable with a 10 ms timeout (the leader still checks the
// mailboxes on every wakeup, so a job is never missed). The workers are pinned to one logical CPU of distinct physical
// cores, from the last core down, leaving the first cores to the thread that feeds the device (GGML_CPU_EXPERT_PIN=0: no
// pinning). GGML_CPU_EXPERT_PLAN=1 (default off, no explicit count): ggml_cpu_expert_plan_workers() workers on the cores of the
// acquiring thread's package (NUMA node), from its first core up, so that no worker reads the experts across the socket interconnect.

#include "ggml-cpu-experts.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "vec.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <memory>

#if defined(__linux__)
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
static inline void cpx_relax() { _mm_pause(); }
#elif defined(__aarch64__)
static inline void cpx_relax() { __asm__ __volatile__("yield" ::: "memory"); }
#else
static inline void cpx_relax() {}
#endif

// int64 sequence words in the shared mailbox (written / polled by the CUDA side too): release store / acquire load.
// GCC and clang use the __atomic builtins; MSVC has none, so it pairs a fence with an aligned volatile 64-bit access
// (single-copy atomic on x64 and ARM64).
static inline int64_t cpx_load_acquire(const char * at) {
#if defined(_MSC_VER) && !defined(__clang__)
    const int64_t v = *(const volatile int64_t *) at;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
#else
    return __atomic_load_n((const int64_t *) at, __ATOMIC_ACQUIRE);
#endif
}

static inline void cpx_store_release(char * at, int64_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile int64_t *) at = v;
#else
    __atomic_store_n((int64_t *) at, v, __ATOMIC_RELEASE);
#endif
}

namespace {

constexpr int CPX_MAX_CHANNELS = 8;
constexpr int CPX_ROWS_A       = 4; // gate/up rows per block: the granularity of the split between workers
constexpr int CPX_ROWS_C       = 4; // down rows per block

int64_t cpx_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int64_t cpx_env_i64(const char * name, int64_t def) {
    const char * e = getenv(name);
    return e != nullptr && *e != '\0' ? atoll(e) : def;
}

struct cpx_layer {
    const char * gate = nullptr; // expert e, row r: gate + e*gu_nb2 + r*gu_nb1
    const char * up   = nullptr;
    const char * down = nullptr;
    size_t  gu_nb1 = 0, gu_nb2 = 0;
    size_t  d_nb1  = 0, d_nb2  = 0;
    int64_t n_embd = 0, n_ff = 0, n_expert = 0;
    ggml_vec_dot_t    gu_dot  = nullptr, d_dot  = nullptr;
    ggml_from_float_t gu_from = nullptr, d_from = nullptr; // nullptr: the vec_dot type is F32
    size_t  gu_qrow = 0, d_qrow = 0;                       // bytes of a converted input row
    int32_t glu = GGML_GLU_OP_SWIGLU;
    float   act_limit = 0.0f;
};

struct cpx_channel {
    char *  mb        = nullptr;
    size_t  size      = 0;
    int64_t n_embd    = 0;
    int32_t n_ids_max = 0;
    int32_t n_tok_max = 0;
    int64_t seen      = 0; // the last request served (leader only)
    std::vector<cpx_layer> layers;
    std::vector<std::vector<int32_t>> last_experts; // GGML_CPU_EXPERT_NEXTPF: the experts of the last job of each layer (leader only)
};

// the job being served, written by the leader before it publishes the job
struct cpx_job {
    const cpx_channel * ch = nullptr;
    const cpx_layer   * l  = nullptr;
    int64_t seq      = 0;
    int32_t n_tokens = 0;
    int32_t n_ids    = 0;
    const float * x  = nullptr; // [n_embd, n_tokens]
    float       * y  = nullptr; // [n_embd, n_ids, n_tokens]
    // CPU slots grouped by expert: expert j has the pairs [pair_beg[j], pair_beg[j + 1])
    std::vector<int32_t> experts;  // [m]
    std::vector<int32_t> pair_beg; // [m + 1]
    std::vector<int32_t> pair_tok; // [n_pairs]
    std::vector<int32_t> pair_out; // [n_pairs] index of the output row (t*n_ids + k)
    int32_t n_units_a = 0, n_units_c = 0;
    int32_t blocks_a = 0, blocks_c = 0; // per expert
    int32_t chunk_a = 1, chunk_c = 1;   // claim mode: units per claimed chunk
    // GGML_CPU_EXPERT_NEXTPF: the layer to prefetch after this job and its experts (empty: none)
    const cpx_layer * pf_l = nullptr;
    std::vector<int32_t> pf_experts;
};

struct cpx_worker_scratch {
    std::vector<char>    qx;      // [n_tok_max] converted inputs
    std::vector<int64_t> qx_seq;  // job of each converted input
    std::vector<float>   act;     // [n_ff]
    std::vector<char>    qact;    // [n_pairs_max] converted GLU outputs
    std::vector<int64_t> qact_seq;
};

} // namespace

struct ggml_cpu_expert_pool {
    int32_t n_threads = 0;
    std::vector<int> cpus; // pinned CPU of each worker, -1: not pinned
    std::vector<std::thread> threads;
    std::vector<cpx_worker_scratch> scratch;

    std::mutex mtx; // channels, refcount
    int32_t refs = 0;
    cpx_channel channels[CPX_MAX_CHANNELS];
    std::atomic<uint32_t> ch_mask{0}; // channels in use

    // job publication
    cpx_job job;
    alignas(64) std::atomic<int64_t> job_gen{0};
    alignas(64) std::atomic<int32_t> n_bar{0};
    alignas(64) std::atomic<int32_t> n_done{0};
    std::vector<float> g; // [n_pairs_max, n_ff_max] gate outputs
    std::vector<float> u; // up outputs
    size_t n_ff_max    = 0;
    size_t n_pairs_max = 0;
    size_t qrow_max    = 0;

    // waiting
    std::atomic<bool>    stop{false};
    std::atomic<int64_t> t_active{0}; // last job or kick
    int64_t spin_ns  = 0;
    int64_t idle_ns  = 0;
    size_t  pf_ahead = 0; // GGML_CPU_EXPERT_PREFETCH: bytes requested ahead of each gate/up stream, 0 = off
    size_t  pf_down  = 0; // and of the down range before the barrier
    std::mutex              sleep_mtx;
    std::condition_variable sleep_cv;
    std::atomic<int32_t>    n_sleeping{0};

    // GGML_CPU_EXPERT_CLAIM=1 (default off, on with LLAMA_MOE_CPU_MISS): the workers claim chunks of each phase from shared counters
    // instead of a static range each, a C chunk waits only for the gate/up rows of its own expert, and done_seq is raised by the
    // worker that completes the last chunk; a worker that is late or descheduled therefore delays only the chunk it holds
    bool claim = false;
    int32_t claim_tasks = 3; // chunks per phase = claim_tasks*(n_threads + 1), as Strata
    alignas(64) std::atomic<int32_t> next_a{0};
    alignas(64) std::atomic<int32_t> next_c{0};
    alignas(64) std::atomic<int32_t> done_c{0};
    alignas(64) std::atomic<int32_t> n_in{0};   // workers but the leader inside a job (the leader rewrites the job when it is 0)
    std::unique_ptr<std::atomic<int32_t>[]> a_done; // [n_pairs_max]: gate/up blocks done per expert of the job
    size_t a_done_n = 0;
    // GGML_CPU_EXPERT_NEXTPF=1 (claim mode only, default off): after a job, the workers prefetch the experts that the previous
    // job of the next layer of the channel computed (the previous token's CPU experts there), so that a repeat finds them in cache
    bool nextpf = false;
    std::atomic<int64_t> st_pf{0}, st_pf_hit{0};

    // stats
    std::atomic<int64_t> st_jobs{0}, st_pairs{0}, st_t_us{0}, st_wake{0};
};

namespace {

#if defined(_WIN32)
// the first logical CPU of each physical core, as group*64 + index, in the order Windows lists the cores; n_logical counts them all
std::vector<int> cpx_win_cores(int * n_logical = nullptr) {
    std::vector<int> res;
    int n_log = 0;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) {
        return res;
    }
    std::vector<char> buf(len);
    auto * info = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *) buf.data();
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len)) {
        return res;
    }
    for (DWORD off = 0; off < len; ) {
        auto * e = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *) (buf.data() + off);
        if (e->Relationship == RelationProcessorCore && e->Processor.GroupCount >= 1) {
            const GROUP_AFFINITY & ga = e->Processor.GroupMask[0];
            const unsigned long long m = (unsigned long long) ga.Mask;
            int first = -1;
            for (int b = 0; b < 64; ++b) {
                if (m & (1ull << b)) {
                    n_log++;
                    if (first < 0) {
                        first = b;
                    }
                }
            }
            if (first >= 0) {
                res.push_back((int) ga.Group*64 + first);
            }
        }
        off += e->Size;
        if (e->Size == 0) {
            break;
        }
    }
    if (n_logical != nullptr) {
        *n_logical = n_log;
    }
    return res;
}
#endif

// CPUs to pin the workers to: one logical CPU per physical core from the last core down, within the affinity mask
std::vector<int> cpx_pick_cpus(int n) {
    std::vector<int> res;
#if defined(_WIN32)
    // GGML_CPU_EXPERT_PIN_WIN=0: no pinning on Windows (the pool then runs unpinned, as before)
    if (cpx_env_i64("GGML_CPU_EXPERT_PIN_WIN", 1) != 0) {
        const std::vector<int> cores = cpx_win_cores();
        for (int i = (int) cores.size() - 1; i >= 0 && (int) res.size() < n; --i) {
            res.push_back(cores[i]);
        }
    }
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) {
        return res;
    }
    std::set<std::pair<int, int>> seen_core;
    std::vector<int> firsts;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &set)) {
            continue;
        }
        int core = c, pkg = 0;
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/core_id", c);
        if (FILE * f = fopen(path, "r")) { if (fscanf(f, "%d", &core) != 1) { core = c; } fclose(f); }
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", c);
        if (FILE * f = fopen(path, "r")) { if (fscanf(f, "%d", &pkg) != 1) { pkg = 0; } fclose(f); }
        if (seen_core.insert({pkg, core}).second) {
            firsts.push_back(c);
        }
    }
    for (int i = (int) firsts.size() - 1; i >= 0 && (int) res.size() < n; --i) {
        res.push_back(firsts[i]);
    }
#else
    GGML_UNUSED(n);
#endif
    return res;
}

// usable CPUs: the affinity mask, physical cores, and the cgroup quota (cpu.max) on Linux
void cpx_count_cpus(int & n_logical, int & n_physical, double & quota) {
    n_logical  = (int) std::max(1u, std::thread::hardware_concurrency());
    n_physical = n_logical;
    quota      = 0.0;
#if defined(_WIN32)
    {
        int n_log = 0;
        const std::vector<int> cores = cpx_win_cores(&n_log);
        if (!cores.empty()) {
            n_physical = (int) cores.size();
            n_logical  = std::max(n_log, n_physical);
        }
    }
#endif
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        n_logical = CPU_COUNT(&set);
    }
    n_physical = (int) cpx_pick_cpus(1 << 20).size();
    if (n_physical <= 0) {
        n_physical = n_logical;
    }
    if (FILE * f = fopen("/sys/fs/cgroup/cpu.max", "r")) {
        char q[64] = {0};
        long long period = 0;
        if (fscanf(f, "%63s %lld", q, &period) == 2 && strcmp(q, "max") != 0 && period > 0) {
            quota = atof(q)/(double) period;
        }
        fclose(f);
    }
#endif
}

// GGML_CPU_EXPERT_PLAN=1: the package of each CPU, the NUMA node when sysfs lists one (cpuN/nodeK), else physical_package_id
int cpx_cpu_package(int c) {
#if defined(__linux__)
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d", c);
    if (DIR * d = opendir(path)) {
        int node = -1;
        while (struct dirent * e = readdir(d)) {
            if (strncmp(e->d_name, "node", 4) == 0 && e->d_name[4] >= '0' && e->d_name[4] <= '9') {
                node = atoi(e->d_name + 4);
                break;
            }
        }
        closedir(d);
        if (node >= 0) {
            return node;
        }
    }
    int pkg = 0;
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", c);
    if (FILE * f = fopen(path, "r")) { if (fscanf(f, "%d", &pkg) != 1) { pkg = 0; } fclose(f); }
    return pkg;
#else
    GGML_UNUSED(c);
    return 0;
#endif
}

// GGML_CPU_EXPERT_PLAN=1: one logical CPU per physical core of the package of the calling thread's CPU (fallback: of the first
// allowed CPU), within the affinity mask, in ascending order, without the calling thread's own core. host_cores counts that core too.
std::vector<int> cpx_plan_cpus(int & host_pkg, int & host_cores, int & n_packages) {
    std::vector<int> res;
    host_pkg = -1; host_cores = 0; n_packages = 0;
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) {
        return res;
    }
    const int self = sched_getcpu();
    std::set<int> pkgs;
    std::set<std::pair<int, int>> seen_core; // (package, core)
    std::vector<std::pair<int, int>> firsts; // (cpu, package) of the first logical CPU of each core
    std::vector<int> core_of;
    int self_core = -1, self_pkg = -1, first_pkg = -1;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &set)) {
            continue;
        }
        int core = c;
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/core_id", c);
        if (FILE * f = fopen(path, "r")) { if (fscanf(f, "%d", &core) != 1) { core = c; } fclose(f); }
        const int pkg = cpx_cpu_package(c);
        pkgs.insert(pkg);
        if (first_pkg < 0) {
            first_pkg = pkg;
        }
        if (c == self) {
            self_core = core; self_pkg = pkg;
        }
        if (seen_core.insert({pkg, core}).second) {
            firsts.push_back({c, pkg});
            core_of.push_back(core);
        }
    }
    host_pkg   = self_pkg >= 0 ? self_pkg : first_pkg;
    n_packages = (int) pkgs.size();
    for (size_t i = 0; i < firsts.size(); ++i) {
        if (firsts[i].second != host_pkg) {
            continue;
        }
        host_cores++;
        if (self_pkg >= 0 && core_of[i] == self_core) {
            continue; // the calling thread's core (it feeds the device)
        }
        res.push_back(firsts[i].first);
    }
    if (self_pkg < 0 && !res.empty()) {
        res.erase(res.begin()); // the calling thread's CPU is unknown: leave the first core of the package to it
    }
#endif
    return res;
}

void cpx_pin(int cpu) {
#if defined(__linux__)
    if (cpu < 0) {
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#elif defined(_WIN32)
    if (cpu < 0) {
        return;
    }
    GROUP_AFFINITY ga;
    memset(&ga, 0, sizeof(ga));
    ga.Group = (WORD) (cpu/64);
    ga.Mask  = (KAFFINITY) 1 << (cpu%64);
    SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
#else
    GGML_UNUSED(cpu);
#endif
}

// back off after the spin window: poll every 50 us, after idle_ns sleep (with a timeout, so the leader rechecks the mailboxes)
void cpx_backoff(ggml_cpu_expert_pool * p, int64_t now) {
    const int64_t quiet = now - p->t_active.load(std::memory_order_relaxed);
    if (quiet < p->idle_ns) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        return;
    }
    std::unique_lock<std::mutex> lock(p->sleep_mtx);
    p->n_sleeping.fetch_add(1);
    p->sleep_cv.wait_for(lock, std::chrono::milliseconds(10));
    p->n_sleeping.fetch_sub(1);
}

// leader: build the job of request seq on channel ch; false if the request is malformed (it is acknowledged with no output)
bool cpx_prepare(ggml_cpu_expert_pool * p, cpx_channel & ch, int64_t seq) {
    cpx_job & j = p->job;
    char * mb = ch.mb;

    const int32_t layer    = *(const volatile int32_t *) (mb + GGML_CPU_EXPERT_MB_LAYER);
    const int32_t n_tokens = *(const volatile int32_t *) (mb + GGML_CPU_EXPERT_MB_N_TOKENS);
    const int32_t n_ids    = *(const volatile int32_t *) (mb + GGML_CPU_EXPERT_MB_N_IDS);
    if (layer < 0 || layer >= (int32_t) ch.layers.size() || n_tokens < 0 || n_tokens > ch.n_tok_max || n_ids < 0 || n_ids > ch.n_ids_max) {
        return false;
    }
    const cpx_layer & l = ch.layers[layer];
    j.ch = &ch;
    j.l  = &l;
    j.seq      = seq;
    j.n_tokens = n_tokens;
    j.n_ids    = n_ids;
    j.x = (const float *) (mb + ggml_cpu_expert_mb_x(ch.n_embd, ch.n_ids_max, ch.n_tok_max));
    j.y = (float *)       (mb + ggml_cpu_expert_mb_y(ch.n_embd, ch.n_ids_max, ch.n_tok_max));
    const int32_t * ids = (const int32_t *) (mb + ggml_cpu_expert_mb_ids(ch.n_embd, ch.n_ids_max, ch.n_tok_max));

    j.experts.clear();
    for (int32_t i = 0; i < n_ids*n_tokens; ++i) {
        const int32_t e = ids[i];
        if (e >= 0 && e < l.n_expert && std::find(j.experts.begin(), j.experts.end(), e) == j.experts.end()) {
            j.experts.push_back(e);
        }
    }
    const int32_t m = (int32_t) j.experts.size();
    j.pair_beg.assign(m + 1, 0);
    j.pair_tok.clear();
    j.pair_out.clear();
    for (int32_t ie = 0; ie < m; ++ie) {
        j.pair_beg[ie] = (int32_t) j.pair_tok.size();
        for (int32_t t = 0; t < n_tokens; ++t) {
            for (int32_t k = 0; k < n_ids; ++k) {
                if (ids[t*n_ids + k] == j.experts[ie]) {
                    j.pair_tok.push_back(t);
                    j.pair_out.push_back(t*n_ids + k);
                }
            }
        }
    }
    j.pair_beg[m] = (int32_t) j.pair_tok.size();
    j.blocks_a  = (int32_t) ((l.n_ff + CPX_ROWS_A - 1)/CPX_ROWS_A);
    j.blocks_c  = (int32_t) ((l.n_embd + CPX_ROWS_C - 1)/CPX_ROWS_C);
    j.n_units_a = m*j.blocks_a;
    j.n_units_c = m*j.blocks_c;

    p->n_bar .store(0, std::memory_order_relaxed);
    p->n_done.store(0, std::memory_order_relaxed);
    if (p->claim) {
        const int32_t n_tasks = std::max(1, p->claim_tasks*(p->n_threads + 1));
        j.chunk_a = std::max<int32_t>(1, (j.n_units_a + n_tasks - 1)/n_tasks);
        j.chunk_c = std::max<int32_t>(1, (j.n_units_c + n_tasks - 1)/n_tasks);
        GGML_ASSERT((size_t) m <= p->a_done_n);
        for (int32_t ie = 0; ie < m; ++ie) {
            p->a_done[ie].store(0, std::memory_order_relaxed);
        }
        p->next_a.store(0, std::memory_order_relaxed);
        p->next_c.store(0, std::memory_order_relaxed);
        p->done_c.store(0, std::memory_order_relaxed);
        j.pf_l = nullptr;
        j.pf_experts.clear();
        if (p->nextpf && (size_t) layer < ch.last_experts.size()) {
            // repeats of the experts prefetched after the previous job of the layer before (the previous token's experts here)
            std::vector<int32_t> & last = ch.last_experts[layer];
            int64_t hit = 0;
            for (int32_t e : j.experts) {
                hit += std::find(last.begin(), last.end(), e) != last.end();
            }
            p->st_pf    .fetch_add((int64_t) last.size(), std::memory_order_relaxed);
            p->st_pf_hit.fetch_add(hit, std::memory_order_relaxed);
            last = j.experts;
            if ((size_t) layer + 1 < ch.layers.size()) {
                j.pf_l       = &ch.layers[layer + 1];
                j.pf_experts = ch.last_experts[layer + 1];
            }
        }
    }
    return true;
}

// GGML_CPU_EXPERT_PREFETCH=1 (default off): software prefetch of the weight rows. A miss is DRAM-cold by definition and each worker
// reads only a few KB per expert, so the hardware prefetchers (which stop at every 4 KB page) never ramp up: the job is latency bound
// at 25-40 GB/s whatever the worker count. Each worker therefore requests its rows ahead of the dot products (PF_AHEAD bytes per
// stream), and the rows of its down range before it waits at the barrier, so that they arrive while the slower workers finish.
// GGML_GLU_OP_SWIGLU_CLAMP (ggml_swiglu_clamp, DeepSeek-V4 / Maple / GLM5-next / HY-V4 experts): the CPU backend's
// ggml_compute_forward_swiglu_clamp_f32 (ops.cpp) element for element, in the same order, so that the results are bit-identical
static void cpx_swiglu_clamp(int64_t n, float * y, const float * g, const float * u, float limit) {
    for (int64_t k = 0; k < n; ++k) {
        const float gate = std::min(g[k], limit);
        const float up   = std::clamp(u[k], -limit, limit);
        y[k]             = gate / (1.f + expf(-gate)) * up;
    }
}

static inline void cpx_prefetch(const char * at, size_t bytes) {
    for (size_t o = 0; o < bytes; o += 64) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
        _mm_prefetch(at + o, _MM_HINT_T1);
#elif defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(at + o, 0, 2);
#endif
    }
}

void cpx_run(ggml_cpu_expert_pool * p, int ith, int64_t gen) {
    cpx_job & j = p->job;
    const cpx_layer & l = *j.l;
    cpx_worker_scratch & ws = p->scratch[ith];
    const int64_t n_ff   = l.n_ff;
    const int64_t n_embd = l.n_embd;
    const bool    gated  = l.gate != nullptr;
    const size_t  pf     = p->pf_ahead;

    // each worker takes one contiguous range of the (expert, row) space of each phase: no shared counter, and the
    // weight rows stream in order so the prefetchers stay engaged; the ranges are cut at block boundaries
    const int nth = p->n_threads;
    // A: gate and up rows (up only for ungated experts)
    const int32_t a0 = (int32_t) ((int64_t) j.n_units_a*ith/nth), a1 = (int32_t) ((int64_t) j.n_units_a*(ith + 1)/nth);
    for (int32_t un = a0; un < a1; ) {
        const int32_t ie = un/j.blocks_a;
        // the run of blocks of this expert in the range
        const int32_t ue = std::min<int32_t>(a1, (ie + 1)*j.blocks_a);
        const int64_t r0 = (int64_t) (un%j.blocks_a)*CPX_ROWS_A;
        const int64_t r1 = std::min<int64_t>((int64_t) (ue - ie*j.blocks_a)*CPX_ROWS_A, n_ff);
        un = ue;
        const int32_t e  = j.experts[ie];
        const char * gw = gated ? l.gate + e*l.gu_nb2 : nullptr;
        const char * uw = l.up + e*l.gu_nb2;
        // rows ahead of the dot products: pf bytes of each stream now, then one row per row computed
        const int64_t pf_rows = pf > 0 ? std::max<int64_t>(1, (int64_t) (pf/l.gu_nb1)) : 0;
        if (pf_rows > 0) {
            const size_t n = (size_t) std::min<int64_t>(pf_rows, r1 - r0)*l.gu_nb1;
            if (gated) {
                cpx_prefetch(gw + r0*l.gu_nb1, n);
            }
            cpx_prefetch(uw + r0*l.gu_nb1, n);
        }
        for (int32_t ip = j.pair_beg[ie]; ip < j.pair_beg[ie + 1]; ++ip) {
            const int32_t t = j.pair_tok[ip];
            const void * xq = j.x + t*n_embd;
            if (l.gu_from != nullptr) {
                char * q = ws.qx.data() + (size_t) t*p->qrow_max;
                if (ws.qx_seq[t] != gen) {
                    l.gu_from(j.x + t*n_embd, q, n_embd);
                    ws.qx_seq[t] = gen;
                }
                xq = q;
            }
            float * go = p->g.data() + (size_t) ip*p->n_ff_max;
            float * uo = p->u.data() + (size_t) ip*p->n_ff_max;
            const bool first = ip == j.pair_beg[ie];
            for (int64_t r = r0; r < r1; ++r) {
                if (first && pf_rows > 0 && r + pf_rows < r1) {
                    if (gated) {
                        cpx_prefetch(gw + (r + pf_rows)*l.gu_nb1, l.gu_nb1);
                    }
                    cpx_prefetch(uw + (r + pf_rows)*l.gu_nb1, l.gu_nb1);
                }
                if (gated) {
                    l.gu_dot((int) n_embd, go + r, 0, gw + r*l.gu_nb1, 0, xq, 0, 1);
                }
                l.gu_dot((int) n_embd, uo + r, 0, uw + r*l.gu_nb1, 0, xq, 0, 1);
            }
        }
    }

    // C: GLU and down rows
    const int32_t c0 = (int32_t) ((int64_t) j.n_units_c*ith/nth), c1 = (int32_t) ((int64_t) j.n_units_c*(ith + 1)/nth);
    if (pf > 0) {
        // the down rows of this worker's range, requested before the barrier (up to pf_down bytes)
        size_t budget = p->pf_down;
        for (int32_t un = c0; un < c1 && budget > 0; ) {
            const int32_t ie = un/j.blocks_c;
            const int32_t ue = std::min<int32_t>(c1, (ie + 1)*j.blocks_c);
            const int64_t r0 = (int64_t) (un%j.blocks_c)*CPX_ROWS_C;
            const int64_t r1 = std::min<int64_t>((int64_t) (ue - ie*j.blocks_c)*CPX_ROWS_C, n_embd);
            un = ue;
            const size_t n = std::min(budget, (size_t) (r1 - r0)*l.d_nb1);
            cpx_prefetch(l.down + j.experts[ie]*l.d_nb2 + r0*l.d_nb1, n);
            budget -= n;
        }
    }

    // barrier: every gate/up row is done
    p->n_bar.fetch_add(1, std::memory_order_acq_rel);
    while (p->n_bar.load(std::memory_order_acquire) < p->n_threads) {
        cpx_relax();
    }

    for (int32_t un = c0; un < c1; ) {
        const int32_t ie = un/j.blocks_c;
        const int32_t ue = std::min<int32_t>(c1, (ie + 1)*j.blocks_c);
        const int64_t r0 = (int64_t) (un%j.blocks_c)*CPX_ROWS_C;
        const int64_t r1 = std::min<int64_t>((int64_t) (ue - ie*j.blocks_c)*CPX_ROWS_C, n_embd);
        un = ue;
        const int32_t e  = j.experts[ie];
        const char * dw = l.down + e*l.d_nb2;
        for (int32_t ip = j.pair_beg[ie]; ip < j.pair_beg[ie + 1]; ++ip) {
            char * q = ws.qact.data() + (size_t) ip*p->qrow_max;
            if (ws.qact_seq[ip] != gen) {
                const float * go = p->g.data() + (size_t) ip*p->n_ff_max;
                const float * uo = p->u.data() + (size_t) ip*p->n_ff_max;
                float * a = l.d_from != nullptr ? ws.act.data() : (float *) q;
                if (l.glu == GGML_CPU_EXPERT_ACT_RELU_SQR) {
                    // ggml_sqr(ggml_relu(up)), as build_moe_ffn with LLM_FFN_RELU_SQR (and build_relu_clamp's scale, tanh, scale)
                    const float lim = l.act_limit;
                    for (int64_t i = 0; i < n_ff; ++i) {
                        float v = uo[i];
                        if (lim > 0.0f) {
                            v = tanhf(v*(1.0f/lim))*lim;
                        }
                        v = v > 0.0f ? v : 0.0f;
                        a[i] = v*v;
                    }
                } else if (l.glu == GGML_GLU_OP_SWIGLU_CLAMP) {
                    cpx_swiglu_clamp(n_ff, a, go, uo, l.act_limit);
                } else if (l.glu == GGML_GLU_OP_GEGLU) {
                    ggml_vec_geglu_f32((int) n_ff, a, go, uo);
                } else {
                    ggml_vec_swiglu_f32((int) n_ff, a, go, uo);
                }
                if (l.d_from != nullptr) {
                    l.d_from(a, q, n_ff);
                }
                ws.qact_seq[ip] = gen;
            }
            float * yo = j.y + (size_t) j.pair_out[ip]*n_embd;
            for (int64_t r = r0; r < r1; ++r) {
                l.d_dot((int) n_ff, yo + r, 0, dw + r*l.d_nb1, 0, q, 0, 1);
            }
        }
    }
}

// the last worker to finish a job raises done_seq
void cpx_finish(ggml_cpu_expert_pool * p) {
    if (p->n_done.fetch_add(1, std::memory_order_acq_rel) == p->n_threads - 1) {
        cpx_store_release(p->job.ch->mb + GGML_CPU_EXPERT_MB_DONE_SEQ, p->job.seq);
    }
}

// claim mode: the gate/up rows [r0, r1) of expert ie for every token routed to it
static void cpx_rows_a(ggml_cpu_expert_pool * p, cpx_worker_scratch & ws, int64_t gen, int32_t ie, int64_t r0, int64_t r1) {
    const cpx_job & j = p->job;
    const cpx_layer & l = *j.l;
    const int64_t n_embd = l.n_embd;
    const bool    gated  = l.gate != nullptr;
    const int32_t e  = j.experts[ie];
    const char * gw = gated ? l.gate + e*l.gu_nb2 : nullptr;
    const char * uw = l.up + e*l.gu_nb2;
    const size_t pf = p->pf_ahead;
    const int64_t pf_rows = pf > 0 ? std::max<int64_t>(1, (int64_t) (pf/l.gu_nb1)) : 0;
    if (pf_rows > 0) {
        const size_t n = (size_t) std::min<int64_t>(pf_rows, r1 - r0)*l.gu_nb1;
        if (gated) {
            cpx_prefetch(gw + r0*l.gu_nb1, n);
        }
        cpx_prefetch(uw + r0*l.gu_nb1, n);
    }
    for (int32_t ip = j.pair_beg[ie]; ip < j.pair_beg[ie + 1]; ++ip) {
        const int32_t t = j.pair_tok[ip];
        const void * xq = j.x + t*n_embd;
        if (l.gu_from != nullptr) {
            char * q = ws.qx.data() + (size_t) t*p->qrow_max;
            if (ws.qx_seq[t] != gen) {
                l.gu_from(j.x + t*n_embd, q, n_embd);
                ws.qx_seq[t] = gen;
            }
            xq = q;
        }
        float * go = p->g.data() + (size_t) ip*p->n_ff_max;
        float * uo = p->u.data() + (size_t) ip*p->n_ff_max;
        const bool first = ip == j.pair_beg[ie];
        for (int64_t r = r0; r < r1; ++r) {
            if (first && pf_rows > 0 && r + pf_rows < r1) {
                if (gated) {
                    cpx_prefetch(gw + (r + pf_rows)*l.gu_nb1, l.gu_nb1);
                }
                cpx_prefetch(uw + (r + pf_rows)*l.gu_nb1, l.gu_nb1);
            }
            if (gated) {
                l.gu_dot((int) n_embd, go + r, 0, gw + r*l.gu_nb1, 0, xq, 0, 1);
            }
            l.gu_dot((int) n_embd, uo + r, 0, uw + r*l.gu_nb1, 0, xq, 0, 1);
        }
    }
}

// claim mode: the GLU of expert ie (once per worker and job) and its down rows [r0, r1) for every token routed to it
static void cpx_rows_c(ggml_cpu_expert_pool * p, cpx_worker_scratch & ws, int64_t gen, int32_t ie, int64_t r0, int64_t r1) {
    const cpx_job & j = p->job;
    const cpx_layer & l = *j.l;
    const int64_t n_ff   = l.n_ff;
    const int64_t n_embd = l.n_embd;
    const int32_t e  = j.experts[ie];
    const char * dw = l.down + e*l.d_nb2;
    for (int32_t ip = j.pair_beg[ie]; ip < j.pair_beg[ie + 1]; ++ip) {
        char * q = ws.qact.data() + (size_t) ip*p->qrow_max;
        if (ws.qact_seq[ip] != gen) {
            const float * go = p->g.data() + (size_t) ip*p->n_ff_max;
            const float * uo = p->u.data() + (size_t) ip*p->n_ff_max;
            float * a = l.d_from != nullptr ? ws.act.data() : (float *) q;
            if (l.glu == GGML_CPU_EXPERT_ACT_RELU_SQR) {
                const float lim = l.act_limit;
                for (int64_t i = 0; i < n_ff; ++i) {
                    float v = uo[i];
                    if (lim > 0.0f) {
                        v = tanhf(v*(1.0f/lim))*lim;
                    }
                    v = v > 0.0f ? v : 0.0f;
                    a[i] = v*v;
                }
            } else if (l.glu == GGML_GLU_OP_SWIGLU_CLAMP) {
                cpx_swiglu_clamp(n_ff, a, go, uo, l.act_limit);
            } else if (l.glu == GGML_GLU_OP_GEGLU) {
                ggml_vec_geglu_f32((int) n_ff, a, go, uo);
            } else {
                ggml_vec_swiglu_f32((int) n_ff, a, go, uo);
            }
            if (l.d_from != nullptr) {
                l.d_from(a, q, n_ff);
            }
            ws.qact_seq[ip] = gen;
        }
        float * yo = j.y + (size_t) j.pair_out[ip]*n_embd;
        for (int64_t r = r0; r < r1; ++r) {
            l.d_dot((int) n_ff, yo + r, 0, dw + r*l.d_nb1, 0, q, 0, 1);
        }
    }
}

// GGML_CPU_EXPERT_CLAIM=1: claim chunks of units from the shared counters. Every output value is still computed by one worker with the
// vec_dot of the CPU backend in the same order, so the result is the same as with the static split (bit-identical).
void cpx_run_claim(ggml_cpu_expert_pool * p, int ith, int64_t gen) {
    const cpx_job & j = p->job;
    cpx_worker_scratch & ws = p->scratch[ith];
    const int64_t n_ff   = j.l->n_ff;
    const int64_t n_embd = j.l->n_embd;
    // A: gate and up rows; a chunk may span experts
    for (;;) {
        const int32_t u0 = p->next_a.fetch_add(j.chunk_a, std::memory_order_relaxed);
        if (u0 >= j.n_units_a) {
            break;
        }
        const int32_t u1 = std::min<int32_t>(u0 + j.chunk_a, j.n_units_a);
        for (int32_t un = u0; un < u1; ) {
            const int32_t ie = un/j.blocks_a;
            const int32_t ue = std::min<int32_t>(u1, (ie + 1)*j.blocks_a);
            const int64_t r0 = (int64_t) (un%j.blocks_a)*CPX_ROWS_A;
            const int64_t r1 = std::min<int64_t>((int64_t) (ue - ie*j.blocks_a)*CPX_ROWS_A, n_ff);
            cpx_rows_a(p, ws, gen, ie, r0, r1);
            p->a_done[ie].fetch_add(ue - un, std::memory_order_release);
            un = ue;
        }
    }
    // C: GLU and down rows; a chunk of an expert waits only for the gate/up rows of that expert
    for (;;) {
        const int32_t u0 = p->next_c.fetch_add(j.chunk_c, std::memory_order_relaxed);
        if (u0 >= j.n_units_c) {
            break;
        }
        const int32_t u1 = std::min<int32_t>(u0 + j.chunk_c, j.n_units_c);
        for (int32_t un = u0; un < u1; ) {
            const int32_t ie = un/j.blocks_c;
            const int32_t ue = std::min<int32_t>(u1, (ie + 1)*j.blocks_c);
            const int64_t r0 = (int64_t) (un%j.blocks_c)*CPX_ROWS_C;
            const int64_t r1 = std::min<int64_t>((int64_t) (ue - ie*j.blocks_c)*CPX_ROWS_C, n_embd);
            while (p->a_done[ie].load(std::memory_order_acquire) < j.blocks_a) {
                cpx_relax();
            }
            cpx_rows_c(p, ws, gen, ie, r0, r1);
            un = ue;
        }
        // the worker that completes the last chunk raises done_seq
        if (p->done_c.fetch_add(u1 - u0, std::memory_order_acq_rel) + (u1 - u0) == j.n_units_c) {
            cpx_store_release(j.ch->mb + GGML_CPU_EXPERT_MB_DONE_SEQ, j.seq);
        }
    }
}

// GGML_CPU_EXPERT_NEXTPF: once the job is complete, this worker's slice of the experts to prefetch (into the outer caches)
void cpx_prefetch_next(ggml_cpu_expert_pool * p, int ith) {
    const cpx_job & j = p->job;
    if (j.pf_l == nullptr || j.pf_experts.empty()) {
        return;
    }
    while (p->done_c.load(std::memory_order_acquire) < j.n_units_c) {
        cpx_relax();
    }
    const cpx_layer & l = *j.pf_l;
    const int nth = p->n_threads;
    auto slice = [&](const char * base, size_t bytes) {
        const size_t b0 = (bytes*ith/nth) & ~(size_t) 63, b1 = (bytes*(ith + 1)/nth) & ~(size_t) 63;
        for (size_t o = b0; o < b1; o += 64) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
            _mm_prefetch(base + o, _MM_HINT_T2);
#elif defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(base + o, 0, 1);
#endif
        }
    };
    for (int32_t e : j.pf_experts) {
        if (e < 0 || e >= l.n_expert) {
            continue;
        }
        if (l.gate != nullptr) {
            slice(l.gate + e*l.gu_nb2, (size_t) l.n_ff*l.gu_nb1);
        }
        slice(l.up + e*l.gu_nb2, (size_t) l.n_ff*l.gu_nb1);
        slice(l.down + e*l.d_nb2, (size_t) l.n_embd*l.d_nb1);
    }
}

// claim mode: the time of the last job or kick also tells the CPU backend that the workers are spinning (GGML_CPU_EXPERT_OWN_CORES)
std::atomic<int64_t> g_hot_until{0};
std::atomic<int32_t> g_free_cores{0};

void cpx_mark_active(ggml_cpu_expert_pool * p, int64_t t) {
    p->t_active.store(t, std::memory_order_relaxed);
    if (g_free_cores.load(std::memory_order_relaxed) > 0) {
        g_hot_until.store(t + p->spin_ns, std::memory_order_relaxed);
    }
}

void cpx_worker(ggml_cpu_expert_pool * p, int ith, int64_t gen0) {
    if (ith < (int) p->cpus.size()) {
        cpx_pin(p->cpus[ith]);
    }
    // the job counter when the workers were started: a worker that starts late must not take a job published meanwhile as seen
    int64_t gen_seen = gen0;
    int     spins    = 0;
    while (!p->stop.load(std::memory_order_relaxed)) {
        if (ith == 0) {
            // the leader polls the mailboxes
            bool served = false;
            const uint32_t mask = p->ch_mask.load(std::memory_order_acquire);
            for (int ic = 0; ic < CPX_MAX_CHANNELS; ++ic) {
                if (!(mask & (1u << ic))) {
                    continue;
                }
                cpx_channel & ch = p->channels[ic];
                const int64_t req = cpx_load_acquire(ch.mb + GGML_CPU_EXPERT_MB_REQ_SEQ);
                if (req == ch.seen) {
                    continue;
                }
                const int64_t t0 = cpx_now_ns();
                if (t0 - p->t_active.load(std::memory_order_relaxed) > p->spin_ns) {
                    p->st_wake.fetch_add(1, std::memory_order_relaxed);
                }
                ch.seen = req;
                if (p->claim) {
                    // claim mode: mark the job state busy (a negative counter), then wait until no worker is inside the previous job.
                    // A worker enters by counting itself in n_in and checking the counter again, so it either is seen here or sees the
                    // mark and stays out. Workers that never noticed the previous job (late or descheduled) are not waited for.
                    p->job_gen.store(-(gen_seen + 1), std::memory_order_seq_cst);
                    while (p->n_in.load(std::memory_order_seq_cst) != 0) {
                        cpx_relax();
                    }
                }
                if (cpx_prepare(p, ch, req)) {
                    p->job_gen.store(gen_seen + 1, p->claim ? std::memory_order_seq_cst : std::memory_order_release);
                    gen_seen++;
                    if (p->n_sleeping.load(std::memory_order_relaxed) > 0) {
                        p->sleep_cv.notify_all();
                    }
                    if (p->claim) {
                        cpx_run_claim(p, 0, gen_seen);
                        if (p->job.n_units_c == 0) {
                            cpx_store_release(ch.mb + GGML_CPU_EXPERT_MB_DONE_SEQ, req);
                        }
                        // the job is complete when its last chunk is; the other workers may still be leaving (cpx_prepare waits for them)
                        while (p->done_c.load(std::memory_order_acquire) < p->job.n_units_c) {
                            cpx_relax();
                        }
                    } else {
                        cpx_run(p, 0, gen_seen);
                        cpx_finish(p);
                        // the next job reuses the shared state: wait until every worker is done with this one
                        while (p->n_done.load(std::memory_order_acquire) < p->n_threads) {
                            cpx_relax();
                        }
                    }
                    p->st_pairs.fetch_add((int64_t) p->job.pair_tok.size(), std::memory_order_relaxed);
                } else {
                    static std::atomic<bool> warned{false};
                    if (!warned.exchange(true)) {
                        GGML_LOG_WARN("%s: malformed CPU expert job on channel %d (layer %d), acknowledged without output\n", __func__, ic,
                            *(const volatile int32_t *) (ch.mb + GGML_CPU_EXPERT_MB_LAYER));
                    }
                    cpx_store_release(ch.mb + GGML_CPU_EXPERT_MB_DONE_SEQ, req);
                    if (p->claim) {
                        p->job_gen.store(gen_seen, std::memory_order_seq_cst);
                    }
                }
                const int64_t t1 = cpx_now_ns();
                p->st_jobs.fetch_add(1, std::memory_order_relaxed);
                p->st_t_us.fetch_add((t1 - t0)/1000, std::memory_order_relaxed);
                cpx_mark_active(p, t1);
                if (p->claim && p->nextpf) {
                    cpx_prefetch_next(p, 0);
                }
                served = true;
            }
            if (served) {
                spins = 0;
                continue;
            }
        } else {
            const int64_t gen = p->job_gen.load(std::memory_order_acquire);
            if (gen != gen_seen && (!p->claim || gen > 0)) {
                gen_seen = gen;
                if (p->claim) {
                    p->n_in.fetch_add(1, std::memory_order_seq_cst);
                    if (p->job_gen.load(std::memory_order_seq_cst) == gen) {
                        cpx_run_claim(p, ith, gen);
                        if (p->nextpf) {
                            cpx_prefetch_next(p, ith);
                        }
                    }
                    p->n_in.fetch_sub(1, std::memory_order_seq_cst);
                } else {
                    cpx_run(p, ith, gen);
                    cpx_finish(p);
                }
                spins = 0;
                continue;
            }
        }
        cpx_relax();
        if (++spins >= 1024) {
            spins = 0;
            const int64_t now = cpx_now_ns();
            if (now - p->t_active.load(std::memory_order_relaxed) > p->spin_ns) {
                cpx_backoff(p, now);
            }
        }
    }
}

ggml_cpu_expert_pool * g_pool     = nullptr;
std::mutex             g_pool_mtx;

ggml_cpu_expert_pool * cpx_acquire(int32_t n_threads) {
    std::lock_guard<std::mutex> lock(g_pool_mtx);
    if (g_pool != nullptr) {
        g_pool->refs++;
        return g_pool;
    }
    int n_logical, n_physical;
    double quota;
    cpx_count_cpus(n_logical, n_physical, quota);
    // leave one core (or one CPU of the quota) to the thread that feeds the device
    int n_max = std::max(1, n_physical - 1);
    if (quota > 0.0) {
        n_max = std::min(n_max, std::max(1, (int) quota - 1));
    }
    // GGML_CPU_EXPERT_OWN_CORES=1 (LLAMA_MOE_CPU_MISS) without an explicit count: half the cores. The CPU backend keeps the other half for
    // the graphs it still runs per token (e.g. the MTP layer's experts, which stay on the CPU), measured on a Ryzen 9 5900XT + RTX 5060 Ti:
    // 8 workers 1.02 / 0.99 / 1.08x of P0 (d0 / d16k / chat) against 0.89 / 0.86 / 0.96x for 15 workers with the CPU graphs on 1 thread
    if (n_threads <= 0 && cpx_env_i64("GGML_CPU_EXPERT_OWN_CORES", 0) != 0) {
        n_max = std::max(1, std::min(n_max, n_physical/2));
    }
    int n = (int) cpx_env_i64("GGML_CPU_EXPERT_THREADS", n_threads > 0 ? n_threads : n_max);
    n = std::max(1, std::min(n, 256));

    // GGML_CPU_EXPERT_PLAN=1 (default off) without an explicit count: the workers of ggml_cpu_expert_plan_workers() on the cores of
    // the calling thread's package, from its first core up (ggml-cpu-experts.h); unset: n_max workers on the last cores down
    std::vector<int> plan_cpus;
    const char * env_threads = getenv("GGML_CPU_EXPERT_THREADS");
    if (cpx_env_i64("GGML_CPU_EXPERT_PLAN", 0) != 0 && n_threads <= 0 && (env_threads == nullptr || *env_threads == '\0')) {
        int host_pkg = -1, host_cores = 0, n_packages = 0;
        plan_cpus = cpx_plan_cpus(host_pkg, host_cores, n_packages);
        if (host_cores > 0) {
            n = ggml_cpu_expert_plan_workers(host_cores, quota, GGML_CPU_EXPERT_PLAN_CAP);
            plan_cpus.resize(std::min<size_t>(plan_cpus.size(), (size_t) n));
            GGML_LOG_INFO("%s: plan: %d workers on package %d (%d cores there, %d packages, quota %.1f, cap %d)\n", __func__, n, host_pkg, host_cores,
                n_packages, quota, GGML_CPU_EXPERT_PLAN_CAP);
        } else {
            plan_cpus.clear();
            GGML_LOG_WARN("%s: plan: the CPU topology is not known, GGML_CPU_EXPERT_PLAN is ignored\n", __func__);
        }
    }

    ggml_cpu_init();

    ggml_cpu_expert_pool * p = new ggml_cpu_expert_pool();
    p->n_threads = n;
    p->spin_ns   = cpx_env_i64("GGML_CPU_EXPERT_SPIN_US", 20000)*1000;
    if (cpx_env_i64("GGML_CPU_EXPERT_PREFETCH", 0) != 0) {
        // GGML_CPU_EXPERT_PREFETCH_KB (default 8): the distance ahead per stream; the down range up to 16x that
        const int64_t kb = std::max<int64_t>(1, cpx_env_i64("GGML_CPU_EXPERT_PREFETCH_KB", 8));
        p->pf_ahead = (size_t) kb*1024;
        p->pf_down  = (size_t) kb*1024*16;
        GGML_LOG_INFO("%s: software prefetch of the expert rows: %lld KB ahead per stream, %lld KB of down rows before the barrier\n", __func__,
            (long long) kb, (long long) kb*16);
    }
    p->idle_ns   = 1000000000LL;
    p->t_active  = cpx_now_ns();
    p->claim       = cpx_env_i64("GGML_CPU_EXPERT_CLAIM", 0) != 0;
    p->claim_tasks = (int32_t) std::max<int64_t>(1, cpx_env_i64("GGML_CPU_EXPERT_CLAIM_TASKS", 3));
    p->nextpf      = p->claim && cpx_env_i64("GGML_CPU_EXPERT_NEXTPF", 0) != 0;
    if (p->claim) {
        GGML_LOG_INFO("%s: GGML_CPU_EXPERT_CLAIM=1: %d chunks per phase claimed by the workers, a down chunk waits only for its expert%s\n", __func__,
            p->claim_tasks*(n + 1), p->nextpf ? "; GGML_CPU_EXPERT_NEXTPF=1: the next layer's previous experts are prefetched after each job" : "");
    }
    if (cpx_env_i64("GGML_CPU_EXPERT_PIN", 1) != 0) {
        p->cpus = plan_cpus.empty() ? cpx_pick_cpus(n) : plan_cpus;
        if ((int) p->cpus.size() < n) {
            p->cpus.clear(); // fewer cores than workers: let the OS place them
        }
    }
    p->scratch.resize(n);
    p->refs = 1;
    std::string cpus;
    for (int c : p->cpus) {
        cpus += (cpus.empty() ? "" : ",") + std::to_string(c);
    }
    GGML_LOG_INFO("%s: %d workers (%d logical CPUs, %d cores, quota %.1f), pinned to CPUs %s\n", __func__, n, n_logical, n_physical, quota,
        cpus.empty() ? "none" : cpus.c_str());
    // GGML_CPU_EXPERT_OWN_CORES=1 (default off, on with LLAMA_MOE_CPU_MISS): while the workers spin (within the spin window of a job or
    // kick), the CPU backend computes its graphs with at most the cores the workers leave free. Its threads would otherwise share the
    // workers' cores, and an OpenMP team keeps spinning there after each graph (the wait policy cannot be changed once the runtime is
    // loaded), which stretches every job of the next GPU graph.
    if (cpx_env_i64("GGML_CPU_EXPERT_OWN_CORES", 0) != 0) {
        const int n_free = std::max(1, n_physical - n);
        g_free_cores.store(n_free, std::memory_order_relaxed);
        GGML_LOG_INFO("%s: GGML_CPU_EXPERT_OWN_CORES=1: CPU graphs use at most %d threads while the workers spin\n", __func__, n_free);
    }
    g_pool = p;
    return p;
}

void cpx_start_locked(ggml_cpu_expert_pool * p) {
    if (!p->threads.empty()) {
        return;
    }
    // no job is in flight here, the counter is the same for all workers
    const int64_t gen0 = p->job_gen.load(std::memory_order_acquire);
    p->n_in.store(0, std::memory_order_release);
    for (int i = 0; i < p->n_threads; ++i) {
        p->threads.emplace_back(cpx_worker, p, i, gen0);
    }
}

void cpx_stop_locked(ggml_cpu_expert_pool * p) {
    p->stop.store(true);
    p->sleep_cv.notify_all();
    for (auto & t : p->threads) {
        t.join();
    }
    p->threads.clear();
    p->stop.store(false);
}

void cpx_release(ggml_cpu_expert_pool * p) {
    std::lock_guard<std::mutex> lock(g_pool_mtx);
    GGML_ASSERT(p == g_pool && p->refs > 0);
    if (--p->refs > 0) {
        return;
    }
    g_free_cores.store(0, std::memory_order_relaxed);
    g_hot_until.store(0, std::memory_order_relaxed);
    if (p->nextpf && p->st_pf.load() > 0) {
        GGML_LOG_INFO("%s: GGML_CPU_EXPERT_NEXTPF: %lld experts prefetched, %lld of them computed by the next job of their layer (%.1f%%)\n", __func__,
            (long long) p->st_pf.load(), (long long) p->st_pf_hit.load(), 100.0*p->st_pf_hit.load()/p->st_pf.load());
    }
    cpx_stop_locked(p);
    delete p;
    g_pool = nullptr;
}

// the scratch buffers grow with the channels; the workers are stopped while they change
void cpx_resize_locked(ggml_cpu_expert_pool * p, size_t n_ff, size_t n_pairs, size_t qrow, int32_t n_tok) {
    if (n_ff <= p->n_ff_max && n_pairs <= p->n_pairs_max && qrow <= p->qrow_max && (size_t) n_tok <= p->scratch[0].qx_seq.size()) {
        return;
    }
    const bool running = !p->threads.empty();
    if (running) {
        cpx_stop_locked(p);
    }
    p->n_ff_max    = std::max(p->n_ff_max, n_ff);
    p->n_pairs_max = std::max(p->n_pairs_max, n_pairs);
    p->qrow_max    = std::max(p->qrow_max, (qrow + 63) & ~(size_t) 63);
    p->g.assign(p->n_pairs_max*p->n_ff_max, 0.0f);
    p->u.assign(p->n_pairs_max*p->n_ff_max, 0.0f);
    if (p->a_done_n < p->n_pairs_max) {
        p->a_done.reset(new std::atomic<int32_t>[p->n_pairs_max]);
        p->a_done_n = p->n_pairs_max;
    }
    const size_t n_tok_max = std::max(p->scratch[0].qx_seq.size(), (size_t) n_tok);
    for (auto & ws : p->scratch) {
        ws.qx.assign(n_tok_max*p->qrow_max, 0);
        ws.qx_seq.assign(n_tok_max, -1);
        ws.act.assign(p->n_ff_max, 0.0f);
        ws.qact.assign(p->n_pairs_max*p->qrow_max, 0);
        ws.qact_seq.assign(p->n_pairs_max, -1);
    }
    if (running) {
        cpx_start_locked(p);
    }
}

int32_t cpx_add_channel(ggml_cpu_expert_pool * p, void * mailbox, size_t size, int64_t n_embd, int32_t n_ids_max, int32_t n_tok_max) {
    std::lock_guard<std::mutex> lock(g_pool_mtx);
    if (mailbox == nullptr || n_embd <= 0 || n_ids_max <= 0 || n_tok_max <= 0 || size < ggml_cpu_expert_mb_size(n_embd, n_ids_max, n_tok_max)) {
        return -1;
    }
    const uint32_t mask = p->ch_mask.load();
    for (int ic = 0; ic < CPX_MAX_CHANNELS; ++ic) {
        if (mask & (1u << ic)) {
            continue;
        }
        cpx_channel & ch = p->channels[ic];
        ch = cpx_channel();
        ch.mb        = (char *) mailbox;
        ch.size      = size;
        ch.n_embd    = n_embd;
        ch.n_ids_max = n_ids_max;
        ch.n_tok_max = n_tok_max;
        ch.seen      = cpx_load_acquire(ch.mb + GGML_CPU_EXPERT_MB_REQ_SEQ);
        cpx_resize_locked(p, 0, (size_t) n_ids_max*n_tok_max, 0, n_tok_max);
        return ic;
    }
    return -1;
}

int32_t cpx_add_layer(ggml_cpu_expert_pool * p, int32_t channel, const ggml_cpu_expert_layer * in) {
    std::lock_guard<std::mutex> lock(g_pool_mtx);
    if (channel < 0 || channel >= CPX_MAX_CHANNELS || p->channels[channel].mb == nullptr) {
        return -1;
    }
    cpx_channel & ch = p->channels[channel];
    const ggml_tensor * down = in->down;
    // ungated experts (GGML_CPU_EXPERT_ACT_RELU_SQR): up only; the checks below then compare up with itself
    const bool ungated = in->glu_op == GGML_CPU_EXPERT_ACT_RELU_SQR;
    const ggml_tensor * gate = ungated ? in->up : in->gate_up ? in->gate_up : in->gate;
    const ggml_tensor * up   = ungated ? in->up : in->gate_up ? in->gate_up : in->up;
    if (down == nullptr || gate == nullptr || up == nullptr || (ungated && (in->gate != nullptr || in->gate_up != nullptr))) {
        return -1;
    }
    if (in->glu_op != GGML_GLU_OP_SWIGLU && in->glu_op != GGML_GLU_OP_GEGLU && in->glu_op != GGML_GLU_OP_SWIGLU_CLAMP && !ungated) {
        return -1;
    }
    if (in->glu_op == GGML_GLU_OP_SWIGLU_CLAMP && !(in->act_limit > 0.0f)) {
        return -1;
    }
    const int64_t n_ff = in->gate_up && !ungated ? gate->ne[1]/2 : gate->ne[1];
    if (gate->ne[0] != ch.n_embd || down->ne[1] != ch.n_embd || down->ne[0] != n_ff || gate->ne[2] != down->ne[2] ||
            (!in->gate_up && (up->type != gate->type || up->ne[0] != gate->ne[0] || up->ne[1] != n_ff || up->nb[1] != gate->nb[1] || up->nb[2] != gate->nb[2]))) {
        return -1;
    }
    const ggml_type_traits_cpu * tg = ggml_get_type_traits_cpu(gate->type);
    const ggml_type_traits_cpu * td = ggml_get_type_traits_cpu(down->type);
    if (tg->vec_dot == nullptr || td->vec_dot == nullptr) {
        return -1;
    }
    // the input rows are converted with the from_float of the vec_dot type, as the CPU matmul does
    const ggml_type_traits_cpu * tgq = ggml_get_type_traits_cpu(tg->vec_dot_type);
    const ggml_type_traits_cpu * tdq = ggml_get_type_traits_cpu(td->vec_dot_type);
    if ((tg->vec_dot_type != GGML_TYPE_F32 && tgq->from_float == nullptr) || (td->vec_dot_type != GGML_TYPE_F32 && tdq->from_float == nullptr)) {
        return -1;
    }
    if (ch.n_embd % ggml_blck_size(tg->vec_dot_type) != 0 || n_ff % ggml_blck_size(td->vec_dot_type) != 0 ||
            ch.n_embd % ggml_blck_size(gate->type) != 0 || n_ff % ggml_blck_size(down->type) != 0) {
        return -1;
    }
    cpx_layer l;
    l.gate     = ungated ? nullptr : (const char *) gate->data;
    l.up       = (const char *) up->data + (in->gate_up && !ungated ? n_ff*gate->nb[1] : 0);
    l.down     = (const char *) down->data;
    l.gu_nb1   = gate->nb[1];
    l.gu_nb2   = gate->nb[2];
    l.d_nb1    = down->nb[1];
    l.d_nb2    = down->nb[2];
    l.n_embd   = ch.n_embd;
    l.n_ff     = n_ff;
    l.n_expert = down->ne[2];
    l.gu_dot   = tg->vec_dot;
    l.d_dot    = td->vec_dot;
    l.gu_from  = tg->vec_dot_type == GGML_TYPE_F32 ? nullptr : tgq->from_float;
    l.d_from   = td->vec_dot_type == GGML_TYPE_F32 ? nullptr : tdq->from_float;
    l.gu_qrow  = ggml_row_size(tg->vec_dot_type, ch.n_embd);
    l.d_qrow   = ggml_row_size(td->vec_dot_type, n_ff);
    l.glu      = in->glu_op;
    l.act_limit = ungated || in->glu_op == GGML_GLU_OP_SWIGLU_CLAMP ? in->act_limit : 0.0f;
    cpx_resize_locked(p, (size_t) n_ff, (size_t) ch.n_ids_max*ch.n_tok_max, std::max(l.gu_qrow, l.d_qrow), ch.n_tok_max);
    // the leader reads the layers of a live channel
    const bool running = !p->threads.empty() && (p->ch_mask.load() & (1u << channel));
    if (running) {
        cpx_stop_locked(p);
    }
    ch.layers.push_back(l);
    ch.last_experts.resize(ch.layers.size());
    if (running) {
        cpx_start_locked(p);
    }
    return (int32_t) ch.layers.size() - 1;
}

// the channel goes live with its first kick: the workers start then, after the layers are known
void cpx_kick(ggml_cpu_expert_pool * p) {
    cpx_mark_active(p, cpx_now_ns());
    if (p->threads.empty()) {
        std::lock_guard<std::mutex> lock(g_pool_mtx);
        cpx_start_locked(p);
    }
    if (p->n_sleeping.load(std::memory_order_relaxed) > 0) {
        p->sleep_cv.notify_all();
    }
}

void cpx_remove_channel(ggml_cpu_expert_pool * p, int32_t channel) {
    std::lock_guard<std::mutex> lock(g_pool_mtx);
    if (channel < 0 || channel >= CPX_MAX_CHANNELS) {
        return;
    }
    const bool running = !p->threads.empty();
    if (running) {
        cpx_stop_locked(p);
    }
    p->ch_mask.fetch_and(~(1u << channel));
    p->channels[channel] = cpx_channel();
    if (running && p->ch_mask.load() != 0) {
        cpx_start_locked(p);
    }
}

void cpx_get_stats(ggml_cpu_expert_pool * p, ggml_cpu_expert_pool_stats * st) {
    st->n_jobs    = p->st_jobs.load();
    st->n_experts = p->st_pairs.load();
    st->t_job_us  = p->st_t_us.load();
    st->n_wake    = p->st_wake.load();
    st->n_threads = p->n_threads;
}

// a channel joins the polled set only when its layers are known (on its first kick after add_layer)
void cpx_kick_channels(ggml_cpu_expert_pool * p) {
    std::lock_guard<std::mutex> lock(g_pool_mtx);
    uint32_t mask = 0;
    for (int ic = 0; ic < CPX_MAX_CHANNELS; ++ic) {
        if (p->channels[ic].mb != nullptr) {
            mask |= 1u << ic;
        }
    }
    if (mask != p->ch_mask.load()) {
        const bool running = !p->threads.empty();
        if (running) {
            cpx_stop_locked(p);
        }
        p->ch_mask.store(mask);
        if (running) {
            cpx_start_locked(p);
        }
    }
}

void cpx_kick_all(ggml_cpu_expert_pool * p) {
    cpx_kick_channels(p);
    cpx_kick(p);
}

const ggml_cpu_expert_pool_i g_api = {
    /* .version        = */ GGML_CPU_EXPERT_POOL_VERSION,
    /* .acquire        = */ cpx_acquire,
    /* .release        = */ cpx_release,
    /* .add_channel    = */ cpx_add_channel,
    /* .add_layer      = */ cpx_add_layer,
    /* .remove_channel = */ cpx_remove_channel,
    /* .kick           = */ cpx_kick_all,
    /* .get_stats      = */ cpx_get_stats,
};

} // namespace

extern "C" const ggml_cpu_expert_pool_i * ggml_cpu_expert_pool_api(int32_t version);
extern "C" int ggml_cpu_expert_pool_graph_threads(int n_threads);

// GGML_CPU_EXPERT_OWN_CORES: the threads of a CPU backend graph that starts while the pool's workers spin
extern "C" int ggml_cpu_expert_pool_graph_threads(int n_threads) {
    const int32_t n_free = g_free_cores.load(std::memory_order_relaxed);
    if (n_threads <= 1 || n_free <= 0 || n_threads <= n_free || cpx_now_ns() > g_hot_until.load(std::memory_order_relaxed)) {
        return n_threads;
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: a CPU graph runs with %d threads instead of %d while the expert pool's workers spin\n", __func__, n_free, n_threads);
    }
    return n_free;
}

extern "C" const ggml_cpu_expert_pool_i * ggml_cpu_expert_pool_api(int32_t version) {
    return version == GGML_CPU_EXPERT_POOL_VERSION ? &g_api : nullptr;
}
