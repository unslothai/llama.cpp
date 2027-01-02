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
// mailboxes on every wakeup, so a job is never missed). With GGML_CPU_EXPERT_PIN=1 the workers are pinned to one logical CPU of distinct physical
// cores, from the last core down, leaving the first cores to the thread that feeds the device (default 0: no
// pinning).

#include "ggml-cpu-experts.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "quants.h"
#include "vec.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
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
    ggml_vec_dot_rows_t gu_rows = nullptr, d_rows = nullptr; // many rows per call, the same bits as the vec_dot (nullptr: none for the type)
    ggml_from_float_t gu_from = nullptr, d_from = nullptr; // nullptr: the vec_dot type is F32
    size_t  gu_qrow = 0, d_qrow = 0;                       // bytes of a converted input row
    int32_t glu = GGML_GLU_OP_SWIGLU;
};

struct cpx_channel {
    char *  mb        = nullptr;
    size_t  size      = 0;
    int64_t n_embd    = 0;
    int32_t n_ids_max = 0;
    int32_t n_tok_max = 0;
    int64_t seen      = 0; // the last request served (leader only)
    std::vector<cpx_layer> layers;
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
    std::atomic<bool>    drained{false}; // the leader has left the polling loop
    std::atomic<int64_t> t_active{0}; // last job or kick
    int64_t spin_ns  = 0;
    int64_t idle_ns  = 0;
    std::mutex              sleep_mtx;
    std::condition_variable sleep_cv;
    std::atomic<int32_t>    n_sleeping{0};

    // stats
    std::atomic<int64_t> st_jobs{0}, st_pairs{0}, st_t_us{0}, st_wake{0};
};

namespace {

// CPUs to pin the workers to: one logical CPU per physical core from the last core down, within the affinity mask
std::vector<int> cpx_pick_cpus(int n) {
    std::vector<int> res;
#if defined(__linux__)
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

void cpx_pin(int cpu) {
#if defined(__linux__)
    if (cpu < 0) {
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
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
    return true;
}

void cpx_run(ggml_cpu_expert_pool * p, int ith, int64_t gen) {
    cpx_job & j = p->job;
    const cpx_layer & l = *j.l;
    cpx_worker_scratch & ws = p->scratch[ith];
    const int64_t n_ff   = l.n_ff;
    const int64_t n_embd = l.n_embd;

    // each worker takes one contiguous range of the (expert, row) space of each phase: no shared counter, and the
    // weight rows stream in order so the prefetchers stay engaged; the ranges are cut at block boundaries
    const int nth = p->n_threads;
    // A: gate and up rows
    const int32_t a0 = (int32_t) ((int64_t) j.n_units_a*ith/nth), a1 = (int32_t) ((int64_t) j.n_units_a*(ith + 1)/nth);
    for (int32_t un = a0; un < a1; ) {
        const int32_t ie = un/j.blocks_a;
        // the run of blocks of this expert in the range
        const int32_t ue = std::min<int32_t>(a1, (ie + 1)*j.blocks_a);
        const int64_t r0 = (int64_t) (un%j.blocks_a)*CPX_ROWS_A;
        const int64_t r1 = std::min<int64_t>((int64_t) (ue - ie*j.blocks_a)*CPX_ROWS_A, n_ff);
        un = ue;
        const int32_t e  = j.experts[ie];
        const char * gw = l.gate + e*l.gu_nb2;
        const char * uw = l.up   + e*l.gu_nb2;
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
            if (l.gu_rows != nullptr) {
                l.gu_rows((int) n_embd, go + r0, gw + r0*l.gu_nb1, l.gu_nb1, xq, (int) (r1 - r0));
                l.gu_rows((int) n_embd, uo + r0, uw + r0*l.gu_nb1, l.gu_nb1, xq, (int) (r1 - r0));
                continue;
            }
            for (int64_t r = r0; r < r1; ++r) {
                l.gu_dot((int) n_embd, go + r, 0, gw + r*l.gu_nb1, 0, xq, 0, 1);
                l.gu_dot((int) n_embd, uo + r, 0, uw + r*l.gu_nb1, 0, xq, 0, 1);
            }
        }
    }

    // barrier: every gate/up row is done
    p->n_bar.fetch_add(1, std::memory_order_acq_rel);
    while (p->n_bar.load(std::memory_order_acquire) < p->n_threads) {
        cpx_relax();
    }

    // C: GLU and down rows
    const int32_t c0 = (int32_t) ((int64_t) j.n_units_c*ith/nth), c1 = (int32_t) ((int64_t) j.n_units_c*(ith + 1)/nth);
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
                if (l.glu == GGML_GLU_OP_GEGLU) {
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
            if (l.d_rows != nullptr) {
                l.d_rows((int) n_ff, yo + r0, dw + r0*l.d_nb1, l.d_nb1, q, (int) (r1 - r0));
                continue;
            }
            for (int64_t r = r0; r < r1; ++r) {
                l.d_dot((int) n_ff, yo + r, 0, dw + r*l.d_nb1, 0, q, 0, 1);
            }
        }
    }
}

bool cpx_guard_channels() {
    static const bool enabled = cpx_env_i64("GGML_CPU_EXPERT_CHANNEL_GUARD", 1) != 0;
    return enabled;
}

// the last worker to finish a job raises done_seq
void cpx_finish(ggml_cpu_expert_pool * p) {
    // The leader can reuse job for another channel as soon as it sees n_done == n_threads.
    // Save the reply address and sequence before the increment that allows reuse.
    if (cpx_guard_channels()) {
        char * const done = p->job.ch->mb + GGML_CPU_EXPERT_MB_DONE_SEQ;
        const int64_t seq = p->job.seq;
        if (p->n_done.fetch_add(1, std::memory_order_acq_rel) == p->n_threads - 1) {
            cpx_store_release(done, seq);
        }
    } else if (p->n_done.fetch_add(1, std::memory_order_acq_rel) == p->n_threads - 1) {
        cpx_store_release(p->job.ch->mb + GGML_CPU_EXPERT_MB_DONE_SEQ, p->job.seq);
    }
}

void cpx_worker(ggml_cpu_expert_pool * p, int ith, int64_t gen0) {
    if (ith < (int) p->cpus.size()) {
        cpx_pin(p->cpus[ith]);
    }
    // the job counter when the workers were started: a worker that starts late must not take a job published meanwhile as seen
    int64_t gen_seen = gen0;
    int     spins    = 0;
    // Removing an idle channel may stop the team during another channel's job.
    // Keep every participant in the barriers until the leader has finished polling.
    const auto & stop = ith == 0 || !cpx_guard_channels() ? p->stop : p->drained;
    while (!stop.load(std::memory_order_relaxed)) {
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
                if (cpx_prepare(p, ch, req)) {
                    p->job_gen.store(gen_seen + 1, std::memory_order_release);
                    gen_seen++;
                    if (p->n_sleeping.load(std::memory_order_relaxed) > 0) {
                        p->sleep_cv.notify_all();
                    }
                    cpx_run(p, 0, gen_seen);
                    cpx_finish(p);
                    // the next job reuses the shared state: wait until every worker is done with this one
                    while (p->n_done.load(std::memory_order_acquire) < p->n_threads) {
                        cpx_relax();
                    }
                    p->st_pairs.fetch_add((int64_t) p->job.pair_tok.size(), std::memory_order_relaxed);
                } else {
                    static std::atomic<bool> warned{false};
                    if (!warned.exchange(true)) {
                        GGML_LOG_WARN("%s: malformed CPU expert job on channel %d (layer %d), acknowledged without output\n", __func__, ic,
                            *(const volatile int32_t *) (ch.mb + GGML_CPU_EXPERT_MB_LAYER));
                    }
                    cpx_store_release(ch.mb + GGML_CPU_EXPERT_MB_DONE_SEQ, req);
                }
                const int64_t t1 = cpx_now_ns();
                p->st_jobs.fetch_add(1, std::memory_order_relaxed);
                p->st_t_us.fetch_add((t1 - t0)/1000, std::memory_order_relaxed);
                p->t_active.store(t1, std::memory_order_relaxed);
                served = true;
            }
            if (served) {
                spins = 0;
                continue;
            }
        } else {
            const int64_t gen = p->job_gen.load(std::memory_order_acquire);
            if (gen != gen_seen) {
                gen_seen = gen;
                cpx_run(p, ith, gen);
                cpx_finish(p);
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
    if (ith == 0 && cpx_guard_channels()) {
        p->drained.store(true);
        p->sleep_cv.notify_all();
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
    int n = (int) cpx_env_i64("GGML_CPU_EXPERT_THREADS", n_threads > 0 ? n_threads : n_max);
    n = std::max(1, std::min(n, 256));

    ggml_cpu_init();

    ggml_cpu_expert_pool * p = new ggml_cpu_expert_pool();
    p->n_threads = n;
    p->spin_ns   = cpx_env_i64("GGML_CPU_EXPERT_SPIN_US", 20000)*1000;
    p->idle_ns   = 1000000000LL;
    p->t_active  = cpx_now_ns();
    // not pinned by default: a worker pinned to a CPU that other work keeps busy stalls every job (r14.2: 80 -> 7 tok/s), and pinning gains nothing on a quiet host
    if (cpx_env_i64("GGML_CPU_EXPERT_PIN", 0) != 0) {
        p->cpus = cpx_pick_cpus(n);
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
    g_pool = p;
    return p;
}

void cpx_stop_locked(ggml_cpu_expert_pool * p);

void cpx_start_locked(ggml_cpu_expert_pool * p) {
    if (!p->threads.empty()) {
        return;
    }
    // no job is in flight here, the counter is the same for all workers
    const int64_t gen0 = p->job_gen.load(std::memory_order_acquire);
    if (!cpx_guard_channels()) {
        for (int i = 0; i < p->n_threads; ++i) {
            p->threads.emplace_back(cpx_worker, p, i, gen0);
        }
        return;
    }
    // The leader comes last: it hands out jobs for p->n_threads workers as soon as it runs. If the system has no thread left for all of them
    // (a limit of the user or of the container), the pool goes on with as many as it got: the ranges of a job, not its results, depend on the count.
    while (true) {
        try {
            for (int i = p->n_threads - 1; i >= 0; --i) {
                p->threads.emplace_back(cpx_worker, p, i, gen0);
            }
            return;
        } catch (const std::system_error & e) {
            const int n_got = (int) p->threads.size();
            p->drained.store(true); // there is no leader that would let the others go
            cpx_stop_locked(p);
            if (n_got == 0) {
                throw;
            }
            GGML_LOG_WARN("%s: only %d of %d workers can be started (%s), the pool goes on with %d\n", __func__, n_got, p->n_threads, e.what(), n_got);
            p->n_threads = n_got;
        }
    }
}

void cpx_stop_locked(ggml_cpu_expert_pool * p) {
    p->stop.store(true);
    p->sleep_cv.notify_all();
    for (auto & t : p->threads) {
        t.join();
    }
    p->threads.clear();
    p->drained.store(false);
    p->stop.store(false);
}

void cpx_release(ggml_cpu_expert_pool * p) {
    std::lock_guard<std::mutex> lock(g_pool_mtx);
    GGML_ASSERT(p == g_pool && p->refs > 0);
    if (--p->refs > 0) {
        return;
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
        if ((mask & (1u << ic)) || p->channels[ic].mb != nullptr) { // a channel joins the mask with its first kick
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
    const ggml_tensor * gate = in->gate_up ? in->gate_up : in->gate;
    const ggml_tensor * up   = in->gate_up ? in->gate_up : in->up;
    if (down == nullptr || gate == nullptr || up == nullptr) {
        return -1;
    }
    if (in->glu_op != GGML_GLU_OP_SWIGLU && in->glu_op != GGML_GLU_OP_GEGLU) {
        return -1;
    }
    const int64_t n_ff = in->gate_up ? gate->ne[1]/2 : gate->ne[1];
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
    l.gate     = (const char *) gate->data;
    l.up       = (const char *) up->data + (in->gate_up ? n_ff*gate->nb[1] : 0);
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
#if defined(__AVX2__)
    if (cpx_env_i64("GGML_CPU_DOT_ROWS", 1) != 0) {
        l.gu_rows = ggml_cpu_vec_dot_rows(gate->type, ch.n_embd);
        l.d_rows  = ggml_cpu_vec_dot_rows(down->type, n_ff);
    }
#endif
    l.gu_from  = tg->vec_dot_type == GGML_TYPE_F32 ? nullptr : tgq->from_float;
    l.d_from   = td->vec_dot_type == GGML_TYPE_F32 ? nullptr : tdq->from_float;
    l.gu_qrow  = ggml_row_size(tg->vec_dot_type, ch.n_embd);
    l.d_qrow   = ggml_row_size(td->vec_dot_type, n_ff);
    l.glu      = in->glu_op;
    cpx_resize_locked(p, (size_t) n_ff, (size_t) ch.n_ids_max*ch.n_tok_max, std::max(l.gu_qrow, l.d_qrow), ch.n_tok_max);
    // the leader reads the layers of a live channel
    const bool running = !p->threads.empty() && (p->ch_mask.load() & (1u << channel));
    if (running) {
        cpx_stop_locked(p);
    }
    ch.layers.push_back(l);
    if (running) {
        cpx_start_locked(p);
    }
    return (int32_t) ch.layers.size() - 1;
}

// the channel goes live with its first kick: the workers start then, after the layers are known
void cpx_kick(ggml_cpu_expert_pool * p) {
    p->t_active.store(cpx_now_ns(), std::memory_order_relaxed);
    if (!cpx_guard_channels() && p->threads.empty()) {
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
    // Check the thread vector under the same lock as channel registration and removal.
    // The workers start with a fresh time of activity: after a long pause they would go to sleep before their first look at the mailbox.
    if (cpx_guard_channels() && p->threads.empty()) {
        p->t_active.store(cpx_now_ns(), std::memory_order_relaxed);
        cpx_start_locked(p);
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

extern "C" const ggml_cpu_expert_pool_i * ggml_cpu_expert_pool_api(int32_t version) {
    return version == GGML_CPU_EXPERT_POOL_VERSION ? &g_api : nullptr;
}
