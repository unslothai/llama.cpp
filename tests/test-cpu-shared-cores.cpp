// SPDX-License-Identifier: AGPL-3.0-only
// Threads of a CPU graph wait for each other at every node. While other programs use the cores for longer they must sleep there (GGML_CPU_SHARED_CORES), give the
// same results as one thread, and never miss a wake-up: with several numbers of threads, with a pool of their own and without.
// test-cpu-shared-cores 0|1|2: the value of the switch, an own process for each
#include "ggml.h"
#include "ggml-cpu.h"

#undef NDEBUG
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/resource.h>
#endif

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// one thread works for 0.3 ms, the others wait for it
static void one_thread(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    GGML_UNUSED(userdata);
    if (ith == 0) {
        for (const double t = now_ms(); now_ms() - t < 0.3; ) {
        }
        memcpy(dst->data, a->data, ggml_nbytes(dst));
    }
}

static long n_sleeps() {
#if defined(__linux__)
    struct rusage ru;
    return getrusage(RUSAGE_SELF, &ru) == 0 ? ru.ru_nvcsw : 0;
#else
    return 0;
#endif
}

static int n_runnable() {
    int n = 0;
    if (FILE * f = fopen("/proc/loadavg", "r")) {
        if (fscanf(f, "%*s %*s %*s %d", &n) != 1) {
            n = 0;
        }
        fclose(f);
    }
    return n;
}

struct net {
    std::vector<uint8_t> buf = std::vector<uint8_t>(16u << 20);
    ggml_context * ctx;
    ggml_cgraph  * gf;
    ggml_tensor  * out;

    explicit net(bool slow) {
        ctx = ggml_init({ buf.size(), buf.data(), false });
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 3);
        for (int i = 0; i < 64*64; i++) {
            ((float *) w->data)[i] = (float) ((i*7919) % 200 - 100) / 1000.0f;
        }
        for (int i = 0; i < 64*3; i++) {
            ((float *) x->data)[i] = (float) (i % 17) - 8.0f;
        }
        for (int i = 0; i < 40; i++) {
            x = ggml_add(ctx, ggml_mul_mat(ctx, w, x), x);
            if (slow && i % 10 == 0) {
                x = ggml_map_custom1(ctx, x, one_thread, 1, nullptr);
            }
        }
        out = x;
        gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
    }
    ~net() { ggml_free(ctx); }

    std::vector<float> run(int n_threads, ggml_threadpool * pool) {
        ggml_cplan plan = ggml_graph_plan(gf, n_threads, pool);
        std::vector<uint8_t> work(plan.work_size + 1);
        plan.work_data = work.data();
        assert(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS);
        return std::vector<float>((float *) out->data, (float *) out->data + ggml_nelements(out));
    }
};

int main(int argc, char ** argv) {
    const char * mode = argc > 1 ? argv[1] : "1";
#if defined(_WIN32)
    _putenv_s("GGML_CPU_SHARED_CORES", mode);
#else
    setenv("GGML_CPU_SHARED_CORES", mode, 1);
#endif
    net slow(true);
    net fast(false);
    const auto want_slow = slow.run(1, nullptr);
    const auto want_fast = fast.run(1, nullptr);

    const int n_max = 4;
    ggml_threadpool_params params = ggml_threadpool_params_default(n_max);
    ggml_threadpool * pool = ggml_threadpool_new(&params);
    long n = n_sleeps();
    for (int i = 0; i < 20; i++) {
        assert(slow.run(n_max, pool) == want_slow);
    }
    n = n_sleeps() - n;
    printf("switch %s: %ld sleeps in 20 graphs with 4 long waits each\n", mode, n);
#if defined(__linux__)
    if (strcmp(mode, "2") == 0) {
        assert(n >= 20*4); // three threads wait each time
    }
#endif
    for (int i = 0; i < 200; i++) {
        assert(fast.run(1 + i % n_max, pool) == want_fast);
        if (i % 50 == 0) {
            assert(fast.run(1 + i % n_max, nullptr) == want_fast);
        }
    }

    // other programs on every core
    std::atomic<bool> stop{false};
    std::vector<std::thread> others;
    const int n_cores = (int) std::max(1u, std::thread::hardware_concurrency());
    for (int i = 0; i < 2*n_cores; i++) {
        others.emplace_back([&stop] {
            while (!stop) {
            }
        });
    }
    n = n_sleeps();
    int n_graphs = 0;
    int n_run    = 0; // threads that want a core, as the kernel says
    for (const double t = now_ms(); now_ms() - t < 4000; n_graphs++) {
        assert(fast.run(n_max, pool) == want_fast);
        if (n_run == 0 && now_ms() - t > 2000) {
            n_run = n_runnable();
        }
    }
    n = n_sleeps() - n;
    stop = true;
    for (auto & t : others) {
        t.join();
    }
    printf("switch %s, other programs on every core: %d graphs in 4 s, %ld sleeps, %d threads want one of %d cores\n", mode, n_graphs, n, n_run, n_cores);
    if (strcmp(mode, "1") == 0 && n_run > n_cores) { // else the kernel does not say it
        assert(n >= 20);
    }
    ggml_threadpool_free(pool);
    return 0;
}
