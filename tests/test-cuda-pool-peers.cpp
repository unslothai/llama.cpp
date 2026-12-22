// SPDX-License-Identifier: AGPL-3.0-only
// CPU test of the GGML_CUDA_POOL_CROSS_FLUSH bookkeeping (ggml/src/ggml-cuda/pool-peers.h): the peer that ran out of
// memory is skipped, a computing (locked) peer is skipped without blocking, idle peers give back only the bytes they
// hold on the requested device, and a removed peer is never visited.

#include "ggml-cuda/pool-peers.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>

struct mock_peer {
    std::mutex mtx;
    size_t     cached[2] = {0, 0}; // idle cached bytes per device
    int        n_flush   = 0;

    bool peer_try_lock() { return mtx.try_lock(); }
    void peer_unlock()   { mtx.unlock(); }
    size_t peer_flush(int device) {
        n_flush++;
        const size_t freed = cached[device];
        cached[device] = 0;
        return freed;
    }
};

static int n_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); n_fail++; } } while (0)

int main() {
    const size_t MiB = 1024*1024;

    // self skipped, idle peers flushed, per device bytes
    {
        ggml_cuda_pool_peer_registry<mock_peer> reg;
        mock_peer text, mtmd, draft;
        text.cached[0]  = 860*MiB; text.cached[1] = 7*MiB;
        draft.cached[0] = 64*MiB;
        mtmd.cached[0]  = 0;
        reg.add(&text); reg.add(&mtmd); reg.add(&draft);
        reg.add(&text); // idempotent
        CHECK(reg.size() == 3);

        auto r = reg.flush_others(0, &mtmd);
        CHECK(r.freed == 924*MiB);
        CHECK(r.n_flushed == 2);
        CHECK(r.n_peers == 2);
        CHECK(r.n_busy == 0);
        CHECK(mtmd.n_flush == 0);           // the requester flushed its own pool already
        CHECK(text.cached[1] == 7*MiB);     // device 1 untouched
        CHECK(text.cached[0] == 0 && draft.cached[0] == 0);

        // a second flush finds nothing: the caller must not retry the allocation
        r = reg.flush_others(0, &mtmd);
        CHECK(r.freed == 0 && r.n_flushed == 0 && r.n_peers == 2);

        // nullptr self (buffer allocation outside a graph compute) visits every peer
        mtmd.cached[0] = 491*MiB;
        r = reg.flush_others(0, nullptr);
        CHECK(r.freed == 491*MiB && r.n_peers == 3);

        // the peer this thread computes is skipped as well (its mutex is held by this thread)
        text.cached[0] = 9*MiB; mtmd.cached[0] = 3*MiB;
        r = reg.flush_others(0, &mtmd, &text);
        CHECK(r.freed == 0 && r.n_peers == 1 && text.cached[0] == 9*MiB && mtmd.cached[0] == 3*MiB);
        r = reg.flush_others(0, nullptr, &text);
        CHECK(r.freed == 3*MiB && r.n_peers == 2 && text.cached[0] == 9*MiB);

        // removed peers are not visited
        reg.remove(&draft);
        reg.remove(&draft);
        CHECK(reg.size() == 2);
        draft.cached[0] = 5*MiB;
        const int nf = draft.n_flush;
        r = reg.flush_others(0, nullptr);
        CHECK(draft.n_flush == nf && draft.cached[0] == 5*MiB);
    }

    // a peer that computes on another thread holds its mutex: it is skipped and the flush does not block
    {
        ggml_cuda_pool_peer_registry<mock_peer> reg;
        mock_peer text, mtmd;
        text.cached[0] = 300*MiB;
        reg.add(&text); reg.add(&mtmd);

        std::atomic<bool> locked{false};
        std::atomic<bool> release{false};
        std::thread computing([&] {
            std::lock_guard<std::mutex> lock(text.mtx);
            locked = true;
            while (!release) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
        while (!locked) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        const auto t0 = std::chrono::steady_clock::now();
        auto r = reg.flush_others(0, &mtmd);
        const auto dt = std::chrono::steady_clock::now() - t0;
        CHECK(r.n_busy == 1 && r.freed == 0);
        CHECK(text.cached[0] == 300*MiB);
        CHECK(dt < std::chrono::seconds(1));

        release = true;
        computing.join();

        r = reg.flush_others(0, &mtmd);
        CHECK(r.n_busy == 0 && r.freed == 300*MiB);
        CHECK(text.mtx.try_lock()); // the flush unlocked the peer
        text.mtx.unlock();
    }

    // add / remove / flush from several threads (run under TSAN to check the registry locking)
    {
        ggml_cuda_pool_peer_registry<mock_peer> reg;
        mock_peer peers[8];
        std::atomic<bool> stop{false};
        std::thread churn([&] {
            for (int it = 0; it < 2000; ++it) {
                mock_peer & p = peers[it % 8];
                reg.add(&p);
                if (it % 3 == 0) {
                    reg.remove(&p);
                }
            }
            stop = true;
        });
        size_t total = 0;
        while (!stop) {
            total += reg.flush_others(0, &peers[0]).freed;
        }
        churn.join();
        CHECK(total == 0);
        CHECK(reg.size() <= 8);
    }

    if (n_fail == 0) {
        printf("test-cuda-pool-peers: OK\n");
        return 0;
    }
    printf("test-cuda-pool-peers: %d failures\n", n_fail);
    return 1;
}
