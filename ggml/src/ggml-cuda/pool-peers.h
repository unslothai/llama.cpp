// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// GGML_CUDA_POOL_CROSS_FLUSH=1: when a pool allocation or a buffer allocation runs out of device memory, the idle
// cached buffers of the legacy pools of the OTHER backend contexts on the same device are freed and the allocation
// is retried once. Several contexts share one device in a server: the text model, its MTP / draft context and the
// mtmd vision encoder each own a context and a legacy pool (HIP builds use the legacy pool, GGML_HIP_NO_VMM). The
// text pool keeps its prompt scratch cached after a long prompt and the vision encoder can then not allocate its
// own scratch, so the first image aborts with a ROCm allocation error in ggml_cuda_pool_leg::alloc.
//
// A peer is flushed only while it is idle: the peer mutex is held by a context for the whole graph compute and the
// flush takes it with try_lock, so a busy context (another thread) is skipped and nothing blocks. The registry mutex
// is held while the peers are visited, a context unregisters itself before anything else is destroyed.
//
// This header has no CUDA dependency so the bookkeeping is tested on the CPU (tests/test-cuda-pool-peers.cpp).

#include <cstddef>
#include <mutex>
#include <vector>

// Peer requirements:
//   bool   peer_try_lock();          true if the context is idle and is now locked
//   void   peer_unlock();
//   size_t peer_flush(int device);   frees the idle cached pool buffers the context holds on device, returns the bytes
//                                    freed (a context of a multi-GPU split owns pools on several devices)
template <typename Peer>
class ggml_cuda_pool_peer_registry {
public:
    struct flush_result {
        size_t freed     = 0; // bytes freed over all flushed peers
        int    n_flushed = 0; // peers that gave memory back
        int    n_busy    = 0; // peers skipped because they were computing
        int    n_peers   = 0; // peers other than self
    };

    void add(Peer * p) {
        std::lock_guard<std::mutex> lock(mtx);
        for (Peer * q : peers) {
            if (q == p) {
                return;
            }
        }
        peers.push_back(p);
    }

    void remove(Peer * p) {
        std::lock_guard<std::mutex> lock(mtx);
        for (size_t i = 0; i < peers.size(); ++i) {
            if (peers[i] == p) {
                peers.erase(peers.begin() + i);
                return;
            }
        }
    }

    size_t size() {
        std::lock_guard<std::mutex> lock(mtx);
        return peers.size();
    }

    // self is skipped (it has flushed its own pool already), nullptr visits every peer; computing is the peer whose
    // graph the calling thread computes (its mutex is held by this thread, try_lock on it would be undefined)
    flush_result flush_others(int device, const Peer * self, const Peer * computing = nullptr) {
        flush_result res;
        std::lock_guard<std::mutex> lock(mtx);
        for (Peer * p : peers) {
            if (p == self || p == computing) {
                continue;
            }
            res.n_peers++;
            if (!p->peer_try_lock()) {
                res.n_busy++;
                continue;
            }
            const size_t freed = p->peer_flush(device);
            p->peer_unlock();
            if (freed > 0) {
                res.freed += freed;
                res.n_flushed++;
            }
        }
        return res;
    }

private:
    std::mutex          mtx;
    std::vector<Peer *> peers;
};
