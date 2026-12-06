// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

#pragma once

// picks how the host experts of large ubatches are copied to the device, from the time the first such ubatches take:
//   routed (0): only the experts the ubatch routes to, once its routing is known (upstream's path)
//   whole  (1): every expert of the weight, ahead of the routing on the scheduler copy queue
// which one is faster depends on the platform and the ubatch size (the cost of a copy call and of a sync against the extra bytes), so it is measured per ubatch size
// one warm-up ubatch, then 4 timed ones in the order routed, whole, whole, routed (the order cancels the cost that grows with the KV position)
// the two whole ubatches are timed as one span without a sync between them: the copies of a whole ubatch overlap the end of the one before, which a sync would hide
// whole is kept only if it is at least 3% faster (the span still starts after a sync, which only penalizes whole)
// an undecided size uses routed, and so does a size whose whole span is interrupted max_abort times (e.g. one eligible ubatch per decode call)

#include <cstdint>
#include <map>

struct llama_prefetch_pick {
    static constexpr int    n_warmup = 1;
    static constexpr int    n_probe  = 4;
    static constexpr double margin   = 0.97;
    static constexpr int    max_abort = 3;

    int     forced  = -1; // GGML_SCHED_PREFETCH_EXPERTS: -1 measure, 0 routed, 1 whole
    int64_t recheck = 0;  // GGML_SCHED_PREFETCH_RECHECK: measure again after this many ubatches of a decided size (0: never)

    // what the caller does around one ubatch
    struct step {
        int  mode  = 0;
        bool start = false; // synchronize and start the clock before it
        bool end   = false; // synchronize after it and report() the time since the start
    };

    struct bucket {
        int     n_seen = 0;            // eligible ubatches since the measurement (re)started
        double  t[2]   = { 0.0, 0.0 }; // timed seconds per mode
        int     n[2]   = { 0, 0 };     // timed ubatches per mode
        int     choice = -1;           // -1 undecided
        int64_t since  = 0;            // ubatches since the decision
        int     n_abort = 0;           // interrupted whole spans since the measurement (re)started
    };
    std::map<int64_t, bucket> buckets;

    // mode of a large ubatch that cannot be timed (e.g. partial or with outputs): the decision so far
    int current(int64_t n_ubatch) const {
        if (forced >= 0) {
            return forced;
        }
        auto it = buckets.find(n_ubatch);
        return it != buckets.end() && it->second.choice >= 0 ? it->second.choice : 0;
    }

    // the next eligible ubatch of this size (full, no outputs) follows the previous one directly
    step next(int64_t n_ubatch) {
        step s;
        if (forced >= 0) {
            s.mode = forced;
            return s;
        }
        bucket & b = buckets[n_ubatch];
        if (b.choice >= 0) {
            if (recheck <= 0 || b.since < recheck) {
                b.since++;
                s.mode = b.choice;
                return s;
            }
            restart(b);
        }
        if (b.n_seen < n_warmup) {
            b.n_seen++;
            return s;
        }
        int k = b.n_seen - n_warmup;
        if (k >= n_probe) {
            // a timed ubatch was not reported (e.g. it failed): start the measurement over
            restart(b);
            k = 0;
        }
        b.n_seen++;
        s.mode  = k == 1 || k == 2 ? 1 : 0;
        s.start = k != 2;
        s.end   = k != 1;
        return s;
    }

    // the whole span was interrupted (another ubatch ran between its two ubatches): measure again from the first timed ubatch
    void abort(int64_t n_ubatch) {
        auto it = buckets.find(n_ubatch);
        if (it == buckets.end() || it->second.choice >= 0 || it->second.n_seen <= n_warmup) {
            return;
        }
        bucket & b = it->second;
        const int n_abort = b.n_abort + 1;
        if (n_abort >= max_abort) {
            // the whole span cannot complete for this workload: keep routed instead of probing whole forever
            b.choice = 0;
            b.since  = 0;
            return;
        }
        restart(b);
        b.n_abort = n_abort;
    }

    // time of a timed span of n ubatches in one mode; returns true when this decided the size
    bool report(int64_t n_ubatch, int mode, double seconds, int n) {
        bucket & b = buckets[n_ubatch];
        if (b.choice >= 0 || mode < 0 || mode > 1) {
            return false;
        }
        b.t[mode] += seconds;
        b.n[mode] += n;
        if (b.n[0] < 2 || b.n[1] < 2) {
            return false;
        }
        b.choice = b.t[1]/b.n[1] < margin*b.t[0]/b.n[0] ? 1 : 0;
        b.since  = 0;
        return true;
    }

private:
    static void restart(bucket & b) {
        b = bucket();
        b.n_seen = n_warmup;
    }
};
