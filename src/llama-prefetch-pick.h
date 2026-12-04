// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

#pragma once

// picks how the host experts of large ubatches are copied to the device, from the time the first such ubatches take:
//   routed (0): only the experts the ubatch routes to, once its routing is known (upstream's path)
//   whole  (1): every expert of the weight, ahead of the routing on the scheduler copy queue
// which one is faster depends on the platform and the ubatch size (the cost of a copy call and of a sync against the extra bytes),
// so it is measured: per ubatch size, one warm-up ubatch, then 4 timed ones in the order routed, whole, whole, routed (the order cancels
// the cost that grows with the KV position), and whole is kept only if it is at least 5% faster; an undecided size uses routed

#include <cstdint>
#include <map>

struct llama_prefetch_pick {
    static constexpr int    n_warmup = 1;
    static constexpr int    n_probe  = 4;
    static constexpr double margin   = 0.95;

    int     forced  = -1; // GGML_SCHED_PREFETCH_EXPERTS: -1 measure, 0 routed, 1 whole
    int64_t recheck = 0;  // GGML_SCHED_PREFETCH_RECHECK: measure again after this many ubatches of a decided size (0: never)

    struct bucket {
        int     n_seen = 0;           // eligible ubatches since the measurement (re)started
        double  t[2]   = { 0.0, 0.0 }; // timed seconds per mode
        int     n[2]   = { 0, 0 };
        int     choice = -1;          // -1 undecided
        int64_t since  = 0;           // ubatches since the decision
    };
    std::map<int64_t, bucket> buckets;

    static int probe_mode(int k) {
        return k == 1 || k == 2 ? 1 : 0;
    }

    // mode of a large ubatch that cannot be timed (e.g. partial or with outputs): the decision so far
    int current(int64_t n_ubatch) const {
        if (forced >= 0) {
            return forced;
        }
        auto it = buckets.find(n_ubatch);
        return it != buckets.end() && it->second.choice >= 0 ? it->second.choice : 0;
    }

    // mode of the next eligible ubatch of this size; *timed: report its time with report()
    int next(int64_t n_ubatch, bool * timed) {
        *timed = false;
        if (forced >= 0) {
            return forced;
        }
        bucket & b = buckets[n_ubatch];
        if (b.choice >= 0) {
            if (recheck <= 0 || b.since < recheck) {
                b.since++;
                return b.choice;
            }
            // measure again, without a new warm-up
            b = bucket();
            b.n_seen = n_warmup;
        }
        if (b.n_seen < n_warmup) {
            b.n_seen++;
            return 0;
        }
        int k = b.n_seen - n_warmup;
        if (k >= n_probe) {
            // a timed ubatch was not reported (e.g. it failed): start the measurement over
            b = bucket();
            b.n_seen = n_warmup;
            k = 0;
        }
        b.n_seen++;
        *timed = true;
        return probe_mode(k);
    }

    // time of a timed ubatch; returns true when this decided the size
    bool report(int64_t n_ubatch, int mode, double seconds) {
        bucket & b = buckets[n_ubatch];
        if (b.choice >= 0 || mode < 0 || mode > 1) {
            return false;
        }
        b.t[mode] += seconds;
        b.n[mode]++;
        if (b.n[0] + b.n[1] < n_probe || b.n[0] != b.n[1]) {
            return false;
        }
        b.choice = b.t[1] < margin*b.t[0] ? 1 : 0;
        b.since  = 0;
        return true;
    }
};
