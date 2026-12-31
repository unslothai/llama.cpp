// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>

// LLAMA_MOE_PROMPT_PACE: how many bytes of guessed experts go up for a layer before its routing is known, so that the last of them is on the card when
// the routing is. The link takes uploads in their order: what the guess left out, often a few MiB, comes after all of it.
//
// Two things are measured, each where it can be seen: the time from the start of the guess to the routing (every layer, it does not depend on the link)
// and the speed of the link (only when the card waited for the end of the guess). So a change of one of them is not taken for a change of the other:
//   - a slow or shared link: the first late guess shows its speed, the next one fits
//   - the link is free again: after n_hold guesses that were on time and wanted to be larger the next ones try more, in steps that double. So nothing
//     that was learned stays for longer than half of a group, and there is nothing to forget
//   - one long stall of the host: a measurement at most halves the speed
//   - groups of another size (the short end of a prompt): times of their own
// A model or a context has its own object. Nothing here changes what a product reads, only when it is uploaded
struct llama_prompt_pace {
    static constexpr size_t  n_min   = 4u << 20;
    static constexpr size_t  n_first = 40u << 20; // nothing is known: as without this rule
    static constexpr int64_t t_noise = 50;        // us: a wait of the host for something that is there
    static constexpr int     n_hold  = 8;
    static constexpr double  spare   = 1.0/32;    // of a measured speed. What is left out here are down experts, they go up beside the gate and up products

    // first: the first guess, when nothing is known. A large one shows the speed of the link at once, if it is late
    explicit llama_prompt_pace(size_t first = n_first) : first(first) {}

    size_t first;
    double rate = 0.0;  // bytes per us that the link takes, 0: unknown
    double step = 0.25; // how much more after a guess that was on time
    int    hold = 0;    // guesses on time before that

    // the bytes to guess for layer il of a graph with n_tokens tokens, now: us
    size_t start(int il, int64_t n_tokens, size_t cap, int64_t now) {
        key = { il, (int) std::min<int64_t>(64, (std::max<int64_t>(1, n_tokens) + 1023)/1024) };
        t0  = now;
        size = first;
        if (rate > 0.0) {
            const auto it = window.find(key);
            const double t = it != window.end() ? it->second : last_n > 0 ? last_t*key.second/last_n : 0.0;
            if (t > 0.0) {
                size = (size_t) std::min(rate*t, (double) cap);
            }
        }
        size = std::min(cap, std::max(n_min, size));
        return size;
    }

    // routed: when the routing was known. wait: how long the end of the guess came after that. bytes: what went up. more: the list of experts was longer
    void end(int64_t routed, int64_t wait, size_t bytes, bool more, size_t cap) {
        if (t0 < 0) {
            return;
        }
        const double t = (double) std::max<int64_t>(1, routed - t0);
        t0 = -1;
        window[key] = last_t = t;
        last_n = key.second;
        if (bytes == 0) {
            return;
        }
        if (wait > t_noise) {
            const double r = bytes/(t + wait)*(1.0 - spare);
            rate = rate > 0.0 ? std::max(r, rate/2) : r;
            step = 1.0/64;
            hold = n_hold;
        } else {
            rate = std::max(rate, bytes/t);
            if (more && size < cap && --hold < 0) {
                rate *= 1.0 + step;
                step  = std::max(step, std::min(1.0/8, 2*step));
            }
        }
    }

private:
    std::pair<int, int> key = { -1, 0 }; // layer, tokens/1024 of the graph
    int64_t t0     = -1;                 // start of the guess that is not measured yet
    size_t  size   = 0;
    double  last_t = 0.0;
    int     last_n = 0;
    std::map<std::pair<int, int>, double> window; // us from the start of the guess to the routing
};
