// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

// --spec-draft-adaptive: how many tokens a drafter tries next, for each sequence, from the share of its last drafts that the target kept.
//
// A drafted token is one more row for the target to check: that costs about `cost` of a decode of one token (MoE targets read more
// experts for each row), so a long draft pays only while most of it is kept. The kept share p of a place is a decayed mean. The next
// length is the one with the most tokens for the time, (1 + p + ... + p^n) / (1 + cost*n). It changes at most every `dwell` rounds and
// for a modelled gain of 3%: the target keeps one graph for each number of rows, and a number it has not had yet needs a new one.
//
// Prose keeps about 30% of the second drafts, copied text nearly all of the seventh. A reply that starts at the longest draft loses
// more in its first rounds than a short reply can win back, so `start` can be lower.
struct common_draft_length {
    // the variables, by drafter: whole names, so that a program can look for them in the library
    struct names {
        const char * on;      // 0: off although the flag is set
        const char * cost;
        const char * dwell;
        const char * start;   // first length of a request (0 or not set: the default of the drafter)
        const char * lengths; // the lengths to choose from, for example 2,7 (not set: all from 2 to n_max)
    };

    bool    on    = false;
    float   cost  = 0.12f;
    int32_t dwell = 8;
    int32_t start = 0;

    std::vector<int32_t> lengths; // ascending

    struct state {
        float   kept  = 9.0f;  // decayed drafted tokens that were kept: starts as if 9 of 10 were
        float   tried = 10.0f; // decayed places the target looked at
        int32_t n     = 0;     // current length
        int32_t last  = 0;     // tokens drafted in the last round
        int32_t age   = 0;     // rounds since the length changed
    };

    std::vector<state> seqs;

    // n_first: the length a request starts with when nothing else is set
    bool init(bool enabled, const names & env, uint32_t n_seq, int32_t n_min, int32_t n_max, int32_t n_first) {
        const auto get = [](const char * name) {
            const char * s = std::getenv(name);
            return s != nullptr && *s != '\0' ? s : nullptr;
        };

        on = enabled && n_max > 2;
        if (const char * s = get(env.on)) {
            on = on && std::atoi(s) != 0;
        }
        if (const char * s = get(env.cost)) {
            cost = std::max(0.0f, (float) std::atof(s));
        }
        if (const char * s = get(env.dwell)) {
            dwell = std::max(1, std::atoi(s));
        }

        const int32_t n_lo = std::min(n_max, std::max<int32_t>(2, n_min));

        lengths.clear();
        if (const char * s = get(env.lengths)) {
            while (*s != '\0') {
                char * end = nullptr;
                const long n = std::strtol(s, &end, 10);
                if (end == s) {
                    break;
                }
                lengths.push_back((int32_t) std::min<long>(n_max, std::max<long>(std::min(n_max, std::max(1, n_min)), n)));
                s = *end == ',' ? end + 1 : end;
            }
            std::sort(lengths.begin(), lengths.end());
            lengths.erase(std::unique(lengths.begin(), lengths.end()), lengths.end());
        }
        if (lengths.empty()) {
            for (int32_t n = n_lo; n <= n_max; ++n) {
                lengths.push_back(n);
            }
        }

        start = n_first;
        if (const char * s = get(env.start)) {
            start = std::atoi(s) > 0 ? std::atoi(s) : n_first;
        }
        // the nearest length of the list, the shorter one of two
        start = *std::min_element(lengths.begin(), lengths.end(), [this](int32_t a, int32_t b) {
            return std::abs(a - start) < std::abs(b - start);
        });

        seqs.assign(n_seq, {});
        for (uint32_t s = 0; s < n_seq; ++s) {
            reset((int32_t) s);
        }

        return on;
    }

    void reset(int32_t seq) {
        seqs[seq]   = {};
        seqs[seq].n = start;
    }

    int32_t get(int32_t seq) const {
        return seqs[seq].n;
    }

    void drafted(int32_t seq, int32_t n) {
        seqs[seq].last = n;
    }

    static float score(float p, int32_t n, float cost) {
        float e = 1.0f, pk = 1.0f;
        for (int32_t k = 1; k <= n; ++k) {
            pk *= p;
            e  += pk;
        }
        return e / (1.0f + cost * n);
    }

    // the target kept n_kept tokens of the last draft; true: the length changed
    bool accepted(int32_t seq, int32_t n_kept) {
        state & s = seqs[seq];

        const int32_t n_last = s.last;
        s.last = 0;
        if (!on || n_last <= 0) {
            return false;
        }

        // places 1..k were kept, the next one (if there was one) was not
        const int32_t k = std::min(n_kept, n_last);
        const float decay = 0.95f;
        s.kept  = s.kept  * decay + (float) k;
        s.tried = s.tried * decay + (float) (k + (k < n_last ? 1 : 0));

        if (++s.age < dwell) {
            return false;
        }

        const float p = std::min(0.999f, s.kept / std::max(1e-3f, s.tried));

        int32_t best   = s.n;
        float   s_best = score(p, s.n, cost);
        for (const int32_t n : lengths) {
            const float v = score(p, n, cost);
            if (v > s_best) {
                best   = n;
                s_best = v;
            }
        }
        if (best == s.n || s_best <= 1.03f * score(p, s.n, cost)) {
            return false;
        }

        s.n   = best;
        s.age = 0;

        return true;
    }

    std::string describe() const {
        std::string res = "start " + std::to_string(start) + ", lengths";
        for (const int32_t n : lengths) {
            res += " " + std::to_string(n);
        }
        return res + ", cost " + std::to_string(cost).substr(0, 5) + ", dwell " + std::to_string(dwell);
    }
};
