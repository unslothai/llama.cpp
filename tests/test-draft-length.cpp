// SPDX-License-Identifier: AGPL-3.0-only
// --spec-draft-adaptive: the variables, the lengths it gives for prose and for copied text, and the old rule at the defaults.

#include "draft-length.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static int n_fail = 0;

static void check(bool ok, const char * what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    n_fail += !ok;
}

static void set(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static const common_draft_length::names N = { "T_ADAPT", "T_ADAPT_COST", "T_ADAPT_DWELL", "T_ADAPT_START", "T_ADAPT_LENGTHS" };

static common_draft_length make(int32_t n_max, int32_t n_first, int32_t n_min = 0, bool enabled = true) {
    common_draft_length l;
    l.init(enabled, N, 2, n_min, n_max, n_first);
    return l;
}

// the rule as it was in common/speculative.cpp before it moved here
struct old_rule {
    float acc = 9.0f, tried = 10.0f;
    int32_t n = 7, age = 0, n_max = 7, n_min = 0, dwell = 8;
    float cost = 0.12f;

    void accepted(int32_t n_accepted, int32_t n_last) {
        if (n_last <= 0) {
            return;
        }
        const int32_t n_acc = std::min(n_accepted, n_last);
        acc   = acc   * 0.95f + (float) n_acc;
        tried = tried * 0.95f + (float) (n_acc + (n_acc < n_last ? 1 : 0));
        if (++age < dwell) {
            return;
        }
        const float   p      = std::min(0.999f, acc / std::max(1e-3f, tried));
        const int32_t n_lo   = std::min(n_max, std::max<int32_t>(2, n_min));
        int32_t       best   = n;
        float         s_best = common_draft_length::score(p, n, cost);
        for (int32_t k = n_lo; k <= n_max; ++k) {
            const float s = common_draft_length::score(p, k, cost);
            if (s > s_best) {
                best   = k;
                s_best = s;
            }
        }
        if (best != n && s_best > 1.03f * common_draft_length::score(p, n, cost)) {
            n   = best;
            age = 0;
        }
    }
};

static int32_t kept(std::mt19937 & rng, int32_t n, float p) {
    int32_t k = 0;
    while (k < n && std::uniform_real_distribution<float>(0.0f, 1.0f)(rng) < p) {
        k++;
    }
    return k;
}

struct result {
    double mean   = 0.0; // length over all rounds
    double end    = 0.0; // length in the last round
    double change = 0.0; // changes per request
};

// 200 requests of n_round rounds that keep each place with chance p
static result requests(common_draft_length l, float p, int n_round) {
    std::mt19937 rng(7);
    result res;
    const int n_req = 200;
    for (int r = 0; r < n_req; ++r) {
        l.reset(1);
        for (int i = 0; i < n_round; ++i) {
            const int32_t n = l.get(1);
            res.mean += n;
            l.drafted(1, n);
            res.change += l.accepted(1, kept(rng, n, p));
        }
        res.end += l.get(1);
    }
    res.mean /= n_req * n_round;
    res.end /= n_req;
    res.change /= n_req;
    return res;
}

int main() {
    // the variables
    check(!make(7, 7, 0, false).on, "off without the flag");
    check(!make(2, 2).on, "off with 2 drafts at most");
    check(make(7, 7).on && make(7, 7).get(0) == 7 && make(7, 7).get(1) == 7, "a request starts at the drafter's own first length");
    check(make(7, 2).get(0) == 2 && make(1, 2).get(0) == 1, "the first length is at most n_max");
    set("T_ADAPT", "0");
    check(!make(7, 7).on, "0 turns it off");
    set("T_ADAPT", nullptr);
    set("T_ADAPT_START", "3");
    check(make(7, 7).get(0) == 3, "start 3");
    set("T_ADAPT_START", "99");
    check(make(7, 2).get(0) == 7, "a start past n_max is n_max");
    set("T_ADAPT_START", "0");
    check(make(7, 2).get(0) == 2, "start 0 is the default");
    set("T_ADAPT_START", nullptr);
    set("T_ADAPT_LENGTHS", "7,2,99,2");
    check(make(7, 2).lengths == std::vector<int32_t>({ 2, 7 }), "lengths are sorted, cut at n_max and named once");
    check(make(7, 3).get(0) == 2, "a start between two lengths takes the nearest");
    set("T_ADAPT_LENGTHS", "abc");
    check(make(4, 2).lengths == std::vector<int32_t>({ 2, 3, 4 }), "a list that cannot be read: all lengths");
    set("T_ADAPT_LENGTHS", nullptr);
    check(make(5, 2, 4).lengths == std::vector<int32_t>({ 4, 5 }), "no length under n_min");

    // the lengths of the old rule, round by round
    {
        std::mt19937 rng(3);
        bool same = true;
        int  n_change = 0;
        for (const int32_t dwell : { 1, 6, 8 }) {
            for (const char * cost : { "0.12", "0.25", "0.45" }) {
                set("T_ADAPT_COST", cost);
                set("T_ADAPT_DWELL", std::to_string(dwell).c_str());
                auto l = make(7, 7);
                old_rule o;
                o.dwell = dwell;
                o.cost  = (float) std::atof(cost);
                for (int i = 0; i < 4000; ++i) {
                    same = same && l.get(0) == o.n;
                    const int32_t sent = i % 97 == 0 ? 0 : o.n; // now and then nothing is drafted
                    const int32_t k    = kept(rng, o.n, (i / 300) % 2 ? 0.97f : 0.55f);
                    l.drafted(0, sent);
                    n_change += l.accepted(0, k);
                    o.accepted(k, sent);
                }
            }
        }
        set("T_ADAPT_COST", nullptr);
        set("T_ADAPT_DWELL", nullptr);
        check(same && n_change > 100, "the lengths of the rule before it moved (9 settings, 4,000 rounds each)");
    }

    // what it is for: prose stays short, copied text gets long soon
    {
        const result old_prose = requests(make(7, 7), 0.55f, 45);
        check(old_prose.mean > 3.5, "from n_max on, a short reply of prose has long drafts");
        set("T_ADAPT_COST", "0.25");
        set("T_ADAPT_DWELL", "6");
        const result prose = requests(make(7, 2), 0.55f, 45);
        printf("     prose, mean length: %.2f from n_max on, %.2f from 2 on (%.2f changes)\n", old_prose.mean, prose.mean, prose.change);
        check(prose.mean < 2.3, "from 2 on it stays short");
        const result copy = requests(make(7, 2), 0.99f, 60);
        printf("     copied text, mean length: %.2f, at the end %.2f\n", copy.mean, copy.end);
        check(copy.mean > 5.5 && copy.end > 6.5, "copied text gets long");

        set("T_ADAPT_LENGTHS", "2,7");
        auto l = make(7, 2);
        std::mt19937 rng(11);
        bool only = true;
        int  n_change = 0;
        for (int i = 0; i < 3000; ++i) {
            const int32_t n = l.get(0);
            only = only && (n == 2 || n == 7);
            l.drafted(0, n);
            n_change += l.accepted(0, kept(rng, n, (i / 100) % 2 ? 0.98f : 0.5f));
        }
        check(only && n_change > 10, "with the list 2,7 a text that changes has these two lengths and no other");
        check(l.get(1) == 2, "another sequence keeps its own length");
    }

    printf("%s\n", n_fail ? "FAILED" : "all passed");
    return n_fail ? 1 : 0;
}
