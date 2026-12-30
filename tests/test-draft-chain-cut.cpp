// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_DFLASH2_P_CUM: the switch, the lengths it gives, and that sampled drafts with the cut still give the target distribution.
// "test-draft-chain-cut peek" runs the last part with a rule that looks at the drawn token: it has to fail.

#include "draft-chain-cut.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int n_fail = 0;

static void check(bool ok, const char * what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    n_fail += !ok;
}

static int length(common_draft_chain_cut cut, const std::vector<float> & p_top) {
    int n = 0;
    for (float p : p_top) {
        if (!cut.next(n, p)) {
            break;
        }
        cut.took(p);
        n++;
    }
    return n;
}

static int draw(std::mt19937 & rng, const std::vector<double> & p) {
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    for (size_t k = 0; k + 1 < p.size(); ++k) {
        if ((u -= p[k]) < 0.0) {
            return (int) k;
        }
    }
    return (int) p.size() - 1;
}

static bool c_every(const char * rule) {
    return strchr(rule, ':') == nullptr;
}

int main(int argc, char ** argv) {
    const bool peek = argc > 1 && strcmp(argv[1], "peek") == 0;

    // the switch
    const auto make = [](const char * v) { common_draft_chain_cut c; c.parse(v); return c; };
    for (const char * v : { (const char *) nullptr, "", "0", "-1", "1.5", "0.2x", "1:0.2,", "1:0.2,1:0.3", "3:0.2,1:0.3", "0:0.2", "1:0", "1:0.2;3:0.4", ":0.2", "1:" }) {
        check(!make(v).on(), v ? v : "unset");
    }
    check(make("0.2").on() && make("0.2").every && make("1").groups[0].p == 1.0f, "0.2 and 1 are read");
    {
        const auto c = make("1:0.2,3:0.4,7:0.6");
        check(c.groups.size() == 3 && !c.every && c.groups[1].end == 3 && c.groups[2].p == 0.6f, "1:0.2,3:0.4,7:0.6 is read");
    }

    // the lengths
    check(length(make("0"),   { 0.01f, 0.01f, 0.01f }) == 3, "off: the whole block");
    check(length(make("0.2"), { 0.9f, 0.9f, 0.9f }) == 3, "a likely chain stays whole");
    check(length(make("0.2"), { 0.9f, 0.3f, 0.7f }) == 2, "0.9 * 0.3 * 0.7 < 0.2: two tokens");
    check(length(make("0.2"), { 0.1f, 1.0f, 1.0f }) == 0, "0.1 < 0.2: no draft");
    const char * set = "1:0.2,3:0.4,7:0.6";
    check(length(make(set), { 0.1f,  1.0f,  1.0f,  1.0f,  1.0f,  1.0f,  1.0f  }) == 0, "group rule: no draft");
    check(length(make(set), { 0.5f,  0.7f,  1.0f,  1.0f,  1.0f,  1.0f,  1.0f  }) == 1, "group rule: 0.5 * 0.7 < 0.4, one token");
    check(length(make(set), { 0.9f,  0.9f,  0.1f,  1.0f,  1.0f,  1.0f,  1.0f  }) == 3, "group rule: an unlikely third token still comes with the second");
    check(length(make(set), { 0.99f, 0.98f, 0.97f, 0.96f, 0.1f,  0.1f,  0.1f  }) == 7, "group rule: a sure start of the last group takes it whole");
    check(length(make(set), { 0.9f,  0.9f,  0.9f,  0.9f,  0.9f,  0.9f,  0.9f,  0.9f }) == 7, "group rule: never past the last group");
    const char * sure = "1:1e-6,3:0.4";
    check(make(sure).groups.size() == 2, "1:1e-6,3:0.4 is read");
    check(length(make(sure), { 0.01f, 1.0f, 1.0f }) == 1, "sure rule: the first token is always drafted");
    check(length(make(sure), { 0.8f, 0.4f, 0.9f }) == 1, "sure rule: 0.8 * 0.4 < 0.4, one token");
    check(length(make(sure), { 0.8f, 0.6f, 0.1f, 1.0f }) == 3, "sure rule: 0.8 * 0.6 >= 0.4, three tokens and never more");
    {
        std::mt19937 rng(3);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        bool ok = true;
        for (int i = 0; i < 100000; ++i) {
            std::vector<float> p(7);
            for (float & x : p) {
                x = std::sqrt(u(rng));
            }
            const int n = length(make(set), p);
            ok = ok && (n == 0 || n == 1 || n == 3 || n == 7);
        }
        check(ok, "group rule: only the lengths 0, 1, 3 and 7");
    }

    // exact with sampled drafts: a target and a drafter over 6 tokens, both a function of the token before, 3 drafted tokens a round
    const int V = 6;
    std::vector<std::vector<double>> P(V), Q(V);
    std::mt19937 init(5);
    for (int a = 0; a < V; ++a) {
        for (auto * m : { &P, &Q }) {
            double z = 0.0;
            for (int k = 0; k < V; ++k) {
                (*m)[a].push_back(std::exp(2.5*std::uniform_real_distribution<double>(0.0, 1.0)(init)));
                z += (*m)[a].back();
            }
            for (double & x : (*m)[a]) {
                x /= z;
            }
        }
    }
    for (const char * rule : { "0.12", "1:0.3,3:0.2", "1:1e-6,3:0.15" }) {
        std::mt19937 rng_d(11), rng_t(12);
        std::vector<std::vector<double>> n(V, std::vector<double>(V, 0.0));
        int prev = 0;
        size_t n_len[4] = { 0, 0, 0, 0 };
        for (int round = 0; round < 1500000; ++round) {
            common_draft_chain_cut c = make(rule);
            std::vector<int> d;
            for (int i = 0, at = prev; i < 3; ++i) {
                double top = 0.0;
                for (double x : Q[at]) {
                    top = std::max(top, x);
                }
                const int t = draw(rng_d, Q[at]);
                // the wrong rule keeps a token only when that token itself is likely
                if (peek ? c.reach*Q[at][t] < 0.12f : !c.next(i, (float) top)) {
                    break;
                }
                c.took((float) Q[at][t]);
                d.push_back(t);
                at = t;
            }
            n_len[d.size()]++;
            bool refused = false;
            for (int t : d) {
                const double p = P[prev][t], q = Q[prev][t];
                int out = t;
                if (std::uniform_real_distribution<double>(0.0, 1.0)(rng_t) >= p/q) {
                    std::vector<double> r(V);
                    double z = 0.0;
                    for (int k = 0; k < V; ++k) {
                        z += r[k] = std::max(0.0, P[prev][k] - Q[prev][k]);
                    }
                    for (double & x : r) {
                        x /= z;
                    }
                    out     = draw(rng_t, r);
                    refused = true;
                }
                n[prev][out]++;
                prev = out;
                if (refused) {
                    break;
                }
            }
            if (!refused) {
                const int out = draw(rng_t, P[prev]);
                n[prev][out]++;
                prev = out;
            }
        }
        double chi2 = 0.0;
        for (int a = 0; a < V; ++a) {
            double z = 0.0;
            for (double x : n[a]) {
                z += x;
            }
            for (int k = 0; k < V; ++k) {
                chi2 += (n[a][k] - z*P[a][k])*(n[a][k] - z*P[a][k])/(z*P[a][k]);
            }
        }
        // 30 degrees of freedom: 59.7 is exceeded once in a thousand times
        printf("     %s: lengths 0/1/2/3: %zu %zu %zu %zu, chi2 %.1f (30 degrees of freedom)\n", rule, n_len[0], n_len[1], n_len[2], n_len[3], chi2);
        check(chi2 < 59.7, "the target distribution");
        check(n_len[1] > 0 && (n_len[2] > 0) == c_every(rule) && n_len[3] > 0, "short and whole drafts were seen");
    }

    printf("%s\n", n_fail ? "FAILED" : "all passed");
    return n_fail != 0;
}
