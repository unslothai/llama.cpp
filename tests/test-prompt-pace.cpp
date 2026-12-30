// SPDX-License-Identifier: AGPL-3.0-only
// src/llama-prompt-pace.h (LLAMA_MOE_PROMPT_PACE): the size of the guessed uploads of a prompt group, on a model of the card and the link in time.
// Per layer: a guess goes up, the routing is known after a time of the card, and what the guess left out for the first product waits behind it.
// Checked: the first prompt after a start, a fast and three slow links, a link that another program uses for a while, a host that stalls once, prompts
// with a short last group, a second model on the same card. The rule without LLAMA_MOE_PROMPT_PACE runs beside it: it must do worse, or this test shows nothing
#include "../src/llama-prompt-pace.h"

#include <cstdio>
#include <functional>
#include <random>
#include <string>

static int fails = 0;

static void check(bool ok, const std::string & what) {
    if (!ok) {
        printf("FAIL: %s\n", what.c_str());
        fails++;
    }
}

static const double MiB = 1024.0*1024.0;

struct sums {
    double wait = 0.0, time = 0.0, bytes = 0.0, fit = 0.0; // ms, ms, MiB guessed, MiB that would have been on time
    int    late = 0;
};

// one card with one model. The clock runs on from prompt to prompt
struct card {
    explicit card(bool paced) : paced(paced) {}

    bool   paced;
    size_t cap    = 120u << 20;                       // the places: small in the first prompt, as nothing is known yet
    double window = 19500.0, rest = 20000.0;          // us of a group of 4,096 tokens: guess to routing, routing to the next guess
    std::function<double(double)> link = [](double) { return 13000.0; }; // bytes per us at a time
    std::function<double(double)> stall = [](double) { return 0.0; };                       // us that the host loses in the window at a time
    double clock = 0.0;
    llama_prompt_pace pace;
    size_t n_guess = llama_prompt_pace::n_first; // the rule without the switch: a quarter less after a late guess, an eighth more after one that was not
    std::mt19937 gen { 994 };

    double upload_end(double t, double bytes) const { // the link can change on the way
        while (bytes > 0.0) {
            const double r = link(t), step = std::min(bytes, r*50.0);
            t     += step/r;
            bytes -= step;
        }
        return t;
    }

    sums group(int n_tokens, double want_mib = 230.0) {
        sums s;
        const double k = 0.25 + 0.75*n_tokens/4096.0; // the time has a part that does not depend on the tokens
        for (int il = 0; il < 40; ++il) {
            const double begin = clock;
            const double noise = std::uniform_real_distribution<double>(0.98, 1.02)(gen);
            const double lay   = il % 4 == 3 ? 1.3 : 0.9; // a mixer of another kind
            const double lost  = stall(clock);
            const double known = clock + window*k*noise*lay + lost;
            const double want  = want_mib*MiB;
            const size_t size  = paced ? pace.start(il, n_tokens, cap, (int64_t) clock) : std::min(n_guess, cap);
            const double bytes = std::min(want, (double) size);
            const double end   = upload_end(clock, bytes);
            const double wait  = std::max(0.0, end - known);
            if (paced) {
                pace.end((int64_t) known, (int64_t) wait, (size_t) bytes, want > size, cap);
            } else { // it only sees the end of the first of three parts
                const bool late = clock + (end - clock)/3 > known;
                n_guess = late ? std::max<size_t>(4u << 20, n_guess/4*3) : std::min(cap, n_guess + n_guess/8);
            }
            double fit = 0.0;
            for (double t = clock; t < known; t += 50.0) {
                fit += link(t)*50.0;
            }
            clock = known + wait + rest*k;
            s.wait  += wait/1000.0;
            s.late  += wait > llama_prompt_pace::t_noise;
            s.bytes += bytes/MiB;
            s.fit   += std::min({ fit, want, (double) cap })/MiB;
            s.time  += (clock - begin)/1000.0;
        }
        return s;
    }
};

static sums add(sums a, const sums & b) {
    a.wait += b.wait; a.time += b.time; a.bytes += b.bytes; a.fit += b.fit; a.late += b.late;
    return a;
}

static void show(const char * what, const sums & s, const sums * o = nullptr) {
    printf("%-46s waits %6.1f of %7.1f ms (%2d late), guessed %5.1f%% of what fits", what, s.wait, s.time, s.late, 100*s.bytes/s.fit);
    if (o != nullptr) {
        printf(" | without the switch %6.1f ms, %5.1f%%", o->wait, 100*o->bytes/o->fit);
    }
    printf("\n");
}

int main() {
    bool worse = false; // the rule without the switch must fail somewhere
    for (double gbs : { 26.0, 13.0, 6.5, 3.2 }) {
        card p(true), o(false);
        p.link = o.link = [gbs](double) { return gbs*1000.0; };
        const std::string name = std::to_string(gbs).substr(0, 4) + " GB/s";
        const sums fp = p.group(4096), fo = o.group(4096);
        show((name + ", the first group after the start").c_str(), fp, &fo);
        check(fp.wait < 0.01*fp.time || fp.wait < fo.wait, name + ": the first group waits");
        check(fp.bytes > 0.85*fp.fit, name + ": the first group guesses too little");
        p.cap = o.cap = 307u << 20;
        sums sp, so;
        for (int i = 0; i < 6; ++i) {
            const sums a = p.group(i % 3 == 2 ? 1587 : 4096), b = o.group(i % 3 == 2 ? 1587 : 4096); // two prompts that end with a short group
            if (i > 0) {
                sp = add(sp, a);
                so = add(so, b);
            }
        }
        show((name + ", the next prompts").c_str(), sp, &so);
        check(sp.wait < 0.01*sp.time, name + ": the card waits for guesses");
        check(sp.bytes > 0.93*sp.fit, name + ": guesses are too small");
        worse |= so.wait > 0.03*so.time;
    }
    {   // another program takes three quarters of the link during the third group, then it is free again
        sums busy[2], back[2], after[2];
        for (int k = 0; k < 2; ++k) {
            card p(k == 0);
            p.cap = 307u << 20;
            p.group(4096);
            p.group(4096);
            const double t0 = p.clock;
            double t1 = 1e18;
            p.link = [&](double t) { return t >= t0 && t < t1 ? 3250.0 : 13000.0; };
            busy[k]  = p.group(4096);
            t1 = p.clock;
            back[k]  = p.group(4096);
            after[k] = p.group(4096);
        }
        show("a busy link", busy[0], &busy[1]);
        show("free again, the first group", back[0], &back[1]);
        show("free again, the second group", after[0], &after[1]);
        // the guess that is on its way when the link gets slow is late in any case: 54 ms
        check(busy[0].wait < 54.0 + 0.03*busy[0].time && busy[0].wait < 0.1*busy[1].wait, "a busy link: the guesses do not follow");
        check(back[0].bytes > 0.70*back[0].fit, "a busy link is not forgotten in the first group after it");
        check(after[0].bytes > 0.93*after[0].fit && after[0].wait < 0.01*after[0].time, "a busy link is not forgotten");
    }
    {   // LLAMA_MOE_PROMPT_CHAIN_MOVED: a layer without a cached expert needs more than the link carries in time. The first guess is as large as the places
        // and late: from then on the speed of the link is known. A first guess of 40 MiB would leave most of the link's time unused for a long time
        card p(true), q(true);
        p.cap  = q.cap = 288u << 20;
        p.pace = llama_prompt_pace(SIZE_MAX);
        const sums a = p.group(4096, 300.0), b = q.group(4096, 300.0), c = p.group(4096, 300.0);
        show("large layers, the first group", a);
        show("the same with a first guess of 40 MiB", b);
        show("large layers, the second group", c);
        // what is left of the waits: layers of another kind, whose time is not known yet
        check(a.wait < 0.04*a.time && a.bytes > 0.93*a.fit && b.bytes < 0.93*b.fit, "large layers: the first guess does not show the speed of the link");
        check(c.wait < 0.01*c.time && c.bytes > 0.93*c.fit, "large layers: guesses that do not fit");
    }
    {   // the host stands still for 200 ms in one layer
        card p(true);
        p.cap = 307u << 20;
        p.group(4096);
        p.group(4096);
        const double t0 = p.clock + 100000.0, t1 = t0 + 40000.0;
        p.stall = [&](double t) { return t >= t0 && t < t1 ? 200000.0 : 0.0; };
        const sums hit = p.group(4096), after = p.group(4096);
        show("a stall of the host", hit);
        show("the group after it", after);
        check(hit.wait < 0.03*hit.time, "a stall: guesses that are much too large come after it");
        check(after.bytes > 0.93*after.fit && after.wait < 0.01*after.time, "a stall is not forgotten");
    }
    {   // a second model with 60% of the layers' time reads a prompt on the same card: an object of its own, half of the link and twice the time for each
        card p(true), q(true);
        p.cap = q.cap = 307u << 20;
        q.window = 11700.0;
        q.rest   = 12000.0;
        p.group(4096);
        q.group(4096);
        const sums alone = p.group(4096);
        const double w = p.window, v = q.window;
        p.link = q.link = [](double) { return 6500.0; };
        p.window = 2*w;
        q.window = 2*v;
        const sums a = add(p.group(4096), p.group(4096)), b = add(q.group(4096), q.group(4096));
        p.link   = [](double) { return 13000.0; };
        p.window = w;
        const sums again = add(p.group(4096), p.group(4096));
        show("two models at once, the first", a);
        show("two models at once, the second", b);
        show("alone before it", alone);
        show("alone again", again);
        check(a.wait < 0.02*a.time && b.wait < 0.02*b.time, "two models: the card waits");
        check(again.wait < 0.02*again.time && again.bytes > 0.90*again.fit, "two models: what was learned beside the other one stays");
    }
    check(worse, "the rule without the switch does as well: this test shows nothing");
    printf(fails == 0 ? "OK\n" : "FAIL\n");
    return fails == 0 ? 0 : 1;
}
