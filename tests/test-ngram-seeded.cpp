// SPDX-License-Identifier: AGPL-3.0-only
// The n-gram drafter in front of a drafter that samples: a request with a fixed seed learns from its own prompt and reply alone (LLAMA_SPEC_SEEDED_NGRAM),
// so the same request gives the same drafts again. Requests without a seed and greedy ones keep the shared table and get the same drafts as before.
// The switch is read once, so each run is a process of its own.
#include "../common/speculative.cpp"

#include <cstdio>
#include <new>

#include <sys/wait.h>
#include <unistd.h>

static constexpr size_t TABLE_BYTES = size_t(16) << 20;
static int  n_tables      = 0; // allocations of a table
static bool refuse_tables = false;

#ifdef __GNUC__
#define NOINLINE __attribute__((noinline)) // gcc takes an inlined free() for a mismatch
#else
#define NOINLINE
#endif
NOINLINE void * operator new(size_t size) {
    if (size >= TABLE_BYTES) {
        if (refuse_tables) {
            throw std::bad_alloc();
        }
        n_tables++;
    }
    if (void * p = malloc(size ? size : 1)) {
        return p;
    }
    throw std::bad_alloc();
}
NOINLINE void * operator new(size_t size, const std::nothrow_t &) noexcept { return malloc(size ? size : 1); }
NOINLINE void operator delete(void * p) noexcept { free(p); }
NOINLINE void operator delete(void * p, const std::nothrow_t &) noexcept { free(p); }
NOINLINE void operator delete(void * p, size_t) noexcept { free(p); }

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

enum request_kind { NO_SEED, GREEDY, SEED };

struct chats {
    common_params_speculative p;
    std::unique_ptr<common_speculative_impl_ngram_mod> impl;
    std::mt19937 rng{1};

    chats() {
        p.types = { COMMON_SPECULATIVE_TYPE_NGRAM_MOD, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
        p.draft.probabilistic = true;
        p.ngram_mod.n_match = 24;
        p.ngram_mod.n_min   = 48;
        p.ngram_mod.n_max   = 64;
        impl = std::make_unique<common_speculative_impl_ngram_mod>(p, 2);
    }

    llama_tokens text(size_t n) {
        llama_tokens res(n);
        for (auto & t : res) {
            t = (llama_token) (rng() % 50000);
        }
        return res;
    }

    // one request, the drafts are taken as far as they are right; returns every draft with its length in front
    llama_tokens request(int slot, llama_tokens ctx, const llama_tokens & reply, request_kind kind) {
        llama_tokens drafts;
        impl->begin(slot, ctx);
        size_t i = 0;
        while (i + 1 < reply.size()) {
            common_speculative_draft_params dp{};
            llama_tokens out;
            std::vector<std::vector<llama_token_data>> q;
            dp.prompt   = &ctx;
            dp.id_last  = reply[i];
            dp.seed     = kind == NO_SEED ? LLAMA_DEFAULT_SEED : 42;
            dp.result   = &out;
            dp.result_q = kind == GREEDY ? nullptr : &q;
            impl->draft_one(slot, dp);
            size_t n = 0;
            while (n < out.size() && i + 1 + n < reply.size() && out[n] == reply[i + 1 + n]) {
                n++;
            }
            drafts.push_back((llama_token) out.size());
            drafts.insert(drafts.end(), out.begin(), out.end());
            if (!out.empty()) {
                impl->accept(slot, (uint16_t) n, false);
            }
            for (size_t k = 0; k <= n && i < reply.size(); ++k) {
                ctx.push_back(reply[i++]);
            }
        }
        return drafts;
    }
};

static llama_tokens operator+(llama_tokens a, const llama_tokens & b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

static size_t count_drafted(const llama_tokens & drafts) {
    size_t n = 0;
    for (size_t i = 0; i < drafts.size(); i += drafts[i] + 1) {
        n += drafts[i];
    }
    return n;
}

// a chat over two turns, the same request again, a copy from another slot's reply, and wrong drafts until the table is dropped
static llama_tokens all_drafts(request_kind kind, bool after_seeded) {
    chats c;
    const auto q1 = c.text(100), r1 = c.text(300), q2 = c.text(30), wrong = c.text(90);
    if (after_seeded) {
        const auto seeded = c.request(1, c.text(50), r1, SEED); // the shared table has to know this reply too
        CHECK(count_drafted(seeded) == 0);
    }
    llama_tokens res = c.request(0, q1, r1, kind);
    res = res + c.request(0, q1, r1, kind);
    res = res + c.request(0, q1 + r1 + q2, r1, kind);
    res = res + c.request(1, q2, r1, kind);
    llama_tokens bad;
    for (int i = 0; i < 8; ++i) { // the start of the reply, then something else
        bad = bad + llama_tokens(r1.begin() + 40, r1.begin() + 70) + llama_tokens(wrong.begin() + 10*i, wrong.begin() + 10*(i + 1));
    }
    res = res + c.request(1, q2, bad, kind);
    res = res + c.request(0, q1 + r1 + q2, r1, kind);
    CHECK(count_drafted(res) > 500);
    return res;
}

static std::vector<char> in_process(const char * value, const std::function<llama_tokens()> & fn) {
    int fd[2];
    CHECK(pipe(fd) == 0);
    fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {
        setenv("LLAMA_SPEC_SEEDED_NGRAM", value, 1);
        const llama_tokens res = fn();
        const char * p = (const char *) res.data();
        for (size_t n = res.size()*sizeof(llama_token); n > 0; ) {
            const ssize_t w = write(fd[1], p, n);
            CHECK(w > 0);
            p += w;
            n -= (size_t) w;
        }
        exit(0);
    }
    close(fd[1]);
    std::vector<char> data;
    char buf[4096];
    for (ssize_t n; (n = read(fd[0], buf, sizeof(buf))) > 0; ) {
        data.insert(data.end(), buf, buf + n);
    }
    close(fd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    return data;
}

int main() {
    for (const request_kind kind : { NO_SEED, GREEDY }) {
        for (const bool after_seeded : { false, true }) {
            const auto fn = [=] { return all_drafts(kind, after_seeded); };
            CHECK(in_process("0", fn) == in_process("1", fn));
            printf("%s%s: the drafts are those of the shared table\n", kind == GREEDY ? "greedy" : "no seed", after_seeded ? ", after a request with a seed" : "");
        }
    }
    in_process("1", [] {
        chats c;
        const auto q1 = c.text(100), r1 = c.text(300), q2 = c.text(30);
        CHECK(n_tables == 1);
        c.request(0, q1, r1, NO_SEED);
        c.request(1, q1, r1, GREEDY);
        CHECK(n_tables == 1); // no table of their own
        const auto first = c.request(0, q1, r1, SEED);
        CHECK(n_tables == 2);
        CHECK(count_drafted(first) == 0 && c.request(0, q1, r1, SEED) == first && c.request(1, q1, r1, SEED) == first);
        // the history of the chat is known, also after another request in the slot and in another slot
        const auto turn = c.request(0, q1 + r1 + q2, r1, SEED);
        CHECK(count_drafted(turn) >= 192);
        c.request(0, c.text(200), c.text(100), NO_SEED);
        CHECK(c.request(0, q1 + r1 + q2, r1, SEED) == turn && c.request(1, q1 + r1 + q2, r1, SEED) == turn);
        // no memory for the table: the request goes on without these drafts, the others keep theirs
        refuse_tables = true;
        CHECK(count_drafted(c.request(0, q1 + r1 + q2, r1, SEED)) == 0);
        CHECK(count_drafted(c.request(0, q1 + r1 + q2, r1, NO_SEED)) > 0);
        refuse_tables = false;
        CHECK(c.request(0, q1 + r1 + q2, r1, SEED) == turn);
        return llama_tokens();
    });
    printf("fixed seed: the same request gets the same drafts, earlier turns are known\ntest-ngram-seeded: OK\n");
    return 0;
}
