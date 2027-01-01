// SPDX-License-Identifier: AGPL-3.0-only
//
// The prompt cache against the RAM that is left (server-host-ram.h): what goes, what stays, and that nothing changes while there is room.
// The RAM is a model: what it has less what the cache and the slots really hold. No llama model required.
// test-server-host-ram off: the same with LLAMA_SERVER_RAM_GUARD=0, the cache then takes the RAM until nothing is left (it must)
// test-server-host-ram drive: LLAMA_SERVER_PAGEFILE_DRIVES is set, the saved chats leave free space on the drive with the page file. Else no drive is looked at
// test-server-host-ram rocm: the same with a ROCm device and without the variable, the check must be on

#include "testing.h"

#include "../ggml/src/ggml-backend-impl.h"

#include "../tools/server/server-common.h"
#include "../tools/server/server-host-ram.h"
#include "../tools/server/server-slot-sched.h"

#include <climits>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <string>

static const size_t KiB = 1024; // one MiB of the recorded run

static bool guard_on = true;

struct world {
    int64_t                     total = INT64_MAX; // RAM for states and checkpoints
    const server_prompt_cache * cache = nullptr;
    std::vector<const server_prompt *> slots;
    int n_reads = 0;

    int64_t room() const {
        std::set<const common_prompt_checkpoint *> ckpts;
        int64_t used = 0;
        for (const auto & state : cache->states) {
            used += state.data.size();
            for (const auto & c : state.prompt.checkpoints) {
                ckpts.insert(c.get());
            }
        }
        for (const auto * p : slots) {
            for (const auto & c : p->checkpoints) {
                ckpts.insert(c.get());
            }
        }
        for (const auto * c : ckpts) {
            used += c->size();
        }
        return total - used;
    }
};

static world g_world;

static int64_t world_room() {
    g_world.n_reads++;
    return g_world.total == INT64_MAX ? -1 : std::max<int64_t>(0, g_world.room());
}

static std::shared_ptr<const common_prompt_checkpoint> make_ckpt(size_t size) {
    auto res = std::make_shared<common_prompt_checkpoint>();
    res->n_tokens = 1;
    res->pos_min  = 0;
    res->pos_max  = 0;
    res->data_tgt.resize(size);
    return res;
}

static server_prompt make_prompt(int first_token, int n_tokens, const std::vector<size_t> & ckpts = {}) {
    llama_tokens tokens;
    for (int i = 0; i < n_tokens; ++i) {
        tokens.push_back(first_token + i);
    }
    server_prompt prompt;
    prompt.tokens = server_tokens(tokens, false);
    for (size_t size : ckpts) {
        prompt.checkpoints.push_back(make_ckpt(size));
    }
    return prompt;
}

static bool has(const server_prompt_cache & cache, int first_token) {
    for (const auto & state : cache.states) {
        if (state.prompt.tokens[0] == first_token) {
            return true;
        }
    }
    return false;
}

static void set_world(server_prompt_cache & cache, int64_t total, int64_t margin) {
    g_world       = {};
    g_world.total = total;
    g_world.cache = &cache;
    server_host_ram_margin = margin;
}

// macOS: what each value of LLAMA_SERVER_RAM_GUARD_MAC makes of the memory pressure and of the free memory
static void test_mac_rule(testing & t) {
    for (const int level : { 1, 2, 4 }) {
        t.assert_equal("as before", (int64_t) (level == 4 ? 0 : -1), server_host_ram_room_mac(0, level, 700));
        t.assert_equal("from the warning on", (int64_t) (level >= 2 ? 0 : -1), server_host_ram_room_mac(1, level, 700));
        t.assert_equal("and the free memory", (int64_t) (level >= 2 ? 0 : 700), server_host_ram_room_mac(2, level, 700));
        t.assert_equal("free memory not known", (int64_t) (level >= 2 ? 0 : -1), server_host_ram_room_mac(2, level, -1));
    }
}

// room or an unknown amount of it: every entry stays
static void test_room(testing & t) {
    for (const int64_t total : { (int64_t) INT64_MAX, (int64_t) (5*100 + 1000) }) {
        server_prompt_cache cache(0, 0);
        set_world(cache, total, 1000);
        for (int i = 0; i < 5; ++i) {
            t.assert_true("saved", cache.alloc(make_prompt(1000*(i + 1), 10), 90, 10) != nullptr);
        }
        t.assert_equal("all entries stay", (size_t) 5, cache.states.size());
        t.assert_equal("the RAM is read once for each save", guard_on ? 5 : 0, g_world.n_reads);
    }
}

// short of RAM: the oldest entries go, no more than needed, also without --cache-ram limit
static void test_oldest_go(testing & t) {
    server_prompt_cache cache(0, 0);
    set_world(cache, 5*100 + 1000, 1000);
    for (int i = 0; i < 5; ++i) {
        cache.alloc(make_prompt(1000*(i + 1), 10), 100, 0);
    }
    t.assert_true("saved", cache.alloc(make_prompt(6000, 10), 150, 0) != nullptr);
    t.assert_equal("two of 100 bytes make room for 150", (size_t) (guard_on ? 4 : 6), cache.states.size());
    t.assert_equal("the oldest", !guard_on, has(cache, 1000) || has(cache, 2000));
    t.assert_true("the others stay", has(cache, 3000) && has(cache, 4000) && has(cache, 5000) && has(cache, 6000));
}

// the entry that the next task restores stays, even if it is the oldest; without room next to it the new prompt is not cached
static void test_next_stays(testing & t) {
    const std::vector<common_adapter_lora_info> lora;
    server_prompt_cache cache(0, 0);
    set_world(cache, 2*100 + 1000, 1000);
    cache.alloc(make_prompt(1000, 10), 100, 0);
    cache.alloc(make_prompt(2000, 10), 100, 0);
    const auto next = make_prompt(1000, 20);
    cache.next_tokens = &next.tokens;
    cache.next_lora   = &lora;
    t.assert_true("saved", cache.alloc(make_prompt(3000, 10), 100, 0) != nullptr);
    t.assert_true("the next one stays", has(cache, 1000));
    t.assert_equal("the other one goes", !guard_on, has(cache, 2000));
    if (guard_on) {
        t.assert_true("no room beside it", cache.alloc(make_prompt(4000, 10), 150, 0) == nullptr);
        t.assert_true("nothing dropped for nothing", has(cache, 1000) && has(cache, 3000));
    }
}

// the system is short already and the new state cannot fit: the entries give back what is missing, no more
static void test_no_room(testing & t) {
    server_prompt_cache cache(0, 0);
    set_world(cache, 4*100 + 1000, 1000);
    for (int i = 0; i < 4; ++i) {
        cache.alloc(make_prompt(1000*(i + 1), 10), 100, 0);
    }
    g_world.total -= 150; // another program
    const bool saved = cache.alloc(make_prompt(9000, 10), 500, 0) != nullptr;
    t.assert_equal("not saved", !guard_on, saved);
    t.assert_equal("two entries for the 150 bytes", (size_t) (guard_on ? 2 : 5), cache.states.size());
}

// a checkpoint that a slot still has does not come back with the entry
static void test_shared_checkpoint(testing & t) {
    server_prompt_cache cache(0, 0);
    const auto slot = make_prompt(1000, 10, { 300 });
    set_world(cache, 300 + 2*100 + 1000, 1000);
    g_world.slots = { &slot };
    cache.alloc(slot, 100, 0);
    cache.alloc(make_prompt(2000, 10), 100, 0);
    t.assert_true("saved", cache.alloc(make_prompt(3000, 10), 200, 0) != nullptr);
    t.assert_equal("both entries go", (size_t) (guard_on ? 1 : 3), cache.states.size());
    t.assert_equal("room", guard_on, g_world.room() >= 1000);
}

// freed buffers that are kept for reuse go first
static void test_pool(testing & t) {
#if defined(__linux__)
    common_state_trim();
    const size_t size = 8*1024*KiB;
    { common_state_data data(size); data[0] = 1; }
    server_prompt_cache cache(0, 0);
    set_world(cache, INT64_MAX, 1000);
    cache.alloc(make_prompt(1000, 10), 100, 0);
    t.assert_equal("the pool is enough", size, cache.release_ram(size));
    t.assert_equal("no entry dropped", (size_t) 1, cache.states.size());
    t.assert_equal("the pool is empty", (size_t) 0, common_state_trim());
#else
    (void) t;
#endif
}

// the run of row 492 that lost its server: Qwen4-35B-A3B UD-Q4_K_XL, a PC with 28 GB of 32 free at launch, --cache-ram 8192, five chats in turn on
// two slots, each turn adds about 2,060 tokens. Recorded: 4,964 MiB for states and checkpoints, 68.2 MiB per checkpoint, a state of
// 68.2 MiB + 0.02695 MiB per token, killed after turn 11 and before turn 21. Here 1 KiB stands for 1 MiB and 1 token for 32.
static void test_replay(testing & t) {
    server_prompt_cache cache(8, 0); // 8,192 "MiB"
    const std::vector<common_adapter_lora_info> lora;
    set_world(cache, 4964*KiB, 1536*KiB);
    const size_t ckpt = (size_t) (68.2*KiB);
    server_prompt slots[2];
    g_world.slots = { &slots[0], &slots[1] };

    // the seven requests before the chats left 2,060 MiB of states that nobody asked for again
    const std::pair<double, int> before[6] = { { 72.7, 1 }, { 286.9, 2 }, { 75.9, 1 }, { 75.9, 1 }, { 927.1, 2 }, { 75.9, 1 } };
    for (int i = 0; i < 6; ++i) {
        cache.alloc(make_prompt(1000000*(i + 1), 8, std::vector<size_t>(before[i].second, ckpt)), (size_t) (before[i].first*KiB), 0);
    }

    int64_t lowest  = INT64_MAX;
    int     n_dead  = 0; // turn at which nothing is left
    int     n_again = 0; // chats read from the start
    int     n_first = 0; // first turn that dropped or skipped something
    size_t  len[5] = {};
    for (int turn = 1; turn <= 106; ++turn) {
        const int c = (turn - 1) % 5;
        len[c] = len[c] > 24000/32 ? 0 : len[c];
        len[c] += 2060/32;
        const auto next = make_prompt(100000*(c + 1), (int) len[c]);
        server_prompt & slot = slots[turn % 2];
        if (slot.tokens.size() > 0) {
            const size_t n_before = cache.states.size();
            cache.next_tokens = &next.tokens;
            cache.next_lora   = &lora;
            const bool saved = cache.alloc(slot, (size_t) ((68.2 + 0.02695*32*slot.tokens.size())*KiB), 0) != nullptr;
            cache.next_tokens = nullptr;
            cache.next_lora   = nullptr;
            if (n_first == 0 && (!saved || cache.states.size() < n_before)) {
                n_first = turn;
            }
        }
        lowest = std::min(lowest, g_world.room());
        // the slot takes the state of its chat, if it is still there
        slot = make_prompt(100000*(c + 1), 0);
        bool found = false;
        for (auto it = cache.states.begin(); it != cache.states.end(); ++it) {
            if (it->prompt.tokens[0] == 100000*(c + 1) && it->prompt.tokens.size() < len[c]) {
                slot.checkpoints = it->prompt.checkpoints;
                cache.states.erase(it);
                found = true;
                break;
            }
        }
        n_again += !found && len[c] > 2060/32;
        slot.tokens = make_prompt(100000*(c + 1), (int) len[c]).tokens;
        for (int i = 0; i < 2; ++i) {
            if (slot.checkpoints.size() >= 13) {
                slot.checkpoints.pop_front();
            }
            // as make_checkpoint_room() in server-context.cpp
            const int64_t missing = server_host_ram_missing(ckpt);
            size_t freed = missing > 0 ? cache.release_ram(missing) : 0;
            while ((int64_t) freed < missing && slot.checkpoints.size() > 1) {
                freed += slot.checkpoints.front().use_count() == 1 ? slot.checkpoints.front()->size() : 0;
                slot.checkpoints.pop_front();
            }
            if ((int64_t) freed >= missing) {
                slot.checkpoints.push_back(make_ckpt(ckpt));
            }
        }
        lowest = std::min(lowest, g_world.room());
        if (n_dead == 0 && g_world.room() <= 0) {
            n_dead = turn;
        }
    }
    fprintf(stderr, "replay, guard %d: lowest room %.0f MiB, nothing left at turn %d, first entry dropped at turn %d, %d of 106 turns read from the start, %zu entries\n",
            guard_on, lowest/(double) KiB, n_dead, n_first, n_again, cache.states.size());
    if (guard_on) {
        t.assert_true("the margin stays free", lowest >= (int64_t) (1536*KiB));
        t.assert_equal("the server lives", 0, n_dead);
    } else {
        t.assert_true("without the check the RAM is gone after turn 11 and before turn 21, as recorded", n_dead > 11 && n_dead < 21);
    }
}

// the same chats on a PC with 2.2 GB more than the plan needs: the check must not change anything
static void test_replay_healthy(testing & t) {
    server_prompt_cache cache(1396/1024 + 1, 0);
    cache.limit_size = 1396*KiB; // Studio's --cache-ram for this PC since row 492
    set_world(cache, 4964*KiB, 1536*KiB);
    server_prompt slot;
    g_world.slots = { &slot };
    size_t n_max = 0;
    for (int turn = 1; turn <= 106; ++turn) {
        slot = make_prompt(100000*turn, 64, { (size_t) (68.2*KiB), (size_t) (68.2*KiB) });
        const size_t before = cache.states.size();
        const bool   full   = cache.size() + (size_t) (68.2*3*KiB) > cache.limit_size;
        t.assert_true("saved", cache.alloc(slot, (size_t) (68.2*KiB), 0) != nullptr);
        t.assert_equal("only the size limit drops entries", full ? before : before + 1, cache.states.size());
        n_max = std::max(n_max, cache.size());
    }
    t.assert_true("the cache is filled", n_max > 1100*KiB);
}

// a backend with the name of the ROCm one and a single device, which nobody uses
// the smaller margin for the last checkpoints of a chat, never above the one that is set
static void test_chat_margin(testing & t) {
    server_prompt_cache cache(0, 0);
    set_world(cache, INT64_C(600)*1024*1024, INT64_C(1536)*1024*1024);
    t.assert_true("short of RAM", (server_host_ram_missing(1) > 0) == guard_on);
    t.assert_equal("room for the chat",    (int64_t) 0, server_host_ram_missing(0, SERVER_HOST_RAM_MARGIN_CHAT));
    t.assert_true("not without an end", (server_host_ram_missing(100*1024*1024, SERVER_HOST_RAM_MARGIN_CHAT) > 0) == guard_on);
    set_world(cache, 1000, 100);
    t.assert_equal("a smaller margin stays", (int64_t) 0, server_host_ram_missing(900, SERVER_HOST_RAM_MARGIN_CHAT));
}

// a chat that leaves its slot may use the RAM down to the smaller margin, and other copies go only as far as it needs
static void test_chat_leaves(testing & t) {
    const size_t MiB = 1024*1024;
    server_prompt_cache cache(0, 0);
    set_world(cache, (int64_t) (600*MiB), (int64_t) (1536*MiB));
    t.assert_true("the first chat is kept",  cache.alloc(make_prompt(1000, 10), 30*MiB, 0) != nullptr);
    t.assert_true("so is the second one",    cache.alloc(make_prompt(2000, 10), 30*MiB, 0) != nullptr);
    t.assert_equal("copies", (size_t) (guard_on ? 1 : 2), cache.states.size());
    const llama_tokens next = { 2000, 2001, 2002 };
    const server_tokens next_tokens(next, false);
    const std::vector<common_adapter_lora_info> lora;
    cache.next_tokens = &next_tokens;
    cache.next_lora   = &lora;
    t.assert_true("both, if one comes back", cache.alloc(make_prompt(3000, 10), 30*MiB, 0) != nullptr);
    t.assert_true("the one that comes back stays", has(cache, 2000) && has(cache, 3000));
    t.assert_true("no room above the smaller margin", (cache.alloc(make_prompt(4000, 10), 80*MiB, 0) == nullptr) == guard_on);
    t.assert_true("nor for the checkpoints of the next chat", (cache.alloc(make_prompt(6000, 10, { 40*MiB }), 10*MiB, 0) == nullptr) == guard_on);
    cache.can_stay = true;
    t.assert_true("a chat that can stay in its slot stays there", (cache.alloc(make_prompt(5000, 10), MiB, 0) == nullptr) == guard_on);
    t.assert_true("nothing below it", !guard_on || g_world.room() >= SERVER_HOST_RAM_MARGIN_CHAT);
    cache.states.clear();
    common_state_trim(); // the next tests count from zero
}

// the last checkpoint of a chat goes only if the new one fits in its place
static void test_ckpt_place(testing & t) {
    const auto run = [&](const char * name, int64_t left, size_t size, size_t given, bool shared, bool want, size_t n_want) {
        server_prompt_cache cache(0, 0);
        server_prompt prompt = make_prompt(1000, 10, { 100 });
        const auto held = shared ? prompt.checkpoints.front() : nullptr;
        set_world(cache, 100 + left, 1000); // less than SERVER_HOST_RAM_MARGIN_CHAT, so this is the margin
        g_world.slots = { &prompt };
        t.assert_equal(name, want || !guard_on, prompt.make_ckpt_place(size, given));
        t.assert_equal(std::string(name) + ": checkpoints left", guard_on ? n_want : (size_t) 1, prompt.checkpoints.size());
    };
    run("room beside it",                       1100, 100,   0, false, true,  1);
    run("in its place",                         1000, 100,   0, false, true,  0);
    run("in its place, below the margin",        500, 100,   0, false, true,  0);
    run("the old one is smaller",               1060, 150,   0, false, true,  0);
    run("the old one is too small",             1000, 250,   0, false, false, 1);
    run("a cached prompt shares it",            1000, 100,   0, true,  false, 1);
    run("this chat gave up another one for it", 1000, 100, 100, false, true,  1);
    run("this chat gave up a smaller one",       500, 150, 100, false, false, 1);

    // the order: the one at the last user message is kept longest
    server_prompt prompt = make_prompt(1000, 10, { 100, 100, 100 });
    int n = 0;
    for (auto & c : prompt.checkpoints) {
        auto copy = std::make_shared<common_prompt_checkpoint>(*c);
        copy->n_tokens = ++n;
        c = copy;
    }
    prompt.last_user_pos = 1;
    t.assert_equal("one is enough", (size_t) 100, prompt.drop_old_ckpts(1, 50));
    t.assert_equal("the second goes first", (int64_t) 3, prompt.checkpoints.back()->n_tokens);
    t.assert_equal("n_keep", (size_t) 100, prompt.drop_old_ckpts(1, SIZE_MAX));
    t.assert_equal("the last user message stays", (int64_t) 1, prompt.checkpoints.front()->n_tokens);
}

// a state that the cache does not take is told apart from one that is cached already
static void test_refused(testing & t) {
    server_prompt_cache cache(0, 0);
    set_world(cache, 1000, 1000);
    t.assert_true("saved with the check off only", (cache.alloc(make_prompt(1000, 10), 100, 0) == nullptr) == guard_on);
    t.assert_equal("no RAM", guard_on, cache.refused);
    set_world(cache, INT64_MAX, 1000);
    t.assert_true("saved", cache.alloc(make_prompt(2000, 10), 100, 0) != nullptr);
    t.assert_true("in the cache already", cache.alloc(make_prompt(2000, 10), 100, 0) == nullptr);
    t.assert_equal("not refused", false, cache.refused);
    server_prompt_cache small(1, 0);
    t.assert_true("too large", small.alloc(make_prompt(1000, 10), 2*1024*1024, 0) == nullptr);
    t.assert_equal("too large is refused", true, small.refused);
}

// a page file that Windows makes larger when less than 1 GiB of commit is left, and the drive that holds it
struct drive_world {
    int64_t limit    = 0; // RAM and page file
    int64_t room     = 0; // what the drive can give above the space that stays free, negative: below it already
    int64_t grown    = 0;
    int     n_commit = 0;
    int     n_drive  = 0;

    int64_t left() const {
        return limit + grown - (INT64_MAX/2 - g_world.room());
    }

    void grow() {
        grown += std::max<int64_t>(0, INT64_C(1024)*1024*1024 - left());
    }
};

static drive_world g_drive;
static bool        drive_on = false;

static int64_t world_commit() {
    g_drive.n_commit++;
    return g_drive.limit == 0 ? -1 : std::max<int64_t>(0, g_drive.left()); // the other tests know no limit
}

static int64_t world_drive(const char *) {
    g_drive.n_drive++;
    return std::max<int64_t>(0, g_drive.room - g_drive.grown);
}

// the page file grows for saved chats only down to the space that stays free, then the oldest chats go. A chat never costs more than its own size
static void test_drive(testing & t) {
    const int64_t MiB = 1024*1024;
    const auto run = [&](const char * name, int64_t left, int64_t room, size_t n_want, int64_t grown_want, int want_reads) {
        server_prompt_cache cache(0, 0);
        set_world(cache, INT64_MAX/2, 0);
        g_drive       = {};
        g_drive.limit = left;
        g_drive.room  = room;
        g_drive.grow();
        const int64_t before = g_drive.grown;
        for (int i = 0; i < 6; ++i) {
            cache.alloc(make_prompt(1000*(i + 1), 10), 8*MiB, 2*MiB);
            g_drive.grow();
        }
        t.assert_equal(std::string(name) + ": chats", drive_on ? n_want : (size_t) 6, cache.states.size());
        if (drive_on) {
            t.assert_equal(std::string(name) + ": growth", grown_want, g_drive.grown - before);
            t.assert_equal(std::string(name) + ": the drive is read only for a page file that would grow", want_reads, g_drive.n_drive);
            t.assert_equal(std::string(name) + ": newest", n_want > 0, has(cache, 6000));
        } else {
            t.assert_equal(std::string(name) + ": nothing is read", 0, g_drive.n_drive + g_drive.n_commit);
        }
        cache.states.clear();
        common_state_trim();
    };
    run("commit for all",       1024*MiB + 60*MiB,      0, 6,      0, 0);
    run("a drive with room",    1024*MiB,       1000*MiB, 6, 60*MiB, 6);
    run("room for three",       1024*MiB,         30*MiB, 3, 30*MiB, 6);
    run("commit for four",      1024*MiB + 40*MiB,      0, 4,      0, 2);
    run("two and two",          1024*MiB + 20*MiB, 20*MiB, 4, 20*MiB, 4);
    run("a full drive",         1024*MiB,               0, 0,      0, 6);
    run("below it already",      100*MiB,        -500*MiB, 0,      0, 6);

    // other programs filled the drive: a chat that is cached already stays, the next one takes its place
    server_prompt_cache cache(0, 0);
    set_world(cache, INT64_MAX/2, 0);
    g_drive       = {};
    g_drive.limit = 1024*MiB + 20*MiB;
    cache.alloc(make_prompt(1000, 10), 10*MiB, 0);
    cache.alloc(make_prompt(2000, 10), 10*MiB, 0);
    g_drive.limit -= 500*MiB;
    t.assert_equal("nothing goes without a save", (size_t) 2, cache.states.size());
    t.assert_true("saved", cache.alloc(make_prompt(3000, 10), 10*MiB, 0) != nullptr);
    t.assert_equal("one for one", (size_t) (drive_on ? 2 : 3), cache.states.size());
    t.assert_true("the oldest", has(cache, 1000) != drive_on && has(cache, 2000) && has(cache, 3000));
    cache.states.clear();
    common_state_trim();
    g_drive = {};

    // the free space of a real drive
    const int64_t all = server_host_drive_room(".=0");
    t.assert_true("free space", all > 0);
    const int64_t less = server_host_drive_room(".=1");
    t.assert_true("1 MiB stays free", all - less > -64*MiB && all - less < 64*MiB);
    t.assert_equal("more than there is", (int64_t) 0, server_host_drive_room(".=99999999999"));
    t.assert_true("two drives", server_host_drive_room(".=0;.=0;") > all);
    t.assert_equal("no such drive", (int64_t) 0, server_host_drive_room("no-such-folder/x=0"));
    for (const char * bad : { "C", "=5", "C:\\=", "C:\\=5x", "C:\\=-5", ".=0;D", ".=999999999999" }) {
        t.assert_equal(bad, (int64_t) -1, server_host_drive_room(bad));
    }
}

static void register_rocm() {
    static ggml_backend_reg    reg = {};
    static ggml_backend_device dev = {};
    dev.iface.get_name        = [](ggml_backend_dev_t) { return "ROCm0"; };
    dev.iface.get_description = [](ggml_backend_dev_t) { return "test"; };
    dev.reg                   = &reg;
    reg.api_version            = GGML_BACKEND_API_VERSION;
    reg.iface.get_name         = [](ggml_backend_reg_t) { return "ROCm"; };
    reg.iface.get_device_count = [](ggml_backend_reg_t) { return (size_t) 1; };
    reg.iface.get_device       = [](ggml_backend_reg_t, size_t) { return &dev; };
    ggml_backend_register(&reg);
}

// chats A, B, then A again: B may only be saved before A is restored if A stays, else A is read again from its start
static void test_fits_beside(testing & t) {
    g_drive = {};
    const size_t MiB = 1024*1024;
    for (const int64_t left : { (int64_t) (20*MiB), (int64_t) (20*MiB - 1) }) { // next to the margin: room for A and B, one byte less
        common_state_trim(); // buffers kept from the entries before this would count as room
        server_prompt_cache cache(0, 0);
        set_world(cache, 1000 + left, 1000);
        const auto A = make_prompt(1000, 10);
        const auto B = make_prompt(5000, 10);
        t.assert_true("A is saved", cache.alloc(A, 8*MiB, 2*MiB) != nullptr);
        const bool fits = cache.fits_beside(10*MiB, 0, 10);
        t.assert_equal("room for B next to A", !guard_on || left == (int64_t) (20*MiB), fits);
        t.assert_equal("checkpoints are in RAM already", fits, cache.fits_beside(10*MiB, 100*MiB, 10));
        t.assert_equal("A stays while it is asked", true, has(cache, 1000));
        cache.alloc(B, 8*MiB, 2*MiB);
        t.assert_equal("the save of B lets A go exactly when there was no room", fits, has(cache, 1000));
    }
    if (drive_on) {
        for (const int64_t room : { (int64_t) (10*MiB), (int64_t) (10*MiB - 1) }) {
            server_prompt_cache cache(0, 0);
            set_world(cache, INT64_MAX/2, 0);
            g_drive       = {};
            g_drive.limit = 1024*(int64_t) MiB;
            g_drive.room  = room;
            t.assert_equal("room on the drive with the page file", room == (int64_t) (10*MiB), cache.fits_beside(10*MiB, 0, 10));
            g_drive = {};
        }
    }
    server_prompt_cache cache(1, 0); // 1 MiB
    set_world(cache, INT64_MAX, 0);
    t.assert_equal("limit of the cache", true,  cache.fits_beside(MiB/2, MiB/2, 10));
    t.assert_equal("limit of the cache, one byte more", false, cache.fits_beside(MiB/2, MiB/2 + 1, 10));
    common_state_trim(); // the next tests count from zero
}

int main(int argc, char ** argv) {
    const bool rocm = argc > 1 && strcmp(argv[1], "rocm") == 0;
    drive_on = argc > 1 && strcmp(argv[1], "drive") == 0;
    if (drive_on) {
        argc = 1;
    }
    guard_on = argc < 2 || rocm;
#ifdef _WIN32
    _putenv_s("LLAMA_SERVER_RAM_GUARD", rocm ? "" : guard_on ? "1" : "0");
#else
    if (rocm) {
        unsetenv("LLAMA_SERVER_RAM_GUARD");
    } else {
        setenv("LLAMA_SERVER_RAM_GUARD", guard_on ? "1" : "0", 1);
    }
#endif
#ifdef _WIN32
    _putenv_s("LLAMA_SERVER_PAGEFILE_AHEAD_MIB", "1024");
    _putenv_s("LLAMA_SERVER_PAGEFILE_DRIVES", drive_on ? "C:\\=20480" : "");
#else
    setenv("LLAMA_SERVER_PAGEFILE_AHEAD_MIB", "1024", 1);
    drive_on ? setenv("LLAMA_SERVER_PAGEFILE_DRIVES", "C:\\=20480", 1) : unsetenv("LLAMA_SERVER_PAGEFILE_DRIVES");
#endif
    if (rocm) {
        register_rocm();
    }

    fprintf(stderr, "this host: room %.1f MiB, missing for 1 GiB more: %.1f MiB\n", server_host_ram_room()/1048576.0, server_host_ram_missing(1024*1024*KiB)/1048576.0);
    const int64_t t0 = ggml_time_us();
    for (int i = 0; i < 200; ++i) {
        server_host_ram_missing(0);
    }
    fprintf(stderr, "one reading takes %.1f us\n", (ggml_time_us() - t0)/200.0);

    server_host_ram_room_fn = world_room;
    server_host_commit_left_fn = world_commit;
    server_host_drive_room_fn  = world_drive;

    testing t(std::cerr);
    t.test("room",              test_room);
    t.test("macOS",             test_mac_rule);
    t.test("oldest go",         test_oldest_go);
    t.test("next stays",        test_next_stays);
    t.test("no room",           test_no_room);
    t.test("shared checkpoint", test_shared_checkpoint);
    t.test("margin for a chat", test_chat_margin);
    t.test("a chat that leaves its slot", test_chat_leaves);
    t.test("place of a checkpoint", test_ckpt_place);
    t.test("refused for RAM", test_refused);
    t.test("pool",              test_pool);
    t.test("drive with the page file", test_drive);
    t.test("fits beside",       test_fits_beside);
    t.test("replay",            test_replay);
    t.test("replay healthy",    test_replay_healthy);
    return t.summary();
}
