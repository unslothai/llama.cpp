// SPDX-License-Identifier: AGPL-3.0-only
//
// server_prompt_cache::alloc with LLAMA_SERVER_CACHE_CKPT_TRIM and LLAMA_SERVER_CACHE_KEEP_NEXT (both default off).
// the switches are read into ckpt_trim / keep_next when the cache is built; this test sets the fields directly,
// so the off path (today's behaviour) and the on path are checked in one process. no model required.

#include "testing.h"

#include "../tools/server/server-common.h"
#include "../tools/server/server-slot-sched.h"

#include <cstdlib>
#include <memory>
#include <string>

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

// sizes are in bytes: limit_size is set directly instead of through the MiB constructor argument
static server_prompt make_prompt(int n_tokens, int first_token, const std::vector<size_t> & ckpt_sizes) {
    llama_tokens tokens;
    for (int i = 0; i < n_tokens; ++i) {
        tokens.push_back(first_token + i);
    }

    server_prompt prompt;
    prompt.tokens = server_tokens(tokens, false);

    for (size_t i = 0; i < ckpt_sizes.size(); ++i) {
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        ckpt->n_tokens = (int64_t) i; // marks the checkpoint's age: 0 = oldest
        ckpt->pos_min  = 0;
        ckpt->pos_max  = 0;
        ckpt->data_tgt.resize(ckpt_sizes[i]);
        prompt.checkpoints.push_back(ckpt);
    }

    return prompt;
}

static server_prompt_cache make_cache(size_t limit_bytes, bool ckpt_trim, bool keep_next) {
    server_prompt_cache cache(0, 0);
    cache.limit_size = limit_bytes;
    cache.ckpt_trim  = ckpt_trim;
    cache.keep_next  = keep_next;
    cache.ckpt_keep  = 0; // as before, see test_ckpt_keep
    return cache;
}

static const server_prompt_cache_state * find(const server_prompt_cache & cache, int first_token) {
    for (const auto & state : cache.states) {
        if (state.prompt.tokens[0] == first_token) {
            return &state;
        }
    }
    return nullptr;
}

// a chat that stayed in its slot is saved after a newer one: in a full cache the older one goes, as if each had been saved after its last use
static void test_older_prompt(testing & t) {
    const auto old_chat = make_prompt(2000, 100000, {});
    const auto new_chat = make_prompt(2000, 200000, {});
    const auto title    = make_prompt(80,   300000, {});
    const auto run = [&](size_t limit, size_t keep, bool can_stay, const server_prompt & first) {
        auto cache = make_cache(limit, false, false);
        cache.ckpt_keep = keep;
        cache.t_last    = 20;
        cache.alloc(first, 100, 0);
        cache.can_stay  = can_stay;
        cache.t_last    = 10;
        cache.alloc(old_chat, 100, 0);
        return cache;
    };
    {
        auto cache = run(150, 2, false, new_chat);
        t.assert_true("the newer one stays", find(cache, 200000) != nullptr && find(cache, 100000) == nullptr);
        t.assert_equal("the older one does not stay in its slot", false, cache.refused);
    }
    t.assert_equal("it does next to a short request", true, run(150, 2, true, new_chat).refused);
    {
        auto cache = run(150, 0, false, new_chat);
        t.assert_true("0: as before", find(cache, 200000) == nullptr && find(cache, 100000) != nullptr);
    }
    {
        auto cache = run(150, 2, false, title);
        t.assert_true("a newer short one goes for a chat", find(cache, 300000) == nullptr && find(cache, 100000) != nullptr);
    }
    {
        auto cache = run(250, 2, false, new_chat);
        t.assert_true("room for both, the older one first", cache.states.size() == 2 && cache.states.front().prompt.tokens[0] == 100000);
        cache.t_last = 30;
        cache.alloc(make_prompt(2000, 400000, {}), 100, 0);
        t.assert_true("and it goes first", find(cache, 100000) == nullptr && find(cache, 200000) != nullptr && find(cache, 400000) != nullptr);
    }
}

// the checkpoints that a saved chat gives up in a full cache go back to the system: no new chat fits into their buffers
static void test_ckpt_keep_frees(testing & t) {
    const size_t mib = 1024*1024;
    common_state_trim();
    auto cache = make_cache(48*mib, false, false);
    cache.ckpt_keep = 2;
    cache.alloc(make_prompt(1000, 100000, { 8*mib, 8*mib, 8*mib, 8*mib }), 100, 0);
    t.assert_equal("nothing is kept beside the chat", (size_t) 0, common_state_trim());
    cache.alloc(make_prompt(1000, 200000, { 8*mib, 8*mib, 8*mib }), 100, 0);
    const auto * first = find(cache, 100000);
    t.assert_true("the first chat gave up checkpoints for the second", first != nullptr && first->prompt.checkpoints.size() < 4 && find(cache, 200000) != nullptr);
    t.assert_equal("their buffers are not kept", (size_t) 0, common_state_trim());
}

// the checkpoint at the end of the system prompt is not one of the older ones: the next new chat with the same system prompt starts there
static void test_ckpt_keep_system(testing & t) {
    const auto make = [](int first_token, int n_system, int last_user_pos) {
        auto res = make_prompt(1000, first_token, { 60, 60, 60, 60 }); // 100 + 240, without one of them 280
        int i = 0;
        for (auto & ckpt : res.checkpoints) {
            auto copy = std::make_shared<common_prompt_checkpoint>(*ckpt);
            copy->n_tokens = std::vector<int> { 500, 700, 900, 990 }[i++];
            ckpt = copy;
        }
        res.n_system      = n_system;
        res.last_user_pos = last_user_pos;
        return res;
    };
    const auto get = [](const server_prompt_cache & cache, int first_token) {
        std::vector<int64_t> res;
        if (const auto * state = find(cache, first_token)) {
            for (const auto & ckpt : state->prompt.checkpoints) {
                res.push_back(ckpt->n_tokens);
            }
        }
        return res;
    };
    using pos = std::vector<int64_t>;
    const auto run = [&](size_t limit, int n_system, int last_user_pos, bool other) {
        auto cache = make_cache(limit, false, false);
        cache.ckpt_keep = 2;
        cache.alloc(make(100000, n_system, last_user_pos), 100, 0);
        if (other) {
            cache.alloc(make(200000, n_system, last_user_pos), 100, 0);
        }
        t.assert_true("in the limit", cache.size() <= cache.limit_size);
        return get(cache, 100000);
    };
    t.assert_true("one is enough",                     run(620, 510, 900, true)  == pos({ 500, 900, 990 }));
    t.assert_true("no room with it: the chat goes",    run(550, 510, 900, true)  == pos());
    t.assert_true("not known: the oldest goes",        run(620, -1,  900, true)  == pos({ 700, 900, 990 }));
    t.assert_true("not known: the last two are left",  run(560, -1,  900, true)  == pos({ 900, 990 }));
    t.assert_true("the last one before its end",       run(620, 800, 900, true)  == pos({ 700, 900, 990 }));
    t.assert_true("too large for the cache",           run(290, 510, 900, false) == pos({ 500, 900, 990 }));
    t.assert_true("first message: it is the last user message as well", run(560, 510, 500, true) == pos({ 500, 990 }));

    auto prompt = make(100000, 510, 900);
    prompt.drop_old_ckpts(2, SIZE_MAX);
    t.assert_true("short of RAM: the last two stay", prompt.checkpoints.size() == 2 && prompt.checkpoints.front()->n_tokens == 900);
}

// a full cache gives up the older checkpoints of a prompt before the prompt
static void test_ckpt_keep(testing & t) {
    const auto make = [](size_t limit, size_t keep) {
        auto cache = make_cache(limit, false, false);
        cache.ckpt_keep = keep;
        return cache;
    };
    const auto a = make_prompt(1000, 100000, { 60, 60, 60, 60 }); // 100 + 240, with two of them 220
    const auto b = make_prompt(1000, 200000, { 60, 60, 60, 60 });
    const auto title = make_prompt(80, 300000, { 60 });           // 100 + 60
    const auto n = [](const server_prompt_cache_state * state) { return state == nullptr ? (size_t) 0 : state->prompt.checkpoints.size(); };
    {
        // two chats, room for both with two checkpoints each
        auto cache = make(440, 2);
        cache.alloc(a, 100, 0);
        t.assert_equal("room: nothing goes", (size_t) 4, n(find(cache, 100000)));
        t.assert_true("second chat is cached", cache.alloc(b, 100, 0) != nullptr);
        t.assert_equal("first chat: two are left",  (size_t) 2, n(find(cache, 100000)));
        t.assert_equal("second chat: two are left", (size_t) 2, n(find(cache, 200000)));
        t.assert_true("in the limit", cache.size() <= cache.limit_size);
        t.assert_equal("the chat itself keeps all", (size_t) 4, b.checkpoints.size());
        const auto * first = find(cache, 100000);
        t.assert_true("the newest stays", first != nullptr && first->prompt.checkpoints.back()->n_tokens == 3);

        auto before = make(440, 0);
        before.alloc(a, 100, 0);
        before.alloc(b, 100, 0);
        t.assert_true("0: the first chat went", find(before, 100000) == nullptr && n(find(before, 200000)) == 4);
    }
    {
        // the oldest gives up no more than needed
        auto cache = make(640, 2);
        cache.alloc(a, 100, 0);
        cache.alloc(b, 100, 0);
        t.assert_equal("one is enough", (size_t) 3, n(find(cache, 100000)));
        t.assert_equal("the new one keeps all", (size_t) 4, n(find(cache, 200000)));
    }
    {
        // a chat too large with all its checkpoints
        auto cache = make(250, 2);
        t.assert_true("cached", cache.alloc(a, 100, 0) != nullptr);
        t.assert_equal("two are left", (size_t) 2, n(find(cache, 100000)));
        t.assert_equal("not refused", false, cache.refused);
        auto stay = make(250, 2);
        stay.can_stay = true;
        t.assert_true("it stays in its slot if it can", stay.alloc(a, 100, 0) == nullptr && stay.refused);
        auto small = make(210, 2);
        t.assert_true("too large with two", small.alloc(a, 100, 0) == nullptr);
        t.assert_equal("refused, it stays in its slot", true, small.refused);
    }
    {
        // a title does not cost a chat its checkpoints, a chat can cost the title its place
        auto cache = make(400, 2);
        cache.alloc(title, 100, 0);
        cache.alloc(a, 100, 0);
        t.assert_true("the title went", find(cache, 300000) == nullptr);
        t.assert_equal("the chat keeps all", (size_t) 4, n(find(cache, 100000)));
        cache.alloc(title, 100, 0);
        t.assert_equal("the chat gives up two for it and stays", (size_t) 2, n(find(cache, 100000)));
        t.assert_true("title cached", find(cache, 300000) != nullptr);
    }
    {
        // chat, title, chat: the title goes, both chats stay
        auto cache = make(450, 2);
        cache.alloc(a, 100, 0);
        cache.alloc(title, 100, 0);
        cache.alloc(b, 100, 0);
        t.assert_true("both chats stay", find(cache, 100000) != nullptr && find(cache, 200000) != nullptr);
        t.assert_true("the title went", find(cache, 300000) == nullptr);
        // not a chat of 300 tokens: more than 1/8
        auto other = make(450, 2);
        other.alloc(a, 100, 0);
        other.alloc(make_prompt(300, 400000, { 60 }), 100, 0);
        other.alloc(b, 100, 0);
        t.assert_true("the oldest went", find(other, 100000) == nullptr && find(other, 400000) != nullptr && find(other, 200000) != nullptr);
    }
    {
        // no room for a second chat: it stays in its slot if it can, else the oldest one goes. A short prompt goes in any case
        auto cache = make(300, 2);
        cache.alloc(a, 100, 0);
        cache.can_stay = true;
        t.assert_true("refused", cache.alloc(b, 100, 0) == nullptr && cache.refused);
        t.assert_true("the first chat stays", find(cache, 100000) != nullptr);
        cache.can_stay = false;
        t.assert_true("cached", cache.alloc(b, 100, 0) != nullptr && !cache.refused);
        t.assert_true("the first chat went", find(cache, 100000) == nullptr);
        auto other = make(350, 2);
        other.alloc(title, 100, 0);
        other.can_stay = true;
        t.assert_true("in place of a title", other.alloc(b, 100, 0) != nullptr && find(other, 300000) == nullptr);
        // two chats in a full cache: the oldest one goes for a third, that does not stay in its slot
        auto full = make(600, 2);
        full.alloc(a, 100, 0);
        full.alloc(b, 100, 0);
        const auto c = make_prompt(1000, 400000, {});
        full.can_stay = true;
        full.n_stay   = 1;
        t.assert_true("the third chat is cached", full.alloc(c, 350, 0) != nullptr && !full.refused);
        t.assert_true("the oldest one went", find(full, 100000) == nullptr && find(full, 400000) != nullptr);
    }
    {
        // the next task restores the chat in the cache: the prompt of its slot does not push it out
        auto cache = make(300, 2);
        cache.alloc(a, 100, 0);
        cache.keep = &cache.states.front();
        t.assert_true("a title is not cached", cache.alloc(title, 100, 0) == nullptr);
        t.assert_true("the chat stays", find(cache, 100000) != nullptr);
        auto both = make(440, 2);
        both.alloc(a, 100, 0);
        both.keep = &both.states.front();
        t.assert_true("room for a second chat", both.alloc(b, 100, 0) != nullptr);
        t.assert_true("two checkpoints each", n(find(both, 100000)) == 2 && n(find(both, 200000)) == 2);
    }
    {
        // still no room: the oldest one goes
        auto cache = make(300, 2);
        cache.alloc(a, 100, 0);
        t.assert_true("cached", cache.alloc(b, 100, 0) != nullptr);
        t.assert_true("the oldest went", find(cache, 100000) == nullptr && find(cache, 200000) != nullptr);
        t.assert_true("in the limit", cache.size() <= cache.limit_size);
    }
}

static void test_ckpt_trim(testing & t) {
    // state 100 + checkpoints 3 x 60 = 280 > 200
    const auto prompt = make_prompt(50, 1000, { 60, 60, 60 });

    {
        auto cache = make_cache(200, false, false);
        t.assert_true("off: over-limit prompt is not cached", cache.alloc(prompt, 100, 0) == nullptr);
        t.assert_equal("off: cache stays empty", (size_t) 0, cache.states.size());
    }
    {
        auto cache = make_cache(200, true, false);
        const auto * cur = cache.alloc(prompt, 100, 0);
        t.assert_true("on: prompt is cached", cur != nullptr);
        if (cur != nullptr) {
            t.assert_equal("on: one checkpoint kept", (size_t) 1, cur->prompt.checkpoints.size());
            t.assert_equal("on: the newest is kept", (int64_t) 2, cur->prompt.checkpoints.front()->n_tokens);
            t.assert_true("on: entry fits", cache.size() <= cache.limit_size);
            t.assert_equal("on: tokens unchanged", (size_t) 50, cur->prompt.tokens.size());
        }
        t.assert_equal("on: the source prompt keeps all checkpoints", (size_t) 3, prompt.checkpoints.size());
    }
    {
        // the state alone does not fit: not cached either way
        auto cache = make_cache(90, true, false);
        t.assert_true("on: state over the limit is not cached", cache.alloc(prompt, 100, 0) == nullptr);
    }
    {
        // fits without trimming: all checkpoints kept, same as off
        auto cache = make_cache(400, true, false);
        const auto * cur = cache.alloc(prompt, 100, 0);
        t.assert_true("on, fits: cached", cur != nullptr && cur->prompt.checkpoints.size() == 3);
    }
    {
        // no limit: nothing trimmed
        auto cache = make_cache(0, true, false);
        const auto * cur = cache.alloc(prompt, 100, 0);
        t.assert_true("on, no limit: cached with all checkpoints", cur != nullptr && cur->prompt.checkpoints.size() == 3);
    }
}

// a new request takes the slot of a short prompt, not the one of a chat that waits longer
static void test_slot_of_short_prompt(testing & t) {
    server_slot_sched sched;
    sched.slot_prompt_similarity = 0.1f;
    const auto chat  = make_prompt(2000, 100000, {});
    const auto title = make_prompt(90, 300000, {});
    const auto other = make_prompt(1900, 400000, {});
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.tokens = make_prompt(2100, 200000, {}).tokens.clone();
    const auto run = [&](const server_prompt & second, size_t keep) {
        auto cache = make_cache(0, false, false);
        cache.ckpt_keep = keep;
        std::vector<server_slot_info> slots(2);
        slots[0].id = 0; slots[0].prompt = &chat;   slots[0].t_last_used = 1; slots[0].n_ctx = 4096;
        slots[1].id = 1; slots[1].prompt = &second; slots[1].t_last_used = 2; slots[1].n_ctx = 4096;
        return sched.select(slots, task, {}, &cache, 0, 4096).id_slot;
    };
    t.assert_equal("the slot of the title",  1, run(title, 2));
    t.assert_equal("two chats: the older one", 0, run(other, 2));
    t.assert_equal("0: the older one",       0, run(title, 0));

    // a title request that shares its first tokens with both chats, of which one is in the prompt cache
    const auto start = [&](int n) {
        auto tokens = make_prompt(n, 100000, {}).tokens.get_text_tokens();
        tokens.resize(130, 999999);
        task.tokens = server_tokens(tokens, false);
    };
    start(60);
    const auto empty = make_prompt(0, 0, {});
    t.assert_equal("an empty slot, not the one of the chat", 1, run(empty, 2));
    t.assert_equal("a short prompt, not the chat",           1, run(title, 2));
    t.assert_equal("two chats: the one that it shares with", 0, run(other, 2));
    t.assert_equal("0: the one that it shares with",         0, run(empty, 0));

    // a short request with the same system prompt goes on from it instead of reading it again
    start(100);
    t.assert_equal("the slot with the system prompt",        0, run(empty, 2));

    // the same next to a chat that is short itself
    {
        const auto question = make_prompt(300, 100000, {});
        auto cache = make_cache(0, false, false);
        std::vector<server_slot_info> slots(2);
        slots[0].id = 0; slots[0].prompt = &empty;    slots[0].t_last_used = 1; slots[0].n_ctx = 4096;
        slots[1].id = 1; slots[1].prompt = &question; slots[1].t_last_used = 2; slots[1].n_ctx = 4096;
        task.tokens = make_prompt(12, 100000, {}).tokens.clone();
        t.assert_equal("short questions in turn keep their slot", 1, sched.select(slots, task, {}, &cache, 0, 4096).id_slot);
    }

    // the next message of the chat still takes its slot
    task.tokens = make_prompt(2100, 100000, {}).tokens.clone();
    t.assert_equal("the slot of its chat", 0, run(empty, 2));
}

// an old version of a chat is only saved if no other chat has to go for it, and a refused one costs the other chat nothing
static void test_free_room(testing & t) {
    const auto other = make_prompt(1000, 1, { 20, 20, 20, 20 });
    const auto edited = make_prompt(1000, 100000, { 20, 20, 20, 20 });
    for (const size_t limit : { 300, 400 }) {
        auto cache = make_cache(limit, false, false);
        cache.ckpt_keep = 2;
        cache.alloc(other, 100, 0);
        t.assert_equal("room for both chats with all checkpoints", limit == 400, cache.make_idle_room(edited, 100));
        t.assert_true("the other chat stays with all its checkpoints", cache.states.size() == 1 && cache.states.front().prompt.checkpoints.size() == 4);
    }
}

// two chats with the same system prompt: the one with a checkpoint at its end is the better start for a third one
static void test_start_with_checkpoint(testing & t) {
    const auto make = [](int n_tokens, int n_ckpt) {
        auto tokens = make_prompt(1000, 1, {}).tokens.get_text_tokens();
        for (int i = 1000; i < n_tokens; i++) {
            tokens.push_back(100000*n_tokens + i);
        }
        auto prompt = make_prompt(1, 1, { 10 });
        prompt.tokens = server_tokens(tokens, false);
        auto ckpt = std::make_shared<common_prompt_checkpoint>(*prompt.checkpoints.front());
        ckpt->n_tokens = n_ckpt;
        ckpt->pos_min  = n_ckpt - 1;
        ckpt->pos_max  = n_ckpt - 1;
        prompt.checkpoints = { ckpt };
        return prompt;
    };
    const auto chat  = make(1500, 1490);
    const auto other = make(1100, 1000);
    const auto next  = make(1200, 1190);
    for (const bool only_ckpt : { false, true }) {
        auto cache = make_cache(0, false, false);
        cache.only_ckpt = only_ckpt;
        cache.alloc(other, 100, 0);
        t.assert_equal("the start with a checkpoint", only_ckpt, cache.has_better(chat, next.tokens, {}, 4096));
        t.assert_equal("the whole chat", false, cache.has_better(chat, chat.tokens, {}, 4096));

        auto cache_without = make_cache(0, false, false);
        cache_without.only_ckpt = only_ckpt;
        cache_without.alloc(make(1100, 1090), 100, 0);
        t.assert_equal("an empty slot takes a chat without one there", true, cache_without.has_better(server_prompt(), next.tokens, {}, 4096));
        t.assert_equal("a slot with the same start does not",         false, cache_without.has_better(chat, next.tokens, {}, 4096));
    }
}

static void test_keep_next(testing & t) {
    // A: a long agent prompt (state 150), H: a short helper prompt (state 100), limit 200: only one fits
    const auto agent  = make_prompt(1000, 1, {});
    const auto helper = make_prompt(10, 100000, {});

    {
        auto cache = make_cache(200, false, false);
        cache.alloc(agent, 150, 0);
        t.assert_true("off: helper is cached", cache.alloc(helper, 100, 0) != nullptr);
        t.assert_equal("off: agent evicted", (size_t) 1, cache.states.size());
        t.assert_equal("off: only the helper is left", 10, cache.states.front().prompt.n_tokens());
    }
    {
        auto cache = make_cache(200, false, true);
        cache.alloc(agent, 150, 0);
        cache.keep = &cache.states.front();
        t.assert_true("on: helper is not cached", cache.alloc(helper, 100, 0) == nullptr);
        t.assert_equal("on: agent kept", (size_t) 1, cache.states.size());
        t.assert_equal("on: agent kept (tokens)", 1000, cache.states.front().prompt.n_tokens());
    }
    {
        // A then B in the cache, limit 250: the save of H must evict one of them
        const auto other = make_prompt(20, 200000, {});

        auto off = make_cache(250, false, false);
        off.alloc(agent, 150, 0);
        off.alloc(other, 40, 0);
        off.alloc(helper, 100, 0);
        t.assert_equal("off: oldest (agent) evicted first", 20, off.states.front().prompt.n_tokens());

        auto on = make_cache(250, false, true);
        on.alloc(agent, 150, 0);
        on.alloc(other, 40, 0);
        on.keep = &on.states.front();
        t.assert_true("on: helper cached", on.alloc(helper, 100, 0) != nullptr);
        t.assert_equal("on: two entries", (size_t) 2, on.states.size());
        t.assert_equal("on: agent kept", 1000, on.states.front().prompt.n_tokens());
        t.assert_equal("on: helper stored", 10, on.states.back().prompt.n_tokens());
    }
    {
        // the protected entry is shorter than the prompt being saved: the protected one goes
        const auto small = make_prompt(10, 300000, {});
        auto cache = make_cache(200, false, true);
        cache.alloc(small, 150, 0);
        cache.keep = &cache.states.front();
        t.assert_true("on: longer prompt cached", cache.alloc(agent, 100, 0) != nullptr);
        t.assert_equal("on: shorter protected entry evicted", (size_t) 1, cache.states.size());
        t.assert_equal("on: longer prompt stored", 1000, cache.states.front().prompt.n_tokens());
        t.assert_true("on: keep cleared once evicted", cache.keep == nullptr);
    }
}

static void test_both(testing & t) {
    // the agent loop that motivated the switches: the agent prompt only fits with its checkpoints trimmed, and a
    // helper request saved between two agent turns must not push it out
    const auto agent  = make_prompt(1000, 1, { 60, 60, 60 });
    const auto helper = make_prompt(10, 100000, {});

    for (int arm = 0; arm < 4; ++arm) {
        const bool trim = arm & 1;
        const bool keep = arm & 2;

        auto cache = make_cache(250, trim, keep);
        cache.alloc(agent, 150, 0);
        if (keep && !cache.states.empty()) {
            cache.keep = &cache.states.front();
        }
        cache.alloc(helper, 100, 0);
        cache.keep = nullptr;

        bool agent_cached = false;
        for (const auto & s : cache.states) {
            agent_cached = agent_cached || s.prompt.n_tokens() == 1000;
        }
        t.assert_equal("agent prompt survives (trim=" + std::to_string(trim) + ", keep=" + std::to_string(keep) + ")",
                trim && keep, agent_cached);
    }
}

static void test_env(testing & t) {
    // run in this order: each setenv is read by the next make_cache
    set_env("LLAMA_SERVER_CACHE_CKPT_TRIM", nullptr);
    set_env("LLAMA_SERVER_CACHE_KEEP_NEXT", nullptr);
    set_env("LLAMA_SERVER_CACHE_HYBRID_KEEP", nullptr);
    {
        server_prompt_cache cache(1, 0);
        t.assert_true("unset: both off", !cache.ckpt_trim && !cache.keep_next);
    }
    set_env("LLAMA_SERVER_CACHE_CKPT_TRIM", "0");
    {
        server_prompt_cache cache(1, 0);
        t.assert_true("=0: off", !cache.ckpt_trim);
    }
    set_env("LLAMA_SERVER_CACHE_CKPT_TRIM", "1");
    {
        server_prompt_cache cache(1, 0);
        t.assert_true("trim only", cache.ckpt_trim && !cache.keep_next);
    }
    set_env("LLAMA_SERVER_CACHE_CKPT_TRIM", nullptr);
    set_env("LLAMA_SERVER_CACHE_HYBRID_KEEP", "1");
    {
        server_prompt_cache cache(1, 0);
        t.assert_true("hybrid keep: both on", cache.ckpt_trim && cache.keep_next);
    }
    set_env("LLAMA_SERVER_CACHE_HYBRID_KEEP", nullptr);
    for (const char * keep : { (const char *) nullptr, "", "0", "2" }) {
        set_env("LLAMA_SERVER_CACHE_KEEP_CKPT", keep);
        t.assert_equal("checkpoints go before a chat only if asked for", (size_t) (keep != nullptr && *keep == '2' ? 2 : 0), server_prompt_cache(1, 0).ckpt_keep);
    }
    set_env("LLAMA_SERVER_CACHE_KEEP_CKPT", nullptr);
}

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("ckpt_trim", test_ckpt_trim);
    t.test("ckpt_keep", test_ckpt_keep);
    t.test("ckpt_keep gives memory back", test_ckpt_keep_frees);
    t.test("older prompt", test_older_prompt);
    t.test("ckpt_keep of a system prompt", test_ckpt_keep_system);
    t.test("slot of a short prompt", test_slot_of_short_prompt);
    t.test("free room", test_free_room);
    t.test("keep_next", test_keep_next);
    t.test("start with a checkpoint", test_start_with_checkpoint);
    t.test("both",      test_both);
    t.test("env",       test_env);

    return t.summary();
}
