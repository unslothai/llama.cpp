// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

#include "server-common.h"
#include "server-task.h"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

// which context checkpoints of a prompt are worth a pass of their own over the weights
// a checkpoint saves a later request the tokens between it and the restart point before it. A few tokens more in a batch that
// runs anyway cost less than a batch of their own now, plus the copy of the state
// env: LLAMA_SERVER_CKPT_MIN_SPAN=END[,USER] (default 0 = off: cut at every point)
struct server_ckpt_span {
    int32_t n_end  = 0; // near the end of the prompt: only the next turn or a retry can use the checkpoint
    int32_t n_user = 8; // at a user message: every new chat with the same system prompt uses it

    bool enabled() const {
        return n_end > 0;
    }

    static server_ckpt_span parse(const char * value);
};

struct server_ckpt_restart {
    int64_t n_tokens; // a later request restarts from here at best if no further checkpoint is created
    bool    at_start; // that checkpoint does not exist yet: it has to be created at the start of the current batch
};

// a checkpoint that was given up to make room for one at a fork: without the forks it would still be there
struct server_ckpt_given_up {
    int64_t n_tokens;
    int     id_task;
    size_t  size;
};

// What a prompt has because of LLAMA_SERVER_CKPT_FORK_MIN, next to its checkpoints. The checkpoints that it would have without forks are the ones in the
// list that are not extra and the given up ones: every choice is made for those (`before`), so that they are the same as without forks.
struct server_ckpt_forks {
    using ckpt_list = std::list<std::shared_ptr<const common_prompt_checkpoint>>;

    // most tokens that a prompt evaluates again in place of going back to a given up checkpoint
    static constexpr int64_t n_loss_max = 512;

    // tokens of the checkpoints made where two prompts parted, -1 if none: at the end of the fixed start of a chat, which every compaction goes back to,
    // and the last one made far behind it (another chat with a longer start)
    std::array<int64_t, 2> n_fork = { -1, -1 };

    // tokens of the checkpoints that would be gone without forks, but a prompt goes back to them in place of a given up one right behind them
    std::vector<int64_t> stand_in;

    // in the order of their tokens. shared by the copies of a prompt like the checkpoints
    std::vector<std::shared_ptr<const server_ckpt_given_up>> given_up;

    // where the last user message starts and where the prompt ends (then comes the answer), in tokens, -1: not known. An edit of the last message goes
    // back to the first one, a new message after an answer whose reasoning is cut to the second one
    int64_t n_last_user  = -1;
    int64_t n_prompt_end = -1;

    // Whether the checkpoints stay spread over the chat. By default they do not, the oldest ones go: with a short list an edit of one of the last messages would
    // read thousands of tokens again.
    // env: LLAMA_SERVER_CKPT_SPREAD=N, spread with --ctx-checkpoints N or more (1: always), 0: never
    static constexpr int32_t n_spread_min = 0;
    static bool use_spread(int32_t n_ctx_checkpoints, const char * env) {
        const int32_t n_min = env != nullptr && *env != '\0' ? atoi(env) : n_spread_min;
        return n_min > 0 && n_ctx_checkpoints >= n_min;
    }
    bool is_spread = true;

    bool is_fork(int64_t n_tokens) const {
        return n_tokens == n_fork[0] || n_tokens == n_fork[1];
    }

    // it would not be there without forks
    bool is_extra(int64_t n_tokens) const;

    // the checkpoints that there would be without forks
    struct before {
        int64_t n_tokens;
        int     id_task;
        size_t  size;
    };
    std::vector<before> get_before(const ckpt_list & checkpoints) const;

    // the tokens of the last one of them, -1 if none
    int64_t last_before(const ckpt_list & checkpoints) const;

    // there will be one at n_tokens without forks as well: if there is an extra one, it is not extra any more
    void set_before(int64_t n_tokens);

    // drops one that would be dropped without forks
    void drop_before(ckpt_list & checkpoints, int64_t n_tokens);

    // is_spread = false: before a checkpoint at n_new, the ones of the current task, of the last min_step tokens and the oldest one are kept, else only the newest
    // one of every min_step span. Then the oldest ones go until there is room for one more in n_max. An idle chat (id_task -1) gives up one as with is_spread
    // is_spread = true: the ones of the current task, of the last min_step tokens and the oldest one are kept, else as few as leave no gap wider
    // than min_step or, far back, a quarter of the way back to n_new. Then, until there is room for one more in n_max, the one goes that costs least to be
    // without. The newest one stays (in the answer: the one at n_new), with room for it also the last one of the prompt (n_max > 2) and the one at the last user
    // message (n_max > 3). id_task -1: an idle chat gives one up, then nothing is added and these two stay down to a list of 2
    void make_room(ckpt_list & checkpoints, int64_t n_new, int id_task, int64_t n_kept, int64_t min_step, int32_t n_max,
            const std::function<void(const before & cur, bool full)> & on_drop);

    // tokens evaluated again by a prompt that parts right behind this checkpoint or a given up one that relies on it, once it is given up. -1: it has to stay
    int64_t get_loss(const ckpt_list & checkpoints, int64_t n_tokens) const;

    void give_up(ckpt_list & checkpoints, std::shared_ptr<const server_ckpt_given_up> gone);

    // adds a checkpoint at a fork: the first one stays, a second one takes the place of the last second one
    void add_fork(ckpt_list & checkpoints, std::shared_ptr<const common_prompt_checkpoint> ckpt);

    // drops the checkpoints at forks
    void drop_forks(ckpt_list & checkpoints);

    // the prompt is cut: what lies behind n_tokens is gone in any case
    void keep_first(ckpt_list & checkpoints, int64_t n_tokens);

  private:
    void insert(std::shared_ptr<const server_ckpt_given_up> gone);
    // drops the stand-ins that nothing relies on
    void tidy(ckpt_list & checkpoints);
};

// Checkpoints at forks take no memory of their own: the saved states take at no time more than their peak would have been without them. Where they
// would, an ordinary checkpoint in the middle of a chat is given up for each, if a little before it there is another one to go back to. Without one the
// checkpoint at the fork is not made, or dropped.
struct server_ckpt_budget {
    using ckpt_list = server_ckpt_forks::ckpt_list;

    // the checkpoints of one prompt, in a slot or in the prompt cache
    struct view {
        ckpt_list         * checkpoints;
        server_ckpt_forks * forks;
        int64_t             last_user_pos;
        int64_t             n_restart = -1; // the next task goes back to this one
    };

    struct usage {
        size_t now    = 0;
        size_t before = 0; // without forks
        size_t extra  = 0; // checkpoints that would not be there without forks
    };

    size_t peak  = 0; // most bytes of saved states at once, without forks
    size_t extra = 0; // bytes that forks may add to it (LLAMA_SERVER_CKPT_FORK_RAM_MIB)

    // a checkpoint in two views is counted once. n_bytes: other saved states, the same with and without forks
    static usage measure(const std::vector<view> & views, size_t n_bytes);

    usage note(const std::vector<view> & views, size_t n_bytes) {
        const auto res = measure(views, n_bytes);
        peak = std::max(peak, res.before);
        return res;
    }

    // make room for n_now more bytes, of which n_before would come without forks as well. views: the ones to take from first come first, the running chat last.
    // may_drop: drop forks when no ordinary checkpoint is left to give up, else nothing is changed then. false: no room
    bool settle(const std::vector<view> & views, size_t n_bytes, size_t n_now, size_t n_before, bool may_drop);

  private:
    bool give_up(const std::vector<view> & views, size_t n_bytes, size_t n_now, size_t n_before, bool may_drop);
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    // tokens before the first user message (the system prompt), -1 if not known
    // the disk cache keeps a checkpoint there, other prompts with the same system prompt can use it
    int32_t n_system = -1;
    int32_t last_user_pos = -1;

    server_ckpt_forks forks;

    int32_t last_user_end = -1;

    // the checkpoint at the end of the fixed start is still there
    bool has_fork() const;

    // tokens of the last checkpoint that would be there without forks, -1 if none
    int64_t last_ckpt() const {
        return forks.last_before(checkpoints);
    }

    void clear() {
        tokens.clear();
        checkpoints.clear();
        n_system = -1;
        last_user_pos = -1;
        forks = {};
        last_user_end = -1;
    }

    int n_tokens() const {
        return tokens.size();
    }

    // the checkpoint at the end of the system prompt, which every new chat with the same one starts from
    const common_prompt_checkpoint * system_ckpt() const;

    // whether that one is apart from the last two that the next message of this chat needs
    bool has_system_ckpt() const;

    // the checkpoint that goes first when RAM is short: one at a fork, else the oldest, but the one at the last user message only if it is alone,
    // and the one at the end of the system prompt after all but the last two
    std::list<std::shared_ptr<const common_prompt_checkpoint>>::iterator first_ckpt_to_drop();

    // gives up the oldest checkpoints but the last n_keep, until `need` bytes are free. returns the bytes that came back: none for one that a cached prompt shares
    size_t drop_old_ckpts(size_t n_keep, size_t need);

    // place for a new checkpoint of this size with SERVER_HOST_RAM_MARGIN_CHAT left, if it must be by giving up an older one
    // given: bytes that this prompt gave up for it already. false: no place, and every checkpoint is still there
    bool make_ckpt_place(size_t size, size_t given);

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
            n_system,
            last_user_pos,
            forks,
            last_user_end,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;

    // n_start: prompt tokens before the current batch
    // can_start: the memory holds a state that a checkpoint at n_start can save
    // n_min: a checkpoint at n_start is not worth it this close to the last one
    server_ckpt_restart ckpt_restart(int64_t n_start, bool can_start, int32_t n_min) const;

    int32_t get_shareable_prefix(const server_tokens & input, bool exact) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    // Extra per-sequence state for RAM restores, such as the last MTP hidden row.
    std::vector<uint8_t> spec;

    // of the state, with LLAMA_SERVER_IDLE_SAVE of the buffers that hold it: they count against --cache-ram
    static size_t size_of(size_t size_main, size_t size_drft, size_t size_spec);
    size_t size() const {
        return size_of(main.size(), drft.size(), spec.size());
    }
};

// the state of an idle slot, copied in steps before anything needs it (LLAMA_SERVER_IDLE_SAVE): it becomes a cache entry when it is complete,
// and a save that comes earlier only copies the rest
struct server_prompt_staged {
    int     id_slot     = -1;
    int64_t t_last_used = -1;
    size_t  n_tokens    = 0;
    size_t  n_done      = 0; // bytes of data.main, then of data.drft

    server_prompt_data data;

    bool matches(int id, int64_t t, size_t n, size_t size_main, size_t size_drft) const {
        return id_slot == id && t_last_used == t && n_tokens == n && data.main.size() == size_main && data.drft.size() == size_drft;
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += server_prompt_data::size_of(ckpt->data_tgt.size(), ckpt->data_dft.size(), ckpt->data_spec.size());
        }

        return res;
    }

    // without forks: what the limits of the cache are for, so that it keeps the same prompts
    size_t size_before() const;

    // when the chat was last used, see server_prompt_cache::t_last
    int64_t t_last = INT64_MAX;
};

// value of a LLAMA_SERVER_CACHE_* switch: on when `name` or LLAMA_SERVER_CACHE_HYBRID_KEEP is a non-zero integer
static inline bool server_prompt_cache_env(const char * name) {
    for (const char * var : { name, "LLAMA_SERVER_CACHE_HYBRID_KEEP" }) {
        const char * env = getenv(var);
        if (env != nullptr && atoi(env) != 0) {
            return true;
        }
    }
    return false;
}

// prompt cache on disk, one file per prompt in a flat directory: {compat}-{prompt hash}.cache
// file: header | tokens | state | draft state | checkpoints
// the directory can be shared by many servers, every operation holds a lock on it

struct server_prompt_cache_disk_entry {
    std::string name;

    size_t size = 0; // in bytes
    std::filesystem::file_time_type t_used;

    // empty for unreadable files and other compat ids, these still count towards the size limit
    server_tokens tokens;
};

struct server_prompt_cache_disk {
    // compat: 16 hex chars, changes when the saved states can no longer be used (other model, mmproj, etc.)
    // limit_size: in bytes, 0 = no limit
    server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd);

    // the files as of the last operation, another server can change them at any time
    const std::list<server_prompt_cache_disk_entry> & get_entries() const { return entries; }

    size_t size() const;

    server_prompt_cache_disk_stats get_stats() const;

    // shorter prompts are not saved, and a file is not read to gain fewer tokens than this
    int32_t min_tokens = 0;

    // the lora config at startup, the disk only holds the states made with it
    std::vector<common_adapter_lora_info> lora;

    // removes the saved prompts that are a prefix of this one, then the oldest files if over the limit
    bool save(const server_prompt_cache_state & state);

    // loads the saved prompt that shares the longest prefix with the tokens
    // n_prefix_min: the saved prompt must share over min_tokens more tokens than this
    // n_tokens_max: longer saved prompts are skipped
    // f_keep_min: fraction of the slot or RAM prompt kept by the best match so far
    bool load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min = -1.0f);

    // same match as load(), but only among the files that are already known: the directory is not accessed
    bool has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

private:
    using entry_list = std::list<server_prompt_cache_disk_entry>;

    // reads the directory again, the lock must be held
    void refresh();

    // the prompts are compared by their tokens in RAM, no file is read
    entry_list::iterator find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

    bool read(entry_list::iterator it, server_prompt_cache_state & state);

    entry_list::iterator remove(entry_list::iterator it);

    // marks the entry as the most recently used one
    void touch(entry_list::iterator it);

    std::filesystem::path dir;
    std::string compat;
    size_t limit_size;
    bool has_mtmd;

    // oldest first
    entry_list entries;

    std::string lock_path;
    std::filesystem::file_time_type dir_mtime = std::filesystem::file_time_type::min();

    server_prompt_cache_disk_stats stats;
};

// id of everything that makes a saved state unusable when it changes
std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft);

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
        if (idle_save && limit_size > 0) {
            common_state_set_limit(limit_size, /*exact*/ true); // together with the states, see n_free()
        }
    }

    // LLAMA_SERVER_IDLE_SAVE=1: an idle server copies the chats of its slots here at once, not when another chat starts and waits for it, and keeps
    // buffers for the next checkpoints ready. All of it counts against limit_size
    // 2 (test knob): a copy takes three steps and stops after each as if a request had come
    static int get_idle_save();
    const int idle_save = get_idle_save();

    std::list<server_prompt_cache_state> states;

    // optional, the states that are dropped from the RAM are saved there
    std::unique_ptr<server_prompt_cache_disk> disk;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    // env: LLAMA_SERVER_CACHE_KEEP_CKPT, 0 by default, 2 is the value to turn it on. It saves reading chats again, and the server can need about an eighth more RAM then (9B model, --cache-ram 8192). When the cache is full, the oldest prompt gives up its older checkpoints but this many, and the one at the end of the system prompt, before it goes
    // as a whole, and a new one too if that saves a prompt worth it. Its next message starts from the last two (the last user message and the newest).
    // Short prompts (at most 1024 tokens and 1/8 of the oldest one) go before it, and the entry that the next task restores stays (`keep`).
    // 0: only whole prompts go, and one that is too large with all its checkpoints is not cached, as before
    size_t ckpt_keep = get_ckpt_keep();
    static size_t get_ckpt_keep();

    // a prompt of n tokens is not worth much next to a chat of n_chat: reading it again costs little
    static constexpr int n_short = 1024;
    static bool is_short(int n, int n_chat) {
        return n <= n_short && n < n_chat/8;
    }

    // the prompt that alloc() gets can stay in its slot: alloc() refuses it (`refused`) when the RAM is short, and when another chat would have to go for it
    // and the cache holds at most n_stay others
    bool   can_stay = false;
    size_t n_stay   = SIZE_MAX;

    // when the prompt that alloc() gets was last used, in us. In a full cache it does not take the place of a chat that was used after it
    int64_t t_last = INT64_MAX;

    // env: LLAMA_SERVER_CACHE_HYBRID_KEEP=1 turns on both switches below; each one also has its own variable.
    // both are default off, and with both off the cache behaves exactly as before.

    // env: LLAMA_SERVER_CACHE_CKPT_TRIM=1
    // when a prompt's state plus its context checkpoints exceeds limit_size but the state alone fits, alloc()
    // drops the oldest checkpoints from the cached copy until it fits, instead of not caching the prompt at all
    bool ckpt_trim = server_prompt_cache_env("LLAMA_SERVER_CACHE_CKPT_TRIM");

    // env: LLAMA_SERVER_CACHE_KEEP_NEXT=1
    // update_prompt_cache sets `keep` to the entry the next task on the slot restores, around the slot's save
    bool keep_next = server_prompt_cache_env("LLAMA_SERVER_CACHE_KEEP_NEXT");

    // an entry alloc() must not evict to make room (nullptr = none). if it is the only entry left to evict,
    // the one with fewer tokens goes: either the new prompt is not cached, or `keep` is evicted
    const server_prompt_cache_state * keep = nullptr;

    size_t size() const;
    size_t size_before() const; // see server_prompt_cache_state

    // drops checkpoints at forks until n_more bytes fit, from the oldest prompt on
    void drop_forks(size_t n_more);

    size_t n_tokens() const;

    // the task that is about to restore a state after the next alloc(), if any: when RAM is short (server-host-ram.h), that state is not dropped
    const server_tokens *                          next_tokens = nullptr;
    const std::vector<common_adapter_lora_info> *  next_lora   = nullptr;

    // gives at least n_bytes of RAM back if it can: unused buffers first, then the oldest states but `stay`. returns what it gave back
    // is_drive: for the log, the drive with the page file is short and not the RAM
    size_t release_ram(size_t n_bytes, const server_prompt_cache_state * stay = nullptr, bool is_drive = false);

    // the newest state, if SERVER_HOST_RAM_MARGIN_CHAT is left with `need` bytes more: without it, two chats in turn on one slot are read again each time.
    // nullptr: no such state or room, or LLAMA_SERVER_RAM_KEEP_CKPT=0
    const server_prompt_cache_state * last_chat(size_t need) const;

    // ready: take these buffers for the state instead of new ones
    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft, server_prompt_data * ready = nullptr,
            std::vector<uint8_t> data_spec = {});

    server_prompt_staged staged;

    // whether a state of this size can be added while no request needs the room: the prompt is not cached yet and no other prompt has to go.
    // the cached prompts that this one contains are removed then
    bool make_idle_room(const server_prompt & prompt, size_t state_size);

    // whether states of this size can be added without giving up any cached prompt: neither the limit of the cache, nor the RAM, nor the drive with the
    // page file is in the way. size_ckpts: checkpoints that come with the states, they are in RAM already
    bool fits_beside(size_t size, size_t size_ckpts, size_t n_tok) const;

    // the last alloc() did not take the state: no RAM for it, or larger than limit_size (and not: in the cache already)
    bool refused = false;

    // removes the cached states of this chat, also those of its earlier turns
    void forget(const server_prompt & prompt);

    // what is left of limit_size, for buffers that are kept ready
    size_t n_free() const {
        return limit_size > 0 ? limit_size - std::min(limit_size, size() + staged.data.size()) : SIZE_MAX;
    }

    // the memory of the model goes back only to a checkpoint (recurrent state, sliding window), and the window (0 with a recurrent state)
    bool    only_ckpt = false;
    int32_t n_swa     = 0;

    // the tokens that do not have to be read again of the lcp ones that the prompt shares with a longer new one
    int n_reused(const server_prompt & prompt, const server_tokens & tokens_new, int lcp) const;

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_best) const;

    // true if load() can find a better starting point than `prompt`, in the RAM or on disk
    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot) const;

    // restore the result of find_better into the slot `id_slot`
    // n_ctx_slot: longer prompts are not loaded from the disk
    // data_spec: set if a state was restored, empty if that one has no drafter state (it came from the disk)
    // need_cells: the tokens of the saved prompt if it was not restored because the KV cache has no room for them, else 0
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot, std::optional<std::vector<uint8_t>> * data_spec = nullptr, int32_t * need_cells = nullptr);

    void update();

    // saves all the states to disk, they stay in the RAM
    void flush_to_disk();

private:
    // drops the oldest states if the system runs short of RAM with the new state of `need` bytes. false: there is no room for it
    bool make_ram_room(const server_prompt & prompt, size_t need);

    void save_to_disk(const server_prompt_cache_state & state);

    void pop_oldest();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // for logging and the KV preemption policy

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;

    int32_t n_ctx = 0;

    // the slot runs a task whose prompt a new task can copy, see select_donor()
    bool can_donate = false;

    // tokens of the task that are processed, -1 if the task has not started yet
    int32_t n_task_done = -1;
    // KV preemption
    bool is_running = false; // processes its prompt or generates
    bool is_paused = false; // paused because the KV cache was full, its cells are freed
    bool is_alora = false;
    bool is_text_only = true; // the tokens can be replayed from the history, media chunks cannot
    bool audio_wait = false;
    uint64_t preempt_epoch = 0; // number of released requests when it was paused
    int32_t n_preempt_tokens = 0; // tokens that a paused request has to recompute
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;

    // the task goes on with more than half of the slot state and the cache has no better start for it, as after an edit of the last message:
    // the old state is worth a save, but not the place of another chat
    bool only_free_room = false;
};

// a busy slot that has, or will have, the start of the prompt of a new task
struct server_slot_donor {
    int id_slot = -1; // -1 if there is none

    // tokens shared with the new task, the task waits until the donor has them
    int32_t n_tokens = 0;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // a donor must give at least this many tokens more than the slot of the task already has
    int32_t n_donor_min = 256;

    // a short request leaves a long chat in its slot if it reads at most this many shared tokens again in another one
    static constexpr int32_t n_start_again = 64;

    // another conversation takes the slot: its state is saved only if at least this many tokens would be lost
    int32_t n_save_min = 256;

    // the memory can only be copied as a whole: the donor must end a batch exactly at the end of the shared tokens
    bool donor_exact = false;

    // env: LLAMA_SERVER_PASS_PAUSED (0 = off, the default; 1 = on; N > 1 = on, and N tokens are counted for a reply without a limit), see can_pass_paused()
    // 1 counts 1024 tokens, or 256 where --preempt-ram parks the requests
    int32_t pass_paused = 0;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    // no slot while a request is paused, unless can_pass_paused()
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache, uint64_t n_release = 0, int32_t n_ctx = 0) const;

    // the tokens that a request may write while an older one is paused. 0 = it has a limit of its own that it ends at
    // clients send the whole context as the limit when the user has not set one: it says nothing about the length of the reply
    int32_t n_pass_max(const server_task & task, int32_t n_ctx) const;

    // requests that share cells or hold media wait as before
    static bool is_pass_task(const server_task & task);

    // may this new request start although others are paused? one at a time, only while no paused request can resume, and only if its
    // prompt and its reply fit next to the running requests and also next to each paused one, so that it is not in the way of a resume
    // when it writes more than that, it is the request that is paused, as the newest one
    bool can_pass_paused(const std::vector<server_slot_info> & slots, const server_task & task, uint64_t n_release, int32_t n_ctx) const;

    // id_slot: the slot of the task
    // n_have: tokens of the task that its slot already has
    server_slot_donor select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const;
    // the KV cache is full: the request to pause so that the token of the slot `id_failed` can get a cell, -1 if none can be paused
    // n_undecoded: for each slot, the tokens in the batch that are not decoded yet, so they have no cells
    int select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const;

    // a paused request resumes after another request is released and its tokens fit next to the running ones, or when no other request can release cells
    // n_release: number of released requests so far, n_ctx: size of the KV cache in tokens
    bool can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const;
};
