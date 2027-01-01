// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "server-slot-sched.h"

#include "common.h"
#include "file-lock.h"
#include "hash/hash.h"
#include "llama.h"
#include "../../src/llama-ext.h" // staging API: llama_state_seq_set_data_cells
#include "log.h"
#include "server-host-ram.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <cinttypes>
#include <iterator>
#include <regex>
#include <unordered_set>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    // a SWA cache that still holds position 0 has evicted nothing: it holds the whole prefix, also when that is shorter than the window
    // env: LLAMA_SERVER_SWA_LIVE_REUSE (default 1, 0: such a prompt goes back to a checkpoint)
    const char * env_live = getenv("LLAMA_SERVER_SWA_LIVE_REUSE");
    const bool   live     = n_swa > 0 && pos_min == 0 && (env_live == nullptr || atoi(env_live) != 0);

    if (pos_min < pos_min_thold || live) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

bool server_prompt::has_fork() const {
    return std::any_of(checkpoints.begin(), checkpoints.end(), [&](const auto & c) { return c->n_tokens == forks.n_fork[0]; });
}

static size_t server_ckpt_size(const common_prompt_checkpoint & c) {
    return server_prompt_data::size_of(c.data_tgt.size(), c.data_dft.size(), c.data_spec.size());
}

bool server_ckpt_forks::is_extra(int64_t n_tokens) const {
    return is_fork(n_tokens) || std::find(stand_in.begin(), stand_in.end(), n_tokens) != stand_in.end();
}

std::vector<server_ckpt_forks::before> server_ckpt_forks::get_before(const ckpt_list & checkpoints) const {
    std::vector<before> res;
    auto it = given_up.begin();
    const auto add_given_up = [&](int64_t n_tokens) {
        for (; it != given_up.end() && (*it)->n_tokens < n_tokens; ++it) {
            res.push_back({ (*it)->n_tokens, (*it)->id_task, (*it)->size });
        }
    };
    for (const auto & c : checkpoints) {
        if (!is_extra(c->n_tokens)) {
            add_given_up(c->n_tokens);
            res.push_back({ c->n_tokens, c->id_task, server_ckpt_size(*c) });
        }
    }
    add_given_up(INT64_MAX);
    return res;
}

int64_t server_ckpt_forks::last_before(const ckpt_list & checkpoints) const {
    const auto it = std::find_if(checkpoints.rbegin(), checkpoints.rend(), [&](const auto & c) { return !is_extra(c->n_tokens); });
    const int64_t n_last = it == checkpoints.rend() ? -1 : (*it)->n_tokens;
    return given_up.empty() ? n_last : std::max(n_last, given_up.back()->n_tokens);
}

void server_ckpt_forks::set_before(int64_t n_tokens) {
    std::replace(n_fork.begin(), n_fork.end(), n_tokens, (int64_t) -1);
    stand_in.erase(std::remove(stand_in.begin(), stand_in.end(), n_tokens), stand_in.end());
}

void server_ckpt_forks::tidy(ckpt_list & checkpoints) {
    stand_in.erase(std::remove_if(stand_in.begin(), stand_in.end(), [&](int64_t n) {
        // the next one to go back to
        int64_t next = INT64_MAX;
        for (const auto & c : checkpoints) {
            next = c->n_tokens > n && !is_fork(c->n_tokens) ? std::min(next, c->n_tokens) : next;
        }
        if (std::any_of(given_up.begin(), given_up.end(), [&](const auto & g) { return g->n_tokens > n && g->n_tokens < next; })) {
            return false;
        }
        checkpoints.remove_if([&](const auto & c) { return c->n_tokens == n; });
        return true;
    }), stand_in.end());
}

void server_ckpt_forks::drop_before(ckpt_list & checkpoints, int64_t n_tokens) {
    const auto it = std::find_if(given_up.begin(), given_up.end(), [&](const auto & g) { return g->n_tokens == n_tokens; });
    if (it != given_up.end()) {
        given_up.erase(it);
    } else {
        stand_in.push_back(n_tokens); // it goes at once if nothing relies on it
    }
    tidy(checkpoints);
}

void server_ckpt_forks::make_room(ckpt_list & checkpoints, int64_t n_new, int id_task, int64_t n_kept, int64_t min_step, int32_t n_max,
        const std::function<void(const before & cur, bool full)> & on_drop) {
    auto ckpts = get_before(checkpoints);

    const auto drop = [&](const before & cur, bool full) {
        on_drop(cur, full);
        drop_before(checkpoints, cur.n_tokens);
    };

    if (!is_spread && id_task >= 0) {
        int64_t next = n_new;
        for (auto it = ckpts.end(); it != ckpts.begin(); ) {
            --it;

            const bool keep = it->id_task == id_task || it->n_tokens == n_kept || it == ckpts.begin() ||
                it->n_tokens + min_step >= n_new || it->n_tokens + min_step <= next;

            if (!keep) {
                drop(*it, false);
                it = ckpts.erase(it);
                continue;
            }

            next = it->n_tokens;
        }

        for (size_t i = 0; i + n_max <= ckpts.size(); ++i) {
            drop(ckpts[i], true);
        }
        return;
    }

    // the last one of the prompt, before the answer
    const auto is_prompt_end = [&](size_t i) {
        return ckpts[i].n_tokens <= n_prompt_end && (i + 1 == ckpts.size() || ckpts[i + 1].n_tokens > n_prompt_end);
    };

    // from the oldest one: one goes if its neighbours are close enough to each other without it, min_step tokens or a quarter of the way back to n_new.
    // (seen from the end, a checkpoint that leaves the last min_step tokens always had a newer one closer than min_step, and none of them stayed)
    int64_t prev = -1;
    for (size_t i = 0; i < ckpts.size(); ) {
        const auto  & cur    = ckpts[i];
        const int64_t n_back = n_new - cur.n_tokens;
        const int64_t next   = i + 1 < ckpts.size() ? ckpts[i + 1].n_tokens : n_new;

        const bool keep = prev < 0 || cur.id_task == id_task || cur.n_tokens == n_kept ||
            (id_task < 0 && (cur.n_tokens == n_last_user || is_prompt_end(i))) ||
            n_back <= min_step || next - prev > (min_step > 0 ? std::max(min_step, n_back / 4) : 0);

        if (!keep) {
            drop(cur, false);
            ckpts.erase(ckpts.begin() + i);
            continue;
        }

        prev = cur.n_tokens;
        ++i;
    }

    // full: the one goes that costs least to be without, the newest one stays (while the answer is written that is the one at n_new)
    while (!ckpts.empty() && (int64_t) ckpts.size() >= n_max) {
        // checkpoints made while the answer is written must not push out these two: most prompts go back to one of them. An idle chat (id_task < 0) gets no
        // new one, so they are the two that it keeps when others need its room
        const auto is_last = [&](size_t i) {
            return (n_max > 2 && is_prompt_end(i)) || (n_max > (id_task < 0 ? 2 : 3) && ckpts[i].n_tokens == n_last_user);
        };
        // the tokens that a prompt that parts right behind it evaluates again without it, against how far back it is
        size_t i_drop = 0;
        double c_drop = -1;
        // of the answer only the one at n_new has to stay: with a short list the one before it is often the least useful
        const size_t n_cand = n_max > 2 && n_prompt_end >= 0 && ckpts.back().n_tokens > n_prompt_end ? ckpts.size() : ckpts.size() - 1;
        for (size_t i = 0; i < n_cand; ++i) {
            if (is_last(i)) {
                continue;
            }
            const double n_loss = double(ckpts[i].n_tokens - (i > 0 ? ckpts[i - 1].n_tokens : 0));
            const double cost   = n_loss / double(std::max<int64_t>(n_new - ckpts[i].n_tokens, 0) + 512);
            if (c_drop < 0 || cost < c_drop) {
                i_drop = i;
                c_drop = cost;
            }
        }
        drop(ckpts[i_drop], true);
        ckpts.erase(ckpts.begin() + i_drop);
    }
}

int64_t server_ckpt_forks::get_loss(const ckpt_list & checkpoints, int64_t n_tokens) const {
    if (is_extra(n_tokens)) {
        return -1;
    }
    int64_t prev = -1;
    int64_t next = INT64_MAX;
    for (const auto & c : checkpoints) {
        if (is_fork(c->n_tokens)) {
            continue; // it can be dropped later
        }
        prev = c->n_tokens < n_tokens ? std::max(prev, c->n_tokens) : prev;
        next = c->n_tokens > n_tokens ? std::min(next, c->n_tokens) : next;
    }
    int64_t last = n_tokens;
    for (const auto & g : given_up) {
        last = g->n_tokens < next ? std::max(last, g->n_tokens) : last;
    }
    return prev < 0 || next == INT64_MAX || last - prev > n_loss_max ? -1 : last - prev;
}

void server_ckpt_forks::insert(std::shared_ptr<const server_ckpt_given_up> gone) {
    const auto it = std::find_if(given_up.begin(), given_up.end(), [&](const auto & g) { return g->n_tokens > gone->n_tokens; });
    given_up.insert(it, std::move(gone));
}

void server_ckpt_forks::give_up(ckpt_list & checkpoints, std::shared_ptr<const server_ckpt_given_up> gone) {
    checkpoints.remove_if([&](const auto & c) { return c->n_tokens == gone->n_tokens; });
    insert(std::move(gone));
}

void server_ckpt_forks::add_fork(ckpt_list & checkpoints, std::shared_ptr<const common_prompt_checkpoint> ckpt) {
    const bool has_first = std::any_of(checkpoints.begin(), checkpoints.end(), [&](const auto & c) { return c->n_tokens == n_fork[0]; });
    if (has_first && n_fork[1] >= 0) {
        checkpoints.remove_if([&](const auto & c) { return c->n_tokens == n_fork[1]; });
    }
    n_fork[has_first ? 1 : 0] = ckpt->n_tokens;

    const auto it = std::find_if(checkpoints.begin(), checkpoints.end(), [&](const auto & c) { return c->n_tokens > ckpt->n_tokens; });
    checkpoints.insert(it, std::move(ckpt));
}

void server_ckpt_forks::drop_forks(ckpt_list & checkpoints) {
    checkpoints.remove_if([&](const auto & c) { return is_fork(c->n_tokens); });
    n_fork = { -1, -1 };
}

void server_ckpt_forks::keep_first(ckpt_list & checkpoints, int64_t n_tokens) {
    given_up.erase(std::remove_if(given_up.begin(), given_up.end(), [&](const auto & g) { return g->n_tokens > n_tokens; }), given_up.end());
    tidy(checkpoints);
}

server_ckpt_budget::usage server_ckpt_budget::measure(const std::vector<view> & views, size_t n_bytes) {
    usage res;
    res.now = res.before = n_bytes;
    std::unordered_set<const void *> seen_now, seen_before;
    for (const auto & v : views) {
        for (const auto & c : *v.checkpoints) {
            const bool   extra = v.forks->is_extra(c->n_tokens);
            const size_t size  = server_ckpt_size(*c);
            if (seen_now.insert(c.get()).second) {
                res.now   += size;
                res.extra += extra ? size : 0;
            }
            res.before += !extra && seen_before.insert(c.get()).second ? size : 0;
        }
        for (const auto & g : v.forks->given_up) {
            res.before += seen_before.insert(g.get()).second ? g->size : 0;
        }
    }
    return res;
}

bool server_ckpt_budget::settle(const std::vector<view> & views, size_t n_bytes, size_t n_now, size_t n_before, bool may_drop) {
    if (may_drop) {
        return give_up(views, n_bytes, n_now, n_before, true);
    }

    // nothing is given up if it does not suffice
    std::vector<std::pair<ckpt_list, server_ckpt_forks>> copies;
    std::vector<view> v = views;
    copies.reserve(views.size());
    for (size_t i = 0; i < v.size(); ++i) {
        copies.emplace_back(*views[i].checkpoints, *views[i].forks);
        v[i].checkpoints = &copies[i].first;
        v[i].forks       = &copies[i].second;
    }
    if (!give_up(v, n_bytes, n_now, n_before, false)) {
        return false;
    }
    for (size_t i = 0; i < v.size(); ++i) {
        views[i].checkpoints->swap(copies[i].first);
        std::swap(*views[i].forks, copies[i].second);
    }
    return true;
}

bool server_ckpt_budget::give_up(const std::vector<view> & views, size_t n_bytes, size_t n_now, size_t n_before, bool may_drop) {
    const auto too_much = [&]() {
        const auto use = measure(views, n_bytes);
        return (use.extra > 0 || n_now > n_before) && use.now + n_now > std::max(peak, use.before + n_before) + extra;
    };

    const auto get = [](const view & v, const common_prompt_checkpoint * c) {
        return std::find_if(v.checkpoints->begin(), v.checkpoints->end(), [&](const auto & it) { return it.get() == c; });
    };

    // in the middle of a chat: not one of the last request from the last user message on
    const auto get_loss = [](const view & v, const common_prompt_checkpoint & c) -> int64_t {
        if (c.n_tokens == v.last_user_pos || c.n_tokens == v.n_restart || (v.last_user_pos >= 0 && c.n_tokens > v.last_user_pos) ||
                c.id_task == v.checkpoints->back()->id_task) {
            return -1;
        }
        return v.forks->get_loss(*v.checkpoints, c.n_tokens);
    };

    while (too_much()) {
        // the one that costs the least, in the first prompt that has one
        std::shared_ptr<const common_prompt_checkpoint> best;
        for (const auto & v : views) {
            int64_t loss_best = 0;
            for (const auto & c : *v.checkpoints) {
                // a copy of the prompt can need it as well
                int64_t loss = 0;
                for (const auto & o : views) {
                    if (loss >= 0 && get(o, c.get()) != o.checkpoints->end()) {
                        const int64_t n = get_loss(o, *c);
                        loss = n < 0 ? n : std::max(loss, n);
                    }
                }
                if (loss >= 0 && (!best || loss < loss_best)) {
                    best      = c;
                    loss_best = loss;
                }
            }
            if (best) {
                SRV_TRC("gave up the context checkpoint at n_tokens = %" PRId64 " (%.3f MiB) for one where prompts parted: %" PRId64 " tokens behind another one\n",
                        best->n_tokens, best->size() / (1024.0 * 1024.0), loss_best);
                break;
            }
        }
        if (best) {
            const auto gone = std::make_shared<const server_ckpt_given_up>(server_ckpt_given_up { best->n_tokens, best->id_task, server_ckpt_size(*best) });
            for (const auto & v : views) {
                if (get(v, best.get()) != v.checkpoints->end()) {
                    v.forks->give_up(*v.checkpoints, gone);
                }
            }
            continue;
        }
        if (!may_drop) {
            return false;
        }

        // the last way: a checkpoint at a fork itself, one of the running chat last
        for (const bool last : { false, true }) {
            for (const auto & v : views) {
                for (const auto & c : *v.checkpoints) {
                    if (!best && v.forks->is_fork(c->n_tokens) && (last || get(views.back(), c.get()) == views.back().checkpoints->end())) {
                        best = c;
                    }
                }
            }
        }
        if (!best) {
            return false;
        }
        for (const auto & v : views) {
            v.checkpoints->remove(best);
        }
        SRV_TRC("dropped the context checkpoint at n_tokens = %" PRId64 " where prompts parted: no room\n", best->n_tokens);
    }
    return true;
}

server_ckpt_restart server_prompt::ckpt_restart(int64_t n_start, bool can_start, int32_t n_min) const {
    const int64_t n_last = std::max<int64_t>(0, last_ckpt());

    if (can_start && n_start - n_last > n_min) {
        return { n_start, true };
    }

    return { n_last, false };
}

server_ckpt_span server_ckpt_span::parse(const char * value) {
    server_ckpt_span res;
    if (value == nullptr) {
        return res;
    }

    char * end = nullptr;
    res.n_end = (int32_t) std::clamp<long>(strtol(value, &end, 10), 0, 4096);
    if (*end == ',') {
        res.n_user = (int32_t) std::clamp<long>(strtol(end + 1, nullptr, 10), 0, 4096);
    }

    return res;
}

//
// server_prompt_cache_disk
//

namespace fs = std::filesystem;

static const char * FILE_EXT     = ".cache";
static const char * FILE_EXT_TMP = ".tmp";

// of any compat id, other files in the directory are left alone
static const std::regex re_file_name("[0-9a-f]{16}-[0-9a-f]{32}\\.cache");
static const std::regex re_file_name_tmp("[0-9a-f]{16}-[0-9a-f]{32}\\.cache\\.tmp");

struct server_cache_disk_header {
    uint32_t magic   = 0x48434143; // "CACH"
    uint32_t version = 2; // to be increased when the file format changes

    uint64_t n_tokens      = 0;
    uint64_t n_checkpoints = 0;

    // in bytes
    uint64_t size_tokens      = 0; // server_tokens::serialize()
    uint64_t size_main        = 0;
    uint64_t size_drft        = 0;
    uint64_t size_checkpoints = 0; // headers included
};
static_assert(sizeof(server_cache_disk_header) == 56, "unexpected header size");

struct server_cache_disk_checkpoint {
    int64_t n_tokens = 0;
    int32_t pos_min  = 0;
    int32_t pos_max  = 0;

    // in bytes
    uint64_t size_tgt  = 0;
    uint64_t size_dft  = 0;
    uint64_t size_spec = 0;
};
static_assert(sizeof(server_cache_disk_checkpoint) == 40, "unexpected checkpoint header size");

static std::string make_name(const std::string & compat, const server_tokens::prompt_hash & hash) {
    static const char hex[] = "0123456789abcdef";

    // half of the hash is enough for a file name
    std::string res = compat + "-";
    for (size_t i = 0; i < hash.size() / 2; i++) {
        res += hex[hash[i] >> 4];
        res += hex[hash[i] & 0xf];
    }
    return res + FILE_EXT;
}

static void read_bytes(std::ifstream & in, void * data, size_t size) {
    in.read((char *) data, size);
    if (in.bad() || !in.is_open()) {
        throw std::ios_base::failure("cannot read cache file");
    }
    if (!in.good()) {
        throw std::runtime_error("unexpected end of file");
    }
}

static void consume_bytes(uint64_t & remaining, uint64_t size) {
    if (size > remaining) {
        throw std::runtime_error("invalid cache file size");
    }
    remaining -= size;
}

static void write_bytes(std::ofstream & out, const void * data, size_t size) {
    out.write((const char *) data, size);
}

// reads the header and the tokens, the stream is left at the start of the state
static server_cache_disk_header read_header(std::ifstream & in, const std::string & compat, bool has_mtmd, server_prompt_cache_disk_entry & entry) {
    server_cache_disk_header header;
    read_bytes(in, &header, sizeof(header));

    if (header.magic != server_cache_disk_header().magic || header.version != server_cache_disk_header().version) {
        throw std::runtime_error("unsupported file version");
    }

    uint64_t remaining = entry.size;
    consume_bytes(remaining, sizeof(header));
    consume_bytes(remaining, header.size_tokens);
    consume_bytes(remaining, header.size_main);
    consume_bytes(remaining, header.size_drft);
    if (header.size_tokens % sizeof(llama_token) != 0 || header.size_checkpoints != remaining ||
            header.n_checkpoints > remaining / sizeof(server_cache_disk_checkpoint)) {
        throw std::runtime_error("invalid header");
    }

    llama_tokens tokens_data(header.size_tokens / sizeof(llama_token));
    read_bytes(in, tokens_data.data(), header.size_tokens);

    entry.tokens = server_tokens::deserialize(tokens_data, has_mtmd);

    if (entry.tokens.size() != header.n_tokens || make_name(compat, entry.tokens.get_hash()) != entry.name) {
        throw std::runtime_error("the tokens do not match the file name");
    }

    return header;
}

server_prompt_cache_disk::server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd)
        : dir(dir), compat(compat), limit_size(limit_size), has_mtmd(has_mtmd), lock_path((this->dir / ".lock").string()) {
    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return;
    }
    refresh();

    const size_t n_usable = std::count_if(entries.begin(), entries.end(), [](const auto & entry) {
        return !entry.tokens.empty();
    });

    SRV_INF("disk prompt cache '%s': %zu prompts, %zu other files, %.3f MiB (limit: %.3f MiB)\n",
            this->dir.string().c_str(), n_usable, entries.size() - n_usable, size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
}

void server_prompt_cache_disk::refresh() {
    entry_list known = std::move(entries);
    entries.clear();

    std::error_code ec;
    for (const auto & file : fs::directory_iterator(dir, ec)) {
        if (!file.is_regular_file(ec)) {
            continue;
        }

        const std::string name = file.path().filename().string();

        // a file is written under the lock, so this one was left by a server that was killed
        if (std::regex_match(name, re_file_name_tmp)) {
            fs::remove(file.path(), ec);
            continue;
        }

        if (!std::regex_match(name, re_file_name)) {
            continue;
        }

        const auto size_file = file.file_size(ec);
        if (ec || size_file > SIZE_MAX) {
            continue;
        }

        server_prompt_cache_disk_entry entry;
        entry.name   = name;
        entry.size   = size_file;
        entry.t_used = file.last_write_time(ec);

        if (string_starts_with(name, compat + "-")) {
            const auto it = std::find_if(known.begin(), known.end(), [&entry](const auto & cur) {
                return cur.name == entry.name && cur.size == entry.size;
            });

            if (it != known.end() && !it->tokens.empty()) {
                // the header of a known file is not read again
                entry.tokens = std::move(it->tokens);
                known.erase(it);
            } else {
                try {
                    std::ifstream in(file.path(), std::ios::binary);
                    read_header(in, compat, has_mtmd, entry);
                } catch (const std::ios_base::failure & e) {
                    SRV_WRN("skipping '%s': %s\n", name.c_str(), e.what());
                } catch (const std::bad_alloc & e) {
                    SRV_ERR("failed to allocate memory for '%s': %s\n", name.c_str(), e.what());
                    entry.tokens.clear();
                } catch (const std::exception & e) {
                    SRV_WRN("removing '%s': %s\n", name.c_str(), e.what());
                    fs::remove(file.path(), ec);
                    continue;
                }
            }
        }

        entries.push_back(std::move(entry));
    }

    entries.sort([](const auto & a, const auto & b) {
        return a.t_used < b.t_used;
    });
    dir_mtime = fs::last_write_time(dir, ec);
}

size_t server_prompt_cache_disk::size() const {
    size_t res = 0;

    for (const auto & entry : entries) {
        res += entry.size;
    }

    return res;
}

server_prompt_cache_disk_stats server_prompt_cache_disk::get_stats() const {
    server_prompt_cache_disk_stats res = stats;
    res.n_files = entries.size();
    res.size    = size();
    return res;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::remove(entry_list::iterator it) {
    std::error_code ec;
    fs::remove(dir / it->name, ec);

    return entries.erase(it);
}

void server_prompt_cache_disk::touch(entry_list::iterator it) {
    std::error_code ec;
    it->t_used = fs::file_time_type::clock::now();
    fs::last_write_time(dir / it->name, it->t_used, ec);

    entries.splice(entries.end(), entries, it);
}

// tool calls can put the last user message several tasks back
static std::vector<std::shared_ptr<const common_prompt_checkpoint>> select_checkpoints(const server_prompt & prompt) {
    std::vector<std::shared_ptr<const common_prompt_checkpoint>> res;
    if (prompt.checkpoints.empty()) {
        return res;
    }

    // not created by a task, e.g. loaded from a file: nothing is known about them
    const int id_task = prompt.checkpoints.back()->id_task;
    if (id_task == -1) {
        return { prompt.checkpoints.begin(), prompt.checkpoints.end() };
    }

    // a checkpoint at a fork is not saved: files are as large as without forks

    const common_prompt_checkpoint * ckpt_system = nullptr;
    const common_prompt_checkpoint * ckpt_user   = nullptr;
    for (const auto & ckpt : prompt.checkpoints) {
        if (prompt.forks.is_fork(ckpt->n_tokens)) {
            continue;
        }
        if (ckpt->n_tokens <= prompt.n_system) {
            ckpt_system = ckpt.get();
        }
        if (ckpt->n_tokens <= prompt.last_user_pos) {
            ckpt_user = ckpt.get();
        }
    }

    for (const auto & ckpt : prompt.checkpoints) {
        if (!prompt.forks.is_fork(ckpt->n_tokens) && (ckpt->id_task == id_task || ckpt.get() == ckpt_system || ckpt.get() == ckpt_user)) {
            res.push_back(ckpt);
        }
    }

    return res;
}

bool server_prompt_cache_disk::save(const server_prompt_cache_state & state) {
    const auto & tokens = state.prompt.tokens;

    if (tokens.empty() || state.data.main.empty()) {
        return false;
    }
    if (!are_lora_equal(state.prompt.lora, lora)) {
        stats.n_skips_lora++;
        return false;
    }
    if (tokens.size() < (size_t) min_tokens) {
        stats.n_skips_min_tokens++;
        return false;
    }

    const auto checkpoints = select_checkpoints(state.prompt);
    const std::string name = make_name(compat, tokens.get_hash());

    std::vector<char> tokens_data;
    try {
        tokens_data = tokens.serialize();
    } catch (const std::exception & e) {
        SRV_WRN("failed to serialize the prompt: %s\n", e.what());
        return false;
    }

    server_cache_disk_header header;
    header.n_tokens      = tokens.size();
    header.n_checkpoints = checkpoints.size();
    header.size_tokens   = tokens_data.size();
    header.size_main     = state.data.main.size();
    header.size_drft     = state.data.drft.size();

    for (const auto & ckpt : checkpoints) {
        header.size_checkpoints += sizeof(server_cache_disk_checkpoint) + ckpt->data_tgt.size() + ckpt->data_dft.size() + ckpt->data_spec.size();
    }

    const size_t size_file = sizeof(header) + header.size_tokens + header.size_main + header.size_drft + header.size_checkpoints;

    if (limit_size > 0 && size_file > limit_size) {
        stats.n_skips_quota++;
        SRV_WRN(" - prompt size %.3f MiB exceeds disk cache size limit %.3f MiB, skipping\n",
                size_file / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return false;
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->name == name) {
            SRV_TRC(" - prompt is already on disk, '%s'\n", name.c_str());
            touch(it);
            return true;
        }
    }

    const int64_t t_start = ggml_time_us();

    const fs::path path     = dir / name;
    const fs::path path_tmp = dir / (name + FILE_EXT_TMP);

    std::error_code ec;
    {
        std::ofstream out(path_tmp, std::ios::binary | std::ios::trunc);

        write_bytes(out, &header, sizeof(header));
        write_bytes(out, tokens_data.data(), tokens_data.size());
        write_bytes(out, state.data.main.data(), state.data.main.size());
        write_bytes(out, state.data.drft.data(), state.data.drft.size());

        for (const auto & ckpt : checkpoints) {
            server_cache_disk_checkpoint ckpt_header;
            ckpt_header.n_tokens  = ckpt->n_tokens;
            ckpt_header.pos_min   = ckpt->pos_min;
            ckpt_header.pos_max   = ckpt->pos_max;
            ckpt_header.size_tgt  = ckpt->data_tgt.size();
            ckpt_header.size_dft  = ckpt->data_dft.size();
            ckpt_header.size_spec = ckpt->data_spec.size();

            write_bytes(out, &ckpt_header, sizeof(ckpt_header));
            write_bytes(out, ckpt->data_tgt.data(), ckpt->data_tgt.size());
            write_bytes(out, ckpt->data_dft.data(), ckpt->data_dft.size());
            write_bytes(out, ckpt->data_spec.data(), ckpt->data_spec.size());
        }

        out.close();
        if (!out.good()) {
            SRV_ERR("failed to write '%s'\n", path_tmp.string().c_str());
            fs::remove(path_tmp, ec);
            return false;
        }
    }

    // a reader never sees a half written file
    fs::rename(path_tmp, path, ec);
    if (ec) {
        SRV_ERR("failed to rename '%s': %s\n", path_tmp.string().c_str(), ec.message().c_str());
        fs::remove(path_tmp, ec);
        return false;
    }

    server_prompt_cache_disk_entry entry;
    entry.name   = name;
    entry.size   = size_file;
    entry.t_used = fs::last_write_time(path, ec);

    // same as what refresh() reads from the file, a clone would also copy the media data
    llama_tokens packed(tokens_data.size() / sizeof(llama_token));
    memcpy(packed.data(), tokens_data.data(), tokens_data.size());
    entry.tokens = server_tokens::deserialize(packed, has_mtmd);

    for (auto it = entries.begin(); it != entries.end();) {
        const size_t n_cur = it->tokens.size();
        if (0 < n_cur && n_cur < tokens.size() && tokens.get_common_prefix(it->tokens) == n_cur) {
            SRV_TRC(" - removing obsolete prompt with length %zu from disk, '%s'\n", n_cur, it->name.c_str());
            it = remove(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        while (!entries.empty() && size() > limit_size - size_file) {
            SRV_TRC(" - making room on disk, removing oldest file '%s' (size = %.3f MiB)\n",
                    entries.front().name.c_str(), entries.front().size / (1024.0 * 1024.0));
            remove(entries.begin());
            stats.n_evictions++;
        }
    }

    entries.push_back(std::move(entry));
    dir_mtime = fs::last_write_time(dir, ec);

    stats.n_saves++;
    stats.size_saved += size_file;
    stats.t_save     += ggml_time_us() - t_start;

    SRV_INF("saved prompt with %zu tokens to disk, %.3f MiB, '%s'\n", tokens.size(), size_file / (1024.0 * 1024.0), name.c_str());

    return true;
}

static bool is_better_match(size_t lcp, float f_keep, size_t lcp_best, float f_keep_best) {
    return f_keep >= 0.25f && f_keep > f_keep_best && lcp > lcp_best;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    auto   it_best       = entries.end();
    size_t n_prefix_best = n_prefix_min + min_tokens;

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        const size_t n_cur = it->tokens.size();
        if (n_cur == 0 || n_cur > n_tokens_max) {
            continue;
        }

        const size_t n_prefix_cur = tokens.get_common_prefix(it->tokens);

        if (is_better_match(n_prefix_cur, float(n_prefix_cur) / n_cur, n_prefix_best, f_keep_min)) {
            n_prefix_best = n_prefix_cur;
            it_best       = it;
        }
    }

    return it_best;
}

bool server_prompt_cache_disk::has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    return find(tokens, n_prefix_min, n_tokens_max, f_keep_min) != entries.end();
}

bool server_prompt_cache_disk::load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min) {
    if (find(tokens, n_prefix_min, n_tokens_max, f_keep_min) == entries.end()) {
        std::error_code ec;
        if (fs::last_write_time(dir, ec) == dir_mtime && !ec) {
            return false;
        }
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    const auto it = find(tokens, n_prefix_min, n_tokens_max, f_keep_min);
    if (it == entries.end()) {
        return false;
    }

    SRV_TRC(" - found better prompt on disk with length %zu\n", it->tokens.size());

    return read(it, state);
}

bool server_prompt_cache_disk::read(entry_list::iterator it, server_prompt_cache_state & state) {
    server_prompt_cache_state res;

    const int64_t t_start = ggml_time_us();

    try {
        std::ifstream in(dir / it->name, std::ios::binary);

        server_prompt_cache_disk_entry cur;
        cur.name = it->name;
        cur.size = it->size;
        const auto header = read_header(in, compat, has_mtmd, cur);

        res.prompt.tokens = std::move(cur.tokens);

        res.data.main.resize(header.size_main);
        res.data.drft.resize(header.size_drft);
        read_bytes(in, res.data.main.data(), header.size_main);
        read_bytes(in, res.data.drft.data(), header.size_drft);

        uint64_t remaining = header.size_checkpoints;
        for (uint64_t i = 0; i < header.n_checkpoints; i++) {
            server_cache_disk_checkpoint ckpt_header;
            consume_bytes(remaining, sizeof(ckpt_header));
            read_bytes(in, &ckpt_header, sizeof(ckpt_header));
            consume_bytes(remaining, ckpt_header.size_tgt);
            consume_bytes(remaining, ckpt_header.size_dft);
            consume_bytes(remaining, ckpt_header.size_spec);

            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->n_tokens = ckpt_header.n_tokens;
            ckpt->pos_min  = ckpt_header.pos_min;
            ckpt->pos_max  = ckpt_header.pos_max;
            ckpt->data_tgt.resize(ckpt_header.size_tgt);
            ckpt->data_dft.resize(ckpt_header.size_dft);
            ckpt->data_spec.resize(ckpt_header.size_spec);
            read_bytes(in, ckpt->data_tgt.data(), ckpt_header.size_tgt);
            read_bytes(in, ckpt->data_dft.data(), ckpt_header.size_dft);
            read_bytes(in, ckpt->data_spec.data(), ckpt_header.size_spec);

            res.prompt.checkpoints.push_back(std::move(ckpt));
        }
        if (remaining != 0) {
            throw std::runtime_error("invalid checkpoint size");
        }
    } catch (const std::ios_base::failure & e) {
        SRV_WRN("skipping '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::exception & e) {
        SRV_WRN("removing '%s': %s\n", it->name.c_str(), e.what());
        remove(it);
        return false;
    }

    SRV_INF("loaded prompt with %zu tokens from disk, %.3f MiB, '%s'\n", it->tokens.size(), it->size / (1024.0 * 1024.0), it->name.c_str());

    stats.n_loads++;
    stats.size_loaded += it->size;
    stats.t_load      += ggml_time_us() - t_start;

    touch(it);

    state = std::move(res);

    return true;
}

template <typename T>
static void compat_add(std::string & buf, const T & value) {
    static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
    buf.append((const char *) &value, sizeof(value));
}

static void compat_add(std::string & buf, const std::string & value) {
    compat_add(buf, (uint64_t) value.size());
    buf += value;
}

// a file is known by its path, size and time, reading a model to hash it takes too long
static void compat_add_file(std::string & buf, const std::string & path) {
    std::error_code ec;
    compat_add(buf, path);
    compat_add(buf, (uint64_t) (path.empty() ? 0 : fs::file_size(path, ec)));
    compat_add(buf, (int64_t)  (path.empty() ? 0 : fs::last_write_time(path, ec).time_since_epoch().count()));
}

std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft) {
    std::string buf;

    compat_add(buf, id_tgt);
    compat_add_file(buf, params.model.path);
    compat_add_file(buf, params.mmproj.path);
    compat_add_file(buf, params.speculative.draft.mparams.path);
    compat_add(buf, (uint8_t) id_dft.has_value());
    if (id_dft) {
        compat_add(buf, *id_dft);
        compat_add(buf, (uint64_t) params.speculative.types.size());
        for (const auto type : params.speculative.types) {
            compat_add(buf, (int32_t) type);
        }
    }

    for (const auto & lora : params.lora_adapters) {
        compat_add_file(buf, lora.path);
        compat_add(buf, lora.scale);
    }

    for (const auto & cvec : params.control_vectors) {
        compat_add_file(buf, cvec.fname);
        compat_add(buf, cvec.strength);
    }
    compat_add(buf, params.control_vector_layer_start);
    compat_add(buf, params.control_vector_layer_end);

    compat_add(buf, (uint8_t) params.swa_full);

    return hash_sha256_hex(buf.data(), buf.size()).substr(0, 16);
}

//
// server_prompt_cache
//

size_t server_prompt_cache_state::size_before() const {
    size_t res = data.size();
    for (const auto & c : prompt.forks.get_before(prompt.checkpoints)) {
        res += c.size;
    }
    return res;
}

size_t server_prompt_cache::size_before() const {
    size_t res = 0;
    for (const auto & state : states) {
        res += state.size_before();
    }
    return res;
}

void server_prompt_cache::drop_forks(size_t n_more) {
    for (auto & state : states) {
        if (limit_size == 0 || size() + n_more <= limit_size) {
            return;
        }
        state.prompt.forks.drop_forks(state.prompt.checkpoints);
    }
}

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

int server_prompt_cache::get_idle_save() {
    static const int res = [] { const char * env = getenv("LLAMA_SERVER_IDLE_SAVE"); return env ? atoi(env) : 0; }();
    return res;
}

size_t server_prompt_cache::get_ckpt_keep() {
    const char * env = getenv("LLAMA_SERVER_CACHE_KEEP_CKPT");
    return (size_t) std::max(0, env != nullptr && *env != '\0' ? atoi(env) : 0);
}

size_t server_prompt_data::size_of(size_t size_main, size_t size_drft, size_t size_spec) {
    if (server_prompt_cache::get_idle_save()) {
        return common_state_buffer_size(size_main) + common_state_buffer_size(size_drft) + size_spec;
    }
    return size_main + size_drft + size_spec;
}

// whether b is the beginning of a, or all of it
static bool server_prompt_contains(const server_prompt & a, const server_prompt & b) {
    return a.tokens.get_common_prefix(b.tokens) == b.tokens.size() && are_lora_equal(a.lora, b.lora);
}

void server_prompt_cache::forget(const server_prompt & prompt) {
    states.remove_if([&](const server_prompt_cache_state & state) { return server_prompt_contains(prompt, state.prompt); });
}

bool server_prompt_cache::make_idle_room(const server_prompt & prompt, size_t state_size) {
    size_t need = state_size;
    for (const auto & c : prompt.forks.get_before(prompt.checkpoints)) {
        need += c.size;
    }
    size_t n_tok = prompt.n_tokens();
    for (const auto & state : states) {
        if (server_prompt_contains(state.prompt, prompt)) {
            return false;
        }
        if (!server_prompt_contains(prompt, state.prompt)) {
            need  += state.size_before();
            n_tok += state.prompt.n_tokens();
        }
    }
    if (limit_size > 0 ? need > limit_size : limit_tokens > 0 && n_tok > limit_tokens) {
        return false;
    }
    forget(prompt);
    return true;
}

bool server_prompt_cache::fits_beside(size_t size_new, size_t size_ckpts, size_t n_tok) const {
    if (limit_size > 0 ? size() + size_new + size_ckpts > limit_size : limit_tokens > 0 && n_tokens() + n_tok > limit_tokens) {
        return false;
    }
    return server_host_ram_missing(size_new) <= 0 && server_host_drive_missing(size_new) <= 0;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft, server_prompt_data * ready,
        std::vector<uint8_t> data_spec) {
    refused = false;

    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    if (ready) {
        data_spec = std::move(ready->spec);
    }
    const size_t state_size = server_prompt_data::size_of(state_size_tgt, state_size_dft, data_spec.size());

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & c : prompt.forks.get_before(prompt.checkpoints)) {
        checkpoints_size += c.size;
    }

    // LLAMA_SERVER_CACHE_CKPT_TRIM: a hybrid/recurrent slot keeps one checkpoint per turn (tens of MiB each), so its
    // checkpoints alone can exceed the limit and the whole prompt was not cached: the next request on that slot then
    // re-processed the full prompt. drop the oldest checkpoints from the cached copy instead; the live slot keeps all
    // of them. restoring the entry is exact (state at its last token); only a later divergence before the newest kept
    // checkpoint falls back further.
    size_t n_ckpt_drop = 0;
    auto kept_checkpoints = prompt.checkpoints;
    auto kept_forks       = prompt.forks;
    if (ckpt_trim && limit_size > 0 && state_size <= limit_size) {
        for (const auto & c : prompt.forks.get_before(prompt.checkpoints)) {
            if (state_size + checkpoints_size <= limit_size) {
                break;
            }
            checkpoints_size -= c.size;
            kept_forks.drop_before(kept_checkpoints, c.n_tokens);
            n_ckpt_drop++;
        }
        if (n_ckpt_drop > 0) {
            SRV_WRN(" - dropped the %zu oldest of %zu context checkpoints from the cached copy to fit the cache size limit %.3f MiB\n",
                    n_ckpt_drop, prompt.checkpoints.size(), limit_size / (1024.0 * 1024.0));
        }
    }

    size_t state_size_new = state_size + checkpoints_size;

    // LLAMA_SERVER_CACHE_KEEP_CKPT: gives up the older checkpoints of the new copy until it takes at most `size_max`. false: it cannot, and nothing went
    const auto shrink_new = [&](size_t size_max) {
        server_prompt copy;
        copy.checkpoints   = kept_checkpoints;
        copy.forks         = kept_forks;
        copy.n_system      = prompt.n_system;
        copy.last_user_pos = prompt.last_user_pos;
        size_t size = state_size_new;
        while (size > size_max && copy.checkpoints.size() > ckpt_keep + copy.has_system_ckpt()) {
            copy.drop_old_ckpts(copy.checkpoints.size() - 1, SIZE_MAX);
            size = state_size;
            for (const auto & c : copy.forks.get_before(copy.checkpoints)) {
                size += c.size;
            }
        }
        if (size > size_max) {
            return false;
        }
        SRV_TRC(" - the cached copy keeps %zu of %zu context checkpoints to fit\n", copy.checkpoints.size(), prompt.checkpoints.size());
        kept_checkpoints = std::move(copy.checkpoints);
        kept_forks       = std::move(copy.forks);
        state_size_new   = size;
        return true;
    };
    // one that can stay in its slot is not made to fit: the next chat would push it out of the cache
    if (ckpt_keep > 0 && limit_size > 0 && state_size_new > limit_size && !can_stay) {
        shrink_new(limit_size);
    }

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        refused = true;
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    // A short prompt or a victim selected around `keep` leaves RAM just like pop_oldest().
    // Do not save the obsolete prefixes removed above.
    const auto evict = [&](decltype(states)::iterator it) {
        static const bool save = [] {
            const char * env = getenv("LLAMA_SERVER_CACHE_DISK_EVICT");
            return env == nullptr || *env == '\0' || atoi(env) != 0;
        }();
        if (save) {
            save_to_disk(*it);
        }
        states.erase(it);
    };

    // the same for a cached prompt that would go, or for the new copy in its place. false: no room this way, it has to go
    const auto spare = [&](server_prompt_cache_state & state) {
        if (ckpt_keep == 0) {
            return false;
        }
        if (state.prompt.checkpoints.size() > ckpt_keep + state.prompt.has_system_ckpt()) {
            // its buffers are too small for a chat: kept for reuse they would only lie beside the full cache, up to 1 GiB of them
            const auto & ckpt = **state.prompt.first_ckpt_to_drop();
            common_state_no_keep(ckpt.data_tgt.data());
            common_state_no_keep(ckpt.data_dft.data());
            state.prompt.drop_old_ckpts(state.prompt.checkpoints.size() - 1, SIZE_MAX);
            return true;
        }
        // a short one, such as the request for a title, goes before a long chat: it holds two states of a hybrid model too, but reading it again costs little
        const auto it = std::find_if(states.begin(), states.end(), [&](const auto & cur) {
            return &cur != keep && is_short(cur.prompt.n_tokens(), state.prompt.n_tokens());
        });
        if (it != states.end()) {
            SRV_TRC(" - removing a short cached prompt with length %d before a chat with %d\n", it->prompt.n_tokens(), state.prompt.n_tokens());
            evict(it);
            return true;
        }
        const size_t others = size_before();
        return state.prompt.n_tokens() >= prompt.n_tokens()/4 && others < limit_size && shrink_new(limit_size - others);
    };

    // a chat that stayed in its slot is saved later than a newer one: if one of the two has to go, it is the older one, as if it had been saved at once
    const auto is_older = [&]() {
        const auto it = std::find_if(states.begin(), states.end(), [&](const auto & cur) {
            return &cur != keep && !is_short(cur.prompt.n_tokens(), prompt.n_tokens());
        });
        if (ckpt_keep == 0 || it == states.end() || it->t_last <= t_last) {
            return false;
        }
        SRV_TRC(" - not caching a prompt with length %d in place of a newer one with %d\n", prompt.n_tokens(), it->prompt.n_tokens());
        return true;
    };

    // LLAMA_SERVER_CACHE_KEEP_NEXT: make room without evicting `keep`, the entry the next task restores. the loop
    // above cannot remove it: find_better only picks an entry that shares more with the new task than the saved
    // prompt does, so it is never a prefix of the saved prompt.
    if (keep != nullptr && limit_size > 0) {
        while (!states.empty() && size_before() + state_size_new > limit_size) {
            if (is_older()) {
                return nullptr;
            }
            auto it = states.begin();
            if (&*it == keep) {
                ++it;
            }
            if (it == states.end()) {
                // room for both with fewer checkpoints, but `keep` gives up none for a short prompt
                if (!is_short(prompt.n_tokens(), keep->prompt.n_tokens()) && spare(states.front())) {
                    continue;
                }
                // only `keep` is left: keep whichever of the two costs more to re-process
                if (keep->prompt.n_tokens() >= prompt.n_tokens()) {
                    SRV_WRN(" - not caching this prompt (%d tokens, %.3f MiB): it would evict the cached prompt the next task restores (%d tokens)\n",
                            prompt.n_tokens(), state_size_new / (1024.0 * 1024.0), keep->prompt.n_tokens());
                    return nullptr;
                }
                it = states.begin();
                keep = nullptr;
            }
            if (spare(*it)) {
                continue;
            }

            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    it->size() / (1024.0 * 1024.0));

            evict(it);
        }
    }

    if (limit_size > 0) {
        // with more chats in the cache the oldest one goes: it may never come back, and each chat that stays in a slot makes the prompts of others slower
        const size_t n_chats = std::count_if(states.begin(), states.end(), [&](const auto & cur) {
            return !is_short(cur.prompt.n_tokens(), prompt.n_tokens());
        });
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size_before() + state_size_new > limit_size) {
            if (is_older()) {
                refused = can_stay && n_chats <= n_stay;
                return nullptr;
            }
            if (spare(states.front())) {
                continue;
            }
            if (can_stay && n_chats <= n_stay && ckpt_keep > 0 && !is_short(states.front().prompt.n_tokens(), prompt.n_tokens())) {
                SRV_TRC(" - not caching a prompt with length %d in place of a chat with %d\n", prompt.n_tokens(), states.front().prompt.n_tokens());
                refused = true;
                return nullptr;
            }
            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            pop_oldest();
        }
    }

    // the checkpoints at forks do not push the cache over its limit
    {
        const auto get_size = [&]() {
            size_t res = state_size;
            for (const auto & ckpt : kept_checkpoints) {
                res += server_ckpt_size(*ckpt);
            }
            return res;
        };
        drop_forks(get_size());
        if (limit_size > 0 && size() + get_size() > limit_size) {
            kept_forks.drop_forks(kept_checkpoints);
        }
    }

    if (idle_save && !ready) {
        // a copy under way for another slot and the buffers kept for reuse count as well
        if (n_free() < state_size_new) {
            staged = {};
        }
        common_state_trim(n_free(), { state_size_tgt, state_size_dft });
    }

    // the limit above was set at launch, look at the RAM that is left now
    if (!make_ram_room(prompt, ready ? 0 : state_size_tgt + state_size_dft)) {
        refused = true;
        return nullptr;
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        if (ready) {
            state_data_tgt = std::move(ready->main);
            state_data_dft = std::move(ready->drft);
        }
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    // in the order of their last use
    auto pos = states.end();
    while (ckpt_keep > 0 && pos != states.begin() && std::prev(pos)->t_last > t_last) {
        --pos;
    }
    const auto it = states.insert(pos, server_prompt_cache_state {
        /*.prompt =*/ prompt.clone(),
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
            /*.spec =*/ std::move(data_spec),
        },
        /*.t_last =*/ t_last,
    });

    it->prompt.checkpoints = std::move(kept_checkpoints);
    it->prompt.forks       = std::move(kept_forks);

    return &*it;
}

// RAM that comes back with a state: its checkpoints can still belong to a slot
static size_t server_prompt_cache_state_held(const server_prompt_cache_state & state) {
    size_t res = state.data.size();
    for (const auto & ckpt : state.prompt.checkpoints) {
        res += ckpt.use_count() == 1 ? ckpt->size() : 0;
    }
    return res;
}

size_t server_prompt_cache::release_ram(size_t n_bytes, const server_prompt_cache_state * stay, bool is_drive) {
    staged = {};
    size_t res = common_state_trim();
    size_t n_dropped = 0;
    for (auto it = states.begin(); it != states.end() && res < n_bytes; ) {
        if (&*it == stay) {
            ++it;
            continue;
        }
        res += server_prompt_cache_state_held(*it);
        save_to_disk(*it);
        it = states.erase(it);
        n_dropped++;
    }
    if (n_dropped > 0) {
        common_state_trim(); // the freed states are kept for reuse otherwise
        SRV_WRN(" - %s: dropped the %zu oldest cached prompts, %zu left (%.3f MiB given back, %s)\n",
                is_drive ? "the drive with the page file is short of free space" : "the system is short of RAM",
                n_dropped, states.size(), res / (1024.0 * 1024.0),
                is_drive ? "LLAMA_SERVER_PAGEFILE_DRIVES" : "LLAMA_SERVER_RAM_GUARD=0 to disable");
    }
    return res;
}

static bool server_ram_keep_chat() {
    static const bool res = [] {
        const char * env = getenv("LLAMA_SERVER_RAM_KEEP_CKPT");
        return env == nullptr || *env == '\0' || atoi(env) > 0;
    }();
    return res;
}

const server_prompt_cache_state * server_prompt_cache::last_chat(size_t need) const {
    return !states.empty() && server_ram_keep_chat() && server_host_ram_missing(need, SERVER_HOST_RAM_MARGIN_CHAT) <= 0 ? &states.back() : nullptr;
}

bool server_prompt_cache::make_ram_room(const server_prompt & prompt, size_t need) {
    const int64_t missing_ram   = server_host_ram_missing(need);
    const int64_t missing_drive = server_host_drive_missing(need);
    const int64_t missing       = std::max(missing_ram, missing_drive);
    if (missing <= 0) {
        return true;
    }
    const bool is_drive = missing_drive > missing_ram;

    const server_prompt_cache_state * stay = keep;
    if (stay == nullptr && next_tokens != nullptr && next_lora != nullptr) {
        int   lcp    = 0;
        float f_keep = -1.0f;
        const auto it = find_better(prompt, *next_tokens, *next_lora, lcp, f_keep);
        stay = it != states.cend() ? &*it : nullptr;
    }

    size_t held = common_state_trim();
    const size_t trimmed = held;
    for (const auto & state : states) {
        held += &state == stay ? 0 : server_prompt_cache_state_held(state);
    }

    bool fits = (size_t) missing <= held;

    // without room for the new state, give back only what the system is short of already
    size_t target = fits ? (size_t) missing : (size_t) missing - std::min((size_t) missing, need);

    // a chat that loses its slot only needs SERVER_HOST_RAM_MARGIN_CHAT, like its last checkpoints, next to the room for two of them for the chat that comes
    if (!fits && !can_stay && server_ram_keep_chat()) {
        size_t ckpt_max = 0;
        for (const auto & ckpt : prompt.checkpoints) {
            ckpt_max = std::max(ckpt_max, ckpt->size());
        }
        const int64_t missing_chat = std::max(missing_drive, server_host_ram_missing(need + 2*ckpt_max, SERVER_HOST_RAM_MARGIN_CHAT));
        if (missing_chat <= (int64_t) held) {
            fits   = true;
            target = std::max(target, (size_t) missing_chat);
        }
    }
    if (target > trimmed) {
        release_ram(target - trimmed, stay, is_drive);
    }
    if (!fits && is_drive) {
        SRV_WRN(" - prompt not cached: the drive with the page file is short of free space, %.3f MiB more are needed (LLAMA_SERVER_PAGEFILE_DRIVES)\n",
                (missing - (int64_t) held) / (1024.0 * 1024.0));
    } else if (!fits) {
        SRV_WRN(" - prompt not cached: the system is short of RAM, %.3f MiB more are needed (LLAMA_SERVER_RAM_GUARD=0 to disable)\n",
                (missing - (int64_t) held) / (1024.0 * 1024.0));
    }
    return fits;
}

void server_prompt_cache::save_to_disk(const server_prompt_cache_state & state) {
    if (disk) {
        disk->save(state);
    }
}

void server_prompt_cache::flush_to_disk() {
    for (const auto & state : states) {
        save_to_disk(state);
    }
}

void server_prompt_cache::pop_oldest() {
    save_to_disk(states.front());
    states.pop_front();
}

int server_prompt_cache::n_reused(const server_prompt & prompt, const server_tokens & tokens_new, int lcp) const {
    const bool has_new_tokens = lcp < (int) tokens_new.size();
    if (!only_ckpt || lcp == 0 || prompt.n_tokens() <= n_swa || (lcp == prompt.n_tokens() && has_new_tokens)) {
        return lcp;
    }
    return prompt.get_reuse(lcp, has_new_tokens, n_swa, INT32_MAX).n_past;
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_best) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size();
    float f_sim_best = float(lcp) / tokens_new.size();

    // two chats can share as much with the new prompt while only one has a checkpoint there, such as one of two with the same system prompt
    int n_best = is_empty ? 0 : n_reused(prompt, tokens_new, lcp);

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        const int n_cur = n_reused(it->prompt, tokens_new, lcp_cur);

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, reused = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, n_cur, f_keep_cur, f_sim_cur);

        // with the same number the longer start wins, also if nothing of it can be reused: the prompt leaves a checkpoint where the two part, for the next one
        if (is_better_match(n_cur, f_keep_cur, n_best, f_keep_best) || (n_cur == n_best && is_better_match(lcp_cur, f_keep_cur, lcp, f_keep_best))) {
            n_best      = n_cur;
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot) const {
    int lcp = 0;
    float f_keep = -1.0f;
    if (find_better(prompt, tokens_new, lora_new, lcp, f_keep) != states.cend()) {
        return true;
    }

    return disk && !lora_should_clear_cache(disk->lora, lora_new) && disk->has_better(tokens_new, lcp, n_ctx_slot, f_keep);
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot, std::optional<std::vector<uint8_t>> * data_spec, int32_t * need_cells) {
    if (need_cells) {
        *need_cells = 0;
    }
    int lcp_best = 0;
    float f_keep_best = -1.0f;
    auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best, f_keep_best);

    if (disk && !lora_should_clear_cache(disk->lora, lora_new)) {
        server_prompt_cache_state state;
        if (disk->load(tokens_new, lcp_best, n_ctx_slot, state, f_keep_best)) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_DISK_LOAD__\n");
            state.prompt.lora = disk->lora;
            lcp_best = state.prompt.tokens.get_common_prefix(tokens_new);
            states.push_back(std::move(state));
            it_found = std::prev(states.cend());
        }
    }

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        // the slot keeps its tokens and its K/V, or gets both from the entry: an entry without a state is a failed save
        if (it_best->data.main.empty()) {
            SRV_WRN("cached prompt without a state (%d tokens), removing it\n", it_best->prompt.n_tokens());
            states.erase(it_best);
            return false;
        }

        const bool has_draft_state = !it_best->data.drft.empty();
        if (has_draft_state != (ctx_dft != nullptr)) {
            SRV_WRN("%s", "cached prompt does not match the draft context, skipping\n");
            states.erase(it_best);
            return true;
        }

        // a state without cells reads back as a success and leaves the cells of the sequence alone: remove those of the last chat first
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), id_slot, -1, -1);
        if (ctx_dft) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), id_slot, -1, -1);
        }

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            uint32_t need = 0;
            const size_t n = need_cells ? llama_state_seq_set_data_cells(ctx_tgt, data.data(), size, id_slot, need)
                                        : llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                // only when the cells for the whole saved prompt are missing, and all of it can be used
                if (need_cells && lcp_best == it_best->prompt.n_tokens() && need == (uint32_t) lcp_best) {
                    *need_cells = lcp_best;
                }
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (ctx_dft) {
                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        // a model without a K/V cache (BERT) has no cells to restore
        if (llama_get_memory(ctx_tgt) != nullptr && llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id_slot) < 0) {
            SRV_WRN("cached prompt with %d tokens restored no cells, removing it\n", it_best->prompt.n_tokens());
            states.erase(it_best);
            return false;
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        if (data_spec != nullptr) {
            *data_spec = std::move(it_best->data.spec);
        }

        states.erase(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        if (idle_save) {
            common_state_trim(n_free()); // the buffers kept for reuse count as well
        }

        while (!states.empty() && size_before() > limit_size) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            pop_oldest();
        }
        drop_forks(0);
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size_before()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            pop_oldest();
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

bool server_slot_sched::is_pass_task(const server_task & task) {
    return task.type == SERVER_TASK_TYPE_COMPLETION && !task.is_parent() && !task.is_child() && task.tokens.n_media() == 0;
}

int32_t server_slot_sched::n_pass_max(const server_task & task, int32_t n_ctx) const {
    if (task.params.n_predict > 0 && task.params.n_predict + (int64_t) task.tokens.size() < n_ctx) {
        return 0;
    }
    return pass_paused > 1 ? pass_paused : 1024;
}

bool server_slot_sched::can_pass_paused(const std::vector<server_slot_info> & slots, const server_task & task, uint64_t n_release, int32_t n_ctx) const {
    if (pass_paused == 0 || !is_pass_task(task)) {
        return false;
    }

    // the tokens that each request can write until the new one ends
    const int32_t n_max = n_pass_max(task, n_ctx);
    const int64_t n_gen = (n_max > 0 ? n_max : task.params.n_predict) + 1;
    const int64_t n_new = (int64_t) task.tokens.size() + n_gen;

    int     id_oldest = INT_MAX; // paused task
    int64_t n_running = 0;

    for (const auto & slot : slots) {
        if (slot.is_paused) {
            if (can_resume(slots, slot.id, n_release, n_ctx) || slot.n_preempt_tokens + n_gen + n_new > n_ctx) {
                return false;
            }
            id_oldest = std::min(id_oldest, slot.task->id);
        } else if (slot.is_processing) {
            n_running += slot.prompt->n_tokens() + n_gen;
        }
    }

    // a running request that is newer than a paused one has passed it
    return n_running + n_new <= n_ctx && std::none_of(slots.begin(), slots.end(), [&](const server_slot_info & slot) {
        return slot.is_processing && !slot.is_paused && slot.task->id > id_oldest;
    });
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache, uint64_t n_release, int32_t n_ctx) const {
    const server_slot_info * ret = nullptr;

    bool update_cache   = false;
    bool only_free_room = false;

    // a free slot whose prompt is short next to the one of `chat`: empty, or a request such as the one for a title
    // not for a chat that is short itself: it costs little to read again, and short questions in turn would change the slot each time
    const auto slot_of_short = [&](const server_slot_info & chat) -> const server_slot_info * {
        if (prompt_cache != nullptr && prompt_cache->ckpt_keep > 0 && chat.prompt->n_tokens() > server_prompt_cache::n_short) {
            for (const auto * slot : get_free_slot_infos(slots, slots.size(), -1)) {
                if (server_prompt_cache::is_short(slot->prompt->n_tokens(), chat.prompt->n_tokens())) {
                    return slot;
                }
            }
        }
        return nullptr;
    };

    // a new request would take the cells that a paused request needs to resume, so it waits
    for (const auto & slot : slots) {
        if (slot.is_paused && !can_pass_paused(slots, task, n_release, n_ctx)) {
            return {};
        }
    }

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;
        int32_t n_keep = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;
                n_keep = lcp_len;

                ret = &slot;
            }
        }

        // a title request starts with the first tokens of a chat, but that is no reason to put the whole chat out of its slot
        // with a longer start in common, such as the same system prompt, the request goes on from it, and the prompt cache takes the chat
        if (ret != nullptr && task.id_slot == -1 && server_prompt_cache::is_short(task.tokens.size(), ret->prompt->n_tokens())) {
            const auto * slot = slot_of_short(*ret);
            if (slot != nullptr && n_keep - (int32_t) slot->prompt->tokens.get_common_prefix(task.tokens) <= n_start_again) {
                SLT_TRC(*ret, "a chat with %d tokens stays, the request with %d takes slot %d\n", ret->prompt->n_tokens(), (int) task.tokens.size(), slot->id);
                ret = slot;
                n_keep     = (int32_t) ret->prompt->tokens.get_common_prefix(task.tokens);
                f_sim_best = float(n_keep) / task.tokens.size();
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const int32_t n_tokens = ret->prompt->n_tokens();
            const float f_keep = n_tokens > 0 ? float(n_keep) / n_tokens : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // without the last user message of the slot, the task belongs to another conversation
            const bool is_other = n_keep < ret->prompt->last_user_end && n_tokens - n_keep >= n_save_min;

            // if we are about to lose another conversation or a large portion of the existing context - save it in the prompt cache
            if (is_other || f_keep < 0.5f) {
                update_cache   = true;
                only_free_room = f_keep >= 0.5f;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, slots.size(), -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            // a long chat stays if the slot of a short prompt, such as the request for a title, is free as well
            if (const auto * slot = slot_of_short(*ret)) {
                ret = slot;
            }

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    if (!update_cache || only_free_room) {
        const bool has_better = prompt_cache->has_better(*ret->prompt, task.tokens, lora, ret->n_ctx);
        update_cache   = update_cache || has_better;
        only_free_room = only_free_room && !has_better && prompt_cache->ckpt_keep > 0;
    }

    return { ret->id, update_cache, only_free_room };
}

std::list<std::shared_ptr<const common_prompt_checkpoint>>::iterator server_prompt::first_ckpt_to_drop() {
    for (auto it = checkpoints.begin(); it != checkpoints.end(); ++it) {
        if (forks.is_fork((*it)->n_tokens)) {
            return it;
        }
    }
    if (has_system_ckpt()) {
        const auto * ckpt_system = system_ckpt();
        for (auto it = checkpoints.begin(); std::next(it) != checkpoints.end(); ++it) {
            if (it->get() != ckpt_system && (*it)->n_tokens != last_user_pos) {
                return it;
            }
        }
    }
    auto it = checkpoints.begin();
    if (checkpoints.size() > 1 && (*it)->n_tokens == last_user_pos) {
        ++it;
    }
    return it;
}

const common_prompt_checkpoint * server_prompt::system_ckpt() const {
    const common_prompt_checkpoint * res = nullptr;
    for (const auto & ckpt : checkpoints) {
        if (ckpt->n_tokens > server_slot_sched::n_start_again && ckpt->n_tokens <= n_system && !forks.is_fork(ckpt->n_tokens)) {
            res = ckpt.get();
        }
    }
    return res;
}

bool server_prompt::has_system_ckpt() const {
    const auto * ckpt = system_ckpt();
    return ckpt != nullptr && ckpt->n_tokens != last_user_pos && ckpt != checkpoints.back().get();
}

size_t server_prompt::drop_old_ckpts(size_t n_keep, size_t need) {
    size_t res = 0;
    while (res < need && checkpoints.size() > n_keep) {
        const auto it = first_ckpt_to_drop();
        if (!forks.is_fork((*it)->n_tokens)) {
            forks = {}; // it has fewer than without forks from here on
        }
        res += it->use_count() == 1 ? (*it)->size() : 0;
        checkpoints.erase(it);
    }
    return res;
}

bool server_prompt::make_ckpt_place(size_t size, size_t given) {
    const int64_t missing = server_host_ram_missing(size, SERVER_HOST_RAM_MARGIN_CHAT);
    if (missing <= 0 || given >= size) {
        return true;
    }
    if (checkpoints.empty()) {
        return false;
    }
    // asked before it goes: a smaller one, or one that a cached prompt shares, may not give enough
    const auto   it   = first_ckpt_to_drop();
    const size_t back = it->use_count() == 1 ? (*it)->size() : 0;
    if (back < size && (int64_t) back < missing) {
        return false;
    }
    drop_old_ckpts(checkpoints.size() - 1, SIZE_MAX);
    return true;
}

int32_t server_prompt::get_shareable_prefix(const server_tokens & input, bool exact) const {
    const int32_t n = tokens.get_common_prefix(input);
    const bool has_new_tokens = n < (int32_t) input.size();
    if (!exact || n == 0 || (n == n_tokens() && has_new_tokens)) {
        return n;
    }

    // the live state is past the split, only a checkpoint can be shared
    return get_reuse(n, has_new_tokens, 0, INT32_MAX).n_past;
}

server_slot_donor server_slot_sched::select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const {
    server_slot_donor ret;

    int32_t n_done_best = 0;

    for (const auto & slot : slots) {
        if (!slot.can_donate || !slot.is_processing || slot.task == nullptr || slot.id == id_slot) {
            continue;
        }

        // what the slot has now, and what it has once its prompt is processed
        const int32_t n_done = slot.prompt->get_shareable_prefix(task.tokens, donor_exact);
        int32_t       n_cur  = slot.task->tokens.get_common_prefix(task.tokens);

        if (donor_exact) {
            // the task needs at least 1 token of its own to evaluate [TAG_PROMPT_LOGITS]
            if (n_cur > 0 && n_cur == (int32_t) task.tokens.size()) {
                n_cur--;

                // the split would be inside a media chunk
                if (task.tokens[n_cur] == LLAMA_TOKEN_NULL) {
                    n_cur = 0;
                }
            }

            // the slot is already past the shared tokens
            if (slot.n_task_done > n_cur) {
                n_cur = 0;
            }
        }

        n_cur = std::max(n_cur, n_done);

        SLT_TRC(slot, " - checking donor, n_tokens = %d, n_done = %d, n_have = %d\n", n_cur, n_done, n_have);

        if (n_cur < n_have + n_donor_min) {
            continue;
        }

        // the longest prefix wins, then the slot that is the furthest along
        if (n_cur > ret.n_tokens || (n_cur == ret.n_tokens && n_done > n_done_best)) {
            ret         = { slot.id, n_cur };
            n_done_best = n_done;
        }
    }

    return ret;
}

// can the request of this slot be paused and recomputed later?
static bool can_preempt(const server_slot_info & slot) {
    // an idle slot holds no request, and only plain completions are replayed: the other task types are stateless (embedding, rerank) or run their own decode loop (TTS, realtime)
    if (!slot.is_processing || !slot.task || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
        return false;
    }

    // parallel completions (several outputs from one prompt): the children wait for the shared prefix of the parent and share its cells, pausing either side could break that hand-over
    // requests that only reuse a cached prefix are fine
    if (slot.task->is_parent() || slot.task->is_child() || slot.task->n_tokens_shared > 0) {
        return false;
    }

    // the tokens before the invocation of an aLoRA are processed without the adapter, the recompute does not
    if (slot.is_alora) {
        return false;
    }

    if (slot.is_paused) {
        // only when the recompute is under way, otherwise it holds no cells
        if (slot.prompt->n_tokens() == 0) {
            return false;
        }
    } else if (!slot.is_running) {
        return false;
    }

    return slot.is_text_only;
}

// is the request of this slot running and able to release cells when it ends?
static bool can_release_cells(const server_slot_info & slot) {
    if (!slot.is_processing || slot.audio_wait) {
        return false;
    }

    // they drive their own decode loop and may stay open, nothing is gained by waiting for them
    if (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
        return false;
    }

    // paused requests that are not recomputing yet do not run
    return !slot.is_paused || slot.prompt->n_tokens() > 0;
}

int server_slot_sched::select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const {
    GGML_ASSERT(slots.size() == n_undecoded.size());

    const server_slot_info * victim = nullptr;
    int32_t n_cached_victim = 0;
    int n_candidates = 0;

    for (size_t i = 0; i < slots.size(); i++) {
        const auto & slot = slots[i];

        if (!can_preempt(slot)) {
            continue;
        }

        // tokens of this slot with cells in the cache
        const int32_t n_cached = slot.prompt->n_tokens() - n_undecoded[i];
        GGML_ASSERT(n_cached >= 0);

        // a request with nothing in the cache frees nothing
        if (n_cached == 0) {
            continue;
        }

        n_candidates++;

        // pause the newest request
        if (!victim || slot.task->id > victim->task->id) {
            victim = &slot;
            n_cached_victim = n_cached;
        }
    }

    if (!victim) {
        return -1;
    }

    // the request that cannot get a cell is the only one that can be paused, it waits for the others that cannot be paused, unless they do not exist: then it does not fit on its own
    if (n_candidates == 1 && victim->id == id_failed) {
        const bool has_others = std::any_of(slots.begin(), slots.end(), [&](const server_slot_info & slot) {
            return slot.id != victim->id && can_release_cells(slot);
        });

        if (!has_others) {
            return -1;
        }
    }

    SLT_WRN(*victim, "KV cache is full, pausing the request to recompute it later, n_tokens = %d, n_slots_busy = %d\n", n_cached_victim, n_candidates);

    return victim->id;
}

bool server_slot_sched::can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const {
    const server_slot_info * slot = nullptr;
    for (const auto & other : slots) {
        if (other.id == id_slot) {
            slot = &other;
            break;
        }
    }

    GGML_ASSERT(slot);

    if (slot->prompt->n_tokens() > 0) {
        return true; // recompute under way
    }

    // tokens held by the running requests, each one also needs a cell for its next token
    // a request that recomputes is going to hold all of its tokens again
    int64_t n_others = 0;

    for (const auto & other : slots) {
        // the older one goes on first, this one would only be paused again
        if (pass_paused > 0 && other.is_paused && other.prompt->n_tokens() == 0 && other.task->id < slot->task->id) {
            return false;
        }
        // a newer request that has passed this one is paused when the cache is full, so it is not in the way
        if (pass_paused > 0 && !other.is_paused && other.is_processing && other.task->id > slot->task->id) {
            continue;
        }
        if (other.id != slot->id && can_release_cells(other)) {
            n_others += (other.is_paused ? other.n_preempt_tokens : other.prompt->n_tokens()) + 1;
        }
    }

    if (n_others == 0) {
        return true;
    }

    // the recompute would fill the cache and pause a request again, which wastes the work
    return slot->preempt_epoch != n_release &&
           n_others + (int64_t) slot->n_preempt_tokens + 1 <= (int64_t) n_ctx;
}
