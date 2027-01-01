// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "testing.h"

#include "../tools/server/server-chat.h"
#include "../tools/server/server-common.h"
#include "../tools/server/server-decision.h"
#include "../tools/server/server-queue.h"
#include "../tools/server/server-realtime.h"
#include "../tools/server/server-schema.h"
#include "../tools/server/server-slot-sched.h"
#include "../tools/server/server-task.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <regex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// unit tests for server internal components, no model required
// NOTE: end-to-end tests live in tools/server/tests
// see skills/code-review/SKILL.md for more

//
// server_tokens (text only, has_mtmd = false)
//

static void test_server_tokens_basic(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    t.assert_equal("size", (size_t) 3, st.size());
    t.assert_true("not empty", !st.empty());
    t.assert_equal("operator[]", 2, st[1]);

    st.push_back(4);
    t.assert_equal("push_back", (size_t) 4, st.size());
    t.assert_true("get_tokens", st.get_tokens() == llama_tokens({1, 2, 3, 4}));

    st.insert({5, 6});
    t.assert_true("insert appends", st.get_tokens() == llama_tokens({1, 2, 3, 4, 5, 6}));

    st.set_token(0, 9);
    t.assert_equal("set_token", 9, st[0]);

    bool thrown = false;
    try {
        st.push_back(LLAMA_TOKEN_NULL);
    } catch (const std::exception &) {
        thrown = true;
    }
    t.assert_true("push_back(LLAMA_TOKEN_NULL) throws", thrown);
    t.assert_equal("size unchanged after throw", (size_t) 6, st.size());

    st.clear();
    t.assert_true("clear", st.empty());
}

static void test_server_tokens_pos(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    t.assert_equal("pos_next()", (llama_pos) 5, st.pos_next());
    t.assert_equal("pos_next(0)", (llama_pos) 0, st.pos_next(0));
    t.assert_equal("pos_next(3)", (llama_pos) 3, st.pos_next(3));

    t.assert_equal("size_up_to_pos(0)", (size_t) 0, st.size_up_to_pos(0));
    t.assert_equal("size_up_to_pos(3)", (size_t) 3, st.size_up_to_pos(3));
    t.assert_equal("size_up_to_pos clamps", (size_t) 5, st.size_up_to_pos(100));
}

static void test_server_tokens_keep_first(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    st.keep_first(5);
    t.assert_equal("keep all", (size_t) 5, st.size());
    st.keep_first(2);
    t.assert_true("keep 2", st.get_tokens() == llama_tokens({1, 2}));
    st.keep_first(0);
    t.assert_true("keep 0", st.empty());
}

static void test_server_tokens_common_prefix(testing & t) {
    server_tokens a(llama_tokens{1, 2, 3, 4}, false);
    server_tokens empty(llama_tokens{}, false);

    t.assert_equal("both empty",  (size_t) 0, empty.get_common_prefix(empty));
    t.assert_equal("one empty",   (size_t) 0, a.get_common_prefix(empty));
    t.assert_equal("identical",   (size_t) 4, a.get_common_prefix(a));
    t.assert_equal("diverge at 2", (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 9, 4}, false)));
    t.assert_equal("diverge at 0", (size_t) 0, a.get_common_prefix(server_tokens(llama_tokens{9, 2, 3, 4}, false)));
    t.assert_equal("b is prefix",  (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2}, false)));
    t.assert_equal("a is prefix",  (size_t) 4, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 3, 4, 5, 6}, false)));
}

static void test_server_tokens_take_spelling(testing & t) {
    // 1 "a", 2 "b", 3 "ab", 4 "c", 5 "bc", 6 "abc", 7 and 8: control tokens
    const auto piece = [](llama_token id) -> std::string {
        static const std::vector<std::string> pieces = { "", "a", "b", "ab", "c", "bc", "abc", "", "" };
        return pieces.at(id);
    };
    const auto check = [&](const std::string & name, const llama_tokens & cached, const llama_tokens & prompt, const llama_tokens & expected, size_t n_changed) {
        server_tokens b(prompt, false);
        const server_tokens a(cached, false);
        const auto match = b.match_spelling(a, piece);
        b.take_spelling(a, match);
        t.assert_true(name, b.get_tokens() == expected);
        t.assert_equal(name + ": places", n_changed, match.places.size());
    };
    check("same",                     { 7, 1, 2, 8 },    { 7, 1, 2, 8, 4 },    { 7, 1, 2, 8, 4 },    0);
    check("split in the cache",       { 7, 1, 2, 8 },    { 7, 3, 8, 4 },       { 7, 1, 2, 8, 4 },    1);
    check("joined in the cache",      { 7, 3, 8 },       { 7, 1, 2, 8, 4 },    { 7, 3, 8, 4 },       1);
    check("other border",             { 7, 3, 4, 8 },    { 7, 1, 5, 8, 7 },    { 7, 3, 4, 8, 7 },    1);
    check("two places",               { 1, 2, 4, 1, 2 }, { 3, 4, 3, 8 },       { 1, 2, 4, 1, 2, 8 }, 2);
    check("the reply was cut there",  { 7, 1, 2 },       { 7, 6, 8 },          { 7, 6, 8 },          0);
    check("other text",               { 7, 1, 2, 8 },    { 7, 5, 8 },          { 7, 5, 8 },          0);
    check("same, then other text",    { 7, 1, 2, 4, 8 }, { 7, 3, 1, 8 },       { 7, 1, 2, 1, 8 },    1);
    check("a control token stays",    { 7, 8, 1 },       { 7, 7, 1 },          { 7, 7, 1 },          0);
    check("empty cache",              {},                { 1, 2 },             { 1, 2 },             0);

    const server_tokens b(llama_tokens{ 7, 3, 4, 3, 8, 4 }, false);
    const auto match = b.match_spelling(server_tokens(llama_tokens{ 7, 1, 2, 4, 1, 2 }, false), piece);
    const std::vector<size_t> to = { 0, 1, 3, 4, 6, 7 };
    bool moved = true;
    for (size_t i = 0; i < to.size(); ++i) {
        moved = moved && match.moved(i) == to[i];
    }
    t.assert_true("where the tokens go", moved);
    t.assert_equal("tokens with the same text", (size_t) 4, match.n_match);

    // a chat of 200,000 tokens, other tokens for the same text at every 100th place
    llama_tokens cached;
    llama_tokens prompt;
    for (int i = 0; prompt.size() < 200000; ++i) {
        const bool other = i % 100 == 50;
        cached.insert(cached.end(), { 7, 1, 4 });
        prompt.insert(prompt.end(), { 7, 1, 4 });
        cached.insert(cached.end(), other ? std::initializer_list<llama_token>{ 1, 2 } : std::initializer_list<llama_token>{ 3 });
        prompt.push_back(3);
    }
    const server_tokens a(cached, false);
    server_tokens c(prompt, false);
    const int64_t t_start = ggml_time_us();
    const auto large = c.match_spelling(a, piece);
    c.take_spelling(a, large);
    const double t_ms = (ggml_time_us() - t_start) / 1000.0;
    printf("take_spelling: %zu places in %zu tokens, %.2f ms\n", large.places.size(), prompt.size(), t_ms);
    t.assert_true("a long chat", c.get_tokens() == cached && large.places.size() == 500);
    t.assert_true("fast", t_ms < 100);
}

static void test_server_tokens_serialize(testing & t) {
    // same packing as slot save/restore in server-context.cpp
    auto pack = [](const std::vector<char> & data) {
        llama_tokens packed(data.size() / sizeof(llama_token));
        memcpy(packed.data(), data.data(), data.size());
        return packed;
    };

    t.test("roundtrip", [&](testing & t) {
        server_tokens st(llama_tokens{10, 20, 30}, false);
        std::vector<char> data = st.serialize();
        t.assert_equal("aligned to llama_token", (size_t) 0, data.size() % sizeof(llama_token));

        server_tokens restored = server_tokens::deserialize(pack(data), false);
        t.assert_true("tokens", restored.get_tokens() == st.get_tokens());
    });

    t.test("roundtrip empty", [&](testing & t) {
        server_tokens st(llama_tokens{}, false);
        server_tokens restored = server_tokens::deserialize(pack(st.serialize()), false);
        t.assert_true("empty", restored.empty());
    });

    t.test("legacy plain token list", [&](testing & t) {
        server_tokens restored = server_tokens::deserialize(llama_tokens{7, 8, 9}, false);
        t.assert_true("tokens", restored.get_tokens() == llama_tokens({7, 8, 9}));
    });

    auto expect_throw = [](testing & t, const std::string & msg, const llama_tokens & packed) {
        bool thrown = false;
        try {
            server_tokens::deserialize(packed, false);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true(msg, thrown);
    };

    t.test("corrupted", [&](testing & t) {
        llama_tokens good = pack(server_tokens(llama_tokens{10, 20, 30}, false).serialize());

        llama_tokens bad_version = good;
        bad_version[1] = 999;
        expect_throw(t, "bad version", bad_version);

        llama_tokens truncated = good;
        truncated.pop_back();
        expect_throw(t, "truncated", truncated);

        llama_tokens trailing = good;
        trailing.push_back(42);
        expect_throw(t, "trailing data", trailing);

        llama_tokens huge_count = good;
        huge_count[2] = 0x7fffffff;
        expect_throw(t, "huge token count", huge_count);

        expect_throw(t, "marker only", llama_tokens{LLAMA_TOKEN_NULL});
    });
}

static void test_server_tokens_clone(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    server_tokens cl = st.clone();
    cl.push_back(4);
    t.assert_equal("original untouched", (size_t) 3, st.size());
    t.assert_equal("clone grew", (size_t) 4, cl.size());
    t.assert_true("get_text_tokens", cl.get_text_tokens() == llama_tokens({1, 2, 3, 4}));
}

static void test_server_tokens_get_hash(testing & t) {
    auto make_tokens = [](size_t n) {
        llama_tokens res(n);
        for (size_t i = 0; i < n; i++) {
            res[i] = 100 + (llama_token) i;
        }
        return res;
    };

    {
        server_tokens a(make_tokens(200), false);
        t.assert_true("same tokens", a.get_hash() == a.clone().get_hash());

        llama_tokens toks = make_tokens(200);
        toks.back() = 7;
        t.assert_true("other last token", a.get_hash() != server_tokens(toks, false).get_hash());
        t.assert_true("prefix", a.get_hash() != server_tokens(make_tokens(199), false).get_hash());
        t.assert_equal("common prefix, other last token", (size_t) 199, a.get_common_prefix(server_tokens(toks, false)));
    }

    {
        mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
        const mtmd_input_chunk * image = chunks[1];
        const size_t n_image = mtmd_input_chunk_get_n_tokens(image);
        const size_t i_image = 10;

        auto make_mtmd = [&](bool with_image, llama_token last) {
            server_tokens res(make_tokens(i_image), true);
            if (with_image) {
                res.push_back(image);
            }
            while (res.size() < i_image + n_image) {
                res.push_back(5);
            }
            res.push_back(last);
            return res;
        };

        server_tokens a = make_mtmd(true, 1);
        t.assert_true("image, same tokens", a.get_hash() == make_mtmd(true, 1).get_hash());
        t.assert_true("text in place of the image", a.get_hash() != make_mtmd(false, 1).get_hash());
        t.assert_equal("common prefix, image", i_image + n_image, a.get_common_prefix(make_mtmd(true, 2)));
        t.assert_equal("common prefix, text in place of the image", i_image, a.get_common_prefix(make_mtmd(false, 1)));
    }
}

//
// server_prompt_cache_disk
//

// the prompts share the first n_tokens - 1 tokens when only "last" differs
static server_prompt_cache_state make_cache_state(size_t n_tokens, llama_token last, size_t size_main) {
    llama_tokens toks(n_tokens);
    for (size_t i = 0; i < n_tokens; i++) {
        toks[i] = 100 + (llama_token) i;
    }
    toks.back() = last;

    server_prompt_cache_state res;
    res.prompt.tokens = server_tokens(toks, false);
    res.data.main.assign(size_main, (uint8_t) last);
    res.data.drft.assign(3, 7);

    auto ckpt = std::make_shared<common_prompt_checkpoint>();
    ckpt->n_tokens  = n_tokens / 2;
    ckpt->pos_min   = 1;
    ckpt->pos_max   = (llama_pos) n_tokens / 2;
    ckpt->data_tgt  = { 1, 2, 3, 4 };
    ckpt->data_spec = { 5 };
    res.prompt.checkpoints.push_back(std::move(ckpt));

    return res;
}

static void test_server_prompt_cache_disk(testing & t) {
    namespace fs = std::filesystem;

    const size_t n_tok = 138;

    const fs::path dir = fs::temp_directory_path() / ("test-server-cache-disk-" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);

    const std::string compat   = "0123456789abcdef";
    const auto        state    = make_cache_state(n_tok, 1, 1000);
    const auto &      tokens   = state.prompt.tokens;

    {
        common_params params;
        const auto plain = server_prompt_cache_disk_compat(params, 1, std::nullopt);
        t.assert_true("different target layout", server_prompt_cache_disk_compat(params, 2, std::nullopt) != plain);
        params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        const auto mtp = server_prompt_cache_disk_compat(params, 1, 2);
        t.assert_true("MTP without a separate draft model", mtp != plain);
        t.assert_true("MTP disabled at runtime", server_prompt_cache_disk_compat(params, 1, std::nullopt) != mtp);
        t.assert_true("different draft layout", server_prompt_cache_disk_compat(params, 1, 3) != mtp);
    }

    {
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        t.assert_equal("empty dir", (size_t) 0, disk.get_entries().size());
        t.assert_true("save", disk.save(state));
        t.assert_true("save again", disk.save(state));
        t.assert_equal("one file", (size_t) 1, disk.get_entries().size());
        t.assert_equal("size", (size_t) fs::file_size(dir / disk.get_entries().front().name), disk.size());
    }

    {
        // the files are found again after a restart
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        t.assert_equal("scan", (size_t) 1, disk.get_entries().size());

        const auto & entry = disk.get_entries().front();
        t.assert_equal("n_tokens", n_tok, entry.tokens.size());
        t.assert_equal("tokens in the index", n_tok, entry.tokens.get_common_prefix(tokens));

        const auto other = make_cache_state(n_tok + 50, 2, 10);
        t.assert_equal("lookup", n_tok - 1, other.prompt.tokens.get_common_prefix(entry.tokens));

        const size_t n_max = 100000;

        server_prompt_cache_state loaded;
        t.assert_true("load, not enough shared",  !disk.load(other.prompt.tokens, n_tok - 1, n_max, loaded));
        t.assert_true("load, prompt is too long", !disk.load(other.prompt.tokens, 0, n_tok - 1, loaded));
        t.assert_true("load", disk.load(other.prompt.tokens, n_tok - 2, n_max, loaded));
        t.assert_equal("tokens", n_tok, loaded.prompt.tokens.get_common_prefix(tokens));
        t.assert_equal("tokens size", n_tok, loaded.prompt.tokens.size());
        t.assert_true("state", loaded.data.main == state.data.main);
        t.assert_true("draft state", loaded.data.drft == state.data.drft);
        t.assert_equal("checkpoints", (size_t) 1, loaded.prompt.checkpoints.size());

        const auto & ckpt     = *loaded.prompt.checkpoints.front();
        const auto & ckpt_ref = *state.prompt.checkpoints.front();
        t.assert_equal("checkpoint n_tokens", ckpt_ref.n_tokens, ckpt.n_tokens);
        t.assert_equal("checkpoint pos_min", ckpt_ref.pos_min, ckpt.pos_min);
        t.assert_equal("checkpoint pos_max", ckpt_ref.pos_max, ckpt.pos_max);
        t.assert_true("checkpoint data", ckpt.data_tgt == ckpt_ref.data_tgt && ckpt.data_dft.empty() && ckpt.data_spec == ckpt_ref.data_spec);

        // same length, other last token: both are kept
        t.assert_true("save other", disk.save(make_cache_state(n_tok, 2, 1000)));
        t.assert_equal("two files", (size_t) 2, disk.get_entries().size());

        // a longer prompt replaces the prompts that are its prefix
        auto longer = make_cache_state(n_tok, 1, 1000);
        longer.prompt.tokens.push_back(3);
        t.assert_true("save longer", disk.save(longer));
        t.assert_equal("prefix removed", (size_t) 2, disk.get_entries().size());
        t.assert_equal("longer is the newest", n_tok + 1, disk.get_entries().back().tokens.size());
    }

    {
        // a file that is not a cache file is left alone
        const fs::path path_other = dir / "notes.cache";
        std::ofstream(path_other) << "not a cache file";

        // another model sees the files but cannot use them
        server_prompt_cache_disk disk(dir.string(), "fedcba9876543210", 0, false);
        t.assert_equal("other compat, files", (size_t) 2, disk.get_entries().size());
        t.assert_equal("other compat, n_tokens", (size_t) 0, disk.get_entries().front().tokens.size());
        t.assert_true("other compat, size", disk.size() > 2000);
        t.assert_true("file name", string_starts_with(disk.get_entries().front().name, "0123456789abcdef-") && string_ends_with(disk.get_entries().front().name, ".cache"));
    }

    {
        // room for two files of this size
        server_prompt_cache_disk disk(dir.string(), compat, 4000, false);
        const std::string oldest = disk.get_entries().front().name;

        t.assert_true("save over the limit", disk.save(make_cache_state(n_tok, 4, 1000)));
        t.assert_equal("oldest removed", (size_t) 2, disk.get_entries().size());
        t.assert_true("oldest file removed", !fs::exists(dir / oldest));
        t.assert_true("too large", !disk.save(make_cache_state(n_tok, 5, 5000)));
        t.assert_equal("quota skips", (uint64_t) 1, disk.get_stats().n_skips_quota);
    }

    {
        // a broken file is removed
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        const auto & entry = disk.get_entries().front();
        const fs::path path = dir / entry.name;
        fs::resize_file(path, fs::file_size(path) - 1);

        // the other file matches the same prompt and is loaded in its place
        server_prompt_cache_state loaded;
        t.assert_true("load with a broken file", disk.load(tokens, 0, 100000, loaded));
        t.assert_equal("broken file removed", (size_t) 1, disk.get_entries().size());
        t.assert_true("broken file deleted", !fs::exists(path));

        const fs::path path_last = dir / disk.get_entries().front().name;
        fs::resize_file(path_last, fs::file_size(path_last) - 1);
        server_prompt_cache_disk disk_new(dir.string(), compat, 0, false);
        t.assert_equal("broken file removed by the scan", (size_t) 0, disk_new.get_entries().size());
    }

    t.assert_true("other file is kept", fs::exists(dir / "notes.cache"));

    {
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        t.assert_true("save before corrupting header", disk.save(state));
        const fs::path path = dir / disk.get_entries().front().name;
#ifndef _WIN32
        const auto perms = fs::status(path).permissions();
        fs::permissions(path, fs::perms::none);
        if (!std::ifstream(path)) {
            server_prompt_cache_disk unreadable(dir.string(), compat, 0, false);
            t.assert_equal("unreadable file counts towards quota", disk.size(), unreadable.size());
            server_prompt_cache_state loaded;
            t.assert_true("unreadable file not loaded", !disk.load(tokens, 0, 100000, loaded));
            t.assert_true("unreadable file kept", fs::exists(path));
        }
        fs::permissions(path, perms);
#endif
        {
            std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
            const uint64_t sizes[] = { UINT64_MAX, state.data.main.size() + state.data.drft.size() + 1 };
            const std::streamoff offset_main_size = 2 * sizeof(uint32_t) + 3 * sizeof(uint64_t);
            file.seekp(offset_main_size);
            file.write((const char *) sizes, sizeof(sizes));
        }
        server_prompt_cache_disk scanned(dir.string(), compat, 0, false);
        t.assert_true("wrapped header sizes rejected during scan", scanned.get_entries().empty());

        t.assert_true("save before corrupting checkpoint", scanned.save(state));
        {
            std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
            const uint64_t size_tgt = 0;
            const std::streamoff payload = state.prompt.checkpoints.front()->size();
            file.seekp(-payload - 3 * (std::streamoff) sizeof(uint64_t), std::ios::end);
            file.write((const char *) &size_tgt, sizeof(size_tgt));
        }
        server_prompt_cache_state loaded;
        t.assert_true("unused checkpoint bytes rejected", !scanned.load(tokens, 0, 100000, loaded));
        t.assert_true("invalid checkpoint removed", !fs::exists(path));
    }

    {
        // the last user message predates the tool calls
        fs::remove_all(dir);
        fs::create_directories(dir);

        auto st = make_cache_state(n_tok, 1, 1000);
        st.prompt.checkpoints.clear();
        st.prompt.n_system = 25;
        st.prompt.last_user_pos = 75;
        const std::vector<std::pair<int64_t, int>> ckpts = { {10, 1}, {20, 1}, {60, 2}, {70, 2}, {90, 3}, {100, 4}, {130, 4} };
        for (const auto & [n, id_task] : ckpts) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->n_tokens = n;
            ckpt->id_task  = id_task;
            ckpt->pos_min  = 0;
            ckpt->pos_max  = (llama_pos) n;
            ckpt->data_tgt = { 1 };
            st.prompt.checkpoints.push_back(std::move(ckpt));
        }

        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        t.assert_true("thin, save", disk.save(st));

        server_prompt_cache_state loaded;
        t.assert_true("thin, load", disk.load(st.prompt.tokens, 0, 100000, loaded));

        std::vector<int64_t> n_tokens;
        for (const auto & ckpt : loaded.prompt.checkpoints) {
            n_tokens.push_back(ckpt->n_tokens);
        }
        t.assert_true("thin, kept", n_tokens == std::vector<int64_t>({ 20, 70, 100, 130 }));

        st.prompt.tokens.push_back(9);
        st.prompt.last_user_pos = st.prompt.n_system;
        t.assert_true("first turn, save", disk.save(st));
        t.assert_true("first turn, load", disk.load(st.prompt.tokens, 0, 100000, loaded));
        t.assert_equal("first turn, no duplicate", (size_t) 3, loaded.prompt.checkpoints.size());

        disk.min_tokens = n_tok + 1;
        t.assert_true("min tokens, not saved", !disk.save(make_cache_state(n_tok, 9, 1000)));
        t.assert_equal("short prompt skips", (uint64_t) 1, disk.get_stats().n_skips_min_tokens);
        disk.lora.emplace_back();
        t.assert_true("different lora, not saved", !disk.save(state));
        t.assert_equal("lora skips", (uint64_t) 1, disk.get_stats().n_skips_lora);
        t.assert_equal("only one skip reason", (uint64_t) 1, disk.get_stats().n_skips_min_tokens);
    }

    {
        fs::remove_all(dir);
        fs::create_directories(dir);
        server_prompt_cache_disk disk(dir.string(), compat, 4000, false);
        auto longer = make_cache_state(n_tok, 1, 2000);
        longer.prompt.tokens.push_back(3);
        t.assert_true("save replacement", disk.save(longer));
        const auto path = dir / disk.get_entries().front().name;
        fs::remove(path);
        fs::create_directory(path);

        t.assert_true("save prefix", disk.save(state));
        t.assert_true("save unrelated prompt", disk.save(make_cache_state(n_tok, 2, 1000)));
        const auto prefix = dir / disk.get_entries().front().name;
        const auto other  = dir / disk.get_entries().back().name;
        t.assert_true("rename failed", !disk.save(longer));
        t.assert_true("prefix kept", fs::is_regular_file(prefix));
        t.assert_true("unrelated prompt kept", fs::is_regular_file(other));
        t.assert_equal("no eviction on failure", (uint64_t) 0, disk.get_stats().n_evictions);
    }

    {
        fs::remove_all(dir);
        fs::create_directories(dir);
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        t.assert_true("save before lock failure", disk.save(state));
        const auto tmp = dir / (disk.get_entries().front().name + ".tmp");
        std::ofstream(tmp) << "partial";
        const auto lock = dir / ".lock";
        fs::remove(lock);
        fs::create_directory(lock);

        server_prompt_cache_disk restarted(dir.string(), compat, 0, false);
        t.assert_true("no unlocked scan", restarted.get_entries().empty());
        server_prompt_cache_state loaded;
        t.assert_true("no unlocked load", !disk.load(tokens, 0, 100000, loaded));
        t.assert_true("no unlocked save", !disk.save(make_cache_state(n_tok, 2, 1000)));
        t.assert_true("no unlocked cleanup", fs::exists(tmp));

        fs::remove(lock);
        t.assert_true("retry initial scan", restarted.load(tokens, 0, 100000, loaded));
        t.assert_true("cleanup after lock recovery", !fs::exists(tmp));
        t.assert_true("save after lock recovery", disk.save(make_cache_state(n_tok, 2, 1000)));
    }

    {
        fs::remove_all(dir);
        fs::create_directories(dir);
        server_prompt_cache_disk writer(dir.string(), compat, 0, false);
        fs::last_write_time(dir, fs::file_time_type::clock::now() - std::chrono::hours(1));
        server_prompt_cache_disk reader(dir.string(), compat, 0, false);
        server_prompt_cache_state loaded;
        t.assert_true("shared, initial miss", !reader.load(tokens, 0, 100000, loaded));
        t.assert_true("shared, write after miss", writer.save(state));
        t.assert_true("shared, discover new file", reader.load(tokens, 0, 100000, loaded));
        t.assert_true("shared, new state", loaded.data.main == state.data.main);
    }

    {
        fs::remove_all(dir);
        fs::create_directories(dir);
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        const auto request = make_cache_state(101, 3, 1000);
        auto longer = make_cache_state(101, 1, 1000);
        while (longer.prompt.tokens.size() < 200) {
            longer.prompt.tokens.push_back(4);
        }
        t.assert_true("save 100/200 match", disk.save(longer));
        server_prompt_cache_state loaded;
        t.assert_true("equal fraction, skip read", !disk.load(request.prompt.tokens, 50, 200, loaded, 0.5f));
        t.assert_equal("no disk reads", (uint64_t) 0, disk.get_stats().n_loads);
        t.assert_true("save 80/81 match", disk.save(make_cache_state(81, 2, 1000)));
        t.assert_true("shorter prefix with better fraction", disk.load(request.prompt.tokens, 50, 200, loaded, 0.5f));
        t.assert_equal("only eligible file loaded", (size_t) 81, loaded.prompt.tokens.size());

        t.assert_true("has_better, eligible file", disk.has_better(request.prompt.tokens, 50, 200, 0.5f));
        disk.min_tokens = 30;
        t.assert_true("has_better, gain is too small", !disk.has_better(request.prompt.tokens, 50, 200, 0.5f));
        t.assert_true("load, gain is too small", !disk.load(request.prompt.tokens, 50, 200, loaded, 0.5f));
        t.assert_equal("gain is too small, no disk reads", (uint64_t) 1, disk.get_stats().n_loads);
    }

    {
        // two servers with different models share the directory, both started on an empty directory
        fs::remove_all(dir);
        fs::create_directories(dir);

        server_prompt_cache_disk disk_a(dir.string(), compat, 0, false);
        server_prompt_cache_disk disk_b(dir.string(), "fedcba9876543210", 4000, false);

        t.assert_true("shared, save a", disk_a.save(make_cache_state(n_tok, 1, 1000)));
        t.assert_true("shared, save a again", disk_a.save(make_cache_state(n_tok, 2, 1000)));
        const std::string oldest = disk_a.get_entries().front().name;
        fs::last_write_time(dir / oldest, fs::file_time_type::clock::now() - std::chrono::hours(1));

        // b sees the files of a and removes the oldest one to stay under its limit
        t.assert_true("shared, save b", disk_b.save(make_cache_state(n_tok, 3, 1000)));
        t.assert_equal("shared, b sees all files", (size_t) 2, disk_b.get_entries().size());
        t.assert_true("shared, oldest file removed", !fs::exists(dir / oldest));

        // a finds out when it looks for the removed prompt, the other one is still there
        const auto state_1 = make_cache_state(n_tok, 1, 1000);
        const auto state_2 = make_cache_state(n_tok, 2, 1000);
        server_prompt_cache_state loaded;
        t.assert_true("shared, removed prompt", !disk_a.load(state_1.prompt.tokens, n_tok - 1, 100000, loaded));
        t.assert_equal("shared, a sees all files", (size_t) 2, disk_a.get_entries().size());
        t.assert_true("shared, kept prompt", disk_a.load(state_2.prompt.tokens, 0, 100000, loaded));
        t.assert_equal("shared, kept prompt tokens", n_tok, loaded.prompt.tokens.get_common_prefix(state_2.prompt.tokens));

        // a file left by a killed server is removed
        const fs::path path_tmp = dir / (oldest + ".tmp");
        std::ofstream(path_tmp) << "partial";
        t.assert_true("shared, save a after tmp", disk_a.save(make_cache_state(n_tok, 4, 1000)));
        t.assert_true("shared, tmp file removed", !fs::exists(path_tmp));
    }

    fs::remove_all(dir);
}

static void test_server_tokens(testing & t) {
    t.test("basic",         test_server_tokens_basic);
    t.test("pos",           test_server_tokens_pos);
    t.test("keep_first",    test_server_tokens_keep_first);
    t.test("common_prefix", test_server_tokens_common_prefix);
    t.test("take_spelling", test_server_tokens_take_spelling);
    t.test("serialize",     test_server_tokens_serialize);
    t.test("clone",         test_server_tokens_clone);
    t.test("get_hash", test_server_tokens_get_hash);
}

//
// server_slot_sched
//

// Random chats with checkpoints where their prompts part, next to the same chats without: the list without the extra ones and with the given up ones is
// always the one that there would be, a prompt goes back at most 512 tokens further, and the checkpoints never take more than their peak without forks.
static void test_server_ckpt_forks(testing & t) {
    std::mt19937 rng(42);
    const auto rnd = [&](int a, int b) { return (int64_t) std::uniform_int_distribution<int>(a, b)(rng); };

    int64_t n_forks = 0, n_given_up = 0, loss_max = 0;
    bool same = true, near = true, room = true, peaks = true;

    for (int run = 0; run < 300; ++run) {
        struct chat {
            server_ckpt_forks::ckpt_list ckpts;
            server_ckpt_forks            forks;
            int64_t                      last_user_pos = -1;
        };
        // the slots, then the copies in the prompt cache
        const size_t n_slots = rnd(1, 3);
        std::vector<chat> with(n_slots), without(n_slots);
        server_ckpt_budget budget, budget_ref;
        const int64_t min_step = rnd(0, 1) ? 8192 : rnd(200, 2000);
        const int32_t n_max    = rnd(0, 1) ? 32 : rnd(1, 12);
        const int     n_vary   = rnd(0, 1) ? 100 : 0; // a sliding window that is not full yet: a checkpoint can be larger than the one it stands in for

        const auto views = [&](std::vector<chat> & chats, size_t last) {
            std::vector<server_ckpt_budget::view> res;
            for (size_t i = chats.size(); i-- > 0; ) {
                if (i != last) {
                    res.push_back({ &chats[i].ckpts, &chats[i].forks, chats[i].last_user_pos });
                }
            }
            res.push_back({ &chats[last].ckpts, &chats[last].forks, chats[last].last_user_pos });
            return res;
        };
        const auto check = [&](size_t s) {
            const auto use = budget.note(views(with, s), 0);
            const auto ref = budget_ref.note(views(without, s), 0);
            room  = room && use.now <= budget.peak + 2*n_vary && use.before == ref.now;
            peaks = peaks && budget.peak == budget_ref.peak;
            for (size_t i = 0; i < with.size(); ++i) {
                const auto a = with[i].forks.get_before(with[i].ckpts);
                same = same && a.size() == without[i].ckpts.size();
                auto it = without[i].ckpts.begin();
                for (size_t k = 0; same && k < a.size(); ++k, ++it) {
                    same = a[k].n_tokens == (*it)->n_tokens && a[k].size == (size_t) (*it)->size();
                }
                for (const auto & c : without[i].ckpts) {
                    int64_t n_back = -1;
                    for (const auto & o : with[i].ckpts) {
                        n_back = o->n_tokens <= c->n_tokens ? std::max(n_back, o->n_tokens) : n_back;
                    }
                    near     = near && n_back >= 0 && c->n_tokens - n_back <= server_ckpt_forks::n_loss_max;
                    loss_max = std::max(loss_max, c->n_tokens - n_back);
                }
            }
        };

        std::vector<int64_t> n_chat(n_slots, 0);
        for (int task = 0; task < 60; ++task) {
            const size_t s = rnd(0, (int) n_slots - 1);
            chat & a = with[s];
            chat & b = without[s];

            const auto make = [&](int64_t n) {
                auto c = std::make_shared<common_prompt_checkpoint>();
                c->n_tokens = n;
                c->id_task  = task;
                c->data_tgt.resize(1000 + rnd(-n_vary, n_vary));
                for (chat * x : { &a, &b }) {
                    x->forks.set_before(n);
                    x->forks.make_room(x->ckpts, n, task, -1, min_step, n_max, [](const auto &, bool) {});
                }
                budget.settle(views(with, s), 0, c->size(), c->size(), true);
                a.ckpts.push_back(c);
                b.ckpts.push_back(c);
                check(s);
            };

            if (rnd(0, 9) < 3 && n_chat[s] > 200) {
                // the prompt parts from the last one: the old one is kept in the prompt cache or not
                if (rnd(0, 1)) {
                    with.push_back(with[s]);
                    without.push_back(without[s]);
                    if (with.size() > n_slots + 3) {
                        with.erase(with.begin() + n_slots);
                        without.erase(without.begin() + n_slots);
                    }
                }
                const int64_t n_cut = rnd(100, (int) n_chat[s] - 1);
                for (chat * x : { &with[s], &without[s] }) {
                    x->ckpts.remove_if([&](const auto & c) { return c->n_tokens > n_cut; });
                    x->forks.keep_first(x->ckpts, n_cut);
                    x->last_user_pos = -1;
                }
                check(s);
                n_chat[s] = n_cut;
                if (!with[s].forks.is_fork(n_cut) && std::none_of(with[s].ckpts.begin(), with[s].ckpts.end(), [&](const auto & c) { return c->n_tokens == n_cut; })) {
                    with[s].ckpts.remove_if([&](const auto & c) { return with[s].forks.is_fork(c->n_tokens); });
                    auto c = std::make_shared<common_prompt_checkpoint>();
                    c->n_tokens = n_cut;
                    c->id_task  = task;
                    c->data_tgt.resize(1000);
                    if (budget.settle(views(with, s), 0, c->size(), 0, false)) {
                        with[s].forks.n_fork[0] = n_cut;
                        with[s].ckpts.push_back(c);
                        n_forks++;
                    }
                    check(s);
                }
                continue;
            }

            const int64_t n_user = n_chat[s] + rnd(30, 600);
            const int64_t n_end  = n_user + rnd(30, 1500);
            a.last_user_pos = b.last_user_pos = n_user;
            make(n_user);
            make(n_end);
            n_chat[s] = n_end + 4;
        }
        for (const auto & x : with) {
            n_given_up += x.forks.given_up.size();
        }
    }

    t.assert_true("the same list as without forks", same);
    t.assert_true("a prompt goes back at most 512 tokens further", near);
    t.assert_true("no more bytes than their peak without forks", room);
    t.assert_true("the same peak", peaks);
    t.assert_true("there were forks", n_forks > 500 && n_given_up > 100);
    t.assert_true("some tokens further back", loss_max > 0);
}

// A long chat in small steps: wherever a prompt parts from it, a checkpoint is near. "near" is the way back to the end of the chat, and the spacing.
static void test_server_ckpt_spread(testing & t) {
    std::mt19937 rng(7);
    const auto rnd = [&](int a, int b) { return (int64_t) std::uniform_int_distribution<int>(a, b)(rng); };

    // the checkpoints of a chat of n_total tokens
    const auto chat = [&](int64_t n_total, int32_t n_max, int64_t min_step, int step_max) {
        server_ckpt_forks::ckpt_list ckpts;
        server_ckpt_forks forks;
        int64_t n = 0;
        for (int task = 0; n < n_total; ++task) {
            n += rnd(step_max / 10, step_max);
            forks.make_room(ckpts, n, task, -1, min_step, n_max, [](const auto &, bool) {});
            auto c = std::make_shared<common_prompt_checkpoint>();
            c->n_tokens = n;
            c->id_task  = task;
            ckpts.push_back(c);
        }
        return ckpts;
    };
    // tokens evaluated again before n
    const auto loss = [](const server_ckpt_forks::ckpt_list & ckpts, int64_t n) {
        int64_t res = n;
        for (const auto & c : ckpts) {
            res = c->n_tokens <= n ? std::min(res, n - c->n_tokens) : res;
        }
        return res;
    };

    bool room = true, spread = true, few = true, few_last = true, step = true;
    for (int run = 0; run < 50; ++run) {
        const auto all = chat(250000, 32, 8192, 3000);
        const int64_t n_end = all.back()->n_tokens;
        for (int64_t n_back = 0; n_back < n_end - 3000; n_back += 500) {
            spread = spread && loss(all, n_end - n_back) <= std::max<int64_t>(8192, n_back / 3) + 3000; // a quarter of the way from the older side of the gap
        }
        for (const int32_t n_max : { 1, 2, 3, 5, 10 }) {
            const auto part = chat(100000, n_max, 8192, 3000);
            const int64_t n_last = part.back()->n_tokens;
            room = room && (int32_t) part.size() <= n_max;
            // the last two requests, whatever else goes
            few_last = few_last && (n_max < 2 || n_last - (*std::next(part.rbegin()))->n_tokens <= 3000);
            few      = few      && (n_max < 5 || loss(part, n_last - 10000) < 50000);
        }
        // no minimum: the last n_max of a short chat are all there
        step = step && chat(20000, 1000, 0, 100).size() > 100;
    }
    // a long answer with a checkpoint every 1024 tokens: the last user message and the end of the prompt stay, but not at the cost of all older ones
    bool last_user = true, prompt_end = true, idle = true;
    int n_older = 0, n_chats = 0;
    for (int run = 0; run < 100; ++run) {
        const int32_t n_prompt = run % 2 ? 900 : 5000;
        for (const int32_t n_max : { 3, 4, 5, 6, 7, 8, 9, 10, 32 }) {
            server_ckpt_forks::ckpt_list ckpts;
            server_ckpt_forks forks;
            const auto add = [&](int64_t n, int task) {
                forks.make_room(ckpts, n, task, -1, 8192, n_max, [](const auto &, bool) {});
                auto c = std::make_shared<common_prompt_checkpoint>();
                c->n_tokens = n;
                c->id_task  = task;
                ckpts.push_back(c);
            };
            const auto has = [&](int64_t n) {
                return std::any_of(ckpts.begin(), ckpts.end(), [&](const auto & c) { return c->n_tokens == n; });
            };
            int64_t n = rnd(0, 2000);
            for (int task = 0; task < 30; ++task) {
                forks.n_last_user  = n;
                forks.n_prompt_end = n + rnd(600, n_prompt);
                for (const int64_t p : { n, forks.n_prompt_end - 516, forks.n_prompt_end - 4 }) {
                    add(p, task);
                }
                n = forks.n_prompt_end + rnd(300, n_prompt * 3);
                for (int64_t p = forks.n_prompt_end + 1024; p < n; p += 1024) {
                    add(p, task);
                }
                last_user  = last_user  && (n_max < 4 || has(forks.n_last_user));
                prompt_end = prompt_end && has(forks.n_prompt_end - 4);
                room       = room && (int32_t) ckpts.size() <= n_max;
                if (n_max == 4 && n_prompt == 900 && task > 3) {
                    n_chats++;
                    n_older += std::any_of(ckpts.begin(), ckpts.end(), [&](const auto & c) { return c->n_tokens > 0 && c->n_tokens < forks.n_last_user; });
                }
            }
            // idle: others take its room one by one, the two of the last message are the ones that stay
            for (size_t size = ckpts.size(); n_max > 3 && size > 2; ) {
                forks.make_room(ckpts, n, -1, -1, 8192, (int32_t) size, [](const auto &, bool) {});
                idle = idle && ckpts.size() < size && ckpts.size() >= 2 && has(forks.n_last_user) && has(forks.n_prompt_end - 4);
                size = ckpts.size() < size ? ckpts.size() : 0;
            }
        }
    }
    t.assert_true("full: with 4 an older one is left", n_older > n_chats * 9 / 10);
    t.assert_true("full: the one at the last user message stays", last_user);
    t.assert_true("full: the one at the end of the prompt stays", prompt_end);
    t.assert_true("idle: the two of the last message stay", idle);
    t.assert_true("never more than the maximum", room);
    t.assert_true("one is near wherever a prompt parts", spread);
    t.assert_true("full: the last two stay", few_last);
    t.assert_true("full: one is left between the start and the end", few);
    t.assert_true("no minimum spacing", step);
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// By default the list is the one of before the spread, whatever is written.
static void test_server_ckpt_few(testing & t) {
    using forks_t = server_ckpt_forks;
    for (const char * env : { (const char *) nullptr, "" }) {
        for (const int32_t n : { 1, 2, 3, 4, 5, 6, 32 }) {
            t.assert_true("as before with " + std::to_string(n), !forks_t::use_spread(n, env));
        }
    }
    t.assert_true("LLAMA_SERVER_CKPT_SPREAD=0: never",   !forks_t::use_spread(32, "0"));
    t.assert_true("LLAMA_SERVER_CKPT_SPREAD=1: always",   forks_t::use_spread(2, "1"));
    t.assert_true("LLAMA_SERVER_CKPT_SPREAD=3: from 3",  !forks_t::use_spread(2, "3") && forks_t::use_spread(3, "3"));

    std::mt19937 rng(11);
    const auto rnd = [&](int a, int b) { return (int64_t) std::uniform_int_distribution<int>(a, b)(rng); };
    for (const int32_t n_max : { 2, 3, 4, 5 }) {
        bool same = true, before_last = true;
        for (int run = 0; run < 100; ++run) {
            forks_t::ckpt_list ckpts;
            forks_t forks;
            forks.is_spread = forks_t::use_spread(n_max, nullptr);
            std::vector<std::pair<int64_t, int>> want; // tokens and task, the rule of before written down once more
            const auto add = [&](int64_t n, int task) {
                forks.make_room(ckpts, n, task, -1, 8192, n_max, [](const auto &, bool) {});
                auto c = std::make_shared<common_prompt_checkpoint>();
                c->n_tokens = n;
                c->id_task  = task;
                ckpts.push_back(c);

                int64_t next = n;
                for (size_t i = want.size(); i-- > 0; ) {
                    if (want[i].second != task && i > 0 && want[i].first + 8192 < n && want[i].first + 8192 > next) {
                        want.erase(want.begin() + i);
                    } else {
                        next = want[i].first;
                    }
                }
                while ((int32_t) want.size() >= n_max) {
                    want.erase(want.begin());
                }
                want.push_back({ n, task });
                same = same && std::equal(ckpts.begin(), ckpts.end(), want.begin(), want.end(), [](const auto & a, const auto & b) { return a->n_tokens == b.first; });
            };
            // short messages and answers after a long start: one checkpoint for each message
            int64_t n = rnd(20000, 50000);
            for (int task = 0; task < 12; ++task) {
                const int64_t n_prev = n;
                n += rnd(200, 600);
                forks.n_last_user  = n;
                forks.n_prompt_end = n + 30;
                add(n, task);
                // an edit of the message before the last one goes back to its start
                before_last = before_last && (task == 0 || std::any_of(ckpts.begin(), ckpts.end(), [&](const auto & c) { return c->n_tokens == n_prev; }));
            }
        }
        t.assert_equal("the rule of before, list of " + std::to_string(n_max), true, same);
        t.assert_true("the message before the last one, list of " + std::to_string(n_max), before_last);
    }
}
// SPDX-SnippetEnd

static void test_server_slot_sched_donor(testing & t) {
    const int n_min = 64;

    // tokens [0, n_same) are common to all prompts, the rest depends on the seed
    auto make_tokens = [](size_t n_same, size_t n, llama_token seed) {
        llama_tokens res(n);
        for (size_t i = 0; i < n; i++) {
            res[i] = i < n_same ? (llama_token) (i % 1000) : (llama_token) (seed + i % 1000);
        }
        return server_tokens(res, false);
    };

    // a slot that has processed n_done tokens of its task
    struct slot_data {
        server_task   task = server_task(SERVER_TASK_TYPE_COMPLETION);
        server_prompt prompt;
    };

    auto make_slot = [&](size_t n_same, size_t n, llama_token seed, size_t n_done) {
        auto res = std::make_unique<slot_data>();
        res->task.tokens   = make_tokens(n_same, n, seed);
        res->prompt.tokens = make_tokens(n_same, n_done, seed);
        return res;
    };

    auto make_info = [](int id, const slot_data & data) {
        server_slot_info res;
        res.id            = id;
        res.task          = &data.task;
        res.is_processing = true;
        res.prompt        = &data.prompt;
        res.can_donate    = true;
        return res;
    };

    server_slot_sched sched;
    sched.n_donor_min = n_min;

    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.tokens = make_tokens(500, 800, 5000);

    const auto s0 = make_slot(500, 900, 2000, 100); // shares 500 tokens, 100 done
    const auto s1 = make_slot(300, 900, 3000, 300); // shares 300 tokens, all done
    const auto s2 = make_slot(500, 700, 4000, 400); // shares 500 tokens, 400 done

    {
        const auto donor = sched.select_donor({ make_info(0, *s0), make_info(1, *s1) }, task, 3, 0);
        t.assert_equal("longest prefix: slot",     0,   donor.id_slot);
        t.assert_equal("longest prefix: n_tokens", 500, (int) donor.n_tokens);
    }

    {
        const auto donor = sched.select_donor({ make_info(0, *s0), make_info(1, *s1), make_info(2, *s2) }, task, 3, 0);
        t.assert_equal("same prefix, the furthest along: slot",     2,   donor.id_slot);
        t.assert_equal("same prefix, the furthest along: n_tokens", 500, (int) donor.n_tokens);
    }

    t.assert_equal("the slot has enough",      -1, sched.select_donor({ make_info(0, *s0) }, task, 3, 500 - n_min + 1).id_slot);
    t.assert_equal("the slot has just too few", 0, sched.select_donor({ make_info(0, *s0) }, task, 3, 500 - n_min).id_slot);
    t.assert_equal("own slot is skipped",      -1, sched.select_donor({ make_info(0, *s0) }, task, 0, 0).id_slot);
    t.assert_equal("no slots",                 -1, sched.select_donor({}, task, 0, 0).id_slot);

    {
        auto info = make_info(0, *s0);
        info.can_donate = false;
        t.assert_equal("cannot donate", -1, sched.select_donor({ info }, task, 3, 0).id_slot);
    }

    {
        auto info = make_info(0, *s0);
        info.is_processing = false;
        t.assert_equal("idle slot", -1, sched.select_donor({ info }, task, 3, 0).id_slot);
    }

    {
        // the prefix is shorter than the min
        const auto s = make_slot(n_min - 1, 900, 2000, 0);
        t.assert_equal("prefix too short", -1, sched.select_donor({ make_info(0, *s) }, task, 3, 0).id_slot);
    }

    {
        // the slot still holds a longer match from its previous task
        auto s = make_slot(200, 900, 2000, 0);
        s->prompt.tokens = make_tokens(500, 600, 5000);
        const auto donor = sched.select_donor({ make_info(0, *s) }, task, 3, 0);
        t.assert_equal("tokens of the previous task: slot",     0,   donor.id_slot);
        t.assert_equal("tokens of the previous task: n_tokens", 600, (int) donor.n_tokens);
    }

    // the memory is copied as a whole
    sched.donor_exact = true;
    {
        auto info = make_info(0, *s0);

        info.n_task_done = -1;
        t.assert_equal("exact: not started", 0, sched.select_donor({ info }, task, 3, 0).id_slot);

        info.n_task_done = 500;
        t.assert_equal("exact: at the end of the shared tokens", 0, sched.select_donor({ info }, task, 3, 0).id_slot);

        info.n_task_done = 501;
        const auto past = make_slot(500, 900, 2000, 501);
        info.prompt = &past->prompt;
        t.assert_equal("exact: past the shared tokens", -1, sched.select_donor({ info }, task, 3, 0).id_slot);

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        ckpt->pos_min = ckpt->pos_max = 249;
        ckpt->n_tokens = 250;
        past->prompt.checkpoints.push_back(ckpt);
        t.assert_equal("exact: reuse checkpoint", 250, sched.select_donor({ info }, task, 3, 0).n_tokens);
        t.assert_equal("exact: checkpoint saves too little", -1, sched.select_donor({ info }, task, 3, 200).id_slot);
        t.assert_equal("exact: shorter prefix reuses more", 1, sched.select_donor({ info, make_info(1, *s1) }, task, 3, 0).id_slot);
    }

    {
        // the task has the same prompt as the slot: 1 token is left for the task
        server_task same(SERVER_TASK_TYPE_COMPLETION);
        same.tokens = make_tokens(500, 900, 2000);
        const auto donor = sched.select_donor({ make_info(0, *s0) }, same, 3, 0);
        t.assert_equal("exact: same prompt: slot",     0,   donor.id_slot);
        t.assert_equal("exact: same prompt: n_tokens", 899, (int) donor.n_tokens);

        sched.donor_exact = false;
        t.assert_equal("same prompt: n_tokens", 900, (int) sched.select_donor({ make_info(0, *s0) }, same, 3, 0).n_tokens);
    }
}

static void test_server_slot_sched_save(testing & t) {
    auto make_tokens = [](size_t n_same, size_t n, llama_token seed) {
        llama_tokens res(n);
        for (size_t i = 0; i < n; i++) {
            res[i] = i < n_same ? (llama_token) i : (llama_token) (seed + i);
        }
        return server_tokens(res, false);
    };

    server_slot_sched sched;
    sched.slot_prompt_similarity = 0.1f;
    sched.n_save_min = 64;

    server_prompt_cache cache(0, 0);

    // system prompt [0, 600), last user message [600, 800), generated [800, 1000)
    server_prompt prompt;
    prompt.tokens        = make_tokens(1000, 1000, 0);
    prompt.n_system      = 600;
    prompt.last_user_pos = 600;
    prompt.last_user_end = 800;

    server_slot_info slot;
    slot.id     = 0;
    slot.prompt = &prompt;

    auto is_saved = [&](size_t n_same, size_t n) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.tokens = make_tokens(n_same, n, 5000);
        return sched.select({ slot }, task, {}, &cache).update_cache;
    };

    t.assert_true("other conversation, same system prompt", is_saved(600, 900));
    t.assert_true("other conversation, same start of the user message", is_saved(603, 900));
    t.assert_true("less than half is kept", is_saved(400, 900));

    // more than half goes on in the slot: the save does not take the place of another chat
    auto only_free_room = [&](size_t n_same) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.tokens = make_tokens(n_same, 900, 5000);
        return sched.select({ slot }, task, {}, &cache).only_free_room;
    };
    t.assert_true("more than half is kept: only in free room", only_free_room(600));
    t.assert_true("less than half is kept: like every save", !only_free_room(400));
    cache.ckpt_keep = 0;
    t.assert_true("LLAMA_SERVER_CACHE_KEEP_CKPT=0: like every save", !only_free_room(600));
    cache.ckpt_keep = 2;
    t.assert_true("next turn", !is_saved(1000, 1200));
    t.assert_true("next turn, the generated tokens are not sent back", !is_saved(800, 1200));

    prompt.tokens = make_tokens(660, 660, 0);
    t.assert_true("too few tokens are lost", !is_saved(600, 900));
    prompt.tokens = make_tokens(700, 700, 0);
    t.assert_true("the user message was partly processed", is_saved(600, 900));
    t.assert_true("the same user message goes on", !is_saved(700, 900));

    prompt.tokens = make_tokens(1000, 1000, 0);
    prompt.last_user_end = -1;
    t.assert_true("no message spans", !is_saved(600, 900));
}

static void test_server_slot_sched(testing & t) {
    t.test("donor", test_server_slot_sched_donor);
    t.test("save", test_server_slot_sched_save);
}

//
// string / json helpers
//

static void test_utf8(testing & t) {
    t.test("validate_utf8", [](testing & t) {
        t.assert_equal("empty",            (size_t) 0, validate_utf8(""));
        t.assert_equal("ascii",            (size_t) 3, validate_utf8("abc"));
        t.assert_equal("full 2-byte",      (size_t) 3, validate_utf8("a\xC3\xA9"));
        t.assert_equal("full 3-byte",      (size_t) 4, validate_utf8("a\xE2\x82\xAC"));
        t.assert_equal("full 4-byte",      (size_t) 5, validate_utf8("a\xF0\x9F\x98\x80"));
        t.assert_equal("cut 2-byte (1/2)", (size_t) 1, validate_utf8("a\xC3"));
        t.assert_equal("cut 3-byte (1/3)", (size_t) 1, validate_utf8("a\xE2"));
        t.assert_equal("cut 3-byte (2/3)", (size_t) 1, validate_utf8("a\xE2\x82"));
        t.assert_equal("cut 4-byte (1/4)", (size_t) 1, validate_utf8("a\xF0"));
        t.assert_equal("cut 4-byte (2/4)", (size_t) 1, validate_utf8("a\xF0\x9F"));
        t.assert_equal("cut 4-byte (3/4)", (size_t) 1, validate_utf8("a\xF0\x9F\x98"));
        t.assert_equal("cut only",         (size_t) 0, validate_utf8("\xF0\x9F\x98"));
        t.assert_equal("full then cut",    (size_t) 4, validate_utf8("\xF0\x9F\x98\x80\xC3"));
    });

    t.test("realtime text split across tokens", [](testing & t) {
        common_chat_input pending;
        pending.append("a\xE6", 1);
        const auto first = server_realtime_take_text(pending);
        t.assert_equal("complete prefix", std::string("a"), first.text);
        pending.append("\xB5", 2);
        t.assert_true("still incomplete", server_realtime_take_text(pending).empty());
        pending.append("\x84", 3);
        const auto last = server_realtime_take_text(pending);
        t.assert_true("valid delta", is_valid_utf8(last.text));
        t.assert_equal("joined text", std::string("a\xE6\xB5\x84"), first.text + last.text);
        t.assert_true("token alignment", last.tokens == llama_tokens({LLAMA_TOKEN_NULL, 2, 3}));
        t.assert_true("drained", pending.empty());
    });

    t.test("is_valid_utf8", [](testing & t) {
        t.assert_true("empty",          is_valid_utf8(""));
        t.assert_true("ascii",          is_valid_utf8("hello"));
        t.assert_true("multi-byte",     is_valid_utf8("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80"));
        t.assert_true("truncated",      !is_valid_utf8("\xE2\x82"));
        t.assert_true("bad cont. byte", !is_valid_utf8("\xC3\x41"));
        t.assert_true("lone cont. byte", !is_valid_utf8("\x80"));
        t.assert_true("invalid lead",   !is_valid_utf8("\xFF"));
    });
}

static void test_sse(testing & t) {
    t.test("oai", [](testing & t) {
        t.assert_equal("single", std::string("data: {\"a\":1}\n\n"), format_oai_sse(json{{"a", 1}}));
        t.assert_equal("array",  std::string("data: {\"a\":1}\n\ndata: {\"b\":2}\n\n"),
                format_oai_sse(json::array({json{{"a", 1}}, json{{"b", 2}}})));
        t.assert_equal("invalid utf8 replaced", std::string("data: \"x\xEF\xBF\xBD\"\n\n"), format_oai_sse(json("x\xC3")));
    });

    t.test("oai_resp", [](testing & t) {
        json ev = {{"event", "response.created"}, {"data", {{"id", "r1"}}}};
        t.assert_equal("single", std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\n"), format_oai_resp_sse(ev));
        t.assert_equal("array",  std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\nevent: response.created\ndata: {\"id\":\"r1\"}\n\n"),
                format_oai_resp_sse(json::array({ev, ev})));
    });

    t.test("anthropic", [](testing & t) {
        json ev = {{"event", "message_start"}, {"data", {{"type", "message_start"}}}};
        t.assert_equal("with event", std::string("event: message_start\ndata: {\"type\":\"message_start\"}\n\n"), format_anthropic_sse(ev));
        t.assert_equal("data only",  std::string("data: {\"type\":\"ping\"}\n\n"), format_anthropic_sse(json{{"type", "ping"}}));
    });
}

static void test_json_helpers(testing & t) {
    t.test("json_is_array_of_numbers", [](testing & t) {
        t.assert_true("ints",         json_is_array_of_numbers(json::array({1, 2, 3})));
        t.assert_true("empty array",  json_is_array_of_numbers(json::array()));
        t.assert_true("float",        !json_is_array_of_numbers(json::array({1, 2.5})));
        t.assert_true("string",       !json_is_array_of_numbers(json::array({1, "a"})));
        t.assert_true("not an array", !json_is_array_of_numbers(json(1)));
    });

    t.test("json_is_array_of_mixed_numbers_strings", [](testing & t) {
        t.assert_true("mixed",        json_is_array_of_mixed_numbers_strings(json::array({"a", 1})));
        t.assert_true("numbers only", !json_is_array_of_mixed_numbers_strings(json::array({1, 2})));
        t.assert_true("strings only", !json_is_array_of_mixed_numbers_strings(json::array({"a", "b"})));
        t.assert_true("empty",        !json_is_array_of_mixed_numbers_strings(json::array()));
    });

    t.test("json_is_array_and_contains_numbers", [](testing & t) {
        t.assert_true("contains",     json_is_array_and_contains_numbers(json::array({"a", 1})));
        t.assert_true("strings only", !json_is_array_and_contains_numbers(json::array({"a"})));
        t.assert_true("not an array", !json_is_array_and_contains_numbers(json(1)));
    });

    t.test("json_get_nested_values", [](testing & t) {
        json js = {{"a", {{"b", {{"c", 1}}}}}, {"x", 2}};
        json res = json_get_nested_values({"a/b/c", "x", "a/b", "a/missing", "x/y"}, js);
        t.assert_equal("nested",  1, res.at("a/b/c").get<int>());
        t.assert_equal("top",     2, res.at("x").get<int>());
        t.assert_true("object",   res.at("a/b") == json{{"c", 1}});
        t.assert_true("missing",  !res.contains("a/missing"));
        t.assert_true("not obj",  !res.contains("x/y"));
        t.assert_equal("count", (size_t) 3, res.size());
    });
}

//
// server_prompt
//

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static void unset_env(const char * name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

static void test_server_prompt_reuse(testing & t) {
    // 110 text tokens, the position of a token is its index
    auto make_prompt = [](std::vector<std::array<llama_pos, 2>> checkpoints) {
        llama_tokens toks(110);
        for (size_t i = 0; i < toks.size(); i++) {
            toks[i] = 100 + (llama_token) i;
        }

        server_prompt res;
        res.tokens = server_tokens(toks, false);
        for (const auto & range : checkpoints) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->pos_min  = range[0];
            ckpt->pos_max  = range[1];
            ckpt->n_tokens = range[1] + 1;
            res.checkpoints.push_back(std::move(ckpt));
        }
        return res;
    };

    t.test("recurrent", [&](testing & t) {
        // a recurrent state holds one position: the live state is at 109, n_swa is 0
        const auto prompt = make_prompt({{95, 95}, {99, 99}, {105, 105}});
        const llama_pos pos_min = 109;

        auto res = prompt.get_reuse(110, true, 0, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        res = prompt.get_reuse(110, false, 0, pos_min);
        t.assert_true("same prompt, last checkpoint", res.ckpt && res.ckpt->pos_max == 105);
        t.assert_equal("same prompt, n_past", 106, res.n_past);
        t.assert_equal("same prompt, pos_next", 106, res.pos_next);

        // the closest checkpoint before the new tokens is used, the one after them is not
        res = prompt.get_reuse(104, true, 0, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt && res.ckpt->pos_max == 99);
        t.assert_equal("cut at 104, n_past", 100, res.n_past);
        t.assert_equal("cut at 104, pos_next", 100, res.pos_next);

        // the state at 99 already holds the token at 99, it cannot be used to process it again
        res = prompt.get_reuse(99, true, 0, pos_min);
        t.assert_true("cut at 99, checkpoint", res.ckpt && res.ckpt->pos_max == 95);
        t.assert_equal("cut at 99, n_past", 96, res.n_past);

        res = prompt.get_reuse(50, true, 0, pos_min);
        t.assert_true("cut at 50, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 50, n_past", 0, res.n_past);
        t.assert_equal("cut at 50, pos_next", 0, res.pos_next);
    });

    t.test("swa", [&](testing & t) {
        // n_swa is 8: the live state starts at 102, the checkpoint holds the positions 92 to 99
        const auto prompt = make_prompt({{92, 99}});
        const llama_pos pos_min = 102;

        auto res = prompt.get_reuse(110, true, 8, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        // the token at 104 needs the positions 97 to 103, the live state starts too late for a cut at 104
        res = prompt.get_reuse(104, true, 8, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt != nullptr);
        t.assert_equal("cut at 104, n_past", 99, res.n_past);
        t.assert_equal("cut at 104, pos_next", 99, res.pos_next);

        res = prompt.get_reuse(95, true, 8, pos_min);
        t.assert_true("cut at 95, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 95, n_past", 0, res.n_past);
    });

    t.test("swa, prompt shorter than n_swa", [&](testing & t) {
        // n_swa is 128: nothing was evicted, the live state starts at 0
        const auto prompt = make_prompt({{0, 50}});
        const llama_pos pos_min = 0;

        set_env("LLAMA_SERVER_SWA_LIVE_REUSE", "0");
        auto res = prompt.get_reuse(104, true, 128, pos_min);
        t.assert_true("off: back to the checkpoint", res.ckpt && res.ckpt->pos_max == 50);

        // the default
        unset_env("LLAMA_SERVER_SWA_LIVE_REUSE");
        res = prompt.get_reuse(110, false, 128, pos_min);
        t.assert_true("same prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("same prompt, n_past", 110, res.n_past);

        res = prompt.get_reuse(104, true, 128, pos_min);
        t.assert_true("cut at 104, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 104, n_past", 104, res.n_past);

        // position 0 is gone: the window rule decides
        res = prompt.get_reuse(104, true, 128, 1);
        t.assert_true("position 0 evicted, checkpoint", res.ckpt && res.ckpt->pos_max == 50);

        // a recurrent state of one token is no prefix
        res = prompt.get_reuse(104, true, 0, 109);
        t.assert_true("recurrent, checkpoint", res.ckpt && res.ckpt->pos_max == 50);
    });

    t.test("checkpoint span", [&](testing & t) {
        const auto off = server_ckpt_span::parse(nullptr);
        t.assert_true("not set: off", !off.enabled());
        t.assert_true("0: off", !server_ckpt_span::parse("0").enabled());
        const auto one = server_ckpt_span::parse("64");
        t.assert_true("END only", one.enabled() && one.n_end == 64 && one.n_user == 8);
        const auto two = server_ckpt_span::parse("96,0");
        t.assert_true("END,USER", two.n_end == 96 && two.n_user == 0);

        // a new chat: no state yet, everything is measured from the start of the prompt
        auto res = make_prompt({}).ckpt_restart(0, false, 8);
        t.assert_true("new chat", res.n_tokens == 0 && !res.at_start);

        // the batch starts 60 tokens past the last checkpoint: it gets one of its own, the cuts are measured from there
        const auto prompt = make_prompt({{11, 11}, {39, 39}});
        res = prompt.ckpt_restart(100, true, 8);
        t.assert_true("start of the batch", res.n_tokens == 100 && res.at_start);

        // no state to save there (an image chunk before it): the last checkpoint counts
        res = prompt.ckpt_restart(100, false, 8);
        t.assert_true("start without a checkpoint", res.n_tokens == 40 && !res.at_start);

        // right at, close to, or (one token back after a sliding-window restore) before the last checkpoint
        for (const int64_t n_start : { 40, 48, 39 }) {
            res = prompt.ckpt_restart(n_start, true, 8);
            t.assert_true("near the last checkpoint", res.n_tokens == 40 && !res.at_start);
        }
        res = prompt.ckpt_restart(49, true, 8);
        t.assert_true("past the span", res.n_tokens == 49 && res.at_start);
    });
}

static void test_lora_helpers(testing & t) {
    // only pointer identity is used, never dereferenced
    auto * p0 = reinterpret_cast<llama_adapter_lora *>(0x10);
    auto * p1 = reinterpret_cast<llama_adapter_lora *>(0x20);

    auto make = [](llama_adapter_lora * ptr, float scale) {
        common_adapter_lora_info info;
        info.scale = scale;
        info.ptr   = ptr;
        return info;
    };

    t.test("parse_lora_request", [](testing & t) {
        auto res = parse_lora_request(json::array({
            json{{"id", 0}, {"scale", 0.5}},
            json{{"id", 2}, {"scale", 1.0}},
            json{{"id", 0}, {"scale", 0.25}}, // last one wins
        }));
        t.assert_equal("count", (size_t) 2, res.size());
        t.assert_equal("id 0", 0.25f, res.at(0));
        t.assert_equal("id 2", 1.0f,  res.at(2));

        auto defaults = parse_lora_request(json::array({json::object()}));
        t.assert_equal("default id/scale", 0.0f, defaults.at(-1));
    });

    t.test("are_lora_equal", [&](testing & t) {
        t.assert_true("both empty",   are_lora_equal({}, {}));
        t.assert_true("same",         are_lora_equal({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("diff scale",   !are_lora_equal({make(p0, 1.0f)}, {make(p0, 0.5f)}));
        t.assert_true("diff ptr",     !are_lora_equal({make(p0, 1.0f)}, {make(p1, 1.0f)}));
        t.assert_true("diff size",    !are_lora_equal({make(p0, 1.0f)}, {}));
    });

    t.test("lora_should_clear_cache", [&](testing & t) {
        // the adapter pointer is only read when the configs differ
        t.assert_true("both empty", !lora_should_clear_cache({}, {}));
        t.assert_true("same",       !lora_should_clear_cache({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("to no lora", lora_should_clear_cache({make(p0, 0.0f)}, {}));
    });

    t.test("lora_get_enabled_ids", [&](testing & t) {
        auto ids = lora_get_enabled_ids({make(p0, 0.0f), make(p1, 0.5f), make(p0, -1.0f), make(p1, 2.0f)});
        t.assert_true("ids", ids == std::vector<size_t>({1, 3}));
    });
}

//
// server_pipe
//

static void test_server_pipe(testing & t) {
    auto stop_now = []() { return true; };

    t.test("drain then eof", [](testing & t) {
        server_pipe<int> p;
        t.assert_true("write 1", p.write(1));
        t.assert_true("write 2", p.write(2));
        p.close_write();

        int v = 0;
        t.assert_true("read 1", p.read(v, nullptr) && v == 1);
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("broken pipe", [](testing & t) {
        server_pipe<int> p;
        p.close_read();
        t.assert_true("write fails", !p.write(1));
    });

    t.test("max_size drops oldest", [](testing & t) {
        server_pipe<int> p;
        p.max_size = 2;
        p.write(1);
        p.write(2);
        p.write(3);
        p.close_write();

        int v = 0;
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("read 3", p.read(v, nullptr) && v == 3);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("queued data wins over should_stop", [&](testing & t) {
        server_pipe<int> p;
        p.write(1);
        int v = 0;
        t.assert_true("read", p.read(v, stop_now) && v == 1);
    });

    t.test("should_stop closes the pipe", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now));
        t.assert_true("write fails", !p.write(1));
    });

    t.test("should_stop as deadline keeps the pipe open", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now, /* close_on_stop */ false));
        t.assert_true("write ok", p.write(1));
        t.assert_true("read again", p.read(v, nullptr) && v == 1);
    });

    t.test("cross thread", [](testing & t) {
        constexpr int n = 1000;
        server_pipe<int> p;
        std::thread producer([&]() {
            for (int i = 0; i < n; i++) {
                int x = i;
                p.write(std::move(x));
            }
            p.close_write();
        });

        int v = 0;
        int count = 0;
        bool in_order = true;
        while (p.read(v, nullptr)) {
            in_order &= v == count;
            count++;
        }
        producer.join();

        t.assert_equal("count", n, count);
        t.assert_true("in order", in_order);
    });
}

//
// server_response
//

static void test_server_response_terminate(testing & t) {
    auto is_unavailable = [](const server_task_result_ptr & res) {
        const auto * err = dynamic_cast<const server_task_result_error *>(res.get());
        return err != nullptr && err->err_type == ERROR_TYPE_UNAVAILABLE;
    };
    auto post_completion = [](server_response_reader & rd) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id = rd.get_new_id();
        rd.post_task(std::move(task));
    };
    auto stop_now = []() { return true; };

    server_queue    queue_tasks;
    server_response queue_results;

    // task loop is not running, so no result will ever be sent
    server_response_reader rd(queue_tasks, queue_results, 1);
    post_completion(rd);
    queue_results.terminate();
    t.assert_true("waiting reader gets an error", is_unavailable(rd.next(stop_now)));

    server_response_reader rd_late(queue_tasks, queue_results, 1);
    post_completion(rd_late);
    t.assert_true("reader added later gets an error", is_unavailable(rd_late.next(stop_now)));
}

static void test_server_queue_deferred_order(testing & t) {
    server_queue queue;

    std::vector<int> order;
    int n_updates = 0;

    queue.on_new_task([&](server_task && task, bool) {
        if (n_updates < 2) {
            queue.defer(std::move(task));
        } else {
            order.push_back(task.id);
        }
        return true;
    });

    queue.on_update_slots([&]() {
        n_updates++;
        if (n_updates <= 2) {
            queue.pop_deferred_tasks(0);
            queue.pop_deferred_tasks(1);
        } else {
            queue.terminate();
        }
    });

    for (int id = 0; id < 5; id++) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id      = id;
        task.id_slot = id == 3 ? 0 : -1;
        queue.post(std::move(task));
    }

    queue.start_loop();

    t.assert_true("the task of the released slot first, the others in order", order == std::vector<int>({ 3, 0, 1, 2, 4 }));
}

//
// server_decision_escape_special_tokens
//

// "<|name|>" with U+00A6 in place of "|"
static std::string escaped(const std::string & name) {
    return "<\xC2\xA6" + name + "\xC2\xA6>";
}

static void test_decision_escape(testing & t) {
    t.test("cases", [](testing & t) {
        const std::vector<std::pair<std::string, std::string>> cases = {
            { "",                 ""                               },
            { "no tokens",        "no tokens"                      },
            { "<|im_start|>user", escaped("im_start") + "user"     },
            { "<|a_1|><|B|>",     escaped("a_1") + escaped("B")    },
            { "<|<|a|>",          "<|" + escaped("a")              },
            { "<|a|>|>",          escaped("a") + "|>"              },
            { "<||>",             "<||>"                           },
            { "<|a b|>",          "<|a b|>"                        },
            { "<|a|b|>",          "<|a|b|>"                        },
            { "<|caf\xC3\xA9|>",  "<|caf\xC3\xA9|>"                },
            { "<|abc",            "<|abc"                          },
        };
        for (const auto & [text, expected] : cases) {
            t.assert_equal(text, expected, server_decision_escape_special_tokens(text));
        }
    });

    // every string of up to 6 chars from "<|>a-" gives the text of the regex
    t.test("same as std::regex", [](testing & t) {
        static const std::regex re_special("<\\|([A-Za-z0-9_]+)\\|>");
        const std::string chars = "<|>a-";
        size_t n_strings = 0;
        size_t n_diff    = 0;
        for (size_t len = 0; len <= 6; len++) {
            size_t n = 1;
            for (size_t k = 0; k < len; k++) {
                n *= chars.size();
            }
            for (size_t idx = 0; idx < n; idx++) {
                std::string text;
                for (size_t k = 0, v = idx; k < len; k++, v /= chars.size()) {
                    text += chars[v % chars.size()];
                }
                if (server_decision_escape_special_tokens(text) != std::regex_replace(text, re_special, "<\xC2\xA6$1\xC2\xA6>")) {
                    n_diff++;
                }
                n_strings++;
            }
        }
        t.assert_equal("strings that differ, of " + std::to_string(n_strings), (size_t) 0, n_diff);
    });

    // std::regex overflowed the stack on these
    t.test("long input", [](testing & t) {
        const std::string name(1000000, 'a');
        t.assert_true("not closed", server_decision_escape_special_tokens("<|" + name) == "<|" + name);
        t.assert_true("closed", server_decision_escape_special_tokens("<|" + name + "|>") == escaped(name));
    });
}

static void test_rerank_template(testing & t) {
    struct test_case {
        const char * name;
        std::string tmpl;
        std::string query;
        std::string doc;
        std::string expected;
    };
    const test_case cases[] = {
        {"plain inputs", "Q: {query}\nD: {document}", "query", "doc", "Q: query\nD: doc"},
        {"document placeholder in query", "Q: {query}\nD: {document}", "Explain {document}.", "doc", "Q: Explain {document}.\nD: doc"},
        {"query placeholder in query", "{query}|{document}", "{query}", "doc", "{query}|doc"},
        {"placeholders in both inputs", "{query}|{document}", "{query} {document}", "{query} {document}", "{query} {document}|{query} {document}"},
        {"repeated placeholders", "{query}|{document}|{query}|{document}", "{document}", "doc", "{document}|doc|{document}|doc"},
        {"adjacent reversed placeholders", "{document}{query}", "query", "doc", "docquery"},
        {"query only", "{query}", "{document}", "doc", "{document}"},
        {"document only", "{document}", "query", "{query}", "{query}"},
        {"no placeholders", "fixed", "{document}", "{query}", "fixed"},
        {"unknown and incomplete placeholders", "{unknown}|{query}|{document}|{query", "query", "doc", "{unknown}|query|doc|{query"},
        {"nested braces", "{{query}}|{{document}}", "query", "doc", "{query}|{doc}"},
        {"placeholder formed at boundary", "{query}ument}", "{doc", "doc", "{document}"},
        {"empty inputs", "Q: {query}\nD: {document}", "", "", "Q: \nD: "},
        {"empty template", "", "query", "doc", ""},
    };
    for (const auto & test : cases) {
        t.assert_equal(test.name, test.expected, format_rerank_template(test.tmpl, test.query, test.doc));
    }
}

//
// server_decision_context::format_answer, 2 class scores (minicpm-ocr-jev)
//

static void test_decision_class_scores(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    const server_decision_question choice = {"q", SERVER_DECISION_QUESTION_CHOICE, json(), {{"0", json()}, {"1", json()}}};
    const server_decision_question noul   = {"q", SERVER_DECISION_QUESTION_NOUL,   json(), {{"false", json()}, {"true", json()}}};

    const std::vector<std::pair<float, float>> cases = {
        {0.0f, 0.0f}, {-1.5f, 2.25f}, {3.0f, -0.5f}, {80.0f, -80.0f}, {1000.0f, 1001.0f},
    };
    for (const auto & [z0, z1] : cases) {
        const double p1  = 1.0 / (1.0 + std::exp((double) z0 - (double) z1));
        const json   a   = ctx.format_answer(choice, {{z0, z1}});
        const double ap0 = a.at("probabilities").at("0").get<double>();
        const double ap1 = a.at("probabilities").at("1").get<double>();
        t.assert_true("p1", std::fabs(ap1 - p1) <= 1e-6);
        t.assert_true("sum", std::fabs(ap0 + ap1 - 1.0) <= 1e-9);
        // a tie picks the first class
        t.assert_equal("choice", std::string(z1 > z0 ? "1" : "0"), a.at("choice").get<std::string>());
        t.assert_true("confidence", std::fabs(a.at("confidence").get<double>() - (2.0 * std::max(ap0, ap1) - 1.0)) <= 1e-9);

        const json n = ctx.format_answer(noul, {{z0, z1}});
        t.assert_true("noul is p1", n.at("noul").get<double>() == ap1);
    }

    for (const float bad : {std::nanf(""), INFINITY}) {
        bool thrown = false;
        try {
            ctx.format_answer(choice, {{bad, 0.0f}});
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("nan or +inf", thrown);
    }
}

//
// server_decision_context::parse_questions / parse_state, the request checks of minicpm-ocr-jev
//

static void test_decision_ocr_jev_validation(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    // only base64-decoded, the image itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";

    const json choice = {
        {"type",     "choice"},
        {"criteria", json{{"0", nullptr}, {"1", nullptr}}},
    };
    const auto questions_of = [](const json & question) {
        return json{{"state", "some OCR text"}, {"questions", json{{"q", question}}}};
    };
    const auto files_of = [&](size_t n) {
        json files = json::array();
        for (size_t i = 0; i < n; i++) {
            files.push_back(image);
        }
        return json{{"state", "some OCR text"}, {"files", files}};
    };

    const auto reject_questions = [&](const char * name, const json & body, const std::string & expected) {
        std::string error;
        try {
            ctx.parse_questions(body, false);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };
    const auto reject_state = [&](const char * name, const json & body, const std::string & expected) {
        std::vector<raw_buffer> files;
        std::string error;
        try {
            ctx.parse_state(body, files);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };

    reject_state("state is text", {{"state", 42}}, "\"state\" must be the OCR text");

    // one fixed question, no instructions
    reject_questions("one question", {{"state", "x"}, {"questions", json{{"a", choice}, {"b", choice}}}},
        "answers exactly one question");
    reject_questions("no instructions",
        questions_of(json{{"type", "choice"}, {"instructions", "judge it"}, {"criteria", json{{"0", nullptr}, {"1", nullptr}}}}),
        "\"instructions\" is not used by this model");

    // the classes are fixed, so are the criteria
    reject_questions("criteria are the classes",
        questions_of(json{{"type", "choice"}, {"criteria", json{{"yes", nullptr}, {"no", nullptr}}}}),
        "\"criteria\" must be {\"0\": null, \"1\": null}");
    reject_questions("noul without criteria",
        questions_of(json{{"type", "noul"}, {"criteria", json{{"false", "no"}, {"true", "yes"}}}}),
        "\"criteria\" is not supported for a noul question");
    reject_questions("choice or noul only",
        questions_of(json{{"type", "score"}, {"criteria", json::array({"low", "high"})}}),
        "only choice and noul questions are supported");

    // the prompt has the original image, then the one rendered from the OCR text
    reject_state("two images", files_of(1), "this model needs exactly 2 images");
    reject_state("two images, three given", files_of(3), "this model needs exactly 2 images");
}

// server_decision_context::parse_state: "images" and "audio" are aliases of "files"
//

static void test_decision_media_fields(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_CLEF_OMNI;

    // only base64-decoded, the media itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";
    const std::string audio = "data:audio/wav;base64,AQID";

    std::vector<raw_buffer> files;
    ctx.parse_state({{"state", "x"}, {"audio", json::array({audio})}}, files);
    t.assert_equal("audio is read", (size_t) 1, files.size());
    t.assert_true("audio content", files[0] == raw_buffer({1, 2, 3}));

    files.clear();
    ctx.parse_state({{"state", "x"}, {"files", json::array({image})}, {"images", json::array({image})}, {"audio", json::array({audio})}}, files);
    t.assert_equal("all fields are read", (size_t) 3, files.size());
    t.assert_true("audio after files and images", files[2] == raw_buffer({1, 2, 3}));

    files.clear();
    ctx.parse_state({{"state", "x"}, {"audio", nullptr}}, files);
    t.assert_true("null audio", files.empty());

    std::string error;
    try {
        ctx.parse_state({{"state", "x"}, {"audio", audio}}, files);
    } catch (const std::invalid_argument & e) {
        error = e.what();
    }
    t.assert_true("audio must be an array: " + error, error.find("\"audio\" must be an array") != std::string::npos);
}

// server_decision_context::parse_questions / split_sets of lfm3-d1
//

static void test_decision_d1_number_range(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_LFM3_D1;

    const auto parse = [&](const json & range, const json & step) {
        json question = {{"type", "number"}, {"instructions", "How many?"}, {"range", range}};
        if (!step.is_null()) {
            question["step"] = step;
        }
        return ctx.parse_questions({{"state", "x"}, {"questions", json{{"q", question}}}}, false).at(0).n_values;
    };
    t.assert_equal("one value per step", (size_t) 21, parse(json::array({0, 20}), 1));
    t.assert_equal("no step", (size_t) 128, parse(json::array({0, 20}), nullptr));
    // more steps than a size_t can hold
    t.assert_equal("1e20 steps", (size_t) 128, parse(json::array({0, 1e20}), 1));
    t.assert_equal("1e300 steps", (size_t) 128, parse(json::array({0, 1e300}), 1));

    const auto rejects = [&](const char * name, const json & range, const json & step) {
        bool thrown = false;
        try {
            parse(range, step);
        } catch (const std::invalid_argument &) {
            thrown = true;
        }
        t.assert_true(name, thrown);
    };
    rejects("the width of the range overflows", json::array({-1.7e308, 1.7e308}), nullptr);
    rejects("no step fits in the range", json::array({0, 1e-300}), 1e300);
}

static void test_decision_d1_split_sets(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_LFM3_D1;

    const std::vector<server_decision_question> questions(5);
    const std::vector<size_t> n_tokens = { 100, 50, 50, 50, 200, 50 }; // the state, then each question
    const auto split = [&](size_t n_ubatch, size_t set_size = 0) {
        server_decision_params params;
        params.set_size = set_size;
        return ctx.split_sets(questions, params, n_tokens, n_ubatch);
    };
    using ends = std::vector<size_t>;
    t.assert_true("all in one set",               split(500)    == ends({ 5 }));
    t.assert_true("largest size that fits",       split(499)    == ends({ 4, 5 }));
    t.assert_true("every set must fit",           split(350)    == ends({ 3, 5 }));
    t.assert_true("a question too large alone",   split(250)    == ends({ 1, 2, 3, 4, 5 }));
    t.assert_true("set_size of the request kept", split(250, 5) == ends({ 5 }));

    std::vector<server_task> tasks(2);
    tasks[0].decision.attn_scope = { 0, 0, 0, 1, 1, 2 };
    tasks[1].decision.attn_scope = { 0, 0, 0, 1, 1, 1 };
    t.assert_true("tokens of the sets", server_decision_set_tokens(tasks) == std::vector<size_t>({ 3, 2, 1, 3 }));
}

// server_decision_context: the recursive functions stop at RECURSIVE_LIMIT
//

static void test_decision_depth(testing & t) {
    const auto prepare = [](size_t depth) {
        server_decision_context ctx;
        ctx.type = COMMON_DECISION_TYPE_H2O_LIGHTNING; // the state goes through decision_py_dump
        std::string error;
        try {
            ctx.prepare_state(json::parse(std::string(depth, '[') + std::string(depth, ']')));
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        return error;
    };
    t.test("state at the limit", [&](testing & t) {
        const std::string error = prepare(128);
        t.assert_true("accepted: " + error, error.empty());
    });
    t.test("deep state", [&](testing & t) {
        const std::string error = prepare(1000);
        t.assert_true("rejected as nested: " + error, error.find("nested more than 128 levels deep") != std::string::npos);
    });
}

//
// server_decision_context: the joint head reads media grouped by kind (images, then audio, then video)
//

static std::vector<uint8_t> make_wav_16khz(size_t n_samples) {
    std::vector<uint8_t> b(44 + 2 * n_samples, 0);
    const auto put32 = [&](size_t o, uint32_t v) { b[o] = v; b[o + 1] = v >> 8; b[o + 2] = v >> 16; b[o + 3] = v >> 24; };
    const auto put16 = [&](size_t o, uint16_t v) { b[o] = v; b[o + 1] = v >> 8; };
    memcpy(b.data(),      "RIFF", 4);
    put32(4,  36 + (uint32_t) (2 * n_samples));
    memcpy(b.data() +  8, "WAVEfmt ", 8);
    put32(16, 16);             // fmt chunk size
    put16(20, 1);              // PCM
    put16(22, 1);              // channels
    put32(24, 16000);          // sample rate
    put32(28, 16000 * 2);      // byte rate
    put16(32, 2);              // block align
    put16(34, 16);             // bits per sample
    memcpy(b.data() + 36, "data", 4);
    put32(40, (uint32_t) (2 * n_samples));
    return b;
}

static void test_decision_media_order(testing & t) {
    const mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();

    const std::vector<uint8_t> png = { // a 1x1 grayscale PNG
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x3a, 0x7e, 0x9b,
        0x55, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x01, 0x48, 0xaf, 0xa4, 0x71, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae,
        0x42, 0x60, 0x82,
    };
    const raw_buffer image   = png;
    const raw_buffer audio_a = make_wav_16khz(16);
    const raw_buffer audio_b = make_wav_16khz(32);

    // the detector recognizes the buffers, so the test exercises the real grouping
    mtmd_helper_media_meta meta;
    t.assert_true("image detected", mtmd_helper_get_media_meta(image.data(),   image.size(),   opt, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_IMAGE);
    t.assert_true("audio detected", mtmd_helper_get_media_meta(audio_a.data(), audio_a.size(), opt, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_AUDIO);

    // images come first even when the request lists audio first
    const std::vector<raw_buffer> grouped = decision_order_media({audio_a, image}, opt);
    t.assert_equal("count", (size_t) 2, grouped.size());
    t.assert_true("image first", grouped[0] == image);
    t.assert_true("audio last",  grouped[1] == audio_a);

    // the order within a kind is kept
    const std::vector<raw_buffer> stable = decision_order_media({audio_b, image, audio_a}, opt);
    t.assert_equal("stable count", (size_t) 3, stable.size());
    t.assert_true("stable image first", stable[0] == image);
    t.assert_true("stable audio order", stable[1] == audio_b && stable[2] == audio_a);

    // a decoder that reads any buffer as a video, the built-in one needs ffmpeg
    static int decoder_state = 0;
    mtmd_helper_video_decoder decoder = {};
    decoder.open = [](void *, const char *, const unsigned char *, size_t, mtmd_helper_video_stream_info * info) -> void * {
        *info = {16, 16, 2.0f, 4, 2.0f, 0, 0};
        return &decoder_state;
    };
    decoder.read_frame = [](void *, unsigned char *, uint32_t, uint32_t) { return false; };
    decoder.close      = [](void *) {};

    mtmd_helper_init_opt opt_video = opt;
    opt_video.video_params.decoder = &decoder;

    const raw_buffer video = {'v', 'i', 'd', 'e', 'o'};
    t.assert_true("video detected", mtmd_helper_get_media_meta(video.data(), video.size(), opt_video, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_VIDEO);

    const std::vector<raw_buffer> with_video = decision_order_media({video, audio_a, image}, opt_video);
    t.assert_true("video last", with_video.size() == 3 && with_video[0] == image && with_video[1] == audio_a && with_video[2] == video);

    // cloudflare-clef-omni
    std::string error;
    try {
        decision_order_media({image, video}, opt_video, false);
    } catch (const std::invalid_argument & e) {
        error = e.what();
    }
    t.assert_true("video rejected: " + error, error.find("video input is not supported") != std::string::npos);
    t.assert_equal("no video, nothing rejected", (size_t) 2, decision_order_media({audio_a, image}, opt_video, false).size());
}

// DRY sequence breakers
//

static void test_dry_sequence_breakers(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["dry_sequence_breakers"] = json::array({"ab", "ab", "cd", "ab"});
        const auto params = eval(data);
        const std::vector<std::string> expected = {"ab", "cd"};
        t.assert_true("duplicates removed, order kept", params.sampling.dry_sequence_breakers == expected);
    }

    {
        std::vector<std::string> many;
        for (int i = 0; i <= LLAMA_DRY_MAX_SEQ_BREAKERS; ++i) {
            many.push_back("b" + std::to_string(i));
        }
        json data;
        data["dry_sequence_breakers"] = many;

        bool thrown = false;
        try {
            eval(data);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("more than the cap is rejected", thrown);
    }
}

static void test_stop_strings(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["stop"] = "";
        t.assert_true("empty string is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({""});
        t.assert_true("empty string in array is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({"", "zzz"});
        const std::vector<std::string> expected = {"zzz"};
        t.assert_true("only non-empty strings are kept", eval(data).antiprompt == expected);
    }

    {
        params_base.antiprompt = {"User:"};
        json data;
        data["stop"] = json::array({""});
        const std::vector<std::string> expected = {"User:"};
        t.assert_true("falls back to CLI defaults", eval(data).antiprompt == expected);
    }
}

//
// glob_match
//

static void test_cache_ram_auto(testing & t) {
    const int64_t mib = 1024 * 1024;
    const int64_t gib = 1024 * mib;
    // unknown host RAM keeps the --cache-ram default
    t.assert_equal("unknown avail",  8192, server_cache_ram_auto_mib(-1, 16 * gib));
    t.assert_equal("unknown total",  8192, server_cache_ram_auto_mib(8 * gib, -1));
    // big host: capped at the default, never raised
    t.assert_equal("64 GiB host, 40 GiB free", 8192, server_cache_ram_auto_mib(40 * gib, 64 * gib));
    t.assert_equal("1 TiB host, 900 GiB free", 8192, server_cache_ram_auto_mib(900 * gib, 1024 * gib));
    // 16 GiB laptop with 7 GiB of pinned weights: reserve 2 GiB, a quarter of the rest
    t.assert_equal("16 GiB host, 6 GiB free", 1024, server_cache_ram_auto_mib(6 * gib, 16 * gib));
    // 32 GiB host: reserve is total/8 = 4 GiB
    t.assert_equal("32 GiB host, 12 GiB free", 2048, server_cache_ram_auto_mib(12 * gib, 32 * gib));
    // tight: below 256 MiB the cache is disabled
    t.assert_equal("3 GiB free of 16",  256, server_cache_ram_auto_mib(3 * gib, 16 * gib));
    t.assert_equal("3 GiB - 4 MiB free of 16", 0, server_cache_ram_auto_mib(3 * gib - mib * 4, 16 * gib));
    t.assert_equal("nothing free",      0, server_cache_ram_auto_mib(0, 16 * gib));
    t.assert_equal("below the reserve", 0, server_cache_ram_auto_mib(1 * gib, 16 * gib));
}

static void test_cgroup_headroom(testing & t) {
    namespace fs = std::filesystem;
    const int64_t mib = 1024 * 1024;
    const fs::path root = fs::temp_directory_path() / ("test-cgroup-headroom-" + std::to_string(std::rand()));
    auto put = [](const fs::path & file, int64_t value) {
        fs::create_directories(file.parent_path());
        std::ofstream(file) << value << "\n";
    };
    int64_t limit = 0;

    // v2: the parent's memory.max is tighter than the leaf's
    put(root / "v2" / "a" / "b" / "memory.current", 1024 * mib);
    put(root / "v2" / "a" / "b" / "memory.max",     4096 * mib);
    put(root / "v2" / "a" / "memory.current",       2560 * mib);
    put(root / "v2" / "a" / "memory.max",           3072 * mib);
    t.assert_equal("v2 ancestor headroom", 512 * mib, server_cgroup_headroom("0::/a/b\n", "", (root / "v2").string(), limit));
    t.assert_equal("v2 ancestor limit",   3072 * mib, limit);

    // v2 line plus v1 lines without the memory controller: v2
    t.assert_equal("v1 without memory uses v2", 512 * mib, server_cgroup_headroom("3:cpu,cpuacct:/a/b\n0::/a/b\n", "", (root / "v2").string(), limit));

    // v1: the leaf has no limit (a value near INT64_MAX), its parent has one
    put(root / "v1" / "memory" / "x" / "y" / "memory.usage_in_bytes", 1024 * mib);
    put(root / "v1" / "memory" / "x" / "y" / "memory.limit_in_bytes", INT64_C(9223372036854771712));
    put(root / "v1" / "memory" / "x" / "memory.usage_in_bytes",       1536 * mib);
    put(root / "v1" / "memory" / "x" / "memory.limit_in_bytes",       2048 * mib);
    t.assert_equal("v1 ancestor headroom", 512 * mib, server_cgroup_headroom("4:memory:/x/y\n", "", (root / "v1").string(), limit));
    t.assert_equal("v1 ancestor limit",   2048 * mib, limit);

    // hybrid: a 0:: line and a v1 memory line, the v1 hierarchy holds the controller even when a v2 tree has a tighter limit
    put(root / "v1" / "x" / "y" / "memory.current", 0);
    put(root / "v1" / "x" / "y" / "memory.max",     256 * mib);
    t.assert_equal("hybrid uses v1", 512 * mib, server_cgroup_headroom("4:memory:/x/y\n1:name=systemd:/x/y\n0::/x/y\n", "", (root / "v1").string(), limit));

    // hybrid with memory on v2 mounted at unified (found in mountinfo), v1 holds other controllers only
    put(root / "unified" / "a" / "memory.current", 3072 * mib);
    put(root / "unified" / "a" / "memory.max",     4096 * mib);
    const std::string mi_unified =
        "30 1 0:26 / " + root.string() + "/tmpfs ro shared:9 - tmpfs tmpfs ro,mode=755\n"
        "31 30 0:27 / " + root.string() + "/unified rw shared:10 - cgroup2 cgroup2 rw,nsdelegate\n"
        "33 30 0:29 / " + root.string() + "/cpu rw shared:12 - cgroup cgroup rw,cpu,cpuacct\n";
    t.assert_equal("v2 at unified", 1024 * mib, server_cgroup_headroom("3:cpu,cpuacct:/a\n0::/a\n", mi_unified, (root / "none").string(), limit));
    t.assert_equal("v2 at unified limit", 4096 * mib, limit);

    // v1 in a container: the memory mount root is the container cgroup, so its path is stripped off
    put(root / "ctr" / "memory.usage_in_bytes", 1024 * mib);
    put(root / "ctr" / "memory.limit_in_bytes", 1536 * mib);
    const std::string mi_ctr = "40 30 0:35 /docker/abc " + root.string() + "/ctr rw shared:20 - cgroup cgroup rw,memory\n";
    t.assert_equal("v1 mount root", 512 * mib, server_cgroup_headroom("4:memory:/docker/abc\n", mi_ctr, (root / "none").string(), limit));

    // no limit anywhere, or no cgroup at all
    put(root / "none" / "memory.current", 1024 * mib);
    t.assert_equal("no limit", (int64_t) -1, server_cgroup_headroom("0::/\n", "", (root / "none").string(), limit));
    t.assert_equal("no limit, limit_out", (int64_t) -1, limit);
    t.assert_equal("no cgroup", (int64_t) -1, server_cgroup_headroom("", "", (root / "none").string(), limit));

    std::error_code ec;
    fs::remove_all(root, ec);
}

static void test_cache_ram_auto_reload(testing & t) {
    // a reload where auto now resolves to 0: the old cache goes and idle slots are no longer saved
    std::unique_ptr<server_prompt_cache> cache = std::make_unique<server_prompt_cache>(8192, 4096);
    bool idle = true;
    server_cache_ram_auto_reload(cache, idle, true, 0);
    t.assert_true("cache dropped at 0", cache == nullptr);
    t.assert_true("idle slots off at 0", !idle);

    // a later reload with room again: idle slots come back as asked, load_model makes the new cache at the new size
    server_cache_ram_auto_reload(cache, idle, true, 512);
    t.assert_true("cache made again by load_model", cache == nullptr);
    t.assert_true("idle slots back", idle);

    // idle slots that were not asked for stay off
    cache = std::make_unique<server_prompt_cache>(8192, 4096);
    server_cache_ram_auto_reload(cache, idle, false, 1024);
    t.assert_true("cache dropped on resize", cache == nullptr);
    t.assert_true("idle slots stay off", !idle);
}

static void test_glob_match(testing & t) {
    t.test("patterns", [](testing & t) {
        t.assert_true("literal", glob_match("src/main.cpp", "src/main.cpp"));
        t.assert_true("star", glob_match("src/*.cpp", "src/main.cpp"));
        t.assert_true("star stops at /", !glob_match("*.cpp", "src/main.cpp"));
        t.assert_true("double star", glob_match("**/*.cpp", "a/b/c/main.cpp"));
        t.assert_true("double star at end", glob_match("src/**", "src/a/b"));
        t.assert_true("question mark", glob_match("ma?n.cpp", "main.cpp"));
        t.assert_true("question mark not /", !glob_match("a?b", "a/b"));
        t.assert_true("class", glob_match("[a-c]x", "bx"));
        t.assert_true("negated class", !glob_match("[!a-c]x", "bx"));
        t.assert_true("unclosed class", glob_match("[ab", "[ab"));
        t.assert_true("mismatch", !glob_match("main.cpp", "main.c"));
    });
    t.test("long input", [](testing & t) {
        const std::string path(100000, 'a');
        t.assert_true("long literal", glob_match(path, path));
        t.assert_true("long path", glob_match("**", path));
        t.assert_true("too many wildcards", !glob_match(std::string(1000, '*'), "a"));
    });
}

//
// OpenAI speech API
//

static void test_speech_convert(testing & t) {
    const json base = {{"model", "tts"}, {"input", "Hello"}, {"voice", "alba"}};

    auto with = [&](const char * key, const json & value) {
        json body = base;
        body[key] = value;
        return body;
    };
    auto rejected = [&](const char * key, const json & value) {
        try {
            convert_speech_to_tts(with(key, value));
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };

    // defaults
    json out = convert_speech_to_tts(base);
    t.assert_equal("input kept",        std::string("Hello"), out.at("input").get<std::string>());
    t.assert_equal("voice kept",        std::string("alba"),  out.at("voice").get<std::string>());
    t.assert_equal("default format",    std::string("wav"),   out.at("response_format").get<std::string>());
    t.assert_true ("no stream",         !out.contains("stream"));

    // response_format
    out = convert_speech_to_tts(with("response_format", "wav"));
    t.assert_equal("wav",               std::string("wav"),   out.at("response_format").get<std::string>());
    out = convert_speech_to_tts(with("response_format", "pcm"));
    t.assert_equal("pcm is 16-bit",     std::string("pcm16"), out.at("response_format").get<std::string>());
    for (const char * format : {"mp3", "opus", "aac", "flac", "pcm16"}) {
        t.assert_true(std::string("rejects ") + format, rejected("response_format", format));
    }

    // custom voice
    out = convert_speech_to_tts(with("voice", json{{"id", "voice_1234"}}));
    t.assert_equal("voice object",      std::string("voice_1234"), out.at("voice").get<std::string>());

    // stream_format
    out = convert_speech_to_tts(with("stream_format", "audio"));
    t.assert_true ("audio streams",     out.at("stream").get<bool>());
    t.assert_true ("rejects sse",       rejected("stream_format", "sse"));

    // speed is forwarded, the model decides whether it is supported
    out = convert_speech_to_tts(with("speed", 1.5));
    t.assert_equal("speed forwarded",   1.5, out.at("speed").get<double>());

    // instructions are ignored
    t.assert_true ("instructions",      !rejected("instructions", "whisper"));
}

static void test_anthropic_text_content(testing & t) {
    auto convert = [](const char * role, const json & content) {
        return server_chat_convert_anthropic_to_oai({
            {"messages", json::array({{{"role", role}, {"content", content}}})}
        }).at("messages");
    };
    const json cache_control = {{"type", "ephemeral"}, {"ttl", "1h"}};

    t.test("single_text", [&](testing & t) {
        for (const char * role : {"system", "user", "assistant"}) {
            for (const char * text : {"# Environment\nKeep this prefix unchanged.", ""}) {
                json block = {{"type", "text"}, {"text", text}};
                const json expected = convert(role, text);
                t.assert_equal("plain block", expected.dump(), convert(role, json::array({block})).dump());
                block["cache_control"] = cache_control;
                t.assert_equal("cached block", expected.dump(), convert(role, json::array({block})).dump());
            }
        }
    });

    t.test("system_parameter", [&](testing & t) {
        json body = {{"system", "Environment"}, {"messages", json::array({{{"role", "user"}, {"content", "Hello"}}})}};
        const json expected = server_chat_convert_anthropic_to_oai(body);
        body["system"] = json::array({{{"type", "text"}, {"text", "Environment"}, {"cache_control", cache_control}}});
        t.assert_equal("system block", expected.dump(), server_chat_convert_anthropic_to_oai(body).dump());
    });

    t.test("multipart_text", [&](testing & t) {
        const json expected = json::array({
            {{"type", "text"}, {"text", "First"}},
            {{"type", "text"}, {"text", "Second"}}
        });
        json content = expected;
        content[0]["cache_control"] = cache_control;
        content[1]["cache_control"] = cache_control;
        const json messages = convert("user", content);
        t.assert_equal("parts preserved without metadata", expected.dump(), messages.at(0).at("content").dump());
    });

    t.test("image", [&](testing & t) {
        const json image = {{"type", "image"}, {"source", {{"type", "url"}, {"url", "https://example.com/image.png"}}}};
        const json expected_image = {{"type", "image_url"}, {"image_url", {{"url", "https://example.com/image.png"}}}};
        const json text = {{"type", "text"}, {"text", "Describe this"}};
        json cached_text = text;
        cached_text["cache_control"] = cache_control;
        const json messages = convert("user", json::array({cached_text, image}));
        t.assert_equal("text and image preserved", json::array({text, expected_image}).dump(), messages.at(0).at("content").dump());
        const json image_only = convert("user", json::array({image}));
        t.assert_equal("single image stays an array", json::array({expected_image}).dump(), image_only.at(0).at("content").dump());
    });

    t.test("thinking_and_tool_use", [&](testing & t) {
        const json messages = convert("assistant", json::array({
            {{"type", "thinking"}, {"thinking", "Check the weather"}},
            {{"type", "text"}, {"text", "Looking it up"}, {"cache_control", cache_control}},
            {{"type", "tool_use"}, {"id", "call_1"}, {"name", "weather"}, {"input", {{"city", "Chicago"}}}}
        }));
        const json expected = json::array({{
            {"role", "assistant"},
            {"content", "Looking it up"},
            {"reasoning_content", "Check the weather"},
            {"tool_calls", json::array({{
                {"id", "call_1"}, {"type", "function"},
                {"function", {{"name", "weather"}, {"arguments", "{\"city\":\"Chicago\"}"}}}
            }})}
        }});
        t.assert_equal("one assistant message", expected.size(), messages.size());
        for (const char * field : {"role", "content", "reasoning_content", "tool_calls"}) {
            t.assert_equal(field, expected.at(0).at(field).dump(), messages.at(0).at(field).dump());
        }
    });
}

static void test_pcm_f32_to_s16(testing & t) {
    auto sample = [](const std::string & bytes, size_t i) {
        int16_t v;
        memcpy(&v, bytes.data() + i * sizeof(v), sizeof(v));
        return (int) v;
    };

    const std::vector<float> samples = {0.0f, 1.0f, -1.0f, 0.5f, 2.0f, -2.0f};
    const std::string bytes = pcm_f32_to_s16(samples.data(), samples.size());
    t.assert_equal("size",           (size_t) 12, bytes.size());
    t.assert_equal("zero",           0,      sample(bytes, 0));
    t.assert_equal("max",            32767,  sample(bytes, 1));
    t.assert_equal("min",            -32767, sample(bytes, 2));
    t.assert_equal("rounds",         16384,  sample(bytes, 3));
    t.assert_equal("clamps above",   32767,  sample(bytes, 4));
    t.assert_equal("clamps below",   -32767, sample(bytes, 5));
    t.assert_true ("empty",          pcm_f32_to_s16(nullptr, 0).empty());
}

static void test_responses_tool_output_items(testing & t, stop_type stop, size_t expected_arguments_done) {
    server_task_result_cmpl_final result{};
    result.oaicompat_msg.role              = "assistant";
    result.oaicompat_msg.reasoning_content = "Choose the tools.";
    result.oaicompat_msg.content           = "Checking.";
    const char * clock_args = stop == STOP_TYPE_LIMIT_TOKEN ? "{\"zone\":" : "{}";
    result.oaicompat_msg.tool_calls = {
        {"weather", "{\"city\":\"Paris\"}", "weather_id"},
        {"clock",   clock_args,             "clock_id"},
    };
    result.stop = stop;

    const json events = result.to_json_oaicompat_resp_stream();
    const json & terminal = events.at(events.size() - 1);
    const char * terminal_type = stop == STOP_TYPE_LIMIT_TOKEN ? "response.incomplete" : "response.completed";
    t.assert_true("response ends last", terminal.at("event") == terminal_type);
    const json & output = terminal.at("data").at("response").at("output");

    size_t count = 0;
    size_t arguments_done = 0;
    for (size_t i = 0; i < events.size(); ++i) {
        const auto & event = events[i];
        if (event.at("event") == "response.function_call_arguments.done") {
            ++arguments_done;
        }
        if (event.at("event") != "response.output_item.done") {
            continue;
        }
        const json & data = event.at("data");
        const json & item = data.at("item");
        if (item.at("type") != "function_call") {
            continue;
        }
        const auto & call = result.oaicompat_msg.tool_calls.at(count);
        const size_t index = 2 + count; // Reasoning and text already occupy two output slots.
        // The index is in the whole response, not just the list of tool calls.
        t.assert_equal("index", index, data.at("output_index").get<size_t>());
        // Associate each call with its own item and argument payload, in call order.
        t.assert_true("item id", item.at("id") == "fc_" + call.id);
        t.assert_true("arguments", item.at("arguments") == call.arguments);
        // The event and terminal response must describe the same item at that index.
        t.assert_true("same final item", item == output.at(index));
        const bool call_completed = count < expected_arguments_done;
        t.assert_true("tool item status", item.at("status") == (call_completed ? "completed" : "incomplete"));
        const bool has_arguments_done = i > 0 && events.at(i - 1).at("event") == "response.function_call_arguments.done";
        if (call_completed && t.assert_true("arguments done before item done", has_arguments_done)) {
            const auto & args = events.at(i - 1).at("data");
            t.assert_true("arguments event type", args.at("type") == "response.function_call_arguments.done");
            t.assert_true("arguments item id", args.at("item_id") == item.at("id"));
            t.assert_true("arguments output index", args.at("output_index") == data.at("output_index"));
            t.assert_true("final arguments", args.at("arguments") == call.arguments);
        }
        ++count;
    }
    // A truncated call still has an output item, but no arguments.done event.
    t.assert_equal("one done event per tool call", result.oaicompat_msg.tool_calls.size(), count);
    t.assert_equal("one arguments done per completed call", expected_arguments_done, arguments_done);
}

static void test_responses_truncated_item_status(testing & t) {
    for (const std::string last_type : {"reasoning", "message", "function_call"}) {
        t.test(last_type, [&](testing & t) {
            server_task_result_cmpl_final result{};
            result.stop = STOP_TYPE_LIMIT_TOKEN;
            result.oaicompat_msg.role = "assistant";
            if (last_type == "reasoning" || last_type == "function_call") {
                result.oaicompat_msg.reasoning_content = "Thinking.";
            }
            if (last_type != "reasoning") {
                result.oaicompat_msg.content = "Checking.";
            }
            if (last_type == "function_call") {
                result.oaicompat_msg.tool_calls = {{"clock", "{\"zone\":", "clock_id"}};
            }

            const auto response = result.to_json_oaicompat_resp();
            const auto events = result.to_json_oaicompat_resp_stream();
            const auto & terminal = events.back();
            const auto & output = response.at("output");
            const auto & streamed = terminal.at("data").at("response").at("output");
            const std::vector<std::string> types = last_type == "function_call"
                ? std::vector<std::string>{"reasoning", "message", "function_call"}
                : std::vector<std::string>{last_type};
            t.assert_true("JSON incomplete", response.at("status") == "incomplete");
            t.assert_true("SSE incomplete", terminal.at("event") == "response.incomplete");
            t.assert_equal("JSON item count", types.size(), output.size());
            t.assert_equal("SSE item count", types.size(), streamed.size());
            for (size_t i = 0; i < types.size(); ++i) {
                const char * status = i + 1 == types.size() ? "incomplete" : "completed";
                t.assert_true("JSON item type", output.at(i).at("type") == types[i]);
                t.assert_true("SSE item type", streamed.at(i).at("type") == types[i]);
                t.assert_true("JSON item status", output.at(i).at("status") == status);
                t.assert_true("SSE item status", streamed.at(i).at("status") == status);
            }
        });
    }
}

static void test_responses_time_limit(testing & t) {
    server_task_result_cmpl_final result{};
    result.stop = STOP_TYPE_LIMIT_TIME;

    // Verify the wire mapping without depending on a real-time deadline during generation.
    const auto   response = result.to_json_oaicompat_resp();
    const auto   events   = result.to_json_oaicompat_resp_stream();
    const auto & terminal = events.back();
    const auto & streamed = terminal.at("data").at("response");
    t.assert_true("JSON incomplete", response.at("status") == "incomplete");
    t.assert_true("JSON time limit", response.at("incomplete_details").at("reason") == "time_limit");
    t.assert_true("SSE incomplete event", terminal.at("event") == "response.incomplete");
    t.assert_true("SSE matching status", streamed.at("status") == response.at("status"));
    t.assert_true("SSE matching reason", streamed.at("incomplete_details") == response.at("incomplete_details"));
}

static void test_server_slot_sched_paused(testing & t) {
    server_prompt prompt;
    server_slot_sched sched;

    // slot 0 is idle, slot 1 runs a request, slot 2 runs a request that can be paused
    std::vector<server_slot_info> slots(3);
    for (int i = 0; i < 3; i++) {
        slots[i].id = i;
        slots[i].prompt = &prompt;
        slots[i].is_processing = i > 0;
    }

    server_task task(SERVER_TASK_TYPE_COMPLETION);

    t.test("idle slot", [&](testing & t) {
        t.assert_equal("a new request takes the idle slot", 0, sched.select(slots, task, {}, nullptr).id_slot);
    });

    // a new request would take the cells that the paused request needs to resume
    t.test("paused request", [&](testing & t) {
        slots[2].is_paused = true;
        t.assert_equal("a new request waits", -1, sched.select(slots, task, {}, nullptr).id_slot);

        task.id_slot = 0;
        t.assert_equal("a new request for a given slot waits", -1, sched.select(slots, task, {}, nullptr).id_slot);
        task.id_slot = -1;

        slots[2].is_paused = false;
        t.assert_equal("the request resumed, a new request takes the idle slot", 0, sched.select(slots, task, {}, nullptr).id_slot);
    });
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

    t.test("server_tokens",                   test_server_tokens);
    t.test("server_slot_sched",               test_server_slot_sched);
    t.test("server_prompt_cache_disk",        test_server_prompt_cache_disk);
    t.test("utf8",                            test_utf8);
    t.test("sse",                             test_sse);
    t.test("json_helpers",                    test_json_helpers);
    t.test("lora_helpers",                    test_lora_helpers);
    t.test("server_ckpt_forks",               test_server_ckpt_forks);
    t.test("server_ckpt_spread",              test_server_ckpt_spread);
    t.test("server_ckpt_few",                 test_server_ckpt_few);
    t.test("server_prompt_reuse",             test_server_prompt_reuse);
    t.test("server_slot_sched_paused",        test_server_slot_sched_paused);
    t.test("server_pipe",                     test_server_pipe);
    t.test("server_response_terminate",       test_server_response_terminate);
    t.test("server_queue_deferred_order",     test_server_queue_deferred_order);
    t.test("decision_escape",                 test_decision_escape);
    t.test("rerank_template",                 test_rerank_template);
    t.test("decision_class_scores",           test_decision_class_scores);
    t.test("decision_ocr_jev_validation",     test_decision_ocr_jev_validation);
    t.test("decision_media_fields",           test_decision_media_fields);
    t.test("decision_d1_number_range",        test_decision_d1_number_range);
    t.test("decision_d1_split_sets",          test_decision_d1_split_sets);
    t.test("decision_depth",                  test_decision_depth);
    t.test("decision_media_order",            test_decision_media_order);
    t.test("glob_match",                      test_glob_match);
    t.test("cache_ram_auto",                  test_cache_ram_auto);
    t.test("cgroup_headroom",                 test_cgroup_headroom);
    t.test("cache_ram_auto_reload",           test_cache_ram_auto_reload);
    t.test("dry_sequence_breakers",           test_dry_sequence_breakers);
    t.test("stop_strings",                    test_stop_strings);
    t.test("speech_convert",                  test_speech_convert);
    t.test("anthropic_text_content",          test_anthropic_text_content);
    t.test("pcm_f32_to_s16",                  test_pcm_f32_to_s16);
    t.test("responses_tool_output_items",     [](testing & t) { test_responses_tool_output_items(t, STOP_TYPE_EOS, 2); });
    t.test("responses_truncated_tool",        [](testing & t) { test_responses_tool_output_items(t, STOP_TYPE_LIMIT_TOKEN, 1); });
    t.test("responses_truncated_item_status", test_responses_truncated_item_status);
    t.test("responses_time_limit",            test_responses_time_limit);

    return t.summary();
}
