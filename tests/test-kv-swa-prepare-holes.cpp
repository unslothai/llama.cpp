// SPDX-License-Identifier: AGPL-3.0-only
// A batch of several ubatches on a unified SWA cache: prepare() places every ubatch on trial and rolls the cells back. A later ubatch
// can purge window cells of a sequence outside its own slot, and an earlier ubatch of the same batch still attends to them, so they
// must be back before the batch runs. Checked here as llama_decode runs it: when a ubatch is applied, each of its sequences must still
// hold every position of its window. Random schedules of prompts and single-token steps, as several chats of llama-server make them.
// One chat is enough once it came back from a saved state (prompt cache, checkpoint, resume): state_read() packs the window in cell
// order, so in a ring that had wrapped its positions are no longer in order, and a later ubatch purges cells outside its slot.
// No model file: a one-layer cache built from hparams, as test-kv-cache does.

#include "llama-kv-cache.h"
#include "llama-model.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

static void init_model(llama_model & model) {
    model.hparams = {};
    model.hparams.n_layer_all        = 1;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(1);
}

// one ubatch: runs of (seq, first pos, n tokens)
struct ub_data {
    std::vector<llama_token>    token;
    std::vector<llama_pos>      pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id>   seq;
    std::vector<llama_seq_id *> seq_ids;
    std::vector<int8_t>         output;
    std::vector<llama_seq_id>   seq_unq;
    int32_t                     seq_idx[LLAMA_MAX_SEQ];
    llama_ubatch                ub = {};

    struct run { llama_seq_id s; llama_pos p0; uint32_t n; };

    // a saved window as state_read() puts it back: the positions of one sequence in cell order
    ub_data(llama_seq_id s, const std::vector<llama_pos> & saved) : ub_data({ { s, 0, (uint32_t) saved.size() } }) {
        std::copy(saved.begin(), saved.end(), pos.begin());
    }

    explicit ub_data(const std::vector<run> & runs) {
        std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
        for (const auto & r : runs) {
            for (uint32_t i = 0; i < r.n; ++i) {
                token.push_back(1);
                pos.push_back(r.p0 + (llama_pos) i);
                n_seq_id.push_back(1);
                seq.push_back(r.s);
                output.push_back(i == r.n - 1);
            }
            seq_idx[r.s] = (int32_t) seq_unq.size();
            seq_unq.push_back(r.s);
        }
        for (auto & s : seq) {
            seq_ids.push_back(&s);
        }

        ub.b_equal_seqs = runs.size() == 1;
        ub.n_tokens     = (uint32_t) token.size();
        ub.n_seq_tokens = runs.size() == 1 ? ub.n_tokens : 1;
        ub.n_seqs       = runs.size() == 1 ? 1 : ub.n_tokens;
        ub.n_seqs_unq   = (uint32_t) seq_unq.size();
        ub.n_pos        = 1;
        ub.token        = token.data();
        ub.pos          = pos.data();
        ub.n_seq_id     = n_seq_id.data();
        ub.seq_id       = seq_ids.data();
        ub.seq_id_unq   = seq_unq.data();
        ub.seq_idx      = seq_idx;
        ub.output       = output.data();
    }
};

static const uint32_t N_SWA    = 64;
static const uint32_t N_UBATCH = 64;
static const uint32_t N_BATCH  = 256;

struct result {
    int n_batch  = 0;
    int n_ubatch = 0;
    int n_holes  = 0;  // ubatches that ran with a window position missing
    int n_full   = 0;  // batches that did not fit
    int n_saved  = 0;  // windows saved and restored
};

// takes a sequence out and puts its window back, as the prompt cache does
static bool save_and_restore(llama_kv_cache & kv, llama_seq_id s) {
    const auto & cells = kv.get_cells(s);

    std::vector<llama_pos> saved;
    for (uint32_t c = 0; c < cells.size(); ++c) {
        if (!cells.is_empty(c) && cells.seq_has(c, s) && !llama_hparams::is_masked_swa(N_SWA, LLAMA_SWA_TYPE_STANDARD, cells.pos_get(c), cells.seq_pos_max(s))) {
            saved.push_back(cells.pos_get(c));
        }
    }

    kv.seq_rm(s, -1, -1);

    ub_data data(s, saved);

    auto sinfos = kv.prepare({ data.ub });
    if (sinfos.empty()) {
        return false;
    }

    kv.apply_ubatch(sinfos[0], data.ub);

    return true;
}

// n_seq chats: each processes a random prompt, generates a few tokens, then takes its next turn or starts again
static result run(const llama_model & model, uint32_t n_seq_max, uint32_t n_batch, uint32_t seed, bool restore) {
    const uint32_t kv_size = GGML_PAD(N_SWA*n_seq_max + N_UBATCH, 64);

    llama_kv_cache kv(model, false, model.hparams, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true, kv_size,
            n_seq_max, N_SWA, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);

    std::mt19937 rng(seed);
    auto rnd = [&](uint32_t lo, uint32_t hi) { return lo + rng() % (hi - lo + 1); };

    struct chat { llama_pos pos = 0; uint32_t n_prompt = 0; uint32_t n_gen = 0; };
    std::vector<chat> chats(n_seq_max);

    result res;

    for (int step = 0; step < 400; ++step) {
        if (restore) {
            for (uint32_t s = 0; s < n_seq_max; ++s) {
                if (chats[s].pos > 0 && kv.seq_pos_max(s) >= 0 && rng() % 4 == 0) {
                    GGML_ASSERT(save_and_restore(kv, s));
                    res.n_saved++;
                }
            }
        }

        // the batch: one token per generating chat, then the prompts of the others while there is room
        std::vector<ub_data::run> batch;
        uint32_t n = 0;

        for (uint32_t s = 0; s < n_seq_max; ++s) {
            auto & c = chats[s];
            if (c.n_prompt == 0 && c.n_gen == 0) {
                // a new chat, or the next turn of this one
                if (c.pos == 0 || rng() % 4 == 0) {
                    kv.seq_rm(s, -1, -1);
                    c.pos = 0;
                }
                c.n_prompt = rnd(1, 400);
                c.n_gen    = rnd(1, 40);
            } else if (c.n_prompt == 0) {
                batch.push_back({ (llama_seq_id) s, c.pos, 1 });
                c.pos++;
                c.n_gen--;
                n++;
            }
        }
        for (uint32_t s = 0; s < n_seq_max && n < n_batch; ++s) {
            auto & c = chats[s];
            if (c.n_prompt > 0) {
                const uint32_t k = std::min(c.n_prompt, n_batch - n);
                batch.push_back({ (llama_seq_id) s, c.pos, k });
                c.pos      += k;
                c.n_prompt -= k;
                n          += k;
            }
        }

        // cut it into ubatches in order, as split_simple() does
        std::vector<std::vector<ub_data::run>> ubs(1);
        uint32_t n_ub = 0;
        for (auto r : batch) {
            while (r.n > 0) {
                if (n_ub == N_UBATCH) {
                    ubs.emplace_back();
                    n_ub = 0;
                }
                const uint32_t k = std::min(r.n, N_UBATCH - n_ub);
                ubs.back().push_back({ r.s, r.p0, k });
                r.p0 += (llama_pos) k;
                r.n  -= k;
                n_ub += k;
            }
        }

        std::vector<std::unique_ptr<ub_data>> data;
        std::vector<llama_ubatch> ubatches;
        for (const auto & r : ubs) {
            data.push_back(std::make_unique<ub_data>(r));
            ubatches.push_back(data.back()->ub);
        }

        auto sinfos = kv.prepare(ubatches);
        if (sinfos.empty()) {
            res.n_full++;
            kv.clear(true);
            for (auto & c : chats) {
                c = {};
            }
            continue;
        }

        res.n_batch++;

        llama_kv_cache_context mctx(&kv, std::move(sinfos), ubatches);
        size_t i = 0;
        do {
            GGML_ASSERT(mctx.apply());
            res.n_ubatch++;
            bool hole = false;
            for (const auto & r : ubs[i]) {
                // the first token of the run sees the positions above p0 - n_swa
                const llama_pos p_min = std::max(0, r.p0 - (llama_pos) N_SWA + 1);
                const llama_pos p_end = r.p0 + (llama_pos) r.n;

                std::vector<bool> have(p_end - p_min, false);

                const auto & cells = kv.get_cells(r.s);
                for (uint32_t c = 0; c < cells.size(); ++c) {
                    if (!cells.is_empty(c) && cells.seq_has(c, r.s) && cells.pos_get(c) >= p_min && cells.pos_get(c) < p_end) {
                        have[cells.pos_get(c) - p_min] = true;
                    }
                }
                hole |= std::find(have.begin(), have.end(), false) != have.end();
            }
            res.n_holes += hole ? 1 : 0;
            i++;
        } while (mctx.next());
    }

    return res;
}

int main() {
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);

    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model);

    int n_fail = 0;

    for (bool restore : { false, true }) {
        for (uint32_t n_seq : { 1u, 2u, 3u, 4u, 8u }) {
            for (uint32_t n_batch : { N_UBATCH, N_BATCH }) {
                result sum;
                for (uint32_t seed = 1; seed <= 8; ++seed) {
                    const auto r = run(*model, n_seq, n_batch, seed, restore);
                    sum.n_batch += r.n_batch; sum.n_ubatch += r.n_ubatch; sum.n_holes += r.n_holes; sum.n_full += r.n_full; sum.n_saved += r.n_saved;
                }
                const bool ok = sum.n_holes == 0 && sum.n_batch > 0 && (sum.n_saved > 0) == restore;
                printf("%u sequences, n_batch %3u, n_ubatch %u, %5d restored: %5d of %6d ubatches ran with a hole in a window, %d batches did not fit: %s\n",
                        n_seq, n_batch, N_UBATCH, sum.n_saved, sum.n_holes, sum.n_ubatch, sum.n_full, ok ? "ok" : "FAIL");
                n_fail += ok ? 0 : 1;
            }
        }
    }

    llama_backend_free();

    printf("%s\n", n_fail == 0 ? "OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
