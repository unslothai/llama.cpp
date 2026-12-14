// SPDX-License-Identifier: AGPL-3.0-only
// [TAG_EXACT_CONCURRENCY] exercises the paged KV pool's removal and restore paths with LLAMA_KV_CACHE_DEBUG=1 cross-checking page ownership.
// Needs a CUDA build with 256-wide heads and a fully offloaded F16 cache, and otherwise skips.

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static const uint32_t PAGE = 256;

static bool decode_range(llama_context * ctx, llama_seq_id seq, llama_pos first, llama_pos last) {
    common_batch batch(ctx);

    bool ok = true;

    for (llama_pos p = first; p <= last && ok; ) {
        batch.clear();

        for (int i = 0; i < 64 && p <= last; ++i, ++p) {
            batch.add(1, p, seq, false);
        }

        batch.set_output(batch.size() - 1, true);

        ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    }

    return ok;
}

static void set_env_default(const char * name, const char * value) {
    if (getenv(name)) {
        return;
    }
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
}

int main(int argc, char ** argv) {
    // Read before the model is loaded, since both are latched on first use.
    set_env_default("LLAMA_EXACT_CONCURRENCY", "1");
    set_env_default("LLAMA_KV_CACHE_DEBUG",    "1");

    common_params params;

    params.sampling.seed = 1234;
    params.kv_unified    = true;
    params.n_parallel    = 2;
    params.n_ctx         = 2*4*PAGE;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    params.n_gpu_layers = 999;

    ggml_backend_load_all();

    common_init_result_ptr llama_init = common_init_from_params(params);

    llama_context * ctx = llama_init->context();

    if (llama_init->model() == nullptr || ctx == nullptr) {
        printf("%s : skipped, this build and model cannot run exact concurrency\n", __func__);
        return 0;
    }

    llama_memory_t mem = llama_get_memory(ctx);

    const uint32_t gran = llama_memory_alloc_granularity(mem);
    if (gran != PAGE) {
        fprintf(stderr, "%s : allocation granularity is %u, expected %u\n", __func__, gran, PAGE);
        return 1;
    }

    if (!decode_range(ctx, 0, 0, 599)) {
        fprintf(stderr, "%s : failed to fill sequence 0\n", __func__);
        return 1;
    }

    // A page belongs to one sequence, so a cross-sequence copy is refused whole.
    llama_memory_seq_cp(mem, 0, 1, -1, -1);

    if (llama_memory_seq_pos_max(mem, 1) != -1 || llama_memory_seq_pos_max(mem, 0) != 599) {
        fprintf(stderr, "%s : a refused copy left sequence 1 at %d and sequence 0 at %d\n", __func__,
                llama_memory_seq_pos_max(mem, 1), llama_memory_seq_pos_max(mem, 0));
        return 1;
    }

    // Removing an absent rejected tail must leave the pool alone.
    if (!llama_memory_seq_rm(mem, 0, 600, -1) || llama_memory_seq_pos_max(mem, 0) != 599) {
        fprintf(stderr, "%s : a removal past the tail changed the sequence, its end is %d\n",
                __func__, llama_memory_seq_pos_max(mem, 0));
        return 1;
    }

    if (!decode_range(ctx, 0, 600, 655)) {
        fprintf(stderr, "%s : failed to continue sequence 0 after a removal that removed nothing\n", __func__);
        return 1;
    }

    // Holes keep their pages reserved; a hybrid memory refuses the middle removal, so skip then.
    const bool holes = llama_memory_seq_rm(mem, 0, 1, 511);

    if (holes && llama_memory_seq_pos_max(mem, 0) != 655) {
        fprintf(stderr, "%s : a partial removal changed the end of the sequence: %d\n", __func__,
                llama_memory_seq_pos_max(mem, 0));
        return 1;
    }

    printf("%s : interior removal %s\n", __func__, holes ? "left holes" : "was refused, skipping the hole case");

    if (!decode_range(ctx, 1, 0, 5*PAGE - 1)) {
        fprintf(stderr, "%s : failed to fill the pages sequence 0 does not hold\n", __func__);
        return 1;
    }

    // One page more than is left must be refused.
    if (decode_range(ctx, 1, 5*PAGE, 5*PAGE)) {
        fprintf(stderr, "%s : the pool allocated a page that sequence 0 still holds\n", __func__);
        return 1;
    }

    if (!llama_memory_seq_rm(mem, 0, -1, -1) || llama_memory_seq_pos_max(mem, 0) != -1) {
        fprintf(stderr, "%s : sequence 0 is still in the pool after a full removal\n", __func__);
        return 1;
    }

    if (!decode_range(ctx, 1, 5*PAGE, 8*PAGE - 1)) {
        fprintf(stderr, "%s : the three pages of the removed sequence were not reusable\n", __func__);
        return 1;
    }

    if (decode_range(ctx, 1, 8*PAGE, 8*PAGE)) {
        fprintf(stderr, "%s : the pool allocated a ninth page\n", __func__);
        return 1;
    }

    // A negative restored position has no page, so the restore fails; the unpatched state still restores.
    // The attention cache comes first after the magic and sequence id, as n_stream, cell_count, then the first position.
    {
        std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 1));
        state.resize(llama_state_seq_get_data(ctx, state.data(), state.size(), 1));

        const size_t off_pos = 4*sizeof(uint32_t);

        uint32_t head[4] = {};
        int32_t  pos0    = -1;
        if (state.size() >= off_pos + sizeof(pos0)) {
            memcpy(head,  state.data(),           sizeof(head));
            memcpy(&pos0, state.data() + off_pos, sizeof(pos0));
        }

        if (head[1] != 1 || head[2] != 1 || head[3] != 8*PAGE || pos0 < 0 || pos0 >= (int32_t) (8*PAGE)) {
            fprintf(stderr, "%s : unexpected state layout: sequence %u, %u streams, %u cells, first position %d\n",
                    __func__, head[1], head[2], head[3], pos0);
            return 1;
        }

        std::vector<uint8_t> bad = state;
        const int32_t neg = -1;
        memcpy(bad.data() + off_pos, &neg, sizeof(neg));

        if (llama_state_seq_set_data(ctx, bad.data(), bad.size(), 1) != 0) {
            fprintf(stderr, "%s : a state with a negative position was restored\n", __func__);
            return 1;
        }

        if (llama_state_seq_set_data(ctx, state.data(), state.size(), 1) == 0 ||
            llama_memory_seq_pos_max(mem, 1) != (llama_pos) (8*PAGE - 1)) {
            fprintf(stderr, "%s : the unpatched state did not restore, sequence 1 ends at %d\n",
                    __func__, llama_memory_seq_pos_max(mem, 1));
            return 1;
        }

        // A whole-context state is not saved in this mode, and no session file is left behind.
        std::vector<uint8_t> whole(state.size() + 4096);

        if (llama_state_get_size(ctx) != 0 || llama_state_get_data(ctx, whole.data(), whole.size()) != 0) {
            fprintf(stderr, "%s : a whole-context state was saved\n", __func__);
            return 1;
        }

        const char * session = "test-exact-pages.session";
        std::remove(session);

        const llama_token tok = 1;
        FILE * f = nullptr;
        if (llama_state_save_file(ctx, session, &tok, 1) || (f = fopen(session, "rb")) != nullptr) {
            if (f) {
                fclose(f);
            }
            std::remove(session);
            fprintf(stderr, "%s : a whole-context session file was written\n", __func__);
            return 1;
        }

        if (llama_state_set_data(ctx, state.data(), state.size()) != 0) {
            fprintf(stderr, "%s : a whole-context state was restored\n", __func__);
            return 1;
        }
    }

    printf("%s : ok, page ownership survived a no-op removal, holes and a full removal, and a negative restored position and a whole-context save and restore were refused\n", __func__);

    return 0;
}
