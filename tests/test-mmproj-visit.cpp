// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_MMPROJ_VISIT=1 on the mock GPU of test-kv-lend-keep, which has a memory limit: a projector whose weights stay in host memory encodes on the
// card, in the compute buffers of the idle text context.
//   A. encodes: the output of a projector on the card, no byte more on the card while the graph fits in the buffers of the text context, else the
//      difference and only for that time; without room, or when an allocation fails, the CPU does it
//      The room counts what the backend says about its matrix products
//   B. a chat with a picture every few batches: its logits stay bit-identical to a chat without pictures, with a MoE cache, a lent KV and a
//      draft context, also the rows that are read only after the picture. After every decode the whole compute buffer of the text context is
//      overwritten too, so that nothing that is needed later can live anywhere in it
// MUTATE=1: a weight arrives wrong on the card. MUTATE=2: a compute buffer is not given back. Both must fail
#define TEST_MOCK_CARD_ONLY
#include "test-kv-lend-keep.cpp"

#if !defined(_WIN32)

#include "mtmd.h"
#include "mtmd-helper.h"
#undef LOG_DBG
#undef LOG_TRC
#undef LOG_INF
#undef LOG_WRN
#undef LOG_ERR
#undef LOG_CNT
#include "../tools/mtmd/mtmd-impl.h"
#include "ggml-rpc.h"

// also what test-mtmd-model includes, before its namespace
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <random>
#include <regex>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace projectors { // the random projectors of test-mtmd-model
int test_mtmd_model_main(int argc, char ** argv);
#define main test_mtmd_model_main
#include "test-mtmd-model.cpp"
#undef main
}

static int    g_mutate = 0;
static size_t g_peak   = 0;

static ggml_backend_buffer_t peak_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_t buf = dev_alloc(buft, size);
    g_peak = std::max(g_peak, g_used);
    return buf;
}

static bool g_visiting = false;

static void leaky_free_buffer(ggml_backend_buffer_t buffer) {
    const size_t used = g_used;
    const bool leak = g_mutate == 2 && g_visiting && buffer->buft == &g_mock_dev_buft;
    dev_free_buffer(buffer);
    g_used = leak ? used : g_used;
}

// the scheduler copies the weights with cpy_tensor_async
static size_t g_n_cpy = 0;
static bool broken_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    const bool ok = mock_cpy_tensor_async(backend_src, backend_dst, src, dst);
    if (ok && g_mutate == 1 && g_visiting && ggml_nbytes(src) >= 1024 && ++g_n_cpy % 40 == 2) {
        char * p = (char *) dst->data + ggml_nbytes(src)/2;
        static_cast<MockStream *>(backend_dst->context)->enqueue([p]() { memset(p, 0x3c, 64); });
    }
    return ok;
}
static ggml_backend_t visit_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_t b = dev_init_backend(dev, params);
    b->iface.cpy_tensor_async = broken_cpy_tensor_async;
    return b;
}

// a backend that says what its matrix products take next to the compute buffer, and that makes its BLAS library when it is told to
static bool   g_says_pool  = false;
static size_t g_pool_size  = 0;
static int    g_n_blas     = 0;
static bool   g_blas_first = true; // before the free memory is read
static size_t visit_pool_size(ggml_backend_dev_t dev, const ggml_tensor * dst) {
    GGML_ASSERT(dev == g_mock_dev && dst->op == GGML_OP_MUL_MAT);
    g_blas_first = g_blas_first && g_n_blas > 0;
    return g_pool_size;
}
static bool visit_blas_init(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_get_device(backend) == g_mock_dev);
    g_n_blas++;
    return true;
}
static void * visit_get_proc(ggml_backend_reg_t reg, const char * name) {
    if (g_says_pool && strcmp(name, "ggml_backend_mul_mat_pool_size") == 0) {
        return (void *) visit_pool_size;
    }
    if (g_says_pool && strcmp(name, "ggml_backend_blas_init") == 0) {
        return (void *) visit_blas_init;
    }
    return dev_get_proc(reg, name);
}

struct projector {
    std::string            fname;
    projectors::test_model tm;
    llama_model_ptr        text; // for the width of the embeddings only
    mtmd::context_ptr      cpu, card;

    projector(projector_type proj) {
        projectors::mmproj_writer w;
        GGML_ASSERT(projectors::make_mmproj(proj, w, tm));
        fname = projectors::get_tmp_gguf_path();
        gguf_write_to_file(w.gguf.get(), fname.c_str(), false);
        text = projectors::make_text_model(tm.n_embd_out, tm.text_mrope);
        cpu  = load(false, nullptr, false);
        card = load(true,  nullptr, false);
    }
    ~projector() { std::filesystem::remove(fname); }

    mtmd::context_ptr load(bool gpu, llama_context * text_ctx, bool visit) const {
        visit ? setenv("LLAMA_MMPROJ_VISIT", "1", 1) : unsetenv("LLAMA_MMPROJ_VISIT");
        mtmd_context_params p = mtmd_context_params_default();
        p.use_gpu       = gpu;
        p.device        = g_mock_dev;
        p.print_timings = false;
        p.n_threads     = 2;
        p.text_ctx      = text_ctx;
        mtmd::context_ptr res(mtmd_init_from_file(fname.c_str(), text.get(), p));
        GGML_ASSERT(res != nullptr);
        return res;
    }
};

static int g_n_encode = 0; // a picture can be cut into several, each has its own encode

static std::vector<float> encode(const projector & p, mtmd_context * ctx, int nx, int ny) {
    std::vector<uint8_t> rgb((size_t) nx*ny*3);
    for (size_t i = 0; i < rgb.size(); ++i) {
        rgb[i] = (uint8_t) ((i*2654435761u) >> 24);
    }
    mtmd::bitmap bmp(nx, ny, rgb.data());
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    const std::string text = mtmd_default_marker();
    mtmd_input_text txt = { text.c_str(), text.size(), false, true };
    const mtmd_bitmap * b = bmp.ptr.get();
    GGML_ASSERT(mtmd_tokenize(ctx, chunks.ptr.get(), &txt, &b, 1) == 0);
    std::vector<float> res;
    g_visiting = true;
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (mtmd_input_chunk_get_type(chunks[i]) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            continue;
        }
        mtmd::batch_ptr batch(mtmd_batch_init(ctx));
        GGML_ASSERT(mtmd_batch_add_chunk(batch.get(), chunks[i]) == 0);
        g_n_encode++;
        if (mtmd_batch_encode(batch.get()) != 0) {
            res.clear();
            break;
        }
        const float * out = mtmd_batch_get_output_embd(batch.get(), chunks[i]);
        res.insert(res.end(), out, out + mtmd_input_chunk_get_n_tokens(chunks[i])*p.tm.n_embd_out);
    }
    g_visiting = false;
    return res;
}

static bool same(const std::vector<float> & a, const std::vector<float> & b) {
    return !a.empty() && a.size() == b.size() && memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
}

static llama_context_params chat_params(uint32_t n_ubatch) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_batch = 192; cp.n_ubatch = n_ubatch; cp.n_threads = 2; cp.n_threads_batch = 2; cp.kv_unified = true;
    cp.swa_full = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    return cp;
}

static void test_encode(const projector & p, const char * name, llama_model * model) {
    const std::vector<std::pair<int, int>> sizes = { { 224, 224 }, { 640, 480 }, { 64, 640 }, { 224, 224 } };
    int n_fit = 0, n_more = 0;
    for (const uint32_t n_ubatch : { 192u, 8u, 0u }) { // 0: a projector without a text context
        g_cap = SIZE_MAX;
        setenv("LLAMA_MMPROJ_VISIT_PIN", n_ubatch == 8 ? "0" : "1", 1);
        llama_context_ptr ctx(n_ubatch ? llama_init_from_model(model, chat_params(n_ubatch)) : nullptr);
        mtmd::context_ptr visit = p.load(false, ctx.get(), true);
        expect(mtmd_get_visit_stats(visit.get()).pinned == (n_ubatch != 8), "LLAMA_MMPROJ_VISIT_PIN decides where the projector lies");
        std::mt19937 gen(3);
        llama_batch batch = llama_batch_init(192, 0, 1);
        std::vector<float> logits;
        int pos = 0;
        const size_t used = g_used;
        for (const auto & [nx, ny] : sizes) {
            const auto ref_cpu  = encode(p, p.cpu.get(),  nx, ny);
            const auto ref_card = encode(p, p.card.get(), nx, ny);
            const auto before   = mtmd_get_visit_stats(visit.get());
            setenv("LLAMA_MMPROJ_VISIT_FREE_MIB", "0", 1);
            g_peak = g_used;
            g_n_encode = 0;
            const auto out   = encode(p, visit.get(), nx, ny);
            const auto stats = mtmd_get_visit_stats(visit.get());
            const size_t peak = g_peak - used;
            printf("  %-9s ubatch %3u, %3d x %-3d: %zu values, buffer %.2f MiB, %.2f MiB more than the text model has, peak %.2f MiB, %s\n", name, n_ubatch, nx, ny,
                out.size(), stats.n_need/1048576.0, stats.n_more/1048576.0, peak/1048576.0, same(out, ref_card) ? "same bits as on the card" : same(out, ref_cpu) ? "same bits as on the CPU" : "other bits");
            expect(stats.n_gpu == before.n_gpu + g_n_encode && stats.n_cpu == before.n_cpu, "the picture is not encoded on the card");
            expect(projectors::nmse(ref_card, out) <= 1e-8, "the output differs from a projector on the card");
            expect(peak <= (stats.n_more ? stats.n_more + 64*1024 : 0), "more memory on the card than the graph needs");
            expect(g_used == used, "a visit changes the memory in use on the card");
            (stats.n_more ? n_more : n_fit)++;
            if (stats.n_more) {
                g_n_encode = 0;
                // no room: the limit is a byte below what it needs. Then no limit, and the floor that must stay free is above what there is
                g_cap = g_used + stats.n_more - 1;
                const auto full = encode(p, visit.get(), nx, ny);
                g_cap = g_used + stats.n_more + (64u << 20);
                setenv("LLAMA_MMPROJ_VISIT_FREE_MIB", "65", 1);
                const auto floor = encode(p, visit.get(), nx, ny);
                g_cap = SIZE_MAX;
                setenv("LLAMA_MMPROJ_VISIT_FREE_MIB", "0", 1);
                g_alloc_n = 0; g_alloc_fail_at = 0; g_alloc_fail_n = 1; // the card says it has room, but refuses it
                const auto failed = encode(p, visit.get(), nx, ny);
                g_alloc_fail_at = -1;
                expect(same(full, ref_cpu) && same(floor, ref_cpu) && same(failed, ref_cpu), "without room the CPU must encode the picture");
                const auto after = mtmd_get_visit_stats(visit.get());
                expect(after.n_cpu >= stats.n_cpu + 3 && after.n_cpu + after.n_gpu == stats.n_cpu + stats.n_gpu + g_n_encode, "a picture without room is not counted");
                expect(g_used == used, "a visit without room changes the memory in use on the card");
            }
            if (ctx) {
                decode(ctx.get(), batch, gen, 5, pos, logits); // the text model still works
            }
        }
        llama_batch_free(batch);
    }
    expect(n_fit > 0 && n_more > 0, "both ways: in the buffer of the text model, and in a larger one");
}

// what the backend says counts for the room, LLAMA_MMPROJ_VISIT_EXACT=0 asks it nothing
static void test_pool(const projector & p, llama_model * model) {
    g_cap = SIZE_MAX;
    llama_context_ptr ctx(llama_init_from_model(model, chat_params(8)));
    mtmd::context_ptr visit = p.load(false, ctx.get(), true);
    setenv("LLAMA_MMPROJ_VISIT_FREE_MIB", "0", 1);
    const auto ref = encode(p, visit.get(), 640, 480);
    const size_t n_more = mtmd_get_visit_stats(visit.get()).n_more;
    GGML_ASSERT(n_more > 0);
    g_cap = g_used + n_more + (24u << 20); // 20 MiB are always asked for
    g_says_pool = true;
    for (const auto & [size, exact, on_card] : std::vector<std::tuple<size_t, const char *, bool>> { { 0, "1", true }, { 32u << 20, "1", false }, { 32u << 20, "0", true } }) {
        g_pool_size = size;
        g_n_blas    = 0;
        setenv("LLAMA_MMPROJ_VISIT_EXACT", exact, 1);
        const auto before = mtmd_get_visit_stats(visit.get());
        const auto out    = encode(p, visit.get(), 640, 480);
        const auto after  = mtmd_get_visit_stats(visit.get());
        printf("a backend that asks for %zu MiB, LLAMA_MMPROJ_VISIT_EXACT=%s: on the card %d, on the CPU %d, BLAS made %d times\n", size >> 20, exact,
            after.n_gpu - before.n_gpu, after.n_cpu - before.n_cpu, g_n_blas);
        expect((after.n_gpu > before.n_gpu) == on_card && (after.n_cpu > before.n_cpu) != on_card, "the room for the matrix products is not counted");
        expect((g_n_blas > 0) == (atoi(exact) == 1), "BLAS is made for the wrong switch");
        expect(projectors::nmse(ref, out) <= 1e-6, "the picture is encoded wrong");
    }
    expect(g_blas_first, "BLAS must be there before the room is reckoned");
    unsetenv("LLAMA_MMPROJ_VISIT_EXACT");
    g_says_pool = false;
    g_cap = SIZE_MAX;
}

static llama_model * g_borrows = nullptr; // the experts of inkling2_loop cannot be split

// a text model on the CPU: the projector must not go to the card either
static void test_cpu_only(const projector & p) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[] = { nullptr };
    mp.devices = devs;
    ggml_context_ptr stubs;
    gguf_context_ptr meta = make_gemma4_scaled_meta(stubs, false);
    llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_deterministic_tensor, nullptr, mp));
    llama_context_ptr ctx(llama_init_from_model(model.get(), chat_params(64)));
    GGML_ASSERT(ctx != nullptr);
    setenv("LLAMA_MMPROJ_VISIT", "1", 1);
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false; cp.print_timings = false; cp.n_threads = 2; cp.text_ctx = ctx.get();
    mtmd::context_ptr visit(mtmd_init_from_file(p.fname.c_str(), p.text.get(), cp));
    GGML_ASSERT(visit != nullptr);
    const auto out   = encode(p, visit.get(), 224, 224);
    const auto stats = mtmd_get_visit_stats(visit.get());
    printf("text model on the CPU: pictures on the card %d\n", stats.n_gpu);
    expect(same(out, encode(p, p.cpu.get(), 224, 224)) && stats.n_gpu == 0 && stats.n_cpu == 0, "a text model on the CPU: the picture must stay there");
}

// the largest possible visit: 0xFF in every byte of the compute buffer. The bytes written, 0 = no visit
static size_t wipe(llama_context * ctx) {
    ggml_backend_sched_t parent = llama_compute_visit_begin(ctx, llama_compute_visit_device(ctx));
    GGML_ASSERT(parent != nullptr);
    std::vector<ggml_backend_t> bk = { ggml_backend_sched_get_backend(parent, 0), ggml_backend_sched_get_backend(parent, 1) };
    std::vector<ggml_backend_buffer_type_t> bt = { ggml_backend_sched_get_buffer_type(parent, bk[0]), ggml_backend_sched_get_buffer_type(parent, bk[1]) };
    const size_t size = ggml_backend_sched_get_compute_buffer_size(parent, bk[0]);
    size_t res = 0;
    if (size > 0) {
        ggml_backend_sched_ptr child(ggml_backend_sched_new_child(parent, bk.data(), bt.data(), 2, 64, false, false));
        ggml_context_ptr c(ggml_init({ 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
        ggml_tensor * a = ggml_new_tensor_1d(c.get(), GGML_TYPE_I8, size);
        ggml_set_input(a);
        ggml_tensor * b = ggml_view_1d(c.get(), a, 1, 0);
        ggml_cgraph * gf = ggml_new_graph(c.get());
        ggml_build_forward_expand(gf, b);
        ggml_backend_sched_set_tensor_backend(child.get(), a, bk[0]);
        ggml_backend_sched_set_tensor_backend(child.get(), b, bk[0]);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(child.get(), gf));
        GGML_ASSERT(ggml_backend_sched_get_compute_buffer_size(parent, bk[0]) == size);
        ggml_backend_tensor_memset(a, 0xFF, 0, size);
        res = size;
    }
    llama_compute_visit_end(ctx);
    return res;
}

struct chat_arm {
    const char * name;
    bool   pictures;
    size_t cache;
    const char * lend; // LLAMA_KV_LEND
    int    draft;      // 1: a draft context with buffers of its own, 2: in the ones of the target
    bool   full;       // no free memory
    uint32_t n_ubatch = 64; // 16: the pictures need more than the buffers of the text model
};

struct chat_out {
    std::vector<float> logits;
    int    n_pics = 0, n_right = 0, n_wipe = 0;
    size_t n_grow = 0, n_lent = 0, n_borrow = 0;
    mtmd_visit_stats stats;
};

static chat_out chat(llama_model * model, const chat_arm & arm, const projector & p) {
    setenv("LLAMA_MMPROJ_VISIT_FREE_MIB", "0", 1);
    setenv("LLAMA_SHARE_COMPUTE_BUFFERS", arm.draft == 2 ? "1" : "0", 1);
    arm.lend ? setenv("LLAMA_KV_LEND", arm.lend, 1) : unsetenv("LLAMA_KV_LEND");
    arm.lend ? setenv("LLAMA_KV_LEND_KEEP", "1", 1) : unsetenv("LLAMA_KV_LEND_KEEP");
    chat_out res;
    g_cap = SIZE_MAX;
    g_log.clear();
    llama_context_params cp = chat_params(arm.n_ubatch);
    cp.moe_cache_size = arm.cache;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    cp.moe_cache_size = 0;
    cp.ctx_other = ctx.get();
    llama_context_ptr draft(arm.draft ? llama_init_from_model(model, cp) : nullptr);
    GGML_ASSERT(ctx && (draft != nullptr) == (arm.draft != 0));
    res.n_borrow = llama_get_moe_cache_borrow_size(ctx.get(), g_mock_dev);
    GGML_ASSERT(llama_set_logits_topk(ctx.get(), 8)); // LLAMA_LOGITS_TOPK=1: the rows stay on the card until they are read
    mtmd::context_ptr visit = p.load(false, ctx.get(), true);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const std::vector<std::pair<int, int>> sizes = { { 64, 64 }, { 224, 224 } };
    std::vector<std::vector<float>> right;
    for (const auto & [nx, ny] : sizes) {
        right.push_back(encode(p, p.card.get(), nx, ny));
    }

    std::mt19937 gen(7);
    llama_batch batch = llama_batch_init(cp.n_batch, 0, 1);
    int pos = 0;
    // one row at the end, read after the picture that follows
    const auto queue = [&](llama_context * c, int n, int at) {
        std::mt19937 g(at);
        batch.n_tokens = 0;
        for (int i = 0; i < n; ++i) {
            batch_add(batch, (llama_token) (((at/200)*23 + g() % 14) % std::min(n_vocab, 128)), at + i);
            batch.logits[i] = i == n - 1;
        }
        GGML_ASSERT(llama_decode(c, batch) == 0);
    };
    const auto read = [&](llama_context * c) {
        const float * l = llama_get_logits_ith(c, -1);
        res.logits.insert(res.logits.end(), l, l + n_vocab);
    };
    decode(ctx.get(), batch, gen, 150, pos, res.logits);
    if (draft) {
        for (int at = 0; at < pos; at += 75) {
            queue(draft.get(), 75, at);
        }
    }
    if (arm.full) {
        g_cap = g_used;
    }
    for (int turn = 0; turn < 8; ++turn) {
        const int n = turn % 2 == 0 ? 60 + turn*5 : 1;
        queue(ctx.get(), n, pos);
        if (draft) {
            queue(draft.get(), n, pos);
        }
        pos += n;
        const bool wipes = arm.pictures && turn % 4 >= 2; // the other turns: nothing between the decode and the picture
        if (wipes) {
            res.n_wipe += wipe(ctx.get()) > 0;
        }
        if (arm.pictures) {
            const size_t used = g_used;
            const auto & [nx, ny] = sizes[(turn/2) % sizes.size()];
            const auto out = encode(p, visit.get(), nx, ny);
            res.n_pics++;
            res.n_lent += g_used < used;
            res.n_right += projectors::nmse(right[(turn/2) % sizes.size()], out) <= 1e-8;
            // an idle draft context can lend its buffers, it takes them back with its next batch
            expect(draft ? g_used <= used : g_used == used, "a visit changes the memory in use on the card");
        }
        read(ctx.get());
        if (draft) {
            read(draft.get());
        }
        for (int i = 0; i < 10; ++i) {
            decode(ctx.get(), batch, gen, i % 5 == 4 ? 3 : 1, pos, res.logits);
            if (wipes) {
                res.n_wipe += wipe(ctx.get()) > 0;
            }
        }
        if (draft) {
            int at = pos - 14; // i % 5 == 4 twice: 8 + 2*3 tokens
            queue(draft.get(), 14, at);
            read(draft.get());
        }
    }
    llama_batch_free(batch);
    res.stats  = mtmd_get_visit_stats(visit.get());
    res.n_grow = count(g_log, "KV lend: growth ") - count(g_log, "KV lend: growth failed");
    g_cap = SIZE_MAX;
    return res;
}

static void test_chat(const char * name, llama_model * model, size_t cache, lookup_mode lookup, const projector & p) {
    static const char * modes[] = { "lookups on the host", "lookups within the graph", "lookup op" };
    g_lookup = lookup;
    setenv("LLAMA_MOE_CACHE_DEVICE", lookup == LOOKUP_DEVICE ? "1" : "0", 1);
    printf("%s, %s, cache %.2f MiB\n", name, modes[lookup], cache/1048576.0);
    const chat_arm arms[] = {
        { "no pictures",                             false, cache, nullptr, 0, false },
        { "pictures",                                true,  cache, nullptr, 0, false },
        { "pictures, full card",                     true,  cache, nullptr, 0, true  },
        { "pictures, lent KV",                       true,  cache, "256",   0, false },
        { "pictures, draft",                         true,  cache, nullptr, 1, false },
        { "pictures, draft, full card",              true,  cache, nullptr, 1, true  },
        { "pictures, draft in the same buffers",     true,  cache, nullptr, 2, false },
        { "pictures, draft, lent KV",                true,  cache, "256",   1, false },
        { "larger pictures",                         true,  cache, nullptr, 0, false, 16 },
        { "larger pictures, full card",              true,  cache, nullptr, 0, true,  16 },
        { "larger pictures, draft",                  true,  cache, nullptr, 1, false, 16 },
        { "larger pictures, draft, full card",       true,  cache, nullptr, 1, true,  16 },
        { "larger pictures, draft in the same buf.", true,  cache, nullptr, 2, false, 16 },
        { "larger pictures, draft, lent KV",         true,  cache, "256",   1, false, 16 },
        { "experts in the buffer, pictures",         true,  cache/4, nullptr, 0, false, 192 },
    };
    std::map<std::pair<uint32_t, bool>, std::vector<float>> refs; // without a cache and pictures
    for (const chat_arm & arm : arms) {
        const chat_out o = chat(model, arm, p);
        auto & r = refs[{ arm.n_ubatch, arm.draft != 0 }];
        if (r.empty()) {
            r = chat(model, { "", false, 0, nullptr, arm.draft != 0, false, arm.n_ubatch }, p).logits;
        }
        const size_t n = o.logits.size() == r.size() ? n_diff(o.logits, r) : SIZE_MAX;
        printf("  %-41s %zu of %zu logits differ, pictures on the card %d, on the CPU %d, right %d of %d, %.2f MiB more than the text model, wiped %d times, lent by the draft %zu, growths of the KV %zu, experts in the buffer %.2f MiB\n",
            arm.name, n, r.size(), o.stats.n_gpu, o.stats.n_cpu, o.n_right, o.n_pics, o.stats.n_more/1048576.0, o.n_wipe, o.n_lent, o.n_grow, o.n_borrow/1048576.0);
        expect(n == 0, "the logits differ");
        expect(o.n_right == o.n_pics, "a picture is encoded wrong");
        expect(!arm.pictures || o.n_wipe > 40, "the compute buffer is not overwritten");
        expect(o.stats.n_gpu + o.stats.n_cpu == o.n_pics, "a picture is not counted");
        expect(arm.full || o.stats.n_cpu == 0, "with free memory every picture is encoded on the card");
        expect(!arm.lend || o.n_grow > 0, "the KV must grow in this arm");
        expect(arm.n_ubatch != 192 || o.n_borrow > 0 || model != g_borrows, "no experts in the buffer of the text model in this arm");
        expect(!arm.pictures || o.stats.n_gpu == 0 || (o.stats.n_more > 0) == (arm.n_ubatch == 16), "the arm tests the wrong size of pictures");
        expect(!arm.full || arm.n_ubatch != 16 || (arm.draft ? o.n_lent > 0 : o.stats.n_gpu == 0), "a full card: an idle draft context lends its buffers, without one the CPU encodes");
    }
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("LLAMA_LOGITS_TOPK", "1", 1);
    g_mutate = getenv("MUTATE") ? atoi(getenv("MUTATE")) : 0;
    ggml_backend_load_all();
    llama_backend_init();
    init_mock_gpu();
    g_mock_buf_iface.free_buffer         = leaky_free_buffer;
    g_mock_dev_buft.iface.alloc_buffer   = peak_alloc;
    g_mock_device_obj.iface.get_memory   = dev_memory;
    g_mock_device_obj.iface.supports_op  = dev_supports_op;
    g_mock_device_obj.iface.init_backend = visit_init_backend;
    g_mock_reg.iface.get_proc_address    = visit_get_proc;
    g_regions = MOCK_REGIONS_ALL;
    const auto log = [](ggml_log_level level, const char * text, void *) {
        g_log += text;
        if (getenv("LLAMA_TEST_VERBOSE") || (level >= GGML_LOG_LEVEL_ERROR && !strstr(text, "failed to allocate"))) {
            fputs(text, stderr);
        }
    };
    llama_log_set(log, nullptr);
    mtmd_log_set(log, nullptr);
    projectors::init_normal_pool(1234);

    ggml_backend_dev_t devs[] = { g_mock_dev, nullptr };
    const llama_model_tensor_buft_override overrides[] = {
        { "blk\\.[0-9]+\\.ffn_(up|down|gate|gate_up)_exps\\.weight", &g_mock_host_buft },
        { nullptr, nullptr },
    };
    llama_model_params mp = llama_model_default_params();
    mp.devices = devs;
    mp.tensor_buft_overrides = overrides;
    mp.n_gpu_layers = 99;
    const size_t cache = 80*(64*192 + 96*64)*sizeof(float);

    ggml_context_ptr stubs, stubs_loop;
    gguf_context_ptr meta      = make_gemma4_scaled_meta(stubs, false);
    gguf_context_ptr meta_loop = make_inkling2_loop_scaled_meta(stubs_loop);
    llama_model_ptr model     (llama_model_init_from_user(meta.get(),      fill_deterministic_tensor, nullptr, mp));
    llama_model_ptr model_loop(llama_model_init_from_user(meta_loop.get(), fill_deterministic_tensor, nullptr, mp));
    GGML_ASSERT(model && model_loop);

    projector qwen(PROJECTOR_TYPE_QWEN3VL);
    test_encode(qwen, "qwen3vl", model.get());
    test_encode(projector(PROJECTOR_TYPE_GEMMA4V),  "gemma4v",  model.get());
    test_encode(projector(PROJECTOR_TYPE_INTERNVL), "internvl", model.get());

    test_pool(qwen, model.get());
    test_cpu_only(qwen);
    g_borrows = model.get();
    for (const lookup_mode m : { LOOKUP_HOST, LOOKUP_IN_GRAPH, LOOKUP_DEVICE }) {
        test_chat("gemma4", model.get(), cache, m, qwen);
    }
    test_chat("inkling2_loop", model_loop.get(), cache, LOOKUP_HOST, qwen);

    printf(g_fail == 0 ? "OK\n" : "FAIL: %d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
#endif
