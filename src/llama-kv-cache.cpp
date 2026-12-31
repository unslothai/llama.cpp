// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "llama-kv-cache.h"

#include "llama-helper-threads.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"
#include "llama-ext.h"

#include <algorithm>
#include <thread>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

static thread_local int  llama_kv_cache_global_rows_depth      = 0;
static thread_local bool llama_kv_cache_global_rows_kvu        = false;
static thread_local bool llama_kv_cache_global_rows_per_stream = false;

llama_kv_cache_global_rows_scope::llama_kv_cache_global_rows_scope(bool kv_unified_requested, bool per_stream_ok) {
    llama_kv_cache_global_rows_depth++;
    llama_kv_cache_global_rows_kvu        = kv_unified_requested;
    llama_kv_cache_global_rows_per_stream = per_stream_ok;
}

llama_kv_cache_global_rows_scope::~llama_kv_cache_global_rows_scope() {
    llama_kv_cache_global_rows_depth--;
    llama_kv_cache_global_rows_kvu        = false;
    llama_kv_cache_global_rows_per_stream = false;
}

// what a user can change when one write over all streams of a layer is too large for the device: these caches keep a
// stream per sequence whatever --kv-unified says, so only the number of slots and the context size help
static const char * llama_kv_merged_write_hint(bool kv_unified_requested, uint32_t n_stream) {
    if (n_stream <= 1) {
        return "use a smaller context";
    }
    return kv_unified_requested ? "this cache type does not honor --kv-unified yet, use fewer --parallel slots or a smaller context"
                                : "use fewer --parallel slots or a smaller context";
}

// whether dev can run one SET_ROWS into a [n_embd, n_rows] cache tensor of type, as cpy_k/cpy_v do with global row ids
static bool llama_kv_merged_write_supported(ggml_backend_dev_t dev, ggml_type type, int64_t n_embd, int64_t n_rows) {
    ggml_init_params params = {
        /*.mem_size   =*/ 4*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx { ggml_init(params) };
    ggml_tensor * dst  = ggml_new_tensor_2d(ctx.get(), type, n_embd, n_rows);
    ggml_tensor * rows = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, 1);
    ggml_tensor * ids  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, 1);
    return ggml_backend_dev_supports_op(dev, ggml_set_rows(ctx.get(), dst, rows, ids));
}

bool llama_kv_cache_writes_per_stream(ggml_backend_dev_t dev, ggml_type type, int64_t n_embd, int64_t kv_size, uint32_t n_stream) {
    if (n_stream <= 1) {
        return false;
    }
    if (const char * env = getenv("LLAMA_KV_SET_ROWS_PER_STREAM")) {
        return atoi(env) != 0;
    }
    if (ggml_row_size(type, n_embd)*kv_size*n_stream > UINT32_MAX) {
        return true;
    }
    return dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU &&
        !llama_kv_merged_write_supported(dev, type, n_embd, kv_size*n_stream) && llama_kv_merged_write_supported(dev, type, n_embd, kv_size);
}

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

//
// resident KV window
//

static thread_local const llama_kv_resident_params * g_kv_resident = nullptr;

llama_kv_resident_scope::llama_kv_resident_scope(const llama_kv_resident_params * params) {
    g_kv_resident = params;
}

llama_kv_resident_scope::~llama_kv_resident_scope() {
    g_kv_resident = nullptr;
}

typedef ggml_backend_buffer_type_t (*llama_kv_resident_buft_fn)(ggml_backend_dev_t, size_t);

llama_kv_cache::kv_resident_state::~kv_resident_state() {
    if (buf && stats) {
        uint64_t st[5];
        stats(buf, st);
        LLAMA_LOG_INFO("llama_kv_cache: resident KV window: %llu of %llu pages in device memory, %llu pages moved in and %llu out in %llu moves\n",
                (unsigned long long) st[0], (unsigned long long) st[1], (unsigned long long) st[2], (unsigned long long) st[3], (unsigned long long) st[4]);
    }
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

// Masked KV cells still go through the attention math: a cell freed by seq_rm stays inside the padded KV window of
// later ubatches, and in a unified cache the cells of every other sequence do too. The mask removes them only while
// they hold finite values (NaN + -INF = NaN, 0*NaN = NaN), so one non-finite K/V row written by a broken request would
// poison every later request that reads the window, until the cell is overwritten. Quantized caches already store such
// rows as finite values; clamp the rows written into a float cache to its finite range (NaN maps to a range end).
//
// The clamp is an in-place CLAMP between the K/V row and its SET_ROWS. CUDA, ROCm and MUSA fold it into the cache write
// (SET_ROWS, or the fused ROPE -> SET_ROWS), so it costs no kernel there; on the other backends it would be a separate op
// that also breaks their ROPE -> SET_ROWS fusion, so by default the graph is left as it was.
// LLAMA_KV_FINITE=1 clamps on every backend, LLAMA_KV_FINITE=0 on none.
static bool llama_kv_cache_folds_clamp(const ggml_tensor * cache) {
    if (cache->buffer == nullptr || ggml_backend_buffer_is_host(cache->buffer)) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(cache->buffer));
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return false;
    }
    const char * name = ggml_backend_reg_name(reg);
    return strcmp(name, "CUDA") == 0 || strcmp(name, "ROCm") == 0 || strcmp(name, "MUSA") == 0;
}

static ggml_tensor * llama_kv_cache_finite(ggml_context * ctx, ggml_tensor * cur, const ggml_tensor * cache) {
    static const int mode = [] {
        const char * e = getenv("LLAMA_KV_FINITE");
        return e == nullptr ? -1 : (atoi(e) != 0 ? 1 : 0);
    }();
    if (mode == 0 || (mode < 0 && !llama_kv_cache_folds_clamp(cache))) {
        return cur;
    }
    float lim;
    switch (cache->type) {
        case GGML_TYPE_F16:  lim = 65504.0f;        break;
        case GGML_TYPE_BF16: lim = 3.38953139e38f;  break;
        case GGML_TYPE_F32:  lim = std::numeric_limits<float>::max(); break;
        default: return cur;
    }
    if (cur->type != GGML_TYPE_F32) {
        return cur;
    }
    return ggml_clamp(ctx, cur, -lim, lim);
}

//
// llama_kv_cache
//

static bool mtp_verify_kv_requested() {
    static const bool v = [] {
        const char * s = getenv("LLAMA_MTP_VERIFY_KV");
        return s && strcmp(s, "1") == 0;
    }();
    return v;
}

static std::atomic<bool> mtp_verify_kv_allowed{true};

bool llama_mtp_verify_kv_requested() {
    return mtp_verify_kv_requested();
}

void llama_mtp_verify_kv_allow(bool allow) {
    mtp_verify_kv_allowed.store(allow);
}

bool llama_mtp_verify_kv_enabled() {
    return mtp_verify_kv_requested() && mtp_verify_kv_allowed.load();
}

// see llama-kv-cache.h
thread_local uint32_t llama_kv_cache_restore_need = 0;

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
               const char * name_tag,
                     bool   is_indexer,
               const char * mmap_dir,
    const layer_filter_cb & filter_mmap) :
    model(model), hparams(hparams), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_swa(n_swa), is_indexer(is_indexer),
    attn_rot_bufs(no_alloc), swa_type(swa_type), ctxs_bufs(no_alloc),
    other(static_cast<llama_kv_cache *>(mem_other)),
    v_cells_impl(other ? other->v_cells_impl : std::make_shared<llama_kv_cells_vec>()),
    v_cells(*v_cells_impl) {

    // shared cells view the source cache's K/V tensors, so the cell count
    // follows the source allocation: a fitted target can be smaller than the
    // draft default and oversized views would overflow the source tensors
    if (other) {
        const uint32_t size_other = other->get_size();
        if (kv_size != size_other) {
            LLAMA_LOG_WARN("%s: kv_size = %u overridden to %u to match the shared source cache\n", __func__, kv_size, size_other);
            kv_size = size_other;
        }
    }

    // KV window: a cache without a window is made in the better type, so that no recent token is read in the smaller one
    if (const llama_kv_hot_params * req = llama_kv_hot_scope::request(); req && !other) {
        hot_id = llama_kv_hot_scope::next_id();
        hot_why = is_indexer || hparams.n_embd_head_k_full != model.hparams.n_embd_head_k_full ? "it holds the keys of an indexer" :
            v_trans ? "it needs flash attention" :
            swa_type != LLAMA_SWA_TYPE_NONE ? "it is a sliding window already" :
            llama_kv_cache_global_rows_depth > 0 ? "the model writes it with its own row ids" :
            hot_id < 32 && (req->skip >> hot_id) & 1 ? "the model or the device cannot read two types" :
            std::max(ggml_row_size(type_k, 1024), ggml_row_size(type_v, 1024)) > ggml_row_size(req->type, 1024) ? "its type is larger than the type of the window" :
            !llama_kv_hot::saves(*req, kv_size, n_stream, type_k, type_v) ? "a window would not save memory" : nullptr;
        if (hot_why) {
            for (ggml_type * t : { &type_k, &type_v }) {
                if (!v_trans && ggml_row_size(*t, 1024) < ggml_row_size(req->type, 1024)) {
                    *t = req->type;
                }
            }
            LLAMA_LOG_INFO("%s: KV window: this cache of %u cells is all in %s, %s\n", __func__, kv_size, ggml_type_name(type_k), hot_why);
        }
    }

    const uint32_t n_layer = hparams.n_layer_all;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size);
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    // keep the K/V of the sparse attention layers in a file in mmap_dir, mapped to host memory
    // a no-alloc load picks the same layers, so --fit sees them in host memory and reserves the same graphs
    const char * file_dir = (other || mmap_dir == nullptr || mmap_dir[0] == '\0') ? nullptr : mmap_dir;
    ggml_context_ptr ctx_file;

    // resident KV window: the K/V of the requested layers share one buffer whose pages are in device or host memory
    const llama_kv_resident_params * kvres_req = g_kv_resident;
    if (kvres_req && file_dir) {
        if (kvres_req->n_cells > 0 && !is_indexer) {
            LLAMA_LOG_WARN("%s: resident KV window off: the K/V are kept in a file (--kv-offload-dir)\n", __func__);
        }
        kvres_req = nullptr;
    }
    auto kvres_layer = [&](uint32_t il) {
        return kvres_req && hparams.has_kv(il) && (!filter || filter(il)) && kvres_req->layer && kvres_req->layer((int32_t) il);
    };
    // only the model's own attention cache: the indexer cache of llama_memory_hybrid_idx has its own hparams copy, and its
    // pooled keys are scored for every block on every token
    if (kvres_req && kvres_req->n_cells > 0 && !is_indexer && !other && offload && &hparams == &model.hparams) {
        const char * why = nullptr;
        ggml_backend_dev_t dev = nullptr;
        size_t page = 0;
        llama_kv_resident_buft_fn get_buft = nullptr;
        // the window pays off only where attention reads just the selected rows: the CUDA sparse gather reads f16 directly
        // and converts only the selected q8_0 / q4_0 rows, while other types (and q4_0 with the rows converter turned off)
        // convert the whole cache every token, and the row lists index a single stream, so separate per-sequence streams
        // would be converted whole as well
        auto sparse_type = [](ggml_type t) {
            if (t == GGML_TYPE_Q4_0) {
                const char * env = getenv("GGML_CUDA_FATTN_SPARSE_QKV");
                return env == nullptr || atoi(env) != 0;
            }
            return t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0;
        };
        if (!sparse_type(type_k) || !sparse_type(type_v)) {
            why = "the K/V type has no selected-rows attention path (f16, q8_0 and q4_0 do)";
        } else if (n_stream > 1) {
            why = "each sequence has its own KV stream and attention would read all of it (--kv-unified keeps one stream)";
        }
        for (uint32_t il = 0; il < n_layer && !why; il++) {
            if (!kvres_layer(il)) {
                continue;
            }
            if (share && share(il) >= 0) {
                why = "shared layers";
            } else if (dev && model.dev_layer(il) != dev) {
                why = "the layers are on more than one device";
            }
            dev = model.dev_layer(il);
        }
        if (!why && !dev) {
            why = "no layer qualifies";
        }
        if (!why) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            get_buft = reg ? (llama_kv_resident_buft_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_kv_resident_buffer_type") : nullptr;
            ggml_backend_buffer_type_t probe = get_buft ? get_buft(dev, 0) : nullptr;
            if (!probe) {
                why = "the device cannot map host memory into its address space";
            } else {
                page = ggml_backend_buft_get_alignment(probe);
                kvres.set_hot = (int (*)(ggml_backend_buffer_t, const int32_t *, int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_kv_resident_set_hot");
                kvres.stats   = (void (*)(ggml_backend_buffer_t, uint64_t *))           ggml_backend_reg_get_proc_address(reg, "ggml_backend_kv_resident_stats");
                if (!kvres.set_hot || page == 0) {
                    why = "the backend has no page control";
                }
            }
        }
        if (!why) {
            // a unified stream holds every sequence, so it keeps n_cells per sequence
            const uint64_t n_recent = (uint64_t) kvres_req->n_cells * (n_stream == 1 ? n_seq_max : 1);
            size_t total = 0;
            size_t dev_bytes = 0;
            uint32_t sink_cells = UINT32_MAX;
            for (uint32_t il = 0; il < n_layer; il++) {
                if (!kvres_layer(il)) {
                    continue;
                }
                const size_t rows[2] = {
                    ggml_row_size(type_k, hparams.n_embd_k_gqa(il)),
                    is_mla ? 0 : ggml_row_size(type_v, !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max()),
                };
                for (const size_t row : rows) {
                    if (row == 0) {
                        continue;
                    }
                    total     += GGML_PAD(row*kv_size*n_stream, page);
                    // recent cells: their pages plus one for the straddle; the sink: the first page of each stream, two for a straddle
                    dev_bytes += n_stream*page*((n_recent*row + page - 1)/page + 1 + (n_stream > 1 ? 2 : 1));
                    sink_cells = std::min<uint32_t>(sink_cells, (uint32_t) std::max<size_t>(1, page/row));
                }
            }
            const char * env_sink = getenv("LLAMA_KV_RESIDENT_SINK");
            if (env_sink && atoi(env_sink) == 0) {
                sink_cells = 0;
            }
            if (dev_bytes >= total - total/8) {
                why = "the context fits the window";
            } else {
                kvres.buft       = get_buft(dev, dev_bytes);
                kvres.page       = page;
                kvres.dev_bytes  = dev_bytes;
                kvres.n_dev      = dev_bytes/page;
                kvres.n_cells    = (uint32_t) n_recent;
                kvres.sink_cells = sink_cells;
                if (!kvres.buft) {
                    why = "no buffer type";
                } else {
                    LLAMA_LOG_INFO("%s: resident KV window: %u cells per sequence (+ %u sink cells) of %u in %s, %.2f of %.2f MiB in device memory, the rest in pinned host memory\n",
                            __func__, kvres_req->n_cells, sink_cells, kv_size, ggml_backend_dev_name(dev), dev_bytes/1024.0/1024.0, total/1024.0/1024.0);
                }
            }
        }
        if (why) {
            LLAMA_LOG_WARN("%s: resident KV window off: %s, the whole cache stays in device memory\n", __func__, why);
            kvres = {};
        }
    }

    // MTP verify K/V placement (see the device choice below): dense Qwen3.8-27B geometry with its MTP block
    // loaded, Q8_0 K/V, one sequence, one CUDA device. The moved banks are sized from the context: at most
    // 3, within the memory of 3 banks at 32K cells (3 up to 32K, 1 at 64K and 96K, none above 96K).
    uint32_t mtp_kv_max = 0;
    uint32_t n_mtp_kv   = 0;
    if (offload && llama_mtp_verify_kv_enabled() && !other && !v_trans && !is_mla && !is_indexer && n_seq_max == 1 &&
            type_k == GGML_TYPE_Q8_0 && type_v == GGML_TYPE_Q8_0 && model.arch == LLM_ARCH_QWEN35 &&
            hparams.n_layer_all == 65 && hparams.n_layer_nextn == 1 && hparams.n_embd == 5120 &&
            model.layers.size() == 65 && model.layers.back().nextn.eh_proj && model.n_devices() == 1) {
        auto * gpu = model.dev_output();
        ggml_backend_reg_t reg = gpu ? ggml_backend_dev_backend_reg(gpu) : nullptr;
        if (gpu && reg && ggml_backend_dev_type(gpu) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 && ggml_backend_reg_dev_count(reg) == 1) {
            const size_t bank   = 2 * ggml_row_size(GGML_TYPE_Q8_0, 4 * 256) * (size_t) kv_size;
            const size_t budget = 3 * 2 * ggml_row_size(GGML_TYPE_Q8_0, 4 * 256) * (size_t) 32768;
            mtp_kv_max = (uint32_t) std::min<size_t>(3, budget / std::max<size_t>(1, bank));
        }
    }

    for (uint32_t il = 0; il < n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (share && other) {
            const int32_t il_share = share(il);

            if (il_share >= 0) {
                const auto & layer_share = other->layers[other->map_layer_ids[il_share]];

                LLAMA_LOG_WARN("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", __func__, il, il_share,
                        layer_share.k->data, layer_share.v->data);

                map_layer_ids[il] = layers.size();

                layers.push_back(layer_share);
                layers.back().il = il;

                continue;
            }
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (!is_mla) {
            if (n_embd_head_v_all == 0) {
                n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
            } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
                n_embd_head_v_all = -1;
            }
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa =            hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(il);
            // One MTP proposal gives the target two queries. With 24 heads CUDA takes the Q rotation and
            // attention even when the layer weights are on the CPU, so a CPU-homed K/V history is uploaded
            // on every verify pass. Opt-in (LLAMA_MTP_VERIFY_KV=1): place the first K/V banks of CPU layers
            // with the output GPU instead. The same choice is made in the --fit dry runs, which also turn it
            // off (llama_mtp_verify_kv_allow) when it would cost a target layer.
            if (n_mtp_kv < mtp_kv_max && il < 64 && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU &&
                    hparams.n_head(il) == 24 && hparams.n_head_kv(il) == 4 &&
                    hparams.n_embd_head_k(il) == 256 && hparams.n_embd_head_v(il) == 256) {
                dev = model.dev_output();
                n_mtp_kv++;
                LLAMA_LOG_INFO("%s: MTP verify KV layer %u on %s\n", __func__, il, ggml_backend_dev_name(dev));
            }
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        if (kvres.buft && kvres_layer(il)) {
            buft = kvres.buft;
        }

        // with several streams a write without per-stream ids is one SET_ROWS over all streams of the layer; where the device cannot
        // run that (e.g. Vulkan above its storage buffer range) the scheduler would abort on the pre-allocated tensor. Then write
        // per stream if the writer can (any cache outside a llama_kv_cache_global_rows_scope, or one that allows it), else keep
        // the layer in system memory. LLAMA_KV_HOST_FALLBACK=0: keep it on the device
        ggml_backend_dev_t dev_kv = buft != ggml_backend_cpu_buffer_type() ? ggml_backend_buft_get_device(buft) : nullptr;
        const uint32_t n_embd_v_kv = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();
        auto write_supported = [&](int64_t n_rows) {
            return llama_kv_merged_write_supported(dev_kv, type_k, hparams.n_embd_k_gqa(il), n_rows) &&
                (is_mla || llama_kv_merged_write_supported(dev_kv, type_v, n_embd_v_kv, n_rows));
        };
        bool relocate = false;
        if (dev_kv != nullptr && !write_supported(int64_t(kv_size)*n_stream)) {
            // with one stream there is no smaller write to fall back to
            const bool per_stream_ok = n_stream > 1 && (llama_kv_cache_global_rows_depth == 0 || llama_kv_cache_global_rows_per_stream);
            if (per_stream_ok && write_supported(kv_size)) {
                merged_write_unsupported = true;
            } else {
                relocate = llama_kv_cache_global_rows_depth > 0;
            }
        }
        if (relocate) {
            static const bool host_fallback = [] {
                const char * env = getenv("LLAMA_KV_HOST_FALLBACK");
                return env == nullptr || atoi(env) != 0;
            }();
            const int64_t n_rows = int64_t(kv_size)*n_stream;
            if (host_fallback) {
                LLAMA_LOG_WARN("%s: layer %u K cache (%.2f MiB, %u streams) cannot be written on %s: one write covers the whole layer, "
                    "keeping this layer's cache in system memory (LLAMA_KV_HOST_FALLBACK=0 to keep it on the device); to keep it on the device, %s\n",
                    __func__, il, ggml_row_size(type_k, hparams.n_embd_k_gqa(il))*double(n_rows)/1024.0/1024.0, n_stream, dev_name,
                    llama_kv_merged_write_hint(llama_kv_cache_global_rows_kvu, n_stream));
                buft     = ggml_backend_cpu_buffer_type();
                dev_name = "CPU";
            }
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        const bool in_file = file_dir != nullptr && !is_indexer && name_tag[0] == '\0' &&
                             (filter_mmap == nullptr || filter_mmap(il));

        ggml_context * ctx = nullptr;
        if (in_file) {
            if (!ctx_file) {
                ggml_init_params params = {
                    /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                    /*.mem_buffer =*/ NULL,
                    /*.no_alloc   =*/ true,
                };
                ctx_file.reset(ggml_init(params));
            }
            ctx = ctx_file.get();
            kv_file_layers.insert(il);
        } else {
            ctx = ctx_for_buft(buft);
        }
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for kv cache");
        }

        const bool has_k = true;
        const bool has_v = !is_mla;

        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
        ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;

        has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
        has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag, il);

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        for (uint32_t s = 0; s < n_stream; ++s) {
            k_stream.push_back(has_k ? ggml_view_2d(ctx, k, n_embd_k_gqa, kv_size, k->nb[1], s*k->nb[2]) : nullptr);
            v_stream.push_back(has_v ? ggml_view_2d(ctx, v, n_embd_v_gqa, kv_size, v->nb[1], s*v->nb[2]) : nullptr);
        }

        map_layer_ids[il] = layers.size();

        layers.push_back({ il, k, v, model.layers[il].k_cache_s, model.layers[il].v_cache_s, k_stream, v_stream, });
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    if (n_stream > 1) {
        const char * env = getenv("LLAMA_KV_SET_ROWS_PER_STREAM");
        if (env) {
            set_rows_per_stream = atoi(env) != 0;
        } else {
            // a device that cannot write all streams of a layer at once (see the layer loop) needs per-stream writes too
            set_rows_per_stream = merged_write_unsupported;
            for (const auto & layer : layers) {
                if ((layer.k && ggml_nbytes(layer.k) > UINT32_MAX) || (layer.v && ggml_nbytes(layer.v) > UINT32_MAX)) {
                    set_rows_per_stream = true;
                    break;
                }
            }
        }
        if (set_rows_per_stream) {
            LLAMA_LOG_INFO("%s: writing the cache per stream (%u streams)\n", __func__, n_stream);
        }
    }

    if (ctx_file && no_alloc) {
        // no file: an empty buffer of the file's type, so the breakdown counts host memory and the graphs gather as in a real load
        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(nullptr, 0);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            t->buffer = buf;
        }
        ctxs_bufs.bufs.emplace_back(std::move(ctx_file), ggml_backend_buffer_ptr(buf));
    } else if (ctx_file) {
#if !defined(__linux__) && !defined(__APPLE__)
        throw std::runtime_error("kv_offload_dir is only supported on Linux and macOS");
#else
        const size_t page = 4096;

        size_t size = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            if (t->view_src == nullptr) {
                size += GGML_PAD(ggml_nbytes(t), page);
            }
        }

        std::string path = std::string(file_dir) + "/llama-kv-XXXXXX";
        kv_file = std::make_unique<kv_file_map>();
        kv_file->fd = mkstemp(path.data());
        if (kv_file->fd < 0) {
            throw std::runtime_error("kv_offload_dir: cannot create " + path);
        }
        unlink(path.c_str());

        // sparse file: reads as zeros, uses no disk space until written
        if (ftruncate(kv_file->fd, size) != 0) {
            throw std::runtime_error("kv_offload_dir: ftruncate failed");
        }
        kv_file->addr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, kv_file->fd, 0);
        if (kv_file->addr == MAP_FAILED) {
            kv_file->addr = nullptr;
            throw std::runtime_error("kv_offload_dir: mmap failed");
        }
        kv_file->size = size;

        // decode reads few rows per layer: no readahead
        madvise(kv_file->addr, size, MADV_RANDOM);

        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(kv_file->addr, size);

        size_t offs = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            if (t->view_src == nullptr) {
                ggml_backend_tensor_alloc(buf, t, (char *) kv_file->addr + offs);
                offs += GGML_PAD(ggml_nbytes(t), page);
            }
        }
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            if (t->view_src != nullptr) {
                ggml_backend_view_init(t);
            }
        }

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB (%zu layers, file-backed in %s)\n", __func__,
                "mmap", size/1024.0/1024.0, kv_file_layers.size(), file_dir);

        ctxs_bufs.bufs.emplace_back(std::move(ctx_file), ggml_backend_buffer_ptr(buf));
#endif
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");

        if (buft == kvres.buft && ggml_backend_buffer_get_base(buf) != nullptr) {
            kvres.buf = buf;
        }

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (kvres.buf) {
        const char * base = (const char *) ggml_backend_buffer_get_base(kvres.buf);
        for (const auto & layer : layers) {
            for (ggml_tensor * t : { layer.k, layer.v }) {
                if (!t || t->buffer != kvres.buf) {
                    continue;
                }
                for (uint32_t s = 0; s < n_stream; ++s) {
                    const size_t row = t->nb[1];
                    kvres.regions.push_back({ (size_t) ((const char *) t->data - base) + s*t->nb[2], row,
                            (uint32_t) (((size_t) kvres.n_cells*row + kvres.page - 1)/kvres.page + 1) });
                }
            }
        }
        const size_t n_pages = (ggml_backend_buffer_get_size(kvres.buf) + kvres.page - 1)/kvres.page;
        kvres.page_tick.assign(n_pages, 0);
        kvres.page_hot.assign(n_pages, 0);
    }

    {
        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
    }

    if (other) {
        hot = other->hot;
    } else {
        hot_init(kv_size, offload, no_alloc);
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        n_embd_head_k_all = other->n_embd_head_k_all;
        n_embd_head_v_all = other->n_embd_head_v_all;

        n_rot_k = other->n_rot_k;
        n_rot_v = other->n_rot_v;
    } else {
        // two knobs turn the same thing off: the environment variable, for the whole process, and
        //   the model setting, for the contexts of one model - see llama_model_set_attn_rot
        const char * env_rot_disable = getenv("LLAMA_ATTN_ROT_DISABLE");

        const bool attn_rot_disable = !model.attn_rot || (env_rot_disable != nullptr && atoi(env_rot_disable) != 0);
        if (attn_rot_disable) {
            LLAMA_LOG_INFO("%s: attention rotation force disabled (%s)\n", __func__,
                    model.attn_rot ? "LLAMA_ATTN_ROT_DISABLE" : "llama_model_set_attn_rot");
        }

        bool attn_rot_k =
            !attn_rot_disable &&
            n_embd_head_k_all > 0 &&
            ggml_is_quantized(type_k) &&
            hparams.n_embd_head_k() % 64 == 0;

        // always create Hadamard rotation tensors for lightning indexer keys
        if (model.lid_k_hdmd() && hparams.n_embd_head_k_full == hparams.indexer_head_size) {
            attn_rot_k = true;
        }

        const bool attn_rot_v =
            !attn_rot_disable &&
            n_embd_head_v_all > 0 &&
            ggml_is_quantized(type_v) &&
            hparams.n_embd_head_v() % 64 == 0;

        if (attn_rot_k) {
            n_rot_k = 64;

            // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
            while (n_embd_head_k_all % (2*n_rot_k) == 0) {
                n_rot_k *= 2;
            }
        }
        if (attn_rot_v) {
            n_rot_v = 64;
            // using smaller rotation matrices for V seems beneficial
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
            //while (hparams.n_embd_head_v() % (2*n_rot_v) == 0) {
            //    n_rot_v *= 2;
            //}
        }
    }

    LLAMA_LOG_INFO("%s: n_rot_k = %u, n_embd_head_k_all = %d\n", __func__, n_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: n_rot_v = %u, n_embd_head_k_all = %d\n", __func__, n_rot_v, n_embd_head_v_all);

    // pre-compute the haramard matrices and keep them in host memory
    if (n_rot_k || n_rot_v) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    init_rotation(name_tag);

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

void llama_kv_cache::init_rotation(const char * name_tag) {
    if (!(n_rot_k || n_rot_v) || layers.empty()) {
        return;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    for (auto & layer : layers) {
        for (bool is_k : { true, false }) {
            const uint32_t n_rot = is_k ? n_rot_k : n_rot_v;
            auto * cache = is_k ? layer.k : layer.v;
            if (!n_rot || !cache) {
                continue;
            }

            auto buft = ggml_backend_buffer_get_type(cache->buffer);
            if (layer_in_file(layer.il)) {
                // the rotation runs with q/k/v on the device, not with a file-backed cache
                buft = ggml_backend_dev_buffer_type(model.dev_layer(layer.il));
            }
            if (buft == kvres.buft) {
                // the matrices are small and read by every token, keep them out of the paged buffer
                buft = ggml_backend_dev_buffer_type(ggml_backend_buft_get_device(buft));
            }
            auto & ctx = ctx_map[buft];
            if (!ctx) {
                ggml_init_params params = { 2*layers.size()*ggml_tensor_overhead(), nullptr, true };
                ctx.reset(ggml_init(params));
                if (!ctx) {
                    throw std::runtime_error("failed to create ggml context for rotation matrices");
                }
            }

            auto * rot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_rot, n_rot);
            ggml_format_name(rot, "cache_%s%s_rot_l%d", name_tag, is_k ? "k" : "v", layer.il);
            (is_k ? layer.k_rot : layer.v_rot) = rot;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = attn_rot_bufs.emplace(std::move(ctx), buft, "rotation matrices");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        LLAMA_LOG_INFO("%s: %10s rotation buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (!attn_rot_bufs.no_alloc) {
        for (const auto & layer : layers) {
            for (auto * t : { layer.k_rot, layer.v_rot }) {
                if (t) {
                    ggml_backend_tensor_set(t, attn_rot_hadamard.at(t->ne[0]).data(), 0, ggml_nbytes(t));
                }
            }
        }
    }
}

void llama_kv_cache::clear(bool data) {
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
#if defined(__linux__) || defined(__APPLE__)
            if (kv_file && ggml_backend_buffer_get_base(buf.get()) == kv_file->addr) {
                // drop the pages: the file reads as zeros again and stays sparse, the mapping stays valid
                const bool ok = ftruncate(kv_file->fd, 0) == 0 && ftruncate(kv_file->fd, kv_file->size) == 0;
                GGML_ASSERT(ok && "kv_offload_dir: ftruncate failed");
                continue;
            }
#endif
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }

    if (hot && !other) {
        hot->clear();
    }
}

uint32_t llama_kv_cache::n_layers_in_file() const {
    return kv_file_layers.size();
}

// the file is a CPU_Mapped buffer, which a KV cache uses for nothing else
static ggml_backend_buffer_type_t kv_file_buft() {
    static ggml_backend_buffer_type_t buft = [] {
        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(nullptr, 0);
        ggml_backend_buffer_type_t res = ggml_backend_buffer_get_type(buf);
        ggml_backend_buffer_free(buf);
        return res;
    }();
    return buft;
}

bool llama_kv_cache::tensor_in_file(const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src ? t->view_src : t;
    return base->buffer != nullptr && ggml_backend_buffer_get_type(base->buffer) == kv_file_buft();
}

llama_kv_cache::kv_file_map::~kv_file_map() {
#if defined(__linux__) || defined(__APPLE__)
    if (addr) {
        munmap(addr, size);
    }
    if (fd >= 0) {
        close(fd);
    }
#endif
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        const uint32_t new_head = cells.seq_rm(seq_id, p0, p1);

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();

            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_wipe(llama_seq_id seq_id) {
    // a cache that shares the cells of another one has none of its own to give back, as in seq_rm()
    if (!other) {
        state_clear(seq_id);
    }
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }
}

bool llama_kv_cache::can_keep_batch() const {
    return n_stream == 1 && !hparams.use_alibi;
}

bool llama_kv_cache::seq_keep_batch(llama_seq_id seq_id, const int32_t * idxs, int32_t n_idxs) {
    if (other) {
        return true;
    }

    if (n_stream != 1 || last_cells.empty()) {
        return false;
    }

    auto & cells = v_cells[0];
    auto & head  = v_heads[0];

    for (const auto & [idx, cell] : last_cells) {
        if (std::find(idxs, idxs + n_idxs, idx) != idxs + n_idxs) {
            continue;
        }

        if (!cells.is_empty(cell) && cells.seq_has(cell, seq_id) && cells.seq_rm(cell, seq_id)) {
            // the next ubatch fills the holes first
            head = std::min(head, cell);
        }
    }

    last_cells.clear();

    // env LLAMA_TREE_CHECK=1: one cell per position is left, without gaps
    static const bool check = getenv("LLAMA_TREE_CHECK") && atoi(getenv("LLAMA_TREE_CHECK")) != 0;
    if (check) {
        std::vector<llama_pos> pos;
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.is_empty(i) && cells.seq_has(i, seq_id)) {
                pos.push_back(cells.pos_get(i));
            }
        }
        std::sort(pos.begin(), pos.end());
        GGML_ASSERT(std::adjacent_find(pos.begin(), pos.end()) == pos.end() && "a rejected tree node is still visible");
        // a sliding window cache may reuse old cells in any order
        const llama_pos p_min = n_swa == 0 ? pos.front() : std::max(pos.front(), pos.back() + 2 - (llama_pos) n_swa);
        GGML_ASSERT(pos.end() - std::lower_bound(pos.begin(), pos.end(), p_min) == pos.back() - p_min + 1 && "an accepted tree node is missing");
        static int n_ok = 0;
        if (++n_ok % 500 == 0) {
            LLAMA_LOG_WARN("%s: %d tree commits checked, %zu cells in positions [%d, %d]\n", __func__, n_ok, pos.size(), pos.front(), pos.back());
        }
    }

    return true;
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_min(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_max(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    auto ret = ctxs_bufs.memory_breakdown();

    // the resident KV window buffer holds only its device pages in device memory
    if (kvres.buft) {
        auto it = ret.find(kvres.buft);
        if (it != ret.end() && it->second > kvres.dev_bytes) {
            ret[ggml_backend_cpu_buffer_type()] += it->second - kvres.dev_bytes;
            it->second = kvres.dev_bytes;
        }
    }

    for (const auto & [buft, size] : attn_rot_bufs.memory_breakdown()) {
        ret[buft] += size;
    }

    // the host memory of a KV window is not known before it is used
    if (hot && !other) {
        for (const auto & [buft, size] : hot->bufs.memory_breakdown()) {
            ret[buft] += size;
        }
    }

    return ret;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

// [TAG_SWA_KEEP_DRAFT] a sequence with more rows in the batch than this is read as a prompt
// LLAMA_KV_SWA_KEEP_ROWS=0: every row moves the window for good, as before
static uint32_t swa_n_keep_rows() {
    static const uint32_t res = [] {
        const char * env = getenv("LLAMA_KV_SWA_KEEP_ROWS");
        return env == nullptr ? 128u : (uint32_t) std::max(0, atoi(env));
    }();

    return res;
}

uint32_t llama_kv_cache::split_again() {
    if (!swa_keep_failed) {
        return 0;
    }

    n_split_again++;
    // logged at powers of two
    if ((n_split_again & (n_split_again - 1)) == 0) {
        LLAMA_LOG_INFO("%s: batch split again with the drafts last, the window of a sequence would have lost cells (%u batches so far)\n",
                __func__, n_split_again);
    }

    return swa_n_keep_rows();
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    // [TAG_SWA_KEEP_DRAFT] a drafted row can be taken back after the batch, and the window of its sequence moves back with it. The cells
    // that only these rows pushed out of the window are needed again then, so a later ubatch of the batch must not take them, e.g. for
    // the prompt of another sequence. find_slot() measures the window of such a sequence from its first row in the batch
    // a sequence with more rows than this is read as a prompt, which is never taken back and may reuse its own cells
    const uint32_t n_keep_rows = swa_n_keep_rows();

    swa_keep_failed = false;

    std::unordered_map<llama_seq_id, std::pair<llama_pos, uint32_t>> rows; // first position and number of rows

    // a single ubatch is placed before any of its rows count, and a symmetric window has no drafts
    if (n_swa > 0 && (swa_type == LLAMA_SWA_TYPE_STANDARD || swa_type == LLAMA_SWA_TYPE_CHUNKED) && ubatches.size() > 1 && n_keep_rows > 0) {
        for (const auto & ubatch : ubatches) {
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
                    auto [it, is_new] = rows.try_emplace(ubatch.seq_id[i][s], ubatch.pos[i], 0);
                    it->second.first = std::min(it->second.first, ubatch.pos[i]);
                    it->second.second++;
                }
            }
        }
    }

    slot_info_vec_t res;

    // the cells can be missing when all windows are full. The caller can split the batch again then, see split_again(). Otherwise the
    // sequences with the most rows give up first, they are likely the end of a prompt
    for (uint32_t n_rows = n_keep_rows; ; n_rows /= 2) {
        swa_keep_pos.clear();

        for (const auto & [seq_id, r] : rows) {
            // the first row of a verified draft always stays
            if (r.second > 1 && r.second <= n_rows) {
                swa_keep_pos[seq_id] = r.first;
            }
        }

        res = prepare_impl(ubatches);

        if (!res.empty() || swa_keep_pos.empty()) {
            break;
        }

        swa_keep_failed = true;
    }

    swa_keep_pos.clear();

    return res;
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare_impl(const std::vector<llama_ubatch> & ubatches) {
    llama_kv_cache::slot_info_vec_t res;

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells> v_cells; // copy of the old cells, before placing the ubatch
    };

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    // [TAG_SWA_PURGE] with a sliding window, apply_ubatch() also purges cells outside the slot: the positions of a sequence below the
    // one it overwrites. A later ubatch moves the window on, so it can purge cells that an earlier ubatch of this batch still attends
    // to. The states above do not hold them, so they are recorded here and restored too; without them that earlier ubatch would run
    // with holes in its window. It takes a batch of several ubatches, and several sequences in one unified SWA cache or a window that
    // state_read() put back in another order than the ring had
    std::vector<size_t> swa_undo_n;  // number of purges before each ubatch

    // LLAMA_KV_SWA_RESTORE_PURGED=0 leaves the purged cells out, as before
    static const bool restore_purged = [] {
        const char * env = getenv("LLAMA_KV_SWA_RESTORE_PURGED");
        return env == nullptr || atoi(env) != 0;
    }();

    swa_undo.clear();
    // [TAG_KVU_RESIDENT] a SWA cache made for fewer windows than sequences runs out of cells, so a prepare is often retried with another split:
    // there the purges of a single ubatch count too
    swa_trial = (restore_purged && ubatches.size() > 1) || keep_purged_swa;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        const auto sinfo_new = find_slot(ubatch, false);
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {} };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }

        swa_undo_n.push_back(swa_undo.size());

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    swa_trial = false;

    GGML_ASSERT(!states.empty() || !success);

    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], it->v_cells[s]);
            head = it->v_heads_old[s];
        }

        // [TAG_SWA_PURGE] the last purge first: a cell of several sequences can be in more than one
        for (; swa_undo.size() > swa_undo_n.back(); swa_undo.pop_back()) {
            v_cells[swa_undo.back().strm].set(swa_undo.back().idxs, swa_undo.back().cells);
        }

        swa_undo_n.pop_back();
    }

    if (!success) {
        return {};
    }

    return res;
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];

                ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);

                if (layer.v_stream[ssrc]) {
                    ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
                }
            }
            if (hot) {
                hot->copy_stream(ssrc, sdst);
            }
        }
    }

    if (do_shift) {
        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE &&
                std::any_of(layers.begin(), layers.end(), [&](const auto & layer) {
                    return hparams.has_rope(layer.il);
                })) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;

            if (hot && !hot_shift_rest(lctx)) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated;
}

std::vector<uint32_t> llama_kv_cache::draft_window_levels(const llama_kv_cells & cells, const llama_ubatch & ubatch, uint32_t n_tokens) const {
    const uint32_t n_seq = std::min<uint32_t>(seq_to_stream.size(), LLAMA_MAX_SEQ);
    std::vector<uint32_t> n_cells[2]; // of the chats at work, of the idle ones
    std::vector<int>      idle(n_seq, 1);
    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
        idle[ubatch.seq_id_unq[s]] = 0;
    }
    uint32_t n_busy = 0;
    for (uint32_t s = 0; s < n_seq; ++s) {
        idle[s] = idle[s] && (s >= draft_used.size() || draft_clock - draft_used[s] > 64);
        if (const uint32_t n = cells.seq_n_cells(s)) {
            n_cells[idle[s]].push_back(n);
            n_busy += idle[s] ? 0 : n;
        }
    }

    // the same bound for all sequences of a kind; one with fewer cells keeps all of them and leaves its room to the others
    const auto bound = [](std::vector<uint32_t> & n, uint32_t & room) {
        std::sort(n.begin(), n.end());
        for (size_t i = 0; i < n.size(); ++i) {
            const uint32_t level = room / (uint32_t) (n.size() - i);
            if (n[i] > level) {
                room = 0;
                return level;
            }
            room -= n[i];
        }
        return UINT32_MAX;
    };

    // idle chats keep what the others leave, at least 1/16 of the cache each: their next message drafts from there
    const uint32_t size = cells.size();
    const uint32_t all  = size - std::min(size, n_tokens);
    uint32_t room = all - std::min(all, n_busy);
    const uint32_t level_idle = std::max(bound(n_cells[1], room), size/16);
    room = all;
    for (const uint32_t n : n_cells[1]) {
        room -= std::min({ room, n, level_idle });
    }
    const uint32_t level_busy = bound(n_cells[0], room);

    std::vector<uint32_t> res(n_seq);
    for (uint32_t s = 0; s < n_seq; ++s) {
        res[s] = idle[s] ? level_idle : level_busy;
    }
    return res;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    if (hot && !cont) {
        slot_info res_hot = hot_find_slot(ubatch);
        if (!res_hot.empty()) {
            return res_hot;
        }
        if (hot->params.n_full > hot->kv_size && !hot->share_blocks) {
            return {}; // KV lending: the cache grows first
        }
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            LLAMA_LOG_WARN("%s: KV window: no empty block of %d cells left, sequences share blocks now\n", __func__, GGML_FA_HOT_BLOCK);
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    // the next position of a sequence, which the window is measured from [TAG_SWA_KEEP_DRAFT]
    const auto swa_pos_next = [&](const llama_kv_cells & cells, llama_seq_id seq_id) {
        const llama_pos pos_next = cells.seq_pos_max(seq_id) + 1;
        if (swa_keep_pos.empty()) {
            return pos_next;
        }
        const auto it = swa_keep_pos.find(seq_id);
        return it == swa_keep_pos.end() ? pos_next : std::min(pos_next, it->second);
    };

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        // keep the cells of a chat together (see set_kv_range): it goes on right after its own last cell, a new one starts in the longest empty run
        if (kv_range_place && ubatch.n_seqs_unq == 1 && ubatch.n_seq_id[0] == 1) {
            uint32_t lo = 0;
            uint32_t hi = 0;
            if (cells.seq_cell_range(seq_id, -1, lo, hi)) {
                head_cur = hi;
            } else {
                // at a multiple of the padding: the tiles of the attention are then the ones the chat has alone in the cache
                const uint32_t start = cells.longest_empty(lo, hi);
                const uint32_t pad   = GGML_PAD(start, 256);
                head_cur = pad + n_tokens <= hi ? pad : start;
            }
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }

        // [TAG_DRAFT_WINDOW] positions [lo, hi) that each sequence gives up, only when the empty cells are too few for the ubatch
        std::vector<std::pair<llama_pos, llama_pos>> win_drop;
        std::vector<uint32_t> win_level;

        const auto win_set = [&]() {
            win_drop.assign(LLAMA_MAX_SEQ, { 0, 0 });
            for (uint32_t i = 0; i < win_level.size(); ++i) {
                if (cells.seq_n_cells(i) > win_level[i]) {
                    const uint32_t first = std::min(draft_first, win_level[i]/4);
                    win_drop[i] = { (llama_pos) first, cells.seq_pos_max(i) + 1 - (llama_pos) (win_level[i] - first) };
                }
            }
        };

        if (draft_window && cells.get_used() + n_tokens > cells.size()) {
            win_level = draft_window_levels(cells, ubatch, n_tokens);
            win_set();
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > cells.size()) {
                n_tested += cells.size() - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                //  - the cell is shared by several sequences (e.g. after llama_memory_seq_cp in a unified cache):
                //    - mask SWA, the cell must be masked for all of its sequences
                bool can_use = cells.is_empty(idx);

                if (!can_use && !win_drop.empty()) {
                    // [TAG_DRAFT_WINDOW] all sequences of the cell must give it up
                    const llama_pos pos_cell = cells.pos_get(idx);
                    const auto &    seq_set  = cells.seq_get_all(idx);

                    can_use = true;
                    for (uint32_t i = 0; i < LLAMA_MAX_SEQ && can_use; ++i) {
                        can_use = !seq_set.test(i) || (pos_cell >= win_drop[i].first && pos_cell < win_drop[i].second);
                    }
                } else if (!can_use && !swa_full && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, swa_pos_next(cells, seq_id_cell))) {
                            can_use = true;
                        }
                    }
                } else if (!can_use && !swa_full && n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE) {
                    const llama_pos pos_cell = cells.pos_get(idx);
                    const auto &    seq_set  = cells.seq_get_all(idx);

                    // SWA mask
                    can_use = true;

                    for (uint32_t seq_id_cell = 0; seq_id_cell < LLAMA_MAX_SEQ; ++seq_id_cell) {
                        if (seq_set.test(seq_id_cell) &&
                            !llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, swa_pos_next(cells, seq_id_cell))) {
                            can_use = false;
                            break;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= cells.size()) {
                if (!win_drop.empty() && *std::max_element(win_level.begin(), win_level.end()) > 0) {
                    // several cells of one picture share a position, and cells of the kept part can lie apart: give up more
                    for (uint32_t & level : win_level) {
                        level = std::min(level, cells.size()) / 2;
                    }
                    win_set();
                    res.idxs[s].clear();
                    n_tested = 0;
                    continue;
                }
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::kv_resident_update(const slot_info & sinfo) {
    if (!kvres.buf) {
        return;
    }

    const size_t page = kvres.page;
    const uint64_t tick = ++kvres.tick;

    // stamp the pages of the cells just written, note whether one of them is in host memory
    bool miss = false;
    const size_t n_regions_per_stream = kvres.regions.size()/n_stream;
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const uint32_t strm = sinfo.strm[s];
        for (size_t r = 0; r < n_regions_per_stream; ++r) {
            const auto & reg = kvres.regions[r*n_stream + strm];
            for (const uint32_t idx : sinfo.idxs[s]) {
                const size_t p0 = (reg.offs + (size_t) idx*reg.row)/page;
                const size_t p1 = (reg.offs + (size_t) (idx + 1)*reg.row - 1)/page;
                for (size_t p = p0; p <= p1; ++p) {
                    kvres.page_tick[p] = tick;
                    miss |= !kvres.page_hot[p];
                }
            }
        }
    }
    if (!miss) {
        return;
    }

    // the sink pages first, then the most recently written pages of every region, newest first
    const size_t kv_size = get_size();
    std::vector<int32_t> want;
    std::vector<std::pair<uint64_t, int32_t>> recent;
    for (const auto & reg : kvres.regions) {
        const size_t p_lo = reg.offs/page;
        const size_t p_hi = (reg.offs + kv_size*reg.row - 1)/page;
        size_t p_sink = p_lo;
        if (kvres.sink_cells > 0) {
            p_sink = (reg.offs + (size_t) kvres.sink_cells*reg.row - 1)/page;
            for (size_t p = p_lo; p <= p_sink; ++p) {
                want.push_back((int32_t) p);
            }
            p_sink++;
        }
        std::vector<std::pair<uint64_t, int32_t>> cand;
        for (size_t p = p_sink; p <= p_hi; ++p) {
            if (kvres.page_tick[p] > 0) {
                cand.push_back({ kvres.page_tick[p], (int32_t) p });
            }
        }
        const size_t n_keep = std::min<size_t>(cand.size(), reg.n_recent);
        std::partial_sort(cand.begin(), cand.begin() + n_keep, cand.end(), std::greater<>());
        recent.insert(recent.end(), cand.begin(), cand.begin() + n_keep);
    }
    std::sort(recent.begin(), recent.end(), std::greater<>());
    for (const auto & [t, p] : recent) {
        want.push_back(p);
    }

    std::fill(kvres.page_hot.begin(), kvres.page_hot.end(), 0);
    size_t n_hot = 0;
    for (const int32_t p : want) {
        if (n_hot < kvres.n_dev && !kvres.page_hot[p]) {
            kvres.page_hot[p] = 1;
            n_hot++;
        }
    }

    const int n_in = kvres.set_hot(kvres.buf, want.data(), (int) want.size());
    kvres.n_updates++;
    if (n_in > 0) {
        LLAMA_LOG_DEBUG("%s: resident KV window: %d pages moved to device memory (%zu wanted, %zu device pages)\n",
                __func__, n_in, want.size(), kvres.n_dev);
    }
}

void llama_kv_cache::hot_init(uint32_t kv_size, bool offload, bool no_alloc) {
    const llama_kv_hot_params * req = llama_kv_hot_scope::request();
    if (!req || layers.empty() || hot_why) {
        return;
    }

    std::string why;
    if (kvres.n_cells > 0) {
        why = "--kv-resident is on";
    } else if (set_rows_per_stream) {
        why = "it is written per stream";
    }

    std::shared_ptr<llama_kv_hot> res;
    if (why.empty()) {
        res = std::make_shared<llama_kv_hot>(*req, kv_size, n_stream, no_alloc);
        for (const auto & layer : layers) {
            ggml_backend_dev_t dev = offload ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(layer.k->buffer)) : nullptr;
            if (!dev) {
                dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            }
            const char * no = ggml_needs_scale(layer.k->type) ? "its type has a scale" :
                res->check_layer(dev, layer.k, layer.v, hparams.n_embd_head_k(layer.il), hparams.n_embd_head_v(layer.il),
                        hparams.n_head(layer.il), hparams.n_head_kv(layer.il), req->n_ubatch);
            if (no) {
                why = format("layer %u on %s: %s", layer.il, dev ? ggml_backend_dev_name(dev) : "CPU", no);
                break;
            }
        }
    }
    if (!why.empty()) {
        LLAMA_LOG_WARN("%s: KV window off for this %s cache of %u cells: %s\n", __func__,
                ggml_type_name(layers[0].k->type), kv_size, why.c_str());
        if (hot_id < 32) {
            throw llama_kv_hot_unsupported(hot_id, why); // made again in the better type, see llama_kv_hot_create_memory
        }
        return;
    }

    for (const auto & layer : layers) {
        res->add_layer(layer.il, layer.k, layer.v);
    }
    res->alloc();
    hot = std::move(res);
    hot->id = hot_id;
    LLAMA_LOG_INFO("%s: KV window on: the last %u and the first %u tokens of each sequence in %s, older ones in %s (%u of %u blocks of %d cells)\n",
            __func__, req->n_window, req->n_sinks, ggml_type_name(req->type), ggml_type_name(layers[0].k->type),
            hot->n_slots, hot->n_blocks*n_stream, GGML_FA_HOT_BLOCK);
    if (hot->params.n_active < req->n_seq_max) {
        LLAMA_LOG_INFO("%s: KV window: the pool holds the windows of %u of %u sequences, the others wait in host memory\n", __func__,
                hot->params.n_active, req->n_seq_max);
    }
}

void llama_kv_cache::hot_update(const slot_info & sinfo, uint32_t n_kv, const llama_ubatch & ubatch) {
    if (!hot) {
        return;
    }
    hot_plan.n_kv = n_kv;
    hot_plan.s0   = sinfo.s0;
    hot_plan.ns   = sinfo.s1 - sinfo.s0 + 1;
    if (other) { // a cache that views another one does not write
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const llama_seq_id seq_id = ubatch.seq_id_unq[s];
            hot->ensure(v_cells, seq_to_stream[seq_id], { seq_id });
        }
        return;
    }
    hot->update(v_cells, sinfo.strm, sinfo.idxs, hot_plan);
    if (!hot_plan.demote.empty() || !hot_plan.promote.empty()) {
        llama_kv_hot_ubatch_scope::on_failed([this, plan = hot_plan]() { hot_failed(plan); });
    }
}

bool llama_kv_cache::window_stats(llama_memory_window_info & info) const {
    if (!hot) {
        return false;
    }
    info.n_converted = hot->n_demoted;
    info.n_to_host   = hot->n_spilled;
    info.n_from_host = hot->n_restored;
    info.n_forced    = hot->n_forced;
    info.n_uncovered = hot->n_cold;
    info.t_move_ms   = hot->t_moves_us/1000.0;
    info.n_seqs      = hot->params.n_active;
    return true;
}

uint32_t llama_kv_cache::window_seqs(uint32_t n_want) {
    if (!hot) {
        return 0;
    }
    if (n_want > hot->params.n_active) {
        hot->grow(n_want);
    }
    return hot->params.n_active;
}

// Cells for a ubatch so that no block has cells of sequences with different tokens: each token goes behind the last one of its
// sequence, a new block is the next empty one behind it. Then the type of a token depends on its own sequence only.
// Empty if there are not enough empty blocks.
llama_kv_cache::slot_info llama_kv_cache::hot_find_slot(const llama_ubatch & ubatch) const {
    typedef llama_kv_cells::seq_set_t seq_set_t;
    struct cursor {
        seq_set_t set;
        int64_t   next;  // cell for the next token, -1: needs a new block
        int64_t   after; // block of the last token
    };

    const uint32_t n_seqs = n_stream > 1 ? ubatch.n_seqs_unq : 1;
    const uint32_t n_tps  = ubatch.n_tokens/n_seqs;

    slot_info res;
    res.s0 = LLAMA_MAX_SEQ;
    res.s1 = 0;
    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t strm  = seq_to_stream[ubatch.seq_id_unq[s]];
        const auto &   cells = v_cells[strm];
        const int64_t  size  = cells.size();
        const int64_t  n_blk = (size + GGML_FA_HOT_BLOCK - 1)/GGML_FA_HOT_BLOCK;

        res.s0 = std::min<uint32_t>(res.s0, strm);
        res.s1 = std::max<uint32_t>(res.s1, strm);
        res.strm[s] = strm;
        res.idxs[s].reserve(n_tps);

        std::vector<uint8_t> taken(n_blk, 0);
        const auto all_cells = [&](int64_t b, const auto & fn) {
            for (int64_t i = b*GGML_FA_HOT_BLOCK; i < std::min<int64_t>((b + 1)*GGML_FA_HOT_BLOCK, size); ++i) {
                if (!fn((uint32_t) i)) {
                    return false;
                }
            }
            return true;
        };
        const auto is_free = [&](int64_t b) {
            return !taken[b] && all_cells(b, [&](uint32_t i) { return cells.is_empty(i); });
        };

        std::vector<cursor> cursors;
        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;
            seq_set_t set;
            for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                set.set(ubatch.seq_id[i][k]);
            }
            auto it = std::find_if(cursors.begin(), cursors.end(), [&](const cursor & c) { return c.set == set; });
            if (it == cursors.end()) {
                cursor c = { set, -1, -1 };
                const auto & sp = cells.seq_pos_get(ubatch.seq_id[i][0]);
                if (!sp.empty()) {
                    const uint32_t last = sp.rbegin()->second;
                    c.after = last/GGML_FA_HOT_BLOCK;
                    if (all_cells(c.after, [&](uint32_t j) { return cells.is_empty(j) || cells.seq_get_all(j) == set; })) {
                        c.next = last + 1;
                    }
                }
                cursors.push_back(c);
                it = cursors.end() - 1;
            }
            cursor & c = *it;
            if (c.next < 0 || c.next/GGML_FA_HOT_BLOCK != c.after || c.next >= size || !cells.is_empty(c.next)) {
                int64_t b = -1;
                for (int64_t k = 0; k < n_blk && b < 0; ++k) {
                    const int64_t cand = (c.after + 1 + k) % n_blk;
                    if (is_free(cand)) {
                        b = cand;
                    }
                }
                if (b < 0) {
                    return {};
                }
                taken[b] = 1;
                c.after  = b;
                c.next   = b*GGML_FA_HOT_BLOCK;
            }
            res.idxs[s].push_back((uint32_t) c.next++);
        }
    }
    return res;
}

// the blocks of cells with tokens of these sequences, in the order of the positions
void llama_kv_cache::hot_get_blocks(const std::vector<llama_seq_id> & seq_ids, std::vector<std::pair<llama_pos, uint32_t>> & res) const {
    const auto & cells = v_cells[0];
    res.clear();
    for (uint32_t i0 = 0; i0 < cells.used_max_p1(); i0 += GGML_FA_HOT_BLOCK) {
        for (const llama_seq_id seq_id : seq_ids) {
            const size_t n = res.size();
            cells.seq_for_cells(seq_id, i0, i0 + GGML_FA_HOT_BLOCK, [&](uint32_t i) {
                res.emplace_back(cells.pos_get(i), i0/GGML_FA_HOT_BLOCK);
                return false;
            });
            if (res.size() > n) {
                break;
            }
        }
    }
    std::sort(res.begin(), res.end());
}

// blocks of a sequence whose rows are in host memory were left out of the K-shift: they take turns in the pool
bool llama_kv_cache::hot_shift_rest(llama_context * lctx) {
    const auto shifts = [&](int32_t block) {
        const auto & cells = v_cells[block/hot->n_blocks];
        for (uint32_t i = (block%hot->n_blocks)*GGML_FA_HOT_BLOCK, k = 0; k < GGML_FA_HOT_BLOCK && i < cells.size(); ++i, ++k) {
            if (!cells.is_empty(i) && cells.get_shift(i) != 0) {
                return true;
            }
        }
        return false;
    };

    hot->ram_drop_copies(); // the rows in the pool have changed
    std::vector<uint8_t> done(hot->held.size(), 0);
    for (size_t b = 0; b < done.size(); ++b) {
        done[b] = hot->held[b] >= 0 || !shifts(b);
    }
    std::vector<int32_t> todo = hot->ram_only();
    todo.erase(std::remove_if(todo.begin(), todo.end(), [&](int32_t b) { return done[b]; }), todo.end());

    auto * sched = lctx->get_sched();
    while (!todo.empty()) {
        const size_t n = hot->bring(todo, [&](int32_t b) { return done[b] != 0; });
        if (n == 0) {
            return false;
        }
        const std::vector<int32_t> part(todo.begin(), todo.begin() + n);
        todo.erase(todo.begin(), todo.begin() + n);

        ggml_backend_sched_reset(sched);
        auto * res = lctx->get_gf_res_reserve();
        res->reset();
        auto * gf = build_graph_shift(res, lctx, &part);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            return false;
        }
        res->set_inputs(nullptr);
        if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
            return false;
        }
        for (const int32_t b : part) {
            done[b] = 1;
            hot->ram_free(b);
        }
    }
    return true;
}

llama_pos llama_kv_cache::seq_window_start(llama_seq_id seq_id, llama_pos p_end) const {
    if (!hot || seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return p_end;
    }
    const uint32_t strm = seq_to_stream[seq_id];
    return hot->window_start(v_cells[strm], strm, seq_id, p_end);
}

void llama_kv_cache::hot_reserve() {
    if (hot) {
        hot_plan = hot->plan_max();
        if (other) {
            hot_plan.demote.clear(); // a cache that views another one only reads
        }
    }
}

void llama_kv_cache::hot_failed(const llama_kv_hot_plan & plan) {
    if (!hot || other) {
        return;
    }
    for (const int32_t block : hot->undo(plan)) {
        auto & cells = v_cells[block/hot->n_blocks];
        const uint32_t i0 = (block%hot->n_blocks)*GGML_FA_HOT_BLOCK;
        const uint32_t i1 = std::min<uint32_t>(i0 + GGML_FA_HOT_BLOCK, get_size());
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq_max; ++seq_id) {
            for (uint32_t i = i0; i < i1; ++i) {
                if (!cells.is_empty(i) && cells.seq_has(i, seq_id)) {
                    LLAMA_LOG_WARN("%s: sequence %d is removed: the failed ubatch was converting its older tokens and had taken their place\n", __func__, seq_id);
                    seq_rm(seq_id, -1, -1);
                    break;
                }
            }
        }
    }
    hot_plan.demote.clear();
    hot_plan.promote.clear();
    hot_plan.pad.clear();
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());

    if (draft_window) {
        draft_clock++;
        draft_used.resize(seq_to_stream.size());
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            draft_used[ubatch.seq_id_unq[s]] = draft_clock;
        }
    }

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                // the cell can be shared by several sequences (see find_slot)
                const auto &    seq_set = cells.seq_get_all(idx);
                const llama_pos pos     = cells.pos_get(idx);

                for (uint32_t seq_id = 0; seq_id < LLAMA_MAX_SEQ; ++seq_id) {
                    if (seq_set.test(seq_id)) {
                        seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);
                    }
                }

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);

                if (!is_embd) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_embd_token;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        // [TAG_DRAFT_WINDOW] the first tokens of a chat stay
        const llama_pos p_min = draft_window && seq_pos_max_rm[s] >= (llama_pos) draft_first ?
                std::max<llama_pos>(cells.seq_pos_min(s), draft_first) : cells.seq_pos_min(s);

        if (cells.seq_pos_min(s) >= 0 && p_min <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n", __func__, p_min, seq_pos_max_rm[s], s);

            // [TAG_SWA_PURGE] a trial of prepare(): remember the cells, the ubatches before this one may still attend to them
            if (swa_trial) {
                swa_purge purge = { seq_to_stream[s], {}, {} };

                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (!cells.is_empty(i) && cells.seq_has(i, s) && cells.pos_get(i) >= p_min && cells.pos_get(i) <= seq_pos_max_rm[s]) {
                        purge.idxs.push_back(i);
                    }
                }

                purge.cells = cells.cp(purge.idxs);

                swa_undo.push_back(std::move(purge));
            }

            seq_rm(s, p_min, seq_pos_max_rm[s] + 1);
        }
    }

    last_cells.clear();
    if (n_stream == 1 && !other && ubatch.data && ubatch.n_tokens <= 64 && ubatch.data->batch_idxs.size() == ubatch.n_tokens) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            last_cells.emplace_back(ubatch.data->batch_idxs[i], sinfo.idxs[0][i]);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }
}

int32_t llama_kv_cache::n_cells_used(const llama_seq_id * seq_free, size_t n_seq_free, int32_t * n_reclaimable) const {
    // a set, so an id given twice is one owner
    llama_kv_cells::seq_set_t free_set;
    for (size_t j = 0; n_reclaimable && j < n_seq_free; ++j) {
        if (seq_free[j] >= 0 && seq_free[j] < LLAMA_MAX_SEQ) {
            free_set.set(seq_free[j]);
        }
    }

    int64_t n_used    = 0;
    int64_t n_reclaim = 0;

    for (const auto & cells : v_cells) {
        n_used += cells.get_used();

        if (!n_reclaimable) {
            continue;
        }

        // a cell is reclaimable when every sequence holding it is in seq_free
        const uint32_t n = cells.used_max_p1();

        for (uint32_t i = cells.used_min(); i < n; ++i) {
            if (!cells.is_empty(i) && (cells.seq_get_all(i) & ~free_set).none()) {
                n_reclaim++;
            }
        }
    }

    if (n_reclaimable) {
        *n_reclaimable = (int32_t) n_reclaim;
    }

    return (int32_t) n_used;
}

bool llama_kv_cache::get_can_shift() const {
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

bool llama_kv_cache::lend_can_copy_from(const llama_kv_cache & src) const {
    const uint32_t n_src = src.get_size();
    const uint32_t n_dst = get_size();
    // a smaller cache takes them if no cell in use, and no cell a search would start at, is behind its end
    if ((n_src > n_dst && src.lend_extent() > n_dst) || src.n_stream != n_stream || src.layers.size() != layers.size() || src.v_trans != v_trans ||
            other != nullptr || src.other != nullptr || !sc_info.empty() || !src.sc_info.empty() ||
            kvres.n_cells > 0 || src.kvres.n_cells > 0 || (hot != nullptr) != (src.hot != nullptr) || (hot && !hot->can_copy_from(*src.hot))) {
        return false;
    }
    for (uint32_t s = 0; s < n_stream; ++s) {
        if (src.v_cells[s].get_has_shift() || v_cells[s].get_used() > 0) {
            return false;
        }
    }
    for (size_t il = 0; il < layers.size(); ++il) {
        const kv_layer & a = src.layers[il];
        const kv_layer & b = layers[il];
        // the K/V scales are model tensors (<layer>.attn_k.k_scale, F32 {1}, e.g. qwen4exp), not cache state: the rows hold
        // K/V divided by them, so a verbatim copy stays valid while both caches use the same ones
        if (a.il != b.il || (a.k == nullptr) != (b.k == nullptr) || (a.v == nullptr) != (b.v == nullptr) ||
                a.k_scale != b.k_scale || a.v_scale != b.v_scale ||
                (a.k && a.k->type != b.k->type) || (a.v && a.v->type != b.v->type) ||
                a.k_stream.size() != n_stream || a.v_stream.size() != n_stream) {
            return false;
        }
    }

    return true;
}

bool llama_kv_cache::lend_copy_from(const llama_kv_cache & src) {
    if (!lend_can_copy_from(src)) {
        return false;
    }
    if (hot && !hot->copy_from(*src.hot)) {
        return false;
    }

    const uint32_t n_all = src.get_size();
    const uint32_t n_dst = get_size();
    const uint32_t n_src = std::min(n_all, n_dst); // the cells to copy

    // LLAMA_KV_LEND_DEV_COPY=1 (default: on with LLAMA_KV_LEND_KEEP=1, else off): the rows of the cells are copied within the device,
    // not through host memory
    const char * env_keep = getenv("LLAMA_KV_LEND_KEEP");
    const char * env_copy = getenv("LLAMA_KV_LEND_DEV_COPY");
    const bool dev_copy = env_copy != nullptr ? atoi(env_copy) != 0 : env_keep != nullptr && atoi(env_keep) != 0;
    ggml_context_ptr ctx_views;
    if (dev_copy) {
        ctx_views.reset(ggml_init({ /*.mem_size =*/ 2*ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true }));
    }
    // the first n_src rows of t; both tensors have the same row size
    auto copy_rows = [&](ggml_tensor * from, ggml_tensor * to) {
        if (!ctx_views || from->ne[2] != 1 || from->ne[1] != (int64_t) n_all || from->nb[1] != to->nb[1] || from->ne[0] != to->ne[0]) {
            return false;
        }
        ggml_reset(ctx_views.get());
        ggml_tensor * view[2] = {
            ggml_view_2d(ctx_views.get(), from, to->ne[0], n_src, to->nb[1], 0),
            ggml_view_2d(ctx_views.get(), to,   to->ne[0], n_src, to->nb[1], 0),
        };
        for (ggml_tensor * v : view) {
            if (v == nullptr || ggml_backend_view_init(v) != GGML_STATUS_SUCCESS) {
                return false;
            }
        }
        ggml_backend_tensor_copy(view[0], view[1]);
        return true;
    };

    std::vector<uint8_t> buf;
    for (size_t il = 0; il < layers.size(); ++il) {
        const kv_layer & a = src.layers[il];
        const kv_layer & b = layers[il];
        for (uint32_t s = 0; s < n_stream; ++s) {
            if (a.k && copy_rows(a.k_stream[s], b.k_stream[s]) && (!a.v || (!v_trans && copy_rows(a.v_stream[s], b.v_stream[s])))) {
                continue;
            }
            if (a.k) {
                // a row per cell: the first n_src rows
                const size_t n = a.k_stream[s]->nb[1]*n_src;
                buf.resize(n);
                ggml_backend_tensor_get(a.k_stream[s], buf.data(), 0, n);
                ggml_backend_tensor_set(b.k_stream[s], buf.data(), 0, n);
            }
            if (a.v) {
                if (!v_trans) {
                    const size_t n = a.v_stream[s]->nb[1]*n_src;
                    buf.resize(n);
                    ggml_backend_tensor_get(a.v_stream[s], buf.data(), 0, n);
                    ggml_backend_tensor_set(b.v_stream[s], buf.data(), 0, n);
                } else {
                    // transposed: a row of kv_size elements per embedding channel, the first n_src elements of each
                    const size_t  el = ggml_type_size(a.v->type);
                    const int64_t ne = a.v_stream[s]->ne[0];
                    buf.resize(el*n_src*ne);
                    ggml_backend_tensor_get_2d(a.v_stream[s], buf.data(), 0, el*n_src, ne, el*n_all, el*n_src);
                    ggml_backend_tensor_set_2d(b.v_stream[s], buf.data(), 0, el*n_src, ne, el*n_dst, el*n_src);
                }
            }
        }
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].set(0, src.v_cells[s].cp(0, n_src));
        v_heads[s] = src.v_heads[s];
    }

    return true;
}

bool llama_kv_cache::lend_share_blocks() {
    if (!hot || hot->share_blocks) {
        return false;
    }
    hot->share_blocks = true;
    return true;
}

uint32_t llama_kv_cache::lend_extent() const {
    uint32_t res = 0;
    for (uint32_t s = 0; s < n_stream; ++s) {
        res = std::max(res, std::max(v_heads[s], v_cells[s].used_max_p1()));
    }
    return res;
}

uint32_t llama_kv_cache::get_n_seq_max() const {
    return n_seq_max;
}

void llama_kv_cache::set_swa_full(bool full) {
    static const bool keep = [] {
        const char * env = getenv("LLAMA_SWA_FULL_KEEP");
        return env == nullptr || atoi(env) != 0;
    }();
    swa_full = full && keep;
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return layers[0].k->type;
}

ggml_type llama_kv_cache::type_v() const {
    return layers[0].v->type;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;
    res.reserve(layers.size());

    for (const auto & layer : layers) {
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k;
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return v_cells[seq_to_stream[seq_id]];
}

uint32_t llama_kv_cache::get_stream(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return seq_to_stream[seq_id];
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_pad = 256;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        result = std::max(std::min(cells.size(), std::max(n_pad, GGML_PAD(cells.used_max_p1(), n_pad))), result);
    }

    return result;
}

uint32_t llama_kv_cache::get_n_kv_pos_contiguous(const slot_info & sinfo, const llama_ubatch & ubatch) const {
    if (sinfo.n_stream() != 1 || ubatch.n_seqs_unq != 1 || ubatch.n_tokens == 0 ||
        ubatch.pos == nullptr || ubatch.n_seq_id == nullptr ||
        ubatch.seq_id == nullptr || ubatch.seq_id[0] == nullptr) {
        return 0;
    }

    const llama_seq_id seq_id = ubatch.seq_id[0][0];
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return 0;
    }

    const uint32_t stream = seq_to_stream[seq_id];
    if (sinfo.strm[0] < 0 || (uint32_t) sinfo.strm[0] != stream || stream >= v_cells.size()) {
        return 0;
    }

    const auto & cells = v_cells[stream];
    const llama_pos pos_max = cells.seq_pos_max(seq_id);

    if (pos_max < 0 || pos_max >= (llama_pos) cells.size()) {
        return 0;
    }

    // the banded op aligns Q to the tail of K: the ubatch must be that monotonic tail, else dense bias
    if ((uint32_t) pos_max + 1 < ubatch.n_tokens) {
        return 0;
    }
    const llama_pos pos_start = pos_max + 1 - ubatch.n_tokens;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.pos[i] != pos_start + (llama_pos) i ||
            ubatch.n_seq_id[i] < 1 || ubatch.seq_id[i] == nullptr || ubatch.seq_id[i][0] != seq_id) {
            return 0;
        }
    }

    // the sequence must be one run of cells c0 + pos, pos = 0..pos_max; the cells before c0 hold other sequences
    // (several slots in a unified cache) and are masked, so the distances stay cell differences
    uint32_t c0 = 0;
    while (c0 < cells.size() && (cells.is_empty(c0) || !cells.seq_has(c0, seq_id))) {
        ++c0;
    }
    if ((uint64_t) c0 + pos_max + 1 > cells.size()) {
        return 0;
    }
    for (llama_pos pos = 0; pos <= pos_max; ++pos) {
        const uint32_t i = c0 + pos;
        if (cells.is_empty(i) || cells.pos_get(i) != pos || !cells.seq_has(i, seq_id)) {
            return 0;
        }
    }

    return c0 + pos_max + 1;
}

uint32_t llama_kv_cache::get_n_kv_slices(const llama_ubatch & ubatch) {
    if (ubatch.n_seqs_unq == 1) {
        return 1;
    }

    // each sequence set of an equal split is a single sequence
    if (ubatch.equal_seqs() && ubatch.n_seqs == ubatch.n_seqs_unq) {
        return ubatch.n_seqs;
    }

    // runs of equal length with a single sequence each, f.ex. one token per sequence or the drafts of several slots
    // there are n_seqs_unq runs, so each run has a different sequence
    if (ubatch.n_tokens % ubatch.n_seqs_unq == 0) {
        const uint32_t n_tps = ubatch.n_tokens/ubatch.n_seqs_unq;

        bool is_runs = true;
        for (uint32_t i = 0; i < ubatch.n_tokens && is_runs; ++i) {
            is_runs = ubatch.n_seq_id[i] == 1 && ubatch.seq_id[i][0] == ubatch.seq_id[i - i%n_tps][0];
        }

        if (is_runs) {
            return ubatch.n_seqs_unq;
        }
    }

    // cannot split into per-sequence slices - a single slice over the cells of all the sequences of the ubatch
    return 1;
}

bool llama_kv_cache::fa_unified_mask_resplit(const std::vector<llama_ubatch> & ubatches, uint32_t n_seq_max) {
    static const bool enabled = [] {
        const char * s = getenv("LLAMA_FA_UNIFIED_MASK");
        return s != nullptr && strcmp(s, "1") == 0;
    }();
    if (!enabled || n_seq_max < 2) {
        return false;
    }
    for (const auto & ubatch : ubatches) {
        // the same eligibility as use_fa_pos_rows_mask in llama-graph.cpp
        if (ubatch.n_tokens > 8 && ubatch.n_seqs_unq > 1 && get_n_kv_slices(ubatch) == 1) {
            return true;
        }
    }
    return false;
}

// per slice: the sequences whose cells form the list of the slice and the min position of the cells that are not masked by the SWA
static std::vector<llama_kv_rows_slice> get_kv_rows_slices(const llama_ubatch & ubatch, uint32_t n_slices, uint32_t n_swa, llama_swa_type swa_type) {
    std::vector<llama_kv_rows_slice> res(n_slices);

    if (n_slices == 1) {
        res[0].seq_ids.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
    } else {
        const uint32_t n_tps = ubatch.n_tokens/n_slices;

        for (uint32_t s = 0; s < n_slices; ++s) {
            res[s].seq_ids = { ubatch.seq_id[s*n_tps][0] };
        }
    }

    // the cells below these positions are masked by the SWA for all tokens of the slice
    // only for SWA types that mask more cells as the token position grows
    if (n_swa == 0 || (swa_type != LLAMA_SWA_TYPE_STANDARD && swa_type != LLAMA_SWA_TYPE_CHUNKED)) {
        return res;
    }

    const uint32_t n_tps = ubatch.n_tokens/n_slices;

    for (uint32_t s = 0; s < n_slices; ++s) {
        llama_pos p = ubatch.pos[s*n_tps];
        for (uint32_t i = 1; i < n_tps; ++i) {
            p = std::min(p, ubatch.pos[s*n_tps + i]);
        }

        res[s].p_min = swa_type == LLAMA_SWA_TYPE_STANDARD ? p - (llama_pos) n_swa + 1 : (p/(llama_pos) n_swa)*(llama_pos) n_swa;
    }

    return res;
}

uint32_t llama_kv_cache::get_n_kv_rows(const llama_ubatch & ubatch) const {
    if (n_stream != 1) {
        return 0;
    }

    const uint32_t n_slices = get_n_kv_slices(ubatch);

    if (hot) {
        if (get_size() % GGML_FA_HOT_BLOCK != 0) {
            return 0;
        }
        // whole blocks, see hot_get_blocks
        size_t n_max = 1;
        std::vector<std::pair<llama_pos, uint32_t>> blocks;
        for (const auto & slice : get_kv_rows_slices(ubatch, n_slices, n_swa, swa_type)) {
            hot_get_blocks(slice.seq_ids, blocks);
            n_max = std::max(n_max, blocks.size());
        }
        return n_max*GGML_FA_HOT_BLOCK;
    }

    const auto & cells = v_cells[0];

    const uint32_t n_pad_cur = 256;

    uint32_t n_max = 0;

    const auto slices = get_kv_rows_slices(ubatch, n_slices, n_swa, swa_type);

    for (uint32_t s = 0; s < n_slices; ++s) {
        // a cell shared by several sequences of the slice is counted once per sequence, an upper bound is enough
        uint32_t n = 0;
        for (const llama_seq_id seq_id : slices[s].seq_ids) {
            n += slices[s].p_min < 0 ? cells.seq_n_cells(seq_id) : cells.seq_n_cells(seq_id, slices[s].p_min);
        }

        n_max = std::max(n_max, std::min(n, cells.used_max_p1()));
    }

    // pad like n_kv so that the graph can be reused
    // never 0, it means that kv_rows are not used (f.ex. the sequences have no cells yet in a cache that shares the cells of another one)
    return std::min(std::max(n_pad_cur, GGML_PAD(n_max, n_pad_cur)), get_size());
}

void llama_kv_cache::get_kv_range(const llama_ubatch & ubatch, uint32_t & lo, uint32_t & n_kv) const {
    lo = 0;
    if (!kv_range || ubatch.n_tokens == 0) {
        return;
    }

    const auto & cells  = v_cells[0];
    const auto   slices = get_kv_rows_slices(ubatch, get_n_kv_slices(ubatch), n_swa, swa_type);

    // no cells of other chats: read what a cache without this switch reads. The kernels cut the cells into tiles by their number, so another
    // number rounds differently, and a chat that is alone keeps its answers to the bit
    uint32_t n_own = 0;
    for (const auto & slice : slices) {
        for (const llama_seq_id seq_id : slice.seq_ids) {
            n_own += cells.seq_n_cells(seq_id);
        }
    }
    if (n_own >= cells.get_used()) {
        return;
    }

    uint32_t c0 = UINT32_MAX;
    uint32_t c1 = 0;
    for (const auto & slice : slices) {
        for (const llama_seq_id seq_id : slice.seq_ids) {
            uint32_t a = 0;
            uint32_t b = 0;
            if (cells.seq_cell_range(seq_id, slice.p_min, a, b)) {
                c0 = std::min(c0, a);
                c1 = std::max(c1, b);
            }
        }
    }
    if (c0 >= c1) {
        return;
    }

    const uint32_t n_pad = 256; // see get_n_kv
    const uint32_t hi    = std::min(n_kv, (uint32_t) GGML_PAD(c1, n_pad));

    lo = std::min(c0/n_pad*n_pad, hi - std::min(hi, n_pad));
    lo = lo/n_pad*n_pad;

    // logged once, at the first ubatch that leaves cells out
    static std::atomic<bool> logged{false};
    if (hi - lo < n_kv && !logged.exchange(true)) {
        LLAMA_LOG_INFO("%s: attention over the cells of the active chat only (LLAMA_KV_RANGE=1): cells %u to %u of %u\n", __func__, lo, hi, n_kv);
    }
    n_kv = hi - lo;
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo, uint32_t kv_lo) const {
    const int32_t ikv = map_layer_ids.at(il);

    if (hot && llama_kv_hot_graph::current()) {
        llama_kv_hot_graph::current()->read(*hot, hot_plan);
    }

    auto * k = layers[ikv].k;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_k_gqa = k->ne[0];

    assert(n_embd_k_gqa == hparams.n_embd_k_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, ns,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0 + ggml_row_size(k->type, n_embd_k_gqa)*kv_lo);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo, uint32_t kv_lo) const {
    const int32_t ikv = map_layer_ids.at(il);

    if (hot && llama_kv_hot_graph::current()) {
        llama_kv_hot_graph::current()->read(*hot, hot_plan);
    }

    auto * v = layers[ikv].v;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_v_gqa = v->ne[0];

    // [TAG_V_CACHE_VARIABLE]
    assert(n_embd_v_gqa >= hparams.n_embd_v_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_kv, ns,
                ggml_row_size(v->type, hparams.n_embd_head_v(il)),          // v->nb[1]
                ggml_row_size(v->type, n_embd_v_gqa),                   // v->nb[2]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size),           // v->nb[3]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size)*sinfo.s0 + ggml_row_size(v->type, n_embd_v_gqa)*kv_lo);
    }

    GGML_ASSERT(kv_lo == 0); // see set_kv_range

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, hparams.n_head_kv(il), hparams.n_embd_head_v(il), ns,
            ggml_row_size(v->type, kv_size*hparams.n_embd_head_v(il)),  // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_k_scale(int32_t il) const {
    if (!ggml_needs_scale(type_k())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k_scale;
}

ggml_tensor * llama_kv_cache::get_v_scale(int32_t il) const {
    if (!ggml_needs_scale(type_v())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].v_scale;
}

// one SET_ROWS per stream slice with stream-local row ids (set_input_k_idxs / set_input_v_idxs); each view is taken from
// the previous result so every write stays in the graph. nullptr when the streams are not ascending.
static ggml_tensor * llama_kv_set_rows_per_stream(ggml_context * ctx, ggml_tensor * dst, ggml_tensor * cur, ggml_tensor * idxs,
        const std::vector<llama_seq_id> & strm, int64_t row_ne, int64_t n_rows, size_t row_nb) {
    const int64_t ns = (int64_t) strm.size();
    if (ns < 1) {
        return nullptr;
    }
    if (cur->ne[1] % ns != 0) {
        // only a reserve graph can split rows unevenly over its placeholder streams: one write sizes it the same
        return ggml_set_rows(ctx, ggml_view_2d(ctx, dst, row_ne, n_rows, row_nb, (size_t) strm[0]*dst->nb[2]), cur, idxs);
    }
    for (int64_t s = 1; s < ns; ++s) {
        if (strm[s] <= strm[s - 1]) {
            return nullptr;
        }
    }
    const int64_t n_cur = cur->ne[1] / ns;

    ggml_tensor * res  = nullptr;
    size_t        offs = 0; // byte offset of res within dst
    for (int64_t s = 0; s < ns; ++s) {
        const size_t  offs_s = (size_t) strm[s]*dst->nb[2];
        ggml_tensor * dst_s  = res == nullptr
            ? ggml_view_2d(ctx, dst, row_ne, n_rows, row_nb, offs_s)
            : ggml_view_2d(ctx, res, row_ne, n_rows, row_nb, offs_s - offs);
        ggml_tensor * cur_s  = ggml_view_2d(ctx, cur, cur->ne[0], n_cur, cur->nb[1], s*n_cur*cur->nb[1]);
        ggml_tensor * idx_s  = ggml_view_1d(ctx, idxs, n_cur, s*n_cur*idxs->nb[0]);

        res  = ggml_set_rows(ctx, dst_s, cur_s, idx_s);
        offs = offs_s;
    }
    return res;
}

void llama_kv_cache::disable_set_rows_per_stream(bool kv_unified_requested) {
    if (set_rows_per_stream) {
        LLAMA_LOG_INFO("%s: caller writes with global row ids, per-stream writes off\n", __func__);
    }
    set_rows_per_stream = false;

    static const bool check = [] {
        const char * env = getenv("LLAMA_KV_MERGED_WRITE_CHECK");
        return env == nullptr || atoi(env) != 0;
    }();
    if (n_stream <= 1 || !check) {
        return;
    }

    // with global row ids every write is one SET_ROWS into all streams of a layer (cpy_k/cpy_v); a backend that cannot
    // run it on the device holding the cache (e.g. Vulkan, whose storage buffer binding is limited to 4 GiB) would make
    // the scheduler abort on the pre-allocated cache tensor, so fail here with the sizes instead
    for (const auto & layer : layers) {
        for (ggml_tensor * t : { layer.k, layer.v }) {
            if (t == nullptr || t->buffer == nullptr || !ggml_is_contiguous(t)) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
            if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                continue;
            }
            if (!llama_kv_merged_write_supported(dev, t->type, t->ne[0], t->ne[1]*t->ne[2])) {
                throw std::runtime_error(format(
                    "layer %u %s cache (%.2f MiB, %u streams) cannot be written on %s: one write covers the whole layer, which this "
                    "backend does not support at this size; %s",
                    layer.il, t == layer.k ? "K" : "V", ggml_nbytes(t)/1024.0/1024.0, n_stream, ggml_backend_dev_name(dev),
                    llama_kv_merged_write_hint(kv_unified_requested, n_stream)));
            }
        }
    }
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k;

    k_cur = llama_kv_cache_finite(ctx, k_cur, k);

    const int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    if (hot) {
        GGML_ASSERT(llama_kv_hot_graph::current());
        return llama_kv_hot_graph::current()->write(*hot, hot_plan, k_cur, k_idxs, layers[ikv].il, false);
    }

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1 && set_rows_per_stream) {
        ggml_tensor * res = llama_kv_set_rows_per_stream(ctx, k, k_cur, k_idxs, sinfo.strm, k->ne[0], k->ne[1], k->nb[1]);
        GGML_ASSERT(res != nullptr && "per-stream KV write needs ascending streams");
        return res;
    }

    if (n_stream > 1) {
        const int64_t kv_size = get_size();

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    v_cur = llama_kv_cache_finite(ctx, v_cur, v);

    const int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (hot) {
            GGML_ASSERT(llama_kv_hot_graph::current());
            return llama_kv_hot_graph::current()->write(*hot, hot_plan, v_cur, v_idxs, layers[ikv].il, true);
        }

        if (n_stream > 1 && set_rows_per_stream) {
            ggml_tensor * res = llama_kv_set_rows_per_stream(ctx, v, v_cur, v_idxs, sinfo.strm, v->ne[0], v->ne[1], v->nb[1]);
            GGML_ASSERT(res != nullptr && "per-stream KV write needs ascending streams");
            return res;
        }

        if (n_stream > 1) {
            const int64_t kv_size = get_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        return ggml_set_rows(ctx, v, v_cur, v_idxs);
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    if (n_stream > 1 && set_rows_per_stream) {
        v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));
        ggml_tensor * res = llama_kv_set_rows_per_stream(ctx, v, v_cur, v_idxs, sinfo.strm, 1, v->ne[0]*v->ne[1], ggml_element_size(v));
        GGML_ASSERT(res != nullptr && "per-stream KV write needs ascending streams");
        return res;
    }

    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);
    ggml_set_name(k_idxs, "attn_inp_k_idxs");

    if (hot && llama_kv_hot_graph::current()) {
        llama_kv_hot_graph::current()->note_idxs(k_idxs, hot.get());
    }

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);
    ggml_set_name(v_idxs, "attn_inp_v_idxs");

    if (hot && llama_kv_hot_graph::current()) {
        llama_kv_hot_graph::current()->note_idxs(v_idxs, hot.get());
    }

    return v_idxs;
}

std::vector<ggml_tensor *> llama_kv_cache::get_k_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].k_rot;
    }
    return res;
}

std::vector<ggml_tensor *> llama_kv_cache::get_v_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].v_rot;
    }
    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (hot) {
        hot->fill_idxs(data, sinfo.strm, sinfo.idxs, hot_plan);
        return;
    }

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        // per-stream writes address one stream's slice, so their row ids are local to it
        const int64_t offs = n_stream > 1 && set_rows_per_stream ? 0 : sinfo.strm[s]*get_size();

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (hot) {
        hot->fill_idxs(data, sinfo.strm, sinfo.idxs, hot_plan);
        return;
    }

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = n_stream > 1 && set_rows_per_stream ? 0 : sinfo.strm[s]*get_size();

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = n_stream > 1 && set_rows_per_stream ? 0 : sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            data[s*cells.size() + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

void llama_kv_cache::set_input_k_shift_hot(ggml_tensor * dst, const std::vector<int32_t> * only) const {
    std::vector<int32_t> data(ggml_nelements(dst), 0);
    for (uint32_t slot = 0; slot < hot->n_slots; ++slot) {
        const int32_t block = hot->owner[slot];
        if (block < 0 || (only && std::find(only->begin(), only->end(), block) == only->end())) {
            continue;
        }
        const auto &   cells = v_cells[block/hot->n_blocks];
        const uint32_t i0    = (block%hot->n_blocks)*GGML_FA_HOT_BLOCK;
        for (uint32_t i = 0; i < GGML_FA_HOT_BLOCK && i0 + i < cells.size(); ++i) {
            data[size_t(slot)*GGML_FA_HOT_BLOCK + i] = cells.is_empty(i0 + i) ? 0 : cells.get_shift(i0 + i);
        }
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

struct args_set_input_attn_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;

    // cell of each mask column per stream, nullptr if the columns are the cells
    const int32_t * rows;

    // every token of a sequence reuses the mask row of the first one (dspark draft blocks)
    bool block_uniform;
};

static bool lm_host_fast_enabled_kv() {
    static const bool enabled = []() {
        const char * v = getenv("LLAMA_LM_HOST_FAST");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

// 0: off, 1: on, 2: both paths run and must write the same bytes
static int kq_mask_fast_mode() {
    static const int mode = getenv("LLAMA_KQ_MASK_FAST") != nullptr ? atoi(getenv("LLAMA_KQ_MASK_FAST")) : 0;
    return mode;
}

template<typename T, bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data, [[maybe_unused]] const bool general = false) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    const int32_t * rows_all = args.rows;

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    // Wrapped-ring 1-or-2-run SWA mask fast path (strictly swa == true, causal, single seq/stream).
    // Scans columns once O(n_kv) to identify 1 or 2 contiguous monotonic (+1) position runs (covering
    // both unwrapped caches and wrapped SWA ring buffers), then writes each row once with std::fill.
    if constexpr (causal && swa && !is_2d && !alibi) {
        if (lm_host_fast_enabled_kv() &&
                !args.block_uniform &&
                n_stream == 1 &&
                n_tps >= 32 &&
                n_kv > 0 &&
                ubatch->n_seqs_unq == 1 &&
                n_swa > 0 &&
                (swa_type == LLAMA_SWA_TYPE_STANDARD || swa_type == LLAMA_SWA_TYPE_CHUNKED)) {
            const llama_seq_id seq_id = ubatch->seq_id[0][0];
            bool ok = true;
            for (int64_t i = 0; i < n_tps; ++i) {
                if (ubatch->seq_id[i][0] != seq_id || ubatch->pos[i] < 0) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                const auto & cells = v_cells.at(seq_to_stream[seq_id]);
                const int32_t * rows = rows_all;
                struct swa_run {
                    int64_t   c0;
                    int64_t   len;
                    llama_pos p0;
                };
                swa_run runs[2];
                int n_runs = 0;
                int64_t c = 0;
                while (c < n_kv) {
                    const int32_t j = rows ? rows[c] : (int32_t) c;
                    if (j < 0 || cells.is_empty(j) || !cells.seq_has(j, seq_id)) {
                        ++c;
                        continue;
                    }
                    const llama_pos p_start = cells.pos_get(j);
                    if (p_start < 0 || n_runs == 2) {
                        ok = false;
                        break;
                    }
                    int64_t len = 1;
                    while (c + len < n_kv) {
                        const int32_t jn = rows ? rows[c + len] : (int32_t) (c + len);
                        if (jn < 0 || cells.is_empty(jn) || !cells.seq_has(jn, seq_id)) {
                            break;
                        }
                        if (cells.pos_get(jn) != p_start + (llama_pos) len) {
                            break;
                        }
                        ++len;
                    }
                    runs[n_runs++] = { c, len, p_start };
                    c += len;
                }
                if (ok) {
                    for (int64_t i = 0; i < n_tps; ++i) {
                        const int64_t p1 = (int64_t) ubatch->pos[i];
                        const int64_t lo_pos = (swa_type == LLAMA_SWA_TYPE_STANDARD)
                            ? (p1 - (int64_t) n_swa + 1)
                            : ((p1 / (int64_t) n_swa) * (int64_t) n_swa);
                        const int64_t hi_pos = p1;

                        T * row = data + (uint64_t) n_kv * (uint64_t) i;
                        int64_t cur = 0;
                        for (int r = 0; r < n_runs; ++r) {
                            const int64_t v0 = runs[r].c0 + std::max<int64_t>(0, lo_pos - (int64_t) runs[r].p0);
                            const int64_t v1 = runs[r].c0 + std::min<int64_t>(runs[r].len, hi_pos - (int64_t) runs[r].p0 + 1);
                            if (v0 < v1) {
                                if (cur < v0) {
                                    std::fill(row + cur, row + v0, mask_drop);
                                }
                                std::fill(row + v0, row + v1, mask_keep);
                                cur = v1;
                            }
                        }
                        if (cur < n_kv) {
                            std::fill(row + cur, row + n_kv, mask_drop);
                        }
                    }
                    return;
                }
            }
        }
    }

    // LLAMA_KQ_MASK_FAST=1 (default off): a causal mask without a window, one sequence. The cells are a few runs of positions that grow by one, so a
    // row is a kept and a dropped part per run. The bytes are those of the general path, which looks at every cell of the ubatch for every token,
    // written by up to 4 threads.
    if constexpr (causal && !swa && !alibi) {
        if (kq_mask_fast_mode() > 0 && !general && !args.block_uniform && n_stream == 1 && n_tps >= 32 && n_kv > 0 && ubatch->n_seqs_unq == 1) {
            const llama_seq_id seq_id = ubatch->seq_id[0][0];
            bool ok = true;
            for (int64_t i = 0; i < n_tps && ok; ++i) {
                ok = ubatch->seq_id[i][0] == seq_id && ubatch->pos[i] >= 0;
            }
            struct run_t {
                int64_t   c0;
                int64_t   len;
                llama_pos p0;
            };
            std::vector<run_t> runs;
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);
            for (int64_t c = 0; c < n_kv && ok; ++c) {
                const int32_t j = rows_all ? rows_all[c] : (int32_t) c;
                if (j < 0 || cells.is_empty(j) || !cells.seq_has(j, seq_id)) {
                    continue;
                }
                const llama_pos p0 = cells.pos_get(j);
                if (!runs.empty() && runs.back().c0 + runs.back().len == c && runs.back().p0 + (llama_pos) runs.back().len == p0) {
                    runs.back().len++;
                } else {
                    runs.push_back({ c, 1, p0 });
                    ok = runs.size() <= 16;
                }
            }
            if constexpr (is_2d) {
                // tokens at one position (images) compare their x and y: only for positions that no two cells share
                for (size_t a = 0; a < runs.size() && ok; ++a) {
                    for (size_t b = a + 1; b < runs.size() && ok; ++b) {
                        ok = runs[a].p0 + (llama_pos) runs[a].len <= runs[b].p0 || runs[b].p0 + (llama_pos) runs[b].len <= runs[a].p0;
                    }
                }
                // and the cell at a token's position is the token itself
                for (int64_t i = 0; i < n_tps && ok; ++i) {
                    for (const run_t & r : runs) {
                        const int64_t k = (int64_t) ubatch->pos[i] - r.p0;
                        if (k >= 0 && k < r.len) {
                            const int32_t j = rows_all ? rows_all[r.c0 + k] : (int32_t) (r.c0 + k);
                            ok = !cells.ext_get(j).is_2d_gt(ubatch->pos[i + ubatch->n_tokens*2], ubatch->pos[i + ubatch->n_tokens]);
                        }
                    }
                }
            }
            if (ok) {
                auto fill = [&](int64_t i0, int64_t i1) {
                    for (int64_t i = i0; i < i1; ++i) {
                        T * row = data + n_kv*i;
                        int64_t cur = 0;
                        for (const run_t & r : runs) {
                            const int64_t v1 = r.c0 + std::clamp<int64_t>((int64_t) ubatch->pos[i] - r.p0 + 1, 0, r.len);
                            std::fill(row + cur,  row + r.c0, mask_drop);
                            std::fill(row + r.c0, row + v1,   mask_keep);
                            cur = v1;
                        }
                        std::fill(row + cur, row + n_kv, mask_drop);
                    }
                };
                const int n_thr = (int) std::min<int64_t>(4, std::max<int64_t>(1, (n_kv*n_tps) >> 21));
                llama_parallel_parts(n_tps, n_thr, fill);
                if (kq_mask_fast_mode() == 2) {
                    std::vector<T> want(n_kv*n_tps);
                    set_input_attn_mask_impl<T, causal, swa, is_2d, alibi>(args, want.data(), true);
                    GGML_ASSERT(std::memcmp(want.data(), data, want.size()*sizeof(T)) == 0 && "LLAMA_KQ_MASK_FAST=2: the masks differ");
                    static std::atomic<int64_t> n_ok { 0 };
                    if (++n_ok == 1 || n_ok % 64 == 0) {
                        LLAMA_LOG_INFO("%s: %" PRId64 " fast masks equal to the general path (%" PRId64 " x %" PRId64 ", %zu runs)\n", __func__, n_ok.load(), n_kv, n_tps, runs.size());
                    }
                }
                return;
            }
        }
    }

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    // first token of each sequence, used when the mask rows are shared within a sequence
    uint32_t seq_first[LLAMA_MAX_SEQ];
    std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ubatch->n_tokens);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        seq_first[seq_id]   = std::min(seq_first[seq_id],   i);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        const int32_t * rows = rows_all ? rows_all + s*n_kv : nullptr;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            // shared mask rows: every query of the sequence uses the row of its first token
            const uint32_t iq = args.block_uniform ? seq_first[seq_id] : i;

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[iq];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[iq + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[iq + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                // column of the mask
                uint32_t c = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        c = idxs[jj];
                    }
                }

                // cell of the column, negative for padding
                const int32_t j = rows ? rows[c] : (int32_t) c;

                if (j < 0 || cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(c);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    // see llama_non_causal_type
                    const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                    if (!in_span && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + c] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + c] = mask_keep;
                }

                continue;
skip:
                data[idst + c] = mask_drop;
            }
        }
    }
}

template<typename T, bool causal, bool swa, bool is_2d>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_attn_mask_impl<T, causal, swa, is_2d, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, is_2d, false>(args, data);
    }
}

template<typename T, bool causal, bool swa>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_attn_mask_impl<T, causal, swa, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, false>(args, data);
    }
}

template<typename T, bool causal>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_attn_mask_impl<T, causal, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, false>(args, data);
    }
}

// hide the entries of other branches: the positions alone let an entry see the siblings of its ancestors and its own siblings
template<typename T>
static void set_input_attn_mask_tree(const args_set_input_attn_mask & args, const std::vector<std::pair<int32_t, uint32_t>> & last_cells, T * data) {
    const int32_t * parent   = args.ubatch->tree_parent;
    const int64_t   n_tokens = args.ubatch->n_tokens;
    const int64_t   n_kv     = args.n_kv;

    GGML_ASSERT(args.n_stream == 1 && (int64_t) last_cells.size() == n_tokens);

    std::vector<int64_t> cols(n_tokens, -1);
    for (int64_t k = 0; k < n_tokens; ++k) {
        if (args.rows) {
            const int32_t * it = std::find(args.rows, args.rows + n_kv, (int32_t) last_cells[k].second);
            GGML_ASSERT(it != args.rows + n_kv);
            cols[k] = it - args.rows;
        } else {
            cols[k] = last_cells[k].second;
        }
        GGML_ASSERT(cols[k] < n_kv);
    }

    const T mask_drop = llama_cast<T>(-INFINITY);

    std::vector<uint8_t> anc(n_tokens*n_tokens, 0);
    for (int64_t i = 0; i < n_tokens; ++i) {
        if (parent[i] >= 0) {
            std::copy_n(anc.begin() + parent[i]*n_tokens, n_tokens, anc.begin() + i*n_tokens);
        }
        anc[i*n_tokens + i] = 1;

        for (int64_t k = 0; k < n_tokens; ++k) {
            if (!anc[i*n_tokens + k]) {
                data[i*n_kv + cols[k]] = mask_drop;
            }
        }
    }
}

template<typename T>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data, bool causal_attn) {
    if (causal_attn) {
        set_input_attn_mask_impl<T, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, false>(args, data);
    }
}

// I32 position mask over the kv_rows slices: per slice, the key of each listed row (-1 if the row is padding, an empty
// cell or a cell of another sequence) followed by the key of each query of the slice, a query sees a row iff 0 <= key_row <= key_query
// keys are the positions, for a 2D (M-RoPE) ubatch the dense ranks of (pos, y, x) in lexicographic order, which is the order
// of the causal M-RoPE rule: a cell is masked iff p0 > p1 || (p0 == p1 && ext0.is_2d_gt(x1, y1))
static void set_input_attn_pos_mask_rows(
        const llama_ubatch  * ubatch,
        const llama_kv_cells & cells,
        const int32_t * rows,
        int64_t n_rows,
        int64_t n_slices,
        bool block_uniform,
        int32_t * out,
        int64_t ne0) {
    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_tps    = n_tokens/n_slices;

    GGML_ASSERT(n_tokens % n_slices == 0);
    GGML_ASSERT(ne0 >= n_rows + n_tps);

    const bool is_2d = ubatch->is_pos_2d();

    // first token of each sequence, used when the mask rows are shared within a sequence
    std::vector<uint32_t> seq_first(LLAMA_MAX_SEQ, ubatch->n_tokens);
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        seq_first[seq_id] = std::min(seq_first[seq_id], i);
    }

    using key_t = std::array<llama_pos, 3>;
    std::vector<key_t> keys;

    for (int64_t s = 0; s < n_slices; ++s) {
        const int32_t * rows_s = rows + s*n_rows;
        int32_t       * out_s  = out  + s*ne0;
        int32_t       * out_q  = out_s + n_rows;

        const llama_seq_id seq_id = ubatch->seq_id[s*n_tps][0];

        llama_pos q_min = std::numeric_limits<llama_pos>::max();
        llama_pos q_max = std::numeric_limits<llama_pos>::min();

        for (int64_t ii = 0; ii < n_tps; ++ii) {
            const int64_t i = s*n_tps + ii;
            GGML_ASSERT(ubatch->seq_id[i][0] == seq_id && "each kv_rows slice must hold the queries of one sequence");

            const uint32_t iq = block_uniform ? seq_first[seq_id] : (uint32_t) i;

            out_q[ii] = ubatch->pos[iq];
            q_min = std::min(q_min, ubatch->pos[iq]);
            q_max = std::max(q_max, ubatch->pos[iq]);
        }

        for (int64_t c = 0; c < n_rows; ++c) {
            const int32_t j = rows_s[c];
            out_s[c] = (j < 0 || cells.is_empty(j) || !cells.seq_has(j, seq_id)) ? -1 : cells.pos_get(j);
        }

        for (int64_t c = n_rows + n_tps; c < ne0; ++c) {
            out_s[c] = -1;
        }

        if (!is_2d) {
            continue;
        }

        // ranks of the (pos, y, x) of the queries and of the cells at a query position
        // cells below every query position are seen by all queries, cells above every query position by none
        keys.clear();
        for (int64_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t iq = block_uniform ? seq_first[seq_id] : (uint32_t) (s*n_tps + ii);
            keys.push_back({ ubatch->pos[iq], ubatch->pos[iq + ubatch->n_tokens], ubatch->pos[iq + ubatch->n_tokens*2] });
        }
        for (int64_t c = 0; c < n_rows; ++c) {
            if (out_s[c] >= q_min && out_s[c] <= q_max) {
                const auto & ext = cells.ext_get(rows_s[c]);
                keys.push_back({ out_s[c], ext.y, ext.x });
            }
        }
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

        auto rank = [&](const key_t & k) {
            return (int32_t) (1 + (std::lower_bound(keys.begin(), keys.end(), k) - keys.begin()));
        };

        for (int64_t c = 0; c < n_rows; ++c) {
            if (out_s[c] < 0) {
                continue;
            }
            if (out_s[c] < q_min) {
                out_s[c] = 0;
            } else if (out_s[c] > q_max) {
                out_s[c] = -1;
            } else {
                const auto & ext = cells.ext_get(rows_s[c]);
                out_s[c] = rank({ out_s[c], ext.y, ext.x });
            }
        }
        for (int64_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t iq = block_uniform ? seq_first[seq_id] : (uint32_t) (s*n_tps + ii);
            out_q[ii] = rank({ ubatch->pos[iq], ubatch->pos[iq + ubatch->n_tokens], ubatch->pos[iq + ubatch->n_tokens*2] });
        }
    }
}

void llama_kv_cache::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    // fill the cell rows of each slice
    if (attn_mask.rows && attn_mask.rows->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.rows->buffer));
        GGML_ASSERT(n_stream == 1);

        const int64_t n_rows   = attn_mask.rows->ne[0];
        const int64_t n_slices = attn_mask.rows->ne[1];

        const auto & cells = v_cells[0];
        int32_t * data = (int32_t *) attn_mask.rows->data;

        const auto slices = get_kv_rows_slices(*ubatch, n_slices, n_swa, swa_type);
        if (hot) {
            // all cells of each block, the mask leaves out those of other sequences
            std::fill(data, data + n_rows*n_slices, -1);
            std::vector<std::pair<llama_pos, uint32_t>> blocks;
            for (int64_t s = 0; s < n_slices; ++s) {
                hot_get_blocks(slices[s].seq_ids, blocks);
                GGML_ASSERT((int64_t) blocks.size()*GGML_FA_HOT_BLOCK <= n_rows);
                int32_t * dst = data + s*n_rows;
                for (const auto & b : blocks) {
                    std::iota(dst, dst + GGML_FA_HOT_BLOCK, (int32_t) (b.second*GGML_FA_HOT_BLOCK));
                    dst += GGML_FA_HOT_BLOCK;
                }
            }
        } else {
            cells.get_seq_cells(slices, data, n_rows);
        }
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    if (attn_mask.raw && attn_mask.raw->buffer) {
        ggml_tensor * dst = attn_mask.raw;
        const int32_t * rows = attn_mask.rows && attn_mask.rows->buffer ? (const int32_t *) attn_mask.rows->data : nullptr;

        const uint32_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(!(ubatch->tree_parent && dst->type == GGML_TYPE_I32) && "a position mask cannot hold a draft tree");

        if (dst->type == GGML_TYPE_I32 && rows) {
            GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
            GGML_ASSERT(n_stream == 1);
            GGML_ASSERT(ggml_is_contiguous(dst));
            GGML_ASSERT(dst->ne[1] == 1 && dst->ne[2] == 1 && dst->ne[3] == attn_mask.rows->ne[1]);

            // see llama_non_causal_type, the causal order of one key per cell cannot express the other masks
            bool causal = causal_attn;
            if (!causal && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
                causal = swa_type == LLAMA_SWA_TYPE_NONE;
            }
            GGML_ASSERT(causal && swa_type == LLAMA_SWA_TYPE_NONE && !hparams.use_alibi);

            // logged at the first real use: fit and reserve passes build the graph but never set its inputs
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true)) {
                LLAMA_LOG_INFO("%s: FA position mask over kv rows: on (LLAMA_FA_POS_MASK_ROWS=1)\n", __func__);
            }

            set_input_attn_pos_mask_rows(ubatch, v_cells[0], rows, attn_mask.rows->ne[0], attn_mask.rows->ne[1],
                    attn_mask.block_uniform, (int32_t *) dst->data, dst->ne[0]);
            return;
        }

        if (dst->type == GGML_TYPE_I32) {
            GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
            GGML_ASSERT(rows == nullptr && attn_mask.kv_lo == 0);
            GGML_ASSERT(attn_mask.n_kv > 0);
            GGML_ASSERT(dst->ne[0] >= (int64_t) attn_mask.n_kv + n_tokens);
            GGML_ASSERT(dst->ne[1] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1);
            GGML_ASSERT(ubatch->n_seqs_unq == 1);

            const int64_t      n_kv   = attn_mask.n_kv;
            const llama_seq_id seq_id = ubatch->seq_id[0][0];
            const auto &       cells  = v_cells.at(seq_to_stream[seq_id]);
            const int64_t      n_cells = (int64_t) cells.size();

            // logged at the first real use: fit and reserve passes build the graph but never set its inputs
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true)) {
                LLAMA_LOG_INFO("%s: compact 1D FA position mask in use (LLAMA_FA_POS_MASK=1)\n", __func__);
            }

            int32_t * out = (int32_t *) dst->data;
            for (int64_t j = 0; j < n_kv; ++j) {
                out[j] = (j < n_cells && !cells.is_empty(j) && cells.seq_has(j, seq_id)) ? cells.pos_get(j) : -1;
            }
            for (uint32_t i = 0; i < n_tokens; ++i) {
                out[n_kv + i] = ubatch->pos[i];
            }
            for (int64_t j = n_kv + n_tokens; j < dst->ne[0]; ++j) {
                out[j] = -1;
            }
            return;
        }

        const int64_t n_kv     = dst->ne[0];
        const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

        GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

        std::vector<int32_t> cells_lo; // the columns of the mask are the cells from kv_lo on
        if (rows) {
            GGML_ASSERT(attn_mask.kv_lo == 0 && attn_mask.rows->ne[0] == n_kv && attn_mask.rows->ne[1] == n_stream);
        } else if (attn_mask.kv_lo > 0) {
            GGML_ASSERT(n_stream == 1 && attn_mask.kv_lo + n_kv <= (int64_t) v_cells[0].size());
            cells_lo.resize(n_kv);
            std::iota(cells_lo.begin(), cells_lo.end(), (int32_t) attn_mask.kv_lo);
            rows = cells_lo.data();
        }

        GGML_ASSERT(n_tokens%n_stream == 0);

        // n_tps == n_tokens_per_stream
        const int64_t n_tps = n_tokens/n_stream;

        // see llama_non_causal_type
        // only the SWA cache (or the SWA layers of a single cache) become non-causal
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
            causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
        }
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY) {
            causal_attn = swa_type != LLAMA_SWA_TYPE_NONE;
        }

        //const int64_t t_start = ggml_time_us();

        const args_set_input_attn_mask args = {
            /*.hparams          =*/ hparams,
            /*.ubatch           =*/ ubatch,
            /*.v_cells          =*/ v_cells,
            /*.seq_to_stream    =*/ seq_to_stream,
            /*.n_swa            =*/ n_swa,
            /*.swa_type         =*/ swa_type,
            /*.n_kv             =*/ n_kv,
            /*.n_stream         =*/ n_stream,
            /*.n_tps            =*/ n_tps,
            /*.rows             =*/ rows,
            /*.block_uniform    =*/ attn_mask.block_uniform,
        };

        if (dst->type == GGML_TYPE_F16) {
            set_input_attn_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
        } else {
            set_input_attn_mask_impl<float>(args, (float *) dst->data, causal_attn);
        }

        if (ubatch->tree_parent) {
            GGML_ASSERT(causal_attn && "draft trees need causal attention");
            if (dst->type == GGML_TYPE_F16) {
                set_input_attn_mask_tree<ggml_fp16_t>(args, last_cells, (ggml_fp16_t *) dst->data);
            } else {
                set_input_attn_mask_tree<float>(args, last_cells, (float *) dst->data);
            }
        }

        //const int64_t t_end = ggml_time_us();

        //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
    }
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

void llama_kv_cache::set_input_pos_rel_flat(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    const int64_t n_kv = dst->ne[0];
    GGML_ASSERT(dst->ne[1] == n_tokens);

    // [n_kv, n_tokens] in GLOBAL token order (stream-major, same as the KQ mask)
    for (int64_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        const llama_pos p1 = ubatch->pos[i];

        for (int64_t j = 0; j < n_kv; ++j) {
            // use the ACTUAL absolute position in the KV cell; physical slot order is not monotonic
            int32_t rel = (int32_t) extent;
            if (!cells.is_empty(j)) {
                const llama_pos d = p1 - cells.pos_get(j);
                if (d >= 0 && d < (llama_pos) extent) {
                    rel = (int32_t) d;
                }
            }

            data[i*n_kv + j] = (int32_t) (i*(extent + 1)) + rel;
        }
    }
}

void llama_kv_cache::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const {
    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    GGML_ASSERT(pool_idxs->ne[0] == kpool && tail_idxs->ne[0] == kpool);
    GGML_ASSERT(pool_mask->type == GGML_TYPE_F16);
    GGML_ASSERT(sinfo.idxs.size() == 1 && sinfo.idxs[0].size() == ubatch->n_tokens);

    const auto & cells = v_cells[0];

    const int64_t  n_tokens = ubatch->n_tokens;
    const int64_t  n_pool   = pool_idxs->ne[1];
    const uint32_t n_planes = hparams.n_pos_per_embd();
    GGML_ASSERT(pool_mask->ne[0] == n_pool && pool_pos->ne[0] == n_pool*n_planes && n_kv <= cells.size());

    // one pool per kpool consecutive tokens of each sequence of the ubatch, in sequence order
    // the order is the position, then the cell: the tokens of an image share their position with M-RoPE
    // sequences that share a prefix share its pools, a lone sequence has nothing to share
    std::vector<int32_t> idxs;
    std::vector<int32_t> first;
    std::map<std::vector<int32_t>, int32_t> pool_of;
    const bool dedup = ubatch->n_seqs_unq > 1;

    // the pool of each group of each sequence
    std::vector<std::vector<int32_t>> seq_pools(ubatch->n_seqs_unq);

    // the cells of each sequence in order, and the rank of each cell in its sequence
    std::vector<std::vector<int32_t>> order(ubatch->n_seqs_unq);
    std::vector<std::vector<int32_t>> rank (ubatch->n_seqs_unq);

    std::vector<std::pair<llama_pos, int32_t>> seq_cells;
    std::vector<int32_t> members(kpool);
    for (uint32_t s = 0; s < ubatch->n_seqs_unq; ++s) {
        const llama_seq_id seq_id = ubatch->seq_id_unq[s];

        seq_cells.clear();
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                seq_cells.emplace_back(cells.pos_get(j), (int32_t) j);
            }
        }
        if (!std::is_sorted(seq_cells.begin(), seq_cells.end())) {
            std::sort(seq_cells.begin(), seq_cells.end());
        }

        auto & ord = order[s];
        auto & rnk = rank[s];
        ord.resize(seq_cells.size());
        rnk.assign(n_kv, -1);
        for (size_t r = 0; r < seq_cells.size(); ++r) {
            ord[r] = seq_cells[r].second;
            rnk[ord[r]] = (int32_t) r;
        }

        for (int32_t g = 0; (size_t) (g + 1)*kpool <= ord.size(); ++g) {
            const auto beg = ord.begin() + g*kpool;
            const auto end = beg + kpool;
            int32_t k = (int32_t) first.size();
            if (dedup) {
                members.assign(beg, end);
                k = pool_of.try_emplace(members, k).first->second;
            }
            if (k == (int32_t) first.size()) {
                idxs.insert(idxs.end(), beg, end);
                first.push_back(*beg);
            }
            seq_pools[s].push_back(k);
        }
    }

    if ((int64_t) first.size() > n_pool) {
        GGML_ABORT("the ubatch has %zu pools, the graph has room for %lld", first.size(), (long long) n_pool);
    }

    // an unused pool is never picked, its score is -inf, but its members are still gathered: any cell does
    std::vector<int32_t> pool_idxs_data(kpool*n_pool, 0);
    std::copy(idxs.begin(), idxs.end(), pool_idxs_data.begin());

    // the pooled key is rotated at the position of its first member, the M-RoPE planes are t, y, x, t
    std::vector<int32_t> pool_pos_data(n_pool*n_planes, 0);
    for (size_t k = 0; k < first.size(); ++k) {
        const llama_pos t = cells.pos_get(first[k]);
        pool_pos_data[k] = t;
        if (n_planes == 4) {
            const auto & e = cells.ext_get(first[k]);
            pool_pos_data[1*n_pool + k] = e.y;
            pool_pos_data[2*n_pool + k] = e.x;
            pool_pos_data[3*n_pool + k] = t;
        }
    }

    std::vector<ggml_fp16_t> pool_mask_data(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
    std::vector<int32_t>     tail_idxs_data(kpool*n_tokens, 0);

    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    for (int64_t i = 0; i < n_tokens; ++i) {
        // a token shared by several sequences has the same history in each, so its first one stands for all
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        const uint32_t     s      = ubatch->seq_idx[seq_id];
        const int32_t      r      = rank[s][sinfo.idxs[0][i]];
        GGML_ASSERT(r >= 0);
        const int32_t      group  = r/kpool;

        // the token sees the full pools of its sequence before its own
        for (int32_t g = 0; g < group; ++g) {
            pool_mask_data[i*n_pool + seq_pools[s][g]] = zero;
        }

        // the token's own pool, up to the token itself, the token's cell again for the members it does not have yet
        for (int32_t m = 0; m < (int32_t) kpool; ++m) {
            const int32_t rm = group*(int32_t) kpool + m;
            tail_idxs_data[i*kpool + m] = rm <= r ? order[s][rm] : (int32_t) sinfo.idxs[0][i];
        }
    }

    ggml_backend_tensor_set(pool_idxs, pool_idxs_data.data(), 0, ggml_nbytes(pool_idxs));
    ggml_backend_tensor_set(pool_pos,  pool_pos_data.data(),  0, ggml_nbytes(pool_pos));
    ggml_backend_tensor_set(pool_mask, pool_mask_data.data(), 0, ggml_nbytes(pool_mask));
    ggml_backend_tensor_set(tail_idxs, tail_idxs_data.data(), 0, ggml_nbytes(tail_idxs));
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the PLE / Engram n-gram hashes need the token id
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent, uint32_t kv_lo) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    const int64_t n_kv = dst->ne[0];
    std::vector<int32_t> data(n_kv * ubatch->n_tokens);
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[i][0]));
        GGML_ASSERT(kv_lo + n_kv <= (int64_t) cells.size());
        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t distance = cells.is_empty(kv_lo + j) ? -1 : int64_t(ubatch->pos[i]) - cells.pos_get(kv_lo + j);
            data[i*n_kv + j] = distance >= 0 && distance < extent ? distance : extent;
        }
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

void llama_kv_cache::set_input_cell_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t kv_lo) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    // [n_kv, n_seq]: row s holds the keys of the cells for sequence s, the position of a cell of s, else -1 (empty, or
    // the cell of other sequences only); a query of s sees cell j iff 0 <= key <= its position, the causal KQ mask
    if (dst->ne[1] > 1) {
        GGML_ASSERT(v_cells.size() == 1 && dst->ne[2] == 1 && dst->ne[3] == 1);
        const int64_t n_kv  = dst->ne[0];
        const int64_t n_seq = dst->ne[1];
        const auto & cells = v_cells[0];
        GGML_ASSERT(kv_lo + n_kv <= (int64_t) cells.size() && n_seq <= LLAMA_MAX_SEQ);
        std::vector<int32_t> data(n_kv*n_seq, -1);
        for (int64_t j = 0; j < n_kv; ++j) {
            if (cells.is_empty(kv_lo + j)) {
                continue;
            }
            const llama_pos p = cells.pos_get(kv_lo + j);
            for (int64_t s = 0; s < n_seq; ++s) {
                if (cells.seq_has(kv_lo + j, s)) {
                    data[s*n_kv + j] = p;
                }
            }
        }
        ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
        return;
    }
    const int64_t n_kv = dst->ne[0];
    const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[0][0]));
    GGML_ASSERT(kv_lo + n_kv <= (int64_t) cells.size());
    std::vector<int32_t> data(n_kv);
    for (int64_t j = 0; j < n_kv; ++j) {
        data[j] = cells.is_empty(kv_lo + j) ? -1 : cells.pos_get(kv_lo + j);
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch, so the cells cover the tokens
    //       of this very ubatch as well, which is what we want
    // the nearest cell at or before a position also resolves M-RoPE gaps, where multiple tokens
    // share the same temporal pos

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    // same for a mixed ubatch
    const bool by_order = !ubatch.token || ubatch.is_mixed();

    std::vector<uint32_t> ord; // index in this sequence's position history
    std::unordered_map<llama_seq_id, std::vector<llama_pos>> seq_pos;

    if (by_order) {
        static const bool image_history = [] {
            const char * env = std::getenv("LLAMA_PLE_IMAGE_HISTORY");
            return !env || std::strcmp(env, "0") != 0;
        }();
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id seq_id = ubatch.seq_id[i][0];
            auto & v = seq_pos[seq_id];
            const llama_pos t = ubatch.pos[i];

            // Qwen4 image rows share one temporal position and one PLE token. A later
            // ubatch can start partway through that image. Prepend up to n earlier
            // rows, using the spatial order because the KV cells can wrap around.
            if (v.empty() && image_history && model.arch == LLM_ARCH_QWEN4EXP &&
                    ubatch.is_pos_2d() && (!ubatch.token || ubatch.type[i])) {
                llama_kv_cell_ext first;
                first.x = ubatch.pos[i + 2*n_tokens];
                first.y = ubatch.pos[i +   n_tokens];
                if (first.x != t || first.y != t) {
                    const auto & cells = v_cells[seq_to_stream[seq_id]];
                    const auto & index = cells.seq_pos_get(seq_id);
                    for (auto it = index.lower_bound({t, 0}); it != index.end() && it->first == t && v.size() < n; ++it) {
                        const auto & ext = cells.ext_get(it->second);
                        if (first.is_2d_gt(ext.x, ext.y)) {
                            v.push_back(t);
                        }
                    }
                }
            }
            ord[i] = v.size();
            v.push_back(t);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (by_order) {
                const auto & v = seq_pos[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: a token in the position history; k < 0: before the chunk
                p = k >= 0 ? v[k] : v[0] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
        }
    }
}

void llama_kv_cache::get_cells_in_pos_range(
        llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const {
    res.clear();
    if (p0 >= p1) {
        return;
    }

    const auto & cells = v_cells.at(seq_to_stream[seq_id]);
    const uint32_t lim = std::min<uint32_t>(n_kv, cells.size());

    for (uint32_t c = 0; c < lim; ++c) {
        if (cells.is_empty(c) || !cells.seq_has(c, seq_id)) {
            continue;
        }
        const llama_pos p = cells.pos_get(c);
        if (p >= p0 && p < p1) {
            res.push_back(c);
        }
    }
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        size_k_bytes += ggml_nbytes(layer.k);
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        size_v_bytes += layer.v ? ggml_nbytes(layer.v) : 0;
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * k,
                ggml_tensor * shift,
                ggml_tensor * rot,
                   uint32_t   il) const {
    const llama_rope_params rp = is_indexer ? model.get_rope_params_indexer(cparams, il) : model.get_rope_params(cparams, il);

    const auto rope_type = rp.type == LLAMA_ROPE_TYPE_MROPE || rp.type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : rp.type;

    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_k_gqa  = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int64_t n_cells       = ggml_nelements(k)/n_embd_k_gqa;

    if (!ggml_is_quantized(k->type) && !ggml_needs_scale(k->type) && !rot && !rp.k_norm) {
        // we rotate only the n_rot dimensions
        ggml_tensor * k_rope =
            ggml_view_3d(ctx, k,
                rp.n_rot, n_head_kv, n_cells,
                ggml_row_size(k->type, n_embd_head_k),
                ggml_row_size(k->type, n_embd_k_gqa),
                ggml_row_size(k->type, rp.n_offs));

        return ggml_rope_ext_inplace(ctx, k_rope,
                shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    // convert to f32 -> RoPE -> convert back, on whole rows as a head is not always a multiple of the block size
    ggml_tensor * tmp = ggml_reshape_3d(ctx, ggml_cast(ctx, k, GGML_TYPE_F32), n_embd_head_k, n_head_kv, n_cells);

    // rotate back
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    // the RMS norm commutes with RoPE, but the weight does not
    if (rp.k_norm) {
        tmp = ggml_div(ctx, tmp, rp.k_norm);
    }

    tmp = ggml_rope_ext(ctx, tmp,
            shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    if (rp.n_offs > 0) {
        tmp = ggml_rope_set_offset(tmp, rp.n_offs);
    }

    if (rp.k_norm) {
        tmp = ggml_mul(ctx, tmp, rp.k_norm);
    }

    // rotate fwd
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    return ggml_cpy(ctx, tmp, k);
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]
    ggml_tensor * k_shift_hot = nullptr; // I32 [rows of the pool]
    const std::vector<int32_t> * only = nullptr; // these blocks of the pool, nullptr: all

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift && k_shift->buffer) {
        kv_self->set_input_k_shift(k_shift);
    }
    if (k_shift_hot && k_shift_hot->buffer) {
        kv_self->set_input_k_shift_hot(k_shift_hot, only);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx, const std::vector<int32_t> * hot_only) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    GGML_ASSERT(!other);

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) get_size()*n_stream);
    ggml_set_input(inp->k_shift);
    if (hot) {
        inp->k_shift_hot = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, int64_t(hot->n_slots)*GGML_FA_HOT_BLOCK);
        ggml_set_input(inp->k_shift_hot);
        inp->only = hot_only;
    }

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        if (!hparams.has_rope(il)) {
            continue;
        }

        if (!hot_only) {
            ggml_tensor * cur = build_rope_shift(cparams, ctx, layer.k, inp->k_shift, layer.k_rot, il);

            ggml_build_forward_expand(gf, cur);
        }

        if (hot) {
            ggml_tensor * rows = hot->layers[&layer - layers.data()].k_rows;
            ggml_build_forward_expand(gf, build_rope_shift(cparams, ctx, rows, inp->k_shift_hot, layer.k_rot, il));
        }
    }

    res->add_input(std::move(inp));

    return gf;
}

// in the stream count of a saved state: it comes from a cache with a KV window, each stream has the runs of cells it was in
static constexpr uint32_t LLAMA_KV_STATE_WINDOW = 1u << 30;

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    const uint32_t n_stream_flags = n_stream | (hot ? LLAMA_KV_STATE_WINDOW : 0);
    io.write(&n_stream_flags, sizeof(n_stream_flags));

    if (io.layout_only()) {
        io.write(&n_swa, sizeof(n_swa));
        io.write(&swa_type, sizeof(swa_type));
        state_write_data(io, { 0, {} });
        return;
    }

    // a checkpoint of the window (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) stays as small as the window
    const bool keep_all = swa_full && !(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            bool add_cell = true;

            add_cell = add_cell && !cells.is_empty(i);
            add_cell = add_cell && (seq_id == -1 || cells.seq_has(i, seq_id));

            // check the cell is not SWA-masked
            if (add_cell && seq_id != -1) {
                const bool is_masked = !keep_all && llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(seq_id));

                add_cell = !is_masked;
            }

            if (add_cell) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        if (hot) {
            const uint32_t n_runs = cr.data.size();
            io.write(&n_runs, sizeof(n_runs));
            for (const auto & range : cr.data) {
                const uint32_t run[2] = { range.first, range.second };
                io.write(run, sizeof(run));
            }
        }

        state_write_meta(io, cr, seq_id);
        state_write_data(io, cr);
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    const bool has_runs = n_stream_cur & LLAMA_KV_STATE_WINDOW;
    if (has_runs && !hot) {
        throw std::runtime_error("the state was saved with a KV window (--kv-window), this cache has none");
    }
    n_stream_cur &= ~LLAMA_KV_STATE_WINDOW;
    if (n_stream_cur != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here
    // clear() resets all streams at once, so doing it per stream below would keep only the last one
    if (seq_id == -1) {
        clear(true);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            if (sinfos_in && !(*sinfos_in)[s].empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        slot_info sinfo;

        // with a KV window the types are kept per block of cells: use the same cells, or cells a whole number of blocks away
        slot_info sinfo_runs;
        if (has_runs) {
            uint32_t n_runs;
            io.read(&n_runs, sizeof(n_runs));
            if (n_runs > cell_count) {
                throw std::runtime_error("failed to restore kv cache: invalid cell layout");
            }
            std::vector<uint32_t> saved;
            for (uint32_t i = 0; i < n_runs; ++i) {
                uint32_t run[2];
                io.read(run, sizeof(run));
                if (run[0] >= run[1] || run[1] - run[0] > cell_count - saved.size()) {
                    throw std::runtime_error("failed to restore kv cache: invalid cell layout");
                }
                for (uint32_t c = run[0]; c < run[1]; ++c) {
                    saved.push_back(c);
                }
            }
            if (seq_id != -1 && !sinfos_in && saved.size() == cell_count) {
                seq_rm(seq_id, -1, -1);
                sinfo_runs = hot_find_cells(strm, saved);
            }
        }
        const slot_info * sinfo_in = sinfos_in ? &(*sinfos_in)[s] : sinfo_runs.empty() ? nullptr : &sinfo_runs;

        bool res = true;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfo_in);

        try {
            res = res && state_read_data(io, strm, cell_count, sinfo);
        } catch (...) {
            res = false;
        }

        if (!res) {
            state_clear(seq_id, strm, sinfo);
            throw std::runtime_error("failed to restore kv cache");
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
    }
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (has_cell_ext()) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, sizeof(ext));
            }

            for (const auto & seq_id : seq_ids) {
                io.write(&seq_id, sizeof(seq_id));
            }
        }
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    if (hot) {
        state_write_data_hot(io, cr);
        return;
    }

    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = layers.size();

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));
    io.write(&n_rot_k, sizeof(n_rot_k));
    io.write(&n_rot_v, sizeof(n_rot_v));

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[cr.strm];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            llama_kv_cache_restore_need = cell_count;
            return false;
        }

        seq_rm(dest_seq_id, -1, -1);

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        // the ext as it was saved, to put back after apply_ubatch()
        std::vector<llama_kv_cell_ext> exts;
        if (has_cell_ext()) {
            exts.resize(cell_count);
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));

                if (hparams.n_pos_per_embd() > 1) {
                    ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                    ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
                }

                // apply_ubatch() below restores ext.tok from the ubatch tokens
                ubatch.token[i] = ext.tok;

                exts[i] = ext;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held
            // anything else in the way is a cache that had already drifted, which this restore must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || !cells.is_empty(idx)) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    // nothing was taken: with the layout left set, the caller would wipe the cells of the sequence that holds them
                    sinfo.clear();
                    return false;
                }
            }
        } else {
            sinfo = find_slot(ubatch, false);
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  cell_count);
                llama_kv_cache_restore_need = cell_count;
                return false;
            }
        }

        // note: apply_ubatch() rebuilds llama_kv_cell_ext from the ubatch
        //       only ext.tok and the M-RoPE 2D position round-trip through it
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);

        // apply_ubatch() takes the 2D position from the ubatch, and that ubatch is built with this
        // cache's own n_pos_per_embd. a cache that does not use M-RoPE itself but mirrors one that
        // does (the qwen4exp QSA indexer) would drop x and y. put the saved ext back instead, which
        // is what the whole-context path below already does.
        for (uint32_t i = 0; i < (uint32_t) exts.size(); ++i) {
            cells.ext_set(sinfo.idxs[0][i], exts[i]);
        }

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            llama_kv_cache_restore_need = cell_count;
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

// runs of adjacent cells: from inclusive, to exclusive - same convention as cell_ranges_t
struct cell_run { uint32_t from; uint32_t to; };

static std::vector<cell_run> cell_runs(const uint32_t * idxs, uint32_t n) {
    std::vector<cell_run> runs;
    uint32_t i0 = 0;
    while (i0 < n) {
        uint32_t i1 = i0 + 1;
        while (i1 < n && idxs[i1] == idxs[i1 - 1] + 1) {
            ++i1;
        }
        runs.push_back({idxs[i0], idxs[i1 - 1] + 1});
        i0 = i1;
    }
    return runs;
}

llama_kv_cache::slot_info llama_kv_cache::hot_find_cells(uint32_t strm, const std::vector<uint32_t> & saved) const {
    const auto & cells = v_cells[strm];
    const int64_t first = saved.front()/GGML_FA_HOT_BLOCK;
    const int64_t last  = saved.back();
    // the same cells first, then the other places from the start of the cache
    // with whole blocks of their own if possible (see hot_find_slot)
    for (const bool own : { true, false })
    for (int64_t k = -1; k*GGML_FA_HOT_BLOCK < (int64_t) cells.size(); ++k) {
        const int64_t offs = k < 0 ? 0 : (k - first)*GGML_FA_HOT_BLOCK;
        if (last + offs >= (int64_t) cells.size()) {
            continue;
        }
        const auto free = [&](uint32_t c) {
            if (!own) {
                return cells.is_empty(c + offs);
            }
            const uint32_t i0 = (c + offs)/GGML_FA_HOT_BLOCK*GGML_FA_HOT_BLOCK;
            for (uint32_t i = i0; i < i0 + GGML_FA_HOT_BLOCK && i < cells.size(); ++i) {
                if (!cells.is_empty(i)) {
                    return false;
                }
            }
            return true;
        };
        uint32_t checked = UINT32_MAX;
        if (std::all_of(saved.begin(), saved.end(), [&](uint32_t c) {
                if (own && c/GGML_FA_HOT_BLOCK == checked) {
                    return true;
                }
                checked = c/GGML_FA_HOT_BLOCK;
                return free(c);
            })) {
            slot_info res;
            res.s0 = strm;
            res.s1 = strm;
            res.resize(1);
            res.strm[0] = strm;
            for (const uint32_t c : saved) {
                res.idxs[0].push_back(c + offs);
            }
            return res;
        }
    }
    LLAMA_LOG_WARN("%s: no free cells in the layout of the saved state, its KV window can move by part of a block\n", __func__);
    return {};
}

// The state of a cache with a KV window: the header has 2 | v_trans, then one byte per cell
// (0: cold, 1: hot, 2: cold, but the pool still has its rows). Each layer has the rows of the cells 0 and 2 in the type of the cache,
// then those of the cells 1 and 2 in the type of the pool, first for all K, then for all V.
void llama_kv_cache::state_write_data_hot(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const uint32_t flags    = 2;
    const uint32_t n_layer  = layers.size();
    const int32_t  type_hot = hot->params.type;

    io.write(&flags,   sizeof(flags));
    io.write(&n_layer, sizeof(n_layer));
    io.write(&n_rot_k, sizeof(n_rot_k));
    io.write(&n_rot_v, sizeof(n_rot_v));
    io.write(&type_hot, sizeof(type_hot));

    // rows of the stream in the cache, rows of the pool or of a block that is in host memory
    struct run { size_t row; size_t n; int32_t block; };
    std::vector<uint8_t> is_hot;
    std::vector<run> runs[2];
    const auto add = [&](int h, size_t r, int32_t block) {
        if (!runs[h].empty() && runs[h].back().row + runs[h].back().n == r && runs[h].back().block == block) {
            runs[h].back().n++;
        } else {
            runs[h].push_back({ r, 1, block });
        }
    };
    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            const int32_t block = cr.strm*hot->n_blocks + i/GGML_FA_HOT_BLOCK;
            const int64_t held  = hot->held_row(cr.strm, i);
            const uint8_t kind  = !hot->alive(block) ? 0 : hot->is_hot[block] ? 1 : 2;
            is_hot.push_back(kind);
            if (kind != 1) {
                add(0, i, -1);
            }
            if (kind != 0) {
                add(1, held >= 0 ? held : i%GGML_FA_HOT_BLOCK, held >= 0 ? -1 : block);
            }
        }
    }
    if (!is_hot.empty()) {
        io.write(is_hot.data(), is_hot.size());
    }
    std::vector<uint8_t> rows;

    for (const bool is_v : { false, true }) {
        for (size_t il = 0; il < layers.size(); ++il) {
            const ggml_tensor * full = is_v ? layers[il].v : layers[il].k;
            if (!full) {
                continue;
            }
            ggml_tensor * src[2] = {
                is_v ? layers[il].v_stream[cr.strm] : layers[il].k_stream[cr.strm],
                is_v ? hot->layers[il].v_rows       : hot->layers[il].k_rows,
            };
            const int32_t  type = full->type;
            const uint64_t row  = full->nb[1];
            io.write(&type, sizeof(type));
            io.write(&row,  sizeof(row));
            for (int h = 0; h < 2; ++h) {
                for (const auto & r : runs[h]) {
                    if (r.block < 0) {
                        io.write_tensor(src[h], r.row*src[h]->nb[1], r.n*src[h]->nb[1]);
                    } else {
                        rows.resize(r.n*src[h]->nb[1]);
                        hot->rows_get(r.block, il, is_v, r.row, r.n, rows.data());
                        io.write(rows.data(), rows.size());
                    }
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_data_hot(llama_io_read_i & io, uint32_t strm, const slot_info & sinfo, uint32_t flags,
        uint32_t n_rot_k_ref, uint32_t n_rot_v_ref) {
    if (flags != 0 && flags != 2) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }
    if (n_rot_k_ref != n_rot_k || n_rot_v_ref != n_rot_v) {
        LLAMA_LOG_ERROR("%s: incompatible key or value rotation\n", __func__);
        return false;
    }

    const auto & cells = v_cells[strm];
    const auto & idxs  = sinfo.idxs[0];

    // a state without a window has cold cells only
    std::vector<uint8_t> is_hot(idxs.size(), 0);
    if (flags == 2) {
        int32_t type_hot;
        io.read(&type_hot, sizeof(type_hot));
        if (type_hot != (int32_t) hot->params.type) {
            LLAMA_LOG_ERROR("%s: mismatched type of the KV window (%d instead of %d)\n", __func__, type_hot, (int) hot->params.type);
            return false;
        }
        io.read(is_hot.data(), is_hot.size());
    }

    // the blocks that get a pool row have to be in the pool; other tokens they already hold move with them
    std::vector<uint32_t> n_restored(hot->n_blocks, 0);
    std::vector<uint8_t>  any_hot (hot->n_blocks, 0);
    std::vector<uint8_t>  all_kept(hot->n_blocks, 1);
    std::vector<int32_t>  keep;
    for (size_t i = 0; i < idxs.size(); ++i) {
        const uint32_t b = idxs[i]/GGML_FA_HOT_BLOCK;
        n_restored[b]++;
        any_hot[b]  |= is_hot[i] == 1;
        all_kept[b] &= is_hot[i] == 2;
    }
    const auto first_block = strm*hot->n_blocks;
    for (uint32_t b = 0; b < hot->n_blocks; ++b) {
        if (n_restored[b] && (any_hot[b] || all_kept[b])) {
            keep.push_back(first_block + b);
        }
    }
    hot->sync();
    for (const int32_t block : keep) {
        const uint32_t b = block - first_block;
        uint32_t n_used = 0;
        for (uint32_t i = b*GGML_FA_HOT_BLOCK; i < std::min<uint32_t>((b + 1)*GGML_FA_HOT_BLOCK, cells.size()); ++i) {
            n_used += !cells.is_empty(i);
        }
        const bool shared = n_used > n_restored[b];
        const bool was    = hot->alive(block);
        if (hot->acquire_host(block, shared) && !was && !shared && all_kept[b]) {
            hot->is_hot[block]    = 0; // it had left the window: read from the cache, the better rows are kept
            hot->converted[block] = 1;
            hot->map[block]       = -1;
        }
    }
    for (uint32_t b = 0; b < hot->n_blocks; ++b) {
        // the rows go to both places only where the block came back as it was; in a block that was in use the pool has them
        const int32_t block = first_block + b;
        if (n_restored[b] && hot->alive(block) && !(!hot->is_hot[block] && all_kept[b])) {
            hot->is_hot[block]    = 1;
            hot->map[block]       = hot->held[block];
            hot->converted[block] = 0;
        }
    }

    std::vector<uint8_t> src;
    std::vector<uint8_t> dst;
    for (const bool is_v : { false, true }) {
        for (size_t il = 0; il < layers.size(); ++il) {
            ggml_tensor * cache = is_v ? layers[il].v_stream[strm] : layers[il].k_stream[strm];
            if (!cache) {
                continue;
            }
            ggml_tensor * pool = is_v ? hot->layers[il].v_rows : hot->layers[il].k_rows;
            int32_t  type;
            uint64_t row;
            io.read(&type, sizeof(type));
            io.read(&row,  sizeof(row));
            if (type != (int32_t) cache->type || row != cache->nb[1]) {
                LLAMA_LOG_ERROR("%s: mismatched %s type or row size (layer %u)\n", __func__, is_v ? "value" : "key", layers[il].il);
                return false;
            }
            for (int h = 0; h < 2; ++h) {
                ggml_tensor * from = h ? pool : cache; // type of the rows in the state
                const auto block_of = [&](size_t j) { return (int32_t) (first_block + idxs[j]/GGML_FA_HOT_BLOCK); };
                const auto in_part = [&](size_t j) { return is_hot[j] == 2 || is_hot[j] == h; };
                // where row j goes: the better rows of its block (>= 0), the cache (-1), or nowhere (-2) as the other part has the better copy
                const auto place = [&](size_t j) -> int64_t {
                    const int32_t block = block_of(j);
                    const bool    alive = hot->alive(block);
                    if (is_hot[j] != 2) {
                        return alive ? block : -1;
                    }
                    return h == 0 ? (!alive || !hot->is_hot[block] ? -1 : -2) : (alive ? block : -2);
                };
                for (size_t i = 0; i < idxs.size(); ) {
                    if (!in_part(i)) {
                        ++i;
                        continue;
                    }
                    const int64_t p0 = place(i);
                    size_t n = 1;
                    for (size_t j = i + 1; j < idxs.size() && in_part(j) && idxs[j] == idxs[i] + n &&
                            place(j) == p0; ++j) {
                        n++;
                    }
                    ggml_tensor * to = p0 >= 0 ? pool : cache;
                    if (p0 == -1 && to == from) {
                        io.read_tensor(to, idxs[i]*to->nb[1], n*to->nb[1]);
                    } else {
                        src.resize(n*from->nb[1]);
                        io.read(src.data(), src.size());
                        if (p0 != -2) {
                            dst.resize(n*to->nb[1]);
                            llama_kv_hot::convert(from->type, src.data(), to->type, dst.data(), n, from->ne[0]);
                            if (p0 >= 0) {
                                hot->rows_set(p0, il, is_v, idxs[i]%GGML_FA_HOT_BLOCK, n, dst.data());
                            } else {
                                ggml_backend_tensor_set(to, dst.data(), idxs[i]*to->nb[1], dst.size());
                            }
                        }
                    }
                    i += n;
                }
            }
        }
    }
    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    auto & cells = v_cells[strm];

    // batch the scatter reads per contiguous run of destination indices
    // contiguous cells yield a single run covering the whole block
    const auto runs = cell_runs(sinfo.idxs[0].data(), cell_count);

    uint32_t v_trans;
    uint32_t n_layer;
    uint32_t n_rot_k_ref;
    uint32_t n_rot_v_ref;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));
    io.read(&n_rot_k_ref, sizeof(n_rot_k_ref));
    io.read(&n_rot_v_ref, sizeof(n_rot_v_ref));

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        llama_kv_cache_restore_need = cell_count;
        return false;
    }

    if (hot) {
        return state_read_data_hot(io, strm, sinfo, v_trans, n_rot_k_ref, n_rot_v_ref);
    }

    if (v_trans > 1) {
        LLAMA_LOG_ERROR("%s: the state was saved with a KV window (--kv-window), this cache has none\n", __func__);
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    if (n_rot_k_ref != n_rot_k) {
        LLAMA_LOG_ERROR("%s: incompatible key rotation (%u instead of %u)\n", __func__, n_rot_k_ref, n_rot_k);
        return false;
    }

    if (n_rot_v_ref != n_rot_v) {
        LLAMA_LOG_ERROR("%s: incompatible value rotation (%u instead of %u)\n", __func__, n_rot_v_ref, n_rot_v);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        for (const auto & r : runs) {
            io.read_tensor(k, (size_t) r.from * k_size_row, (size_t) (r.to - r.from) * k_size_row);
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            for (const auto & r : runs) {
                io.read_tensor(v, (size_t) r.from * v_size_row, (size_t) (r.to - r.from) * v_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
                    const size_t dst_offset = ((size_t) r.from + j * cells.size()) * v_size_el;
                    io.read_tensor(v, dst_offset, (size_t) (r.to - r.from) * v_size_el);
                }
            }
        }
    }

    return true;
}

void llama_kv_cache::state_clear(llama_seq_id seq_id) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const uint32_t strm = seq_to_stream[seq_id];

    const auto & cells = v_cells[strm];

    slot_info sinfo;
    sinfo.s0 = strm;
    sinfo.s1 = strm;
    sinfo.resize(1);
    sinfo.strm[0] = strm;

    // a cell that another sequence still uses keeps its data
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_has(i, seq_id) && cells.seq_count(i) == 1) {
            sinfo.idxs[0].push_back(i);
        }
    }

    state_clear(seq_id, strm, sinfo);
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
void llama_kv_cache::state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

    // zero the K/V data of the failed restore attempt - the attention can still read the data of free cells
    if (sinfo.empty() || sinfo.size() == 0) {
        return;
    }

    const auto & cells = v_cells[strm];

    // one call per run of adjacent cells: a device waits for each call, and one per cell and layer kept the server busy for seconds
    const auto runs = cell_runs(sinfo.idxs[0].data(), sinfo.size());

    for (const auto & layer : layers) {
        auto * k = layer.k_stream[strm];

        const size_t k_size_row = ggml_row_size(k->type, hparams.n_embd_k_gqa(layer.il));

        for (const auto & r : runs) {
            ggml_backend_tensor_memset(k, 0, r.from * k_size_row, (r.to - r.from) * k_size_row);
        }
    }

    for (const auto & layer : layers) {
        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(layer.il);

        auto * v = layer.v_stream[strm];
        if (!v) {
            continue;
        }

        if (!v_trans) {
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);

            for (const auto & r : runs) {
                ggml_backend_tensor_memset(v, 0, r.from * v_size_row, (r.to - r.from) * v_size_row);
            }
        } else if (cells.get_used() == 0) {
            // no other sequence is left: one call, not one per element of a row
            ggml_backend_tensor_memset(v, 0, 0, ggml_nbytes(v));
        } else {
            const size_t v_size_el = ggml_type_size(v->type);

            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
                    ggml_backend_tensor_memset(v, 0, ((size_t) r.from + j * cells.size()) * v_size_el, (r.to - r.from) * v_size_el);
                }
            }
        }
    }
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    n_kv = kv->get_size();

    // worst case for graph reservation, only a unified cache splits into per-sequence lists
    n_kv_rows = kv->get_n_stream() == 1 && !(kv->get_hot() && n_kv % GGML_FA_HOT_BLOCK) ? n_kv : 0;
    kv->hot_reserve();

    const uint32_t n_stream = kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);

        return true;
    }

    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    kv->kv_resident_update(sinfos[i_cur]);
    n_kv      = kv->get_n_kv(sinfos[i_cur]);
    {
        uint32_t n = n_kv;
        kv->get_kv_range(ubatches[i_cur], kv_lo, n);
        n_kv = n;
    }
    n_kv_rows = kv->get_n_kv_rows(ubatches[i_cur]);
    kv->hot_update(sinfos[i_cur], n_kv, ubatches[i_cur]);

    i_pos_contiguous = SIZE_MAX;

    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

uint32_t llama_kv_cache_context::get_size() const {
    return kv->get_size();
}

uint32_t llama_kv_cache_context::get_n_kv_pos_contiguous() const {
    if (ubatches.empty() || sinfos.empty() || i_cur >= ubatches.size() || i_cur >= sinfos.size()) {
        // reserve the banded path; the dense fallback is unallocatable at large n_ctx
        if (kv != nullptr && lctx == nullptr && kv->get_n_stream() == 1) {
            return n_kv;
        }
        return 0;
    }

    // memoized per ubatch: every layer of the graph asks
    if (i_pos_contiguous != i_cur) {
        n_pos_contiguous = [&]() -> uint32_t {
            // counted from the first cell of the views, see llama_kv_cache::get_kv_range
            const uint32_t end    = kv->get_n_kv_pos_contiguous(sinfos[i_cur], ubatches[i_cur]);
            const uint32_t result = end > kv_lo ? end - kv_lo : 0;
            return result <= (uint32_t) n_kv ? result : 0;
        }();
        i_pos_contiguous = i_cur;
    }
    return n_pos_contiguous;
}

uint32_t llama_kv_cache_context::get_n_kv_rows_window(uint32_t n_tokens) const {
    if (n_tokens > 16 || kv->get_n_swa() == 0) {
        return 0;
    }

    // no ubatches: the worst case for the graph reservation, with the list as long as the cache
    return ubatches.empty() || (int64_t) n_kv_rows < (int64_t) n_kv ? n_kv_rows : 0;
}

void llama_kv_cache_context::note_kv_rows(const ggml_tensor * rows) const {
    if (kv->get_hot() && llama_kv_hot_graph::current()) {
        llama_kv_hot_graph::current()->note_rows(rows, kv->get_hot());
    }
}

uint32_t llama_kv_cache_context::get_n_kv_rows() const {
    // LLAMA_KV_ROWS_SHORTER=1 (default off): with one chat the lists name nearly every cell in use, and reading through them is only slower than
    // the masked attention (Qwen3.8-27B with q8_0 K/V on an RTX 4090, 100K tokens: 0.98x). Then no lists; with no ubatches (the graph
    // reservation) as before, and for batches of several chats. The k-pool selection and a cache with hot cells need the lists, and models with
    // sliding window layers keep them
    static const bool shorter = [] { const char * e = getenv("LLAMA_KV_ROWS_SHORTER"); return e != nullptr && atoi(e) != 0; }();
    if (shorter && !ubatches.empty() && ubatches[i_cur].n_seqs_unq == 1 && !kv->get_hot() && kv->rows_optional() &&
            16*(int64_t) n_kv_rows >= 15*(int64_t) n_kv) {
        return 0;
    }
    return n_kv_rows;
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    return kv->get_k(ctx, il, n_kv, sinfos[i_cur], kv_lo);
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    return kv->get_v(ctx, il, n_kv, sinfos[i_cur], kv_lo);
}

ggml_tensor * llama_kv_cache_context::get_k_scale(int32_t il) const {
    return kv->get_k_scale(il);
}

ggml_tensor * llama_kv_cache_context::get_v_scale(int32_t il) const {
    return kv->get_v_scale(il);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_k_rot() const {
    return kv->get_k_rot();
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_v_rot() const {
    return kv->get_v_rot();
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_attn_mask(attn_mask, ubatch, causal_attn);
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::set_input_pos_rel_flat(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    kv->set_input_pos_rel_flat(dst, ubatch, extent);
}

void llama_kv_cache_context::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, uint32_t kpool) const {
    kv->set_input_kpool(pool_idxs, pool_pos, pool_mask, tail_idxs, ubatch, sinfos[i_cur], kpool, n_kv);
}

void llama_kv_cache_context::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    kv->set_input_relative_pos(dst, ubatch, extent, kv_lo);
}

void llama_kv_cache_context::set_input_cell_pos(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_cell_pos(dst, ubatch, kv_lo);
}

void llama_kv_cache_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    kv->get_prev_tokens(ubatch, n, res);
}
