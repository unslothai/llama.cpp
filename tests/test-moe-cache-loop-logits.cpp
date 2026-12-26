// SPDX-License-Identifier: AGPL-3.0-only
// The MoE cache shares the slots of looped layers: on a mock Inkling-2-Loop model (4 physical layers, core [1, 3) looped
// 3 times = 8 MoE layer visits) every visit of a core layer reads the slots of the first visit (phys_il). The later visits
// hold views of the shared weights and scales (llama_model_shared_host_views), so the owner lookup has to compare the
// weights behind the views: with pointer equality on the views every visit got its own slots (8 layers, 8 visits).
// The mock GPU backend and the model builder are those of test-moe-early-resident.
// Prompt batches (> 32 tokens) copy the cached experts on the device and upload the others: test_prompt_copies checks the logits
// against a context without the cache, and that the later visits also copy their cached experts (LLAMA_MOE_CACHE_LOOP_COPY=1).
// test_smallest_cache: the minimum of --moe-cache-mib auto counts a looped layer once, as the cache does, and a cache of that size
// gives the logits of a large one, also with a full ubatch of 2048 tokens and with two sequences.
#include "common.h"
#include "ggml.h"
#include "../ggml/src/ggml-impl.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#ifdef __clang__
#pragma clang diagnostic ignored "-Wkeyword-macro"
#endif
#define private public
#include "../src/llama-moe-cache.h"
#include "../src/llama-model.h"
#include "../src/llama-context.h"
#undef private
#include "../src/llama-ext.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Deferred Multi-Stream MockGPU Backend:
//   - Separate non-host device buffer type ("MockGPU") and pinned host buffer
//     type ("MockGPU_Host"), plus ggml_backend_register_host_buffer procs so
//     moe_cache_pins::pin() exercises real mmap pinning.
//   - True deferred FIFO stream queues (stream 0 = main compute stream,
//     stream 1+ = async hardware DMA copy stream) with point-in-time event
//     snapshots, raw host-pointer reads on deferred H2D copies, and optional
//     adversarial copy-stream-first draining while Pass A is still queued on
//     main_stream.
// ---------------------------------------------------------------------------

struct MockStream;

struct MockEventData {
    MockStream * stream     = nullptr;
    uint64_t     target_seq = 0;
};

struct MockCmd {
    uint64_t              seq = 0;
    std::function<void()> fn;
};

struct MockMetrics {
    bool     recording              = false;
    bool     adversarial_copy_first = true;
    bool     inject_stale_eviction  = false;
    uint64_t main_full_syncs        = 0;
    uint64_t event_syncs            = 0;
    uint64_t copy_stream_h2d_calls  = 0;
    uint64_t copy_stream_h2d_bytes  = 0;
    uint64_t main_stream_h2d_calls  = 0;
    uint64_t main_stream_d2h_calls  = 0;
    uint64_t mul_mat_id_execs       = 0;
    uint64_t graph_compute_calls    = 0;
    uint64_t uid_key_collisions     = 0;
    uint64_t pinned_host_regs       = 0;
    uint64_t expert_h2d_bytes       = 0; // uploads of at least expert_min_size
    uint64_t expert_min_size        = UINT64_MAX;

    std::unordered_map<uint64_t, uint64_t> key_to_uid;
    std::unordered_map<uint64_t, uint64_t> uid_to_key;

    void reset_step_counters() {
        main_full_syncs       = 0;
        event_syncs           = 0;
        copy_stream_h2d_calls = 0;
        copy_stream_h2d_bytes = 0;
        main_stream_h2d_calls = 0;
        main_stream_d2h_calls = 0;
        mul_mat_id_execs      = 0;
        graph_compute_calls   = 0;
        uid_key_collisions    = 0;
        key_to_uid.clear();
        uid_to_key.clear();
    }
};

static MockMetrics g_metrics;

static uint64_t sim_cuda_graph_key(const ggml_cgraph * cgraph) {
    if (cgraph->n_nodes == 0) {
        return 0;
    }
    uint64_t key = (uint64_t) (uintptr_t) cgraph->nodes[0];
    auto mix = [&key](uint64_t v) {
        key = (key ^ v) * 0x100000001b3ull;
    };
    mix((uint64_t) cgraph->n_nodes);
    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        mix((uint64_t) cgraph->nodes[0]->ne[d]);
        mix((uint64_t) cgraph->nodes[cgraph->n_nodes - 1]->ne[d]);
    }
    return key;
}

struct MockStream {
    int                   stream_id = 0;
    bool                  is_main   = false;
    ggml_backend_t        cpu_exec  = nullptr;
    uint64_t              next_seq  = 1;
    uint64_t              done_seq  = 0;
    bool                  draining  = false;
    std::deque<MockCmd>   cmds;

    uint64_t enqueue(std::function<void()> fn) {
        const uint64_t s = next_seq++;
        cmds.push_back({ s, std::move(fn) });
        return s;
    }

    void drain_until(uint64_t target) {
        if (draining) {
            return;
        }
        draining = true;
        while (!cmds.empty() && cmds.front().seq <= target) {
            MockCmd c = std::move(cmds.front());
            cmds.pop_front();
            c.fn();
            done_seq = c.seq;
        }
        draining = false;
    }

    void drain_all() {
        drain_until(UINT64_MAX);
    }
};

static std::vector<MockStream *> g_live_streams;
static int                       g_next_stream_id = 0;

static void drain_all_live_streams() {
    for (MockStream * s : g_live_streams) {
        s->drain_all();
    }
}

// Buffer implementation (separates non-host device memory from pinned host memory)
struct MockBufCtx {
    void * base    = nullptr;
    size_t size    = 0;
    bool   is_host = false;
};

static void mock_buf_free(ggml_backend_buffer_t buffer) {
    drain_all_live_streams();
    auto * ctx = static_cast<MockBufCtx *>(buffer->context);
    free(ctx->base);
    delete ctx;
}

static void * mock_buf_get_base(ggml_backend_buffer_t buffer) {
    return static_cast<MockBufCtx *>(buffer->context)->base;
}

static void mock_buf_memset_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    drain_all_live_streams();
    memset((char *) tensor->data + offset, value, size);
}

static void mock_buf_set_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    drain_all_live_streams();
    memcpy((char *) tensor->data + offset, data, size);
}

static void mock_buf_get_tensor(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    drain_all_live_streams();
    memcpy(data, (const char *) tensor->data + offset, size);
}

static bool mock_buf_cpy_tensor(ggml_backend_buffer_t, const ggml_tensor * src, ggml_tensor * dst) {
    drain_all_live_streams();
    if (ggml_is_contiguous(src) && ggml_is_contiguous(dst) && ggml_nbytes(src) == ggml_nbytes(dst)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;
}

static void mock_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    drain_all_live_streams();
    auto * ctx = static_cast<MockBufCtx *>(buffer->context);
    if (ctx->base && ctx->size > 0) {
        memset(ctx->base, value, ctx->size);
    }
}

static ggml_backend_buffer_i g_mock_buf_iface = {};

static ggml_backend_dev_t g_mock_dev = nullptr;

static ggml_backend_buffer_t mock_alloc_buf_common(ggml_backend_buffer_type_t buft, size_t size, bool is_host) {
    const size_t alloc_sz = std::max<size_t>(size, 64);
    void * mem = nullptr;
    if (posix_memalign(&mem, 64, alloc_sz) != 0 || mem == nullptr) {
        return nullptr;
    }
    memset(mem, 0, alloc_sz);
    auto * ctx   = new MockBufCtx{ mem, size, is_host };
    return ggml_backend_buffer_init(buft, g_mock_buf_iface, ctx, size);
}

static const char * mock_dev_buft_name(ggml_backend_buffer_type_t) { return "MockGPU"; }
static ggml_backend_buffer_t mock_dev_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    return mock_alloc_buf_common(buft, size, false);
}
static size_t mock_buft_align(ggml_backend_buffer_type_t) { return 64; }
static bool   mock_dev_buft_is_host(ggml_backend_buffer_type_t) { return false; }

static ggml_backend_buffer_type g_mock_dev_buft  = {};
static const char * mock_host_buft_name(ggml_backend_buffer_type_t) { return "CUDA_Host"; }
static ggml_backend_buffer_t mock_host_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    return mock_alloc_buf_common(buft, size, true);
}
static bool mock_host_buft_is_host(ggml_backend_buffer_type_t) { return true; }
static ggml_backend_buffer_type g_mock_host_buft = {};

// Backend stream interface
static ggml_guid_t mock_backend_guid() {
    static ggml_guid guid = { 0x45, 0xa0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee };
    return &guid;
}

static const char * mock_backend_name(ggml_backend_t) { return "MockGPU"; }

static void mock_backend_free(ggml_backend_t backend) {
    auto * s = static_cast<MockStream *>(backend->context);
    s->drain_all();
    g_live_streams.erase(std::remove(g_live_streams.begin(), g_live_streams.end(), s), g_live_streams.end());
    if (s->cpu_exec) {
        ggml_backend_free(s->cpu_exec);
    }
    delete s;
    delete backend;
}

static void mock_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * s = static_cast<MockStream *>(backend->context);
    // Mutation test hook: optionally drop 4-byte cross-layer eviction (-1) invalidations on early_map
    if (g_metrics.inject_stale_eviction && size == sizeof(int32_t) && tensor->name[0] != '\0' &&
            strstr(tensor->name, "early_map") != nullptr) {
        int32_t v = 0;
        memcpy(&v, data, sizeof(int32_t));
        if (v == -1) {
            return;
        }
    }
    // Intentionally capture raw `data` pointer (not copied eagerly) so deferred draining catches any
    // premature host staging buffer reuse or lifetime bug under ASan / 0-ULP comparison!
    char * dst_ptr = (char *) tensor->data + offset;
    s->enqueue([s, dst_ptr, data, size]() {
        if (g_metrics.recording) {
            if (s->is_main) {
                g_metrics.main_stream_h2d_calls++;
            } else {
                g_metrics.copy_stream_h2d_calls++;
                g_metrics.copy_stream_h2d_bytes += size;
            }
        }
        memcpy(dst_ptr, data, size);
        if (size >= g_metrics.expert_min_size) {
            g_metrics.expert_h2d_bytes += size;
        }
    });
}

static void mock_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto * s = static_cast<MockStream *>(backend->context);
    const char * src_ptr = (const char *) tensor->data + offset;
    s->enqueue([s, src_ptr, data, size]() {
        if (g_metrics.recording && s->is_main) {
            g_metrics.main_stream_d2h_calls++;
        }
        memcpy(data, src_ptr, size);
    });
}

static bool mock_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst) || ggml_nbytes(src) != ggml_nbytes(dst)) {
        return false;
    }
    auto * s_dst = static_cast<MockStream *>(backend_dst->context);
    auto * s_src = ggml_guid_matches(backend_src->guid, mock_backend_guid())
        ? static_cast<MockStream *>(backend_src->context) : nullptr;
    const uint64_t src_target = s_src ? s_src->next_seq - 1 : 0;
    const size_t nb           = ggml_nbytes(src);
    const void * src_ptr      = src->data;
    void *       dst_ptr      = dst->data;
    s_dst->enqueue([s_src, src_target, src_ptr, dst_ptr, nb]() {
        if (s_src) {
            s_src->drain_until(src_target);
        }
        memcpy(dst_ptr, src_ptr, nb);
    });
    return true;
}

static void mock_synchronize(ggml_backend_t backend) {
    auto * s = static_cast<MockStream *>(backend->context);
    if (g_metrics.recording && s->is_main) {
        g_metrics.main_full_syncs++;
    }
    s->drain_all();
}

static enum ggml_status mock_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * s = static_cast<MockStream *>(backend->context);

    if (g_metrics.recording && cgraph->n_nodes > 0 && cgraph->uid != 0) {
        const uint64_t key = sim_cuda_graph_key(cgraph);
        auto it_k = g_metrics.key_to_uid.find(key);
        if (it_k != g_metrics.key_to_uid.end() && it_k->second != cgraph->uid) {
            g_metrics.uid_key_collisions++;
        }
        g_metrics.key_to_uid[key] = cgraph->uid;

        auto it_u = g_metrics.uid_to_key.find(cgraph->uid);
        if (it_u != g_metrics.uid_to_key.end() && it_u->second != key) {
            g_metrics.uid_key_collisions++;
        }
        g_metrics.uid_to_key[cgraph->uid] = key;
    }

    ggml_cgraph cg_hdr = *cgraph;
    std::vector<ggml_tensor *> nodes_copy(cgraph->nodes, cgraph->nodes + cgraph->n_nodes);
    std::vector<ggml_tensor *> leafs_copy(cgraph->leafs, cgraph->leafs + cgraph->n_leafs);
    const int n_nodes = cgraph->n_nodes;
    const int n_leafs = cgraph->n_leafs;

    s->enqueue([s, cg_hdr, nodes = std::move(nodes_copy), leafs = std::move(leafs_copy), n_nodes, n_leafs]() mutable {
        if (g_metrics.recording) {
            g_metrics.graph_compute_calls++;
            for (ggml_tensor * node : nodes) {
                if (node->op == GGML_OP_MUL_MAT_ID) {
                    g_metrics.mul_mat_id_execs++;
                }
            }
        }
        if (n_nodes == 0) {
            return;
        }
        ggml_cgraph cg = cg_hdr;
        cg.n_nodes = n_nodes;
        cg.nodes   = nodes.data();
        cg.n_leafs = n_leafs;
        cg.leafs   = leafs.data();
        const ggml_status st = ggml_backend_graph_compute(s->cpu_exec, &cg);
        GGML_ASSERT(st == GGML_STATUS_SUCCESS);
    });
    return GGML_STATUS_SUCCESS;
}

static void mock_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * s  = static_cast<MockStream *>(backend->context);
    auto * ev = static_cast<MockEventData *>(event->context);
    ev->stream     = s;
    ev->target_seq = s->next_seq - 1;
    // Adversarial overlap mode: whenever the async copy stream records an event (ev_up_ready / ev_down_ready),
    // drain the copy stream IMMEDIATELY while main_stream's Pass A is still sitting un-executed in main_stream!
    // If copy_stream wrote to any cache slot read by Pass A, Pass A will read the overwritten slot and fail 0-ULP!
    if (g_metrics.adversarial_copy_first && !s->is_main) {
        s->drain_until(ev->target_seq);
    }
}

static void mock_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * s  = static_cast<MockStream *>(backend->context);
    auto * ev = static_cast<MockEventData *>(event->context);
    MockStream * target_stream = ev->stream;
    const uint64_t target_seq  = ev->target_seq;
    s->enqueue([target_stream, target_seq]() {
        if (target_stream != nullptr) {
            target_stream->drain_until(target_seq);
        }
    });
}

static const char * mock_dev_name(ggml_backend_dev_t) { return "MockGPU0"; }
static const char * mock_dev_desc(ggml_backend_dev_t) { return "Deferred Two-Stream Mock GPU"; }
static void mock_dev_memory(ggml_backend_dev_t, size_t * free_b, size_t * total_b) {
    *free_b  = 8ull * 1024 * 1024 * 1024;
    *total_b = 12ull * 1024 * 1024 * 1024;
}
static enum ggml_backend_dev_type mock_dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static void mock_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    memset(props, 0, sizeof(*props));
    props->name        = mock_dev_name(dev);
    props->description = mock_dev_desc(dev);
    mock_dev_memory(dev, &props->memory_free, &props->memory_total);
    props->type                 = GGML_BACKEND_DEVICE_TYPE_GPU;
    props->caps.async           = true;
    props->caps.host_buffer     = true;
    props->caps.events          = true;
    props->caps.mmap_support    = true;
    props->caps.buffer_from_host_ptr = false;
}

static ggml_backend_t mock_dev_init_backend(ggml_backend_dev_t dev, const char *) {
    auto * s     = new MockStream();
    s->stream_id = g_next_stream_id++;
    s->is_main   = g_live_streams.empty();
    s->cpu_exec  = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(s->cpu_exec, 2);
    g_live_streams.push_back(s);

    auto * b = new ggml_backend();
    memset(b, 0, sizeof(*b));
    b->guid                  = mock_backend_guid();
    b->iface.get_name        = mock_backend_name;
    b->iface.free            = mock_backend_free;
    b->iface.set_tensor_async = mock_set_tensor_async;
    b->iface.get_tensor_async = mock_get_tensor_async;
    b->iface.cpy_tensor_async = mock_cpy_tensor_async;
    b->iface.synchronize     = mock_synchronize;
    b->iface.graph_compute   = mock_graph_compute;
    b->iface.event_record    = mock_event_record;
    b->iface.event_wait      = mock_event_wait;
    b->device                = dev;
    b->context               = s;
    return b;
}

static ggml_backend_buffer_type_t mock_dev_get_buft(ggml_backend_dev_t) { return &g_mock_dev_buft; }
static ggml_backend_buffer_type_t mock_dev_get_host_buft(ggml_backend_dev_t) { return &g_mock_host_buft; }

static bool mock_dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    if (op->op == GGML_OP_MOE_CACHE_LOOKUP || op->op == GGML_OP_CUSTOM) {
        return false;
    }
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    return ggml_backend_dev_supports_op(cpu_dev, op);
}

static bool mock_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return buft == &g_mock_dev_buft;
}

static bool mock_dev_offload_op(ggml_backend_dev_t, const ggml_tensor * op) {
    // Mirrors CUDA: offload large-batch (> 32 tokens) MoE matmuls from host weights, keeping <= 32 on MoE cache
    if (op->op == GGML_OP_MUL_MAT_ID) {
        return op->ne[2] > 32;
    }
    return op->op == GGML_OP_MUL_MAT;
}

static ggml_backend_event_t mock_dev_event_new(ggml_backend_dev_t dev) {
    auto * ev      = new ggml_backend_event();
    ev->device     = dev;
    ev->context    = new MockEventData();
    return ev;
}

static void mock_dev_event_free(ggml_backend_dev_t, ggml_backend_event_t event) {
    if (!event) {
        return;
    }
    delete static_cast<MockEventData *>(event->context);
    delete event;
}

static void mock_dev_event_sync(ggml_backend_dev_t, ggml_backend_event_t event) {
    if (g_metrics.recording) {
        g_metrics.event_syncs++;
    }
    auto * ev = static_cast<MockEventData *>(event->context);
    if (ev->stream != nullptr) {
        ev->stream->drain_until(ev->target_seq);
    }
}

static std::unordered_set<void *> g_registered_host_ptrs;

static bool mock_register_host_buffer(void * ptr, size_t size) {
    if (!ptr || size == 0) {
        return false;
    }
    g_registered_host_ptrs.insert(ptr);
    g_metrics.pinned_host_regs++;
    return true;
}

static void mock_unregister_host_buffer(void * ptr) {
    g_registered_host_ptrs.erase(ptr);
}

// batched copies: off, device to device only (HIP, pageable host weights), or also uploads (CUDA >= 12.8)
enum mock_regions_mode { MOCK_REGIONS_NONE, MOCK_REGIONS_DEVICE, MOCK_REGIONS_ALL };
static mock_regions_mode g_regions = MOCK_REGIONS_NONE;

static bool mock_copy_regions_async(ggml_backend_t backend, const ggml_backend_copy_region * regions, size_t n_regions) {
    if (g_regions == MOCK_REGIONS_NONE) {
        return false;
    }
    for (size_t i = 0; i < n_regions; ++i) {
        if (g_regions == MOCK_REGIONS_DEVICE && regions[i].src->buffer->buft != &g_mock_dev_buft) {
            return false;
        }
    }
    auto * s = static_cast<MockStream *>(backend->context);
    std::vector<ggml_backend_copy_region> copies(regions, regions + n_regions);
    struct raw { const char * src; char * dst; size_t size; bool host; };
    std::vector<raw> raws;
    for (const auto & r : copies) {
        raws.push_back({ (const char *) r.src->data + r.src_offset, (char *) r.dst->data + r.dst_offset, r.size, r.src->buffer->buft != &g_mock_dev_buft });
    }
    s->enqueue([raws = std::move(raws)]() {
        for (const auto & r : raws) {
            memcpy(r.dst, r.src, r.size);
            if (r.host) {
                g_metrics.expert_h2d_bytes += r.size;
            }
        }
    });
    return true;
}

static const char * mock_reg_name(ggml_backend_reg_t) { return "CUDA"; }
static size_t       mock_reg_dev_count(ggml_backend_reg_t) { return 1; }
static ggml_backend_dev_t mock_reg_get_dev(ggml_backend_reg_t, size_t) { return g_mock_dev; }
static void * mock_reg_get_proc(ggml_backend_reg_t, const char * name) {
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *) &mock_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *) &mock_unregister_host_buffer;
    }
    if (g_regions != MOCK_REGIONS_NONE && strcmp(name, "ggml_backend_copy_regions_async") == 0) {
        return (void *) &mock_copy_regions_async;
    }
    return nullptr;
}

static ggml_backend_reg    g_mock_reg        = {};
static ggml_backend_device g_mock_device_obj = {};

static void init_mock_gpu() {
    g_mock_buf_iface = {};
    g_mock_buf_iface.free_buffer   = mock_buf_free;
    g_mock_buf_iface.get_base      = mock_buf_get_base;
    g_mock_buf_iface.memset_tensor = mock_buf_memset_tensor;
    g_mock_buf_iface.set_tensor    = mock_buf_set_tensor;
    g_mock_buf_iface.get_tensor    = mock_buf_get_tensor;
    g_mock_buf_iface.cpy_tensor    = mock_buf_cpy_tensor;
    g_mock_buf_iface.clear         = mock_buf_clear;

    g_mock_reg = {};
    g_mock_reg.api_version            = GGML_BACKEND_API_VERSION;
    g_mock_reg.iface.get_name         = mock_reg_name;
    g_mock_reg.iface.get_device_count = mock_reg_dev_count;
    g_mock_reg.iface.get_device       = mock_reg_get_dev;
    g_mock_reg.iface.get_proc_address = mock_reg_get_proc;

    g_mock_device_obj = {};
    g_mock_device_obj.iface.get_name             = mock_dev_name;
    g_mock_device_obj.iface.get_description      = mock_dev_desc;
    g_mock_device_obj.iface.get_memory           = mock_dev_memory;
    g_mock_device_obj.iface.get_type             = mock_dev_type;
    g_mock_device_obj.iface.get_props            = mock_dev_get_props;
    g_mock_device_obj.iface.init_backend         = mock_dev_init_backend;
    g_mock_device_obj.iface.get_buffer_type      = mock_dev_get_buft;
    g_mock_device_obj.iface.get_host_buffer_type = mock_dev_get_host_buft;
    g_mock_device_obj.iface.supports_op          = mock_dev_supports_op;
    g_mock_device_obj.iface.supports_buft        = mock_dev_supports_buft;
    g_mock_device_obj.iface.offload_op           = mock_dev_offload_op;
    g_mock_device_obj.iface.event_new            = mock_dev_event_new;
    g_mock_device_obj.iface.event_free           = mock_dev_event_free;
    g_mock_device_obj.iface.event_synchronize    = mock_dev_event_sync;
    g_mock_device_obj.reg                        = &g_mock_reg;

    g_mock_dev = &g_mock_device_obj;

    g_mock_dev_buft = {};
    g_mock_dev_buft.iface.get_name      = mock_dev_buft_name;
    g_mock_dev_buft.iface.alloc_buffer  = mock_dev_buft_alloc;
    g_mock_dev_buft.iface.get_alignment = mock_buft_align;
    g_mock_dev_buft.iface.is_host       = mock_dev_buft_is_host;
    g_mock_dev_buft.device              = g_mock_dev;

    g_mock_host_buft = {};
    g_mock_host_buft.iface.get_name      = mock_host_buft_name;
    g_mock_host_buft.iface.alloc_buffer  = mock_host_buft_alloc;
    g_mock_host_buft.iface.get_alignment = mock_buft_align;
    g_mock_host_buft.iface.is_host       = mock_host_buft_is_host;
    g_mock_host_buft.device              = g_mock_dev;
}

// ---------------------------------------------------------------------------
// Deterministic Synthetic Scaled MoE Model Builders
//   1. Gemma-4 scaled MoE (per-expert F32 .scale tensors + GeGLU + SWA/full)
//   2. Inkling-2-Loop scaled MoE (3 loop passes sharing core MoE layers +
//      per-expert F32 .scale tensors + SiTU activation)
// ---------------------------------------------------------------------------

static void add_scale_stub(gguf_context * meta, ggml_context * stub_ctx, const std::string & name, int64_t n_exp) {
    ggml_tensor * s = ggml_new_tensor_1d(stub_ctx, GGML_TYPE_F32, n_exp);
    ggml_set_name(s, name.c_str());
    gguf_add_tensor(meta, s);
}

static void fill_deterministic_tensor(ggml_tensor * t, void *) {
    const int64_t ne = ggml_nelements(t);
    std::mt19937 gen((uint32_t) std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.08f);
    std::vector<float> f32(ne);

    const bool is_scale = strstr(t->name, ".scale") != nullptr;
    const bool is_norm  = strstr(t->name, "norm") != nullptr;
    const bool is_clip  = strstr(t->name, "clip") != nullptr;
    const bool is_gate_inp = strstr(t->name, "ffn_gate_inp.weight") != nullptr;

    for (int64_t i = 0; i < ne; ++i) {
        if (is_scale) {
            // Distinct non-trivial per-expert scales in [0.35, 1.95] so wrong scale slot breaks 0-ULP immediately!
            f32[i] = 0.35f + 0.11f * (float) (i % 15);
        } else if (is_clip) {
            f32[i] = 4.0f + 0.1f * fabsf(dist(gen));
        } else if (is_norm) {
            f32[i] = 1.0f + 0.1f * dist(gen);
        } else if (is_gate_inp) {
            // Varied router weights so different tokens route across all 16 experts
            f32[i] = 0.4f * std::sin(0.37f * (float) i + 0.13f * (float) (i % 7)) + dist(gen);
        } else {
            f32[i] = dist(gen);
        }
    }

    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, f32.data(), 0, ggml_nbytes(t));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> f16(ne);
        ggml_fp32_to_fp16_row(f32.data(), f16.data(), ne);
        ggml_backend_tensor_set(t, f16.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<uint8_t> qbuf(ggml_nbytes(t), 0);
        ggml_quantize_chunk(t->type, f32.data(), qbuf.data(), 0, ne / t->ne[0], t->ne[0], nullptr);
        ggml_backend_tensor_set(t, qbuf.data(), 0, ggml_nbytes(t));
    }
}

static gguf_context_ptr make_gemma4_scaled_meta(ggml_context_ptr & out_stub_ctx, bool add_scale_stubs = true) {
    constexpr uint32_t n_layer  = 4;
    constexpr uint32_t n_expert = 16;
    ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true };
    out_stub_ctx.reset(ggml_init(ip));

    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                          "gemma4");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                          "none");
    gguf_set_val_u32(meta.get(), "gemma4.vocab_size",                             64);
    gguf_set_val_u32(meta.get(), "gemma4.context_length",                         256);
    gguf_set_val_u32(meta.get(), "gemma4.embedding_length",                       64);
    gguf_set_val_u32(meta.get(), "gemma4.embedding_length_per_layer_input",       0);
    gguf_set_val_u32(meta.get(), "gemma4.feed_forward_length",                    128);
    gguf_set_val_u32(meta.get(), "gemma4.block_count",                            n_layer);
    gguf_set_val_u32(meta.get(), "gemma4.attention.head_count",                   2);
    gguf_set_val_u32(meta.get(), "gemma4.attention.head_count_kv",                2);
    gguf_set_val_u32(meta.get(), "gemma4.attention.key_length",                   32);
    gguf_set_val_u32(meta.get(), "gemma4.attention.value_length",                 32);
    gguf_set_val_u32(meta.get(), "gemma4.attention.key_length_swa",               32);
    gguf_set_val_u32(meta.get(), "gemma4.attention.value_length_swa",             32);
    gguf_set_val_u32(meta.get(), "gemma4.attention.sliding_window",               64);
    const bool swa_pat[n_layer] = { true, false, true, false };
    gguf_set_arr_data(meta.get(), "gemma4.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa_pat, n_layer);
    gguf_set_val_f32(meta.get(), "gemma4.attention.layer_norm_rms_epsilon",       1e-5f);
    gguf_set_val_u32(meta.get(), "gemma4.rope.dimension_count",                   32);
    gguf_set_val_u32(meta.get(), "gemma4.expert_feed_forward_length",             96);
    gguf_set_val_u32(meta.get(), "gemma4.expert_count",                           n_expert);
    gguf_set_val_u32(meta.get(), "gemma4.expert_used_count",                      4);

    // Attach per-expert F32 .scale tensors to every MoE layer (mirroring real Gemma-4-26B GGUFs!)
    if (add_scale_stubs) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_gate_up_exps.scale", n_expert);
            add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_gate_exps.scale",    n_expert);
            add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_up_exps.scale",      n_expert);
            add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_down_exps.scale",    n_expert);
        }
    }
    return meta;
}

static gguf_context_ptr make_inkling2_loop_scaled_meta(ggml_context_ptr & out_stub_ctx, uint32_t n_expert = 16, uint32_t n_ff_exp = 96) {
    // 4 physical layers, core = [1, 3) with 3 loop passes -> 8 virtual MoE layer visits!
    constexpr uint32_t n_phys   = 4;
    constexpr uint32_t n_vocab  = 64;
    ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true };
    out_stub_ctx.reset(ggml_init(ip));

    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                             "inkling2_loop");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                             "llama");
    std::vector<const char *> tok_strs;
    std::vector<std::string>  tok_owned(n_vocab);
    std::vector<float>        tok_scores(n_vocab, 0.0f);
    std::vector<int32_t>      tok_types(n_vocab, 1);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tok_owned[i] = "t" + std::to_string(i);
        tok_strs.push_back(tok_owned[i].c_str());
    }
    gguf_set_arr_str (meta.get(), "tokenizer.ggml.tokens",     tok_strs.data(),   n_vocab);
    gguf_set_arr_data(meta.get(), "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, tok_scores.data(), n_vocab);
    gguf_set_arr_data(meta.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   tok_types.data(),  n_vocab);

    gguf_set_val_u32(meta.get(), "inkling2_loop.vocab_size",                         n_vocab);
    gguf_set_val_u32(meta.get(), "inkling2_loop.vocab_size_unpadded",                n_vocab);
    gguf_set_val_u32(meta.get(), "inkling2_loop.context_length",                     256);
    gguf_set_val_u32(meta.get(), "inkling2_loop.embedding_length",                   64);
    gguf_set_val_u32(meta.get(), "inkling2_loop.feed_forward_length",                128);
    gguf_set_val_u32(meta.get(), "inkling2_loop.block_count",                        n_phys);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attn_res.block_size",                1);
    gguf_set_val_u32(meta.get(), "inkling2_loop.shortconv.l_cache",                  4);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.head_count",               2);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.head_count_kv",            2);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.key_length",               32);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.value_length",             32);
    gguf_set_val_f32(meta.get(), "inkling2_loop.attention.layer_norm_rms_epsilon",   1e-5f);
    gguf_set_val_f32(meta.get(), "inkling2_loop.attention.qk_clip",                  32.0f);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.relative_length",          8);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.relative_extent",          64);
    gguf_set_val_f32(meta.get(), "inkling2_loop.attention.relative_clip",            16.0f);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.log_scale_floor",          16);
    gguf_set_val_f32(meta.get(), "inkling2_loop.attention.log_scale_alpha",          0.1f);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.sliding_window",           32);
    const bool swa_pat[n_phys] = { true, true, false, true };
    gguf_set_arr_data(meta.get(), "inkling2_loop.attention.sliding_window_pattern",  GGUF_TYPE_BOOL, swa_pat, n_phys);
    gguf_set_val_u32(meta.get(), "inkling2_loop.expert_feed_forward_length",         n_ff_exp);
    gguf_set_val_u32(meta.get(), "inkling2_loop.expert_count",                       n_expert);
    gguf_set_val_u32(meta.get(), "inkling2_loop.expert_used_count",                  4);
    gguf_set_val_f32(meta.get(), "inkling2_loop.activation.situ_beta",               1.5f);
    gguf_set_val_f32(meta.get(), "inkling2_loop.activation.situ_linear_beta",        2.0f);
    gguf_set_val_u32(meta.get(), "inkling2_loop.loop.start",                         1);
    gguf_set_val_u32(meta.get(), "inkling2_loop.loop.end",                           3);
    gguf_set_val_u32(meta.get(), "inkling2_loop.loop.count",                         3);
    gguf_set_val_u32(meta.get(), "inkling2_loop.loop.gate_rank",                     8);

    // Attach per-expert F32 .scale tensors to every physical MoE layer (mirroring real Inkling-2-Mini GGUFs!)
    for (uint32_t il = 0; il < n_phys; ++il) {
        add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_gate_up_exps.scale", n_expert);
        add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_down_exps.scale",    n_expert);
    }
    return meta;
}

// hits, misses and uploaded MiB of the cache, summed from the lines the cache logs when it is freed

} // namespace

static std::string g_log;

static void batch_add(llama_batch & batch, llama_token token, llama_pos pos) {
    const int i = batch.n_tokens++;
    batch.token[i]     = token;
    batch.pos[i]       = pos;
    batch.n_seq_id[i]  = 1;
    batch.seq_id[i][0] = 0;
    batch.logits[i]    = true;
}

// logits of a few chats: a prompt of 48 tokens (a large batch: host experts, the cached ones copied on the device, then seeded), then 4 tokens
static std::vector<float> run_chats(llama_context * ctx, int n_chats) {
    const int n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const int n_prompt = 48;
    std::vector<float> res;
    llama_batch batch = llama_batch_init(n_prompt, 0, 1);
    for (int c = 0; c < n_chats; ++c) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::mt19937 gen(1234 + c);
        batch.n_tokens = 0;
        for (int i = 0; i < n_prompt; ++i) {
            // each chat uses its own part of the vocabulary, so the most used experts differ
            batch_add(batch, (llama_token) ((c*17 + gen() % 12) % n_vocab), i);
        }
        GGML_ASSERT(llama_decode(ctx, batch) == 0);
        for (int i = 0; i < n_prompt; ++i) {
            const float * l = llama_get_logits_ith(ctx, i);
            res.insert(res.end(), l, l + n_vocab);
        }
        for (int i = 0; i < 4; ++i) {
            batch.n_tokens = 0;
            batch_add(batch, (llama_token) ((c*17 + 5*i) % n_vocab), n_prompt + i);
            GGML_ASSERT(llama_decode(ctx, batch) == 0);
            const float * l = llama_get_logits_ith(ctx, 0);
            res.insert(res.end(), l, l + n_vocab);
        }
    }
    llama_batch_free(batch);
    return res;
}

// logits of two sequences: a ubatch of 2048 tokens for their prompts, then ubatches with a token of each
static std::vector<float> run_two_sequences(llama_context * ctx) {
    const int n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const int n_prompt = 1024;
    std::vector<float> res;
    llama_batch batch = llama_batch_init(2*n_prompt, 0, 1);
    auto add = [&](llama_token token, llama_pos pos, llama_seq_id seq, bool logits) {
        batch_add(batch, token, pos);
        batch.seq_id[batch.n_tokens - 1][0] = seq;
        batch.logits[batch.n_tokens - 1]    = logits;
    };
    auto run = [&]() {
        GGML_ASSERT(llama_decode(ctx, batch) == 0);
        for (int i = 0; i < batch.n_tokens; ++i) {
            if (batch.logits[i]) {
                const float * l = llama_get_logits_ith(ctx, i);
                res.insert(res.end(), l, l + n_vocab);
            }
        }
        batch.n_tokens = 0;
    };
    for (int c = 0; c < 2; ++c) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::mt19937 gen(99 + c);
        for (llama_seq_id seq = 0; seq < 2; ++seq) {
            for (int i = 0; i < n_prompt; ++i) {
                add((llama_token) (gen() % n_vocab), i, seq, i >= n_prompt - 8);
            }
        }
        run();
        for (int i = 0; i < 12; ++i) {
            add((llama_token) ((c*17 + 5*i) % n_vocab), n_prompt + i, 0, true);
            add((llama_token) ((c*29 + 7*i + 3) % n_vocab), n_prompt + i, 1, true);
            run();
        }
    }
    llama_batch_free(batch);
    return res;
}

// a looped model with one layer outside the core whose experts have a size of their own (as layer 0 of Inkling-2-Mini UD-Q3_K_XL)
static bool test_smallest_cache(const llama_model_params & mp) {
    const uint32_t n_expert = 16;
    const uint32_t n_ff     = 96;
    ggml_context_ptr stubs;
    gguf_context_ptr meta = make_inkling2_loop_scaled_meta(stubs, n_expert, n_ff);
    ggml_tensor * up   = ggml_new_tensor_3d(stubs.get(), GGML_TYPE_F16, 64, 2*n_ff, n_expert);
    ggml_tensor * down = ggml_new_tensor_3d(stubs.get(), GGML_TYPE_F16, n_ff, 64, n_expert);
    ggml_set_name(up,   "blk.3.ffn_gate_up_exps.weight");
    ggml_set_name(down, "blk.3.ffn_down_exps.weight");
    gguf_add_tensor(meta.get(), up);
    gguf_add_tensor(meta.get(), down);
    llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_deterministic_tensor, nullptr, mp));
    GGML_ASSERT(model != nullptr);

    // layer 3 has half the size of the layers 0 to 2: 3.5 layers of experts once, 7.5 when the 3 visits of the layers 1 and 2 count.
    // The cache is split by the size of the groups, and layer 3 needs the slots of a token (4) and one more
    const size_t small = ggml_nbytes(up) + ggml_nbytes(down);
    const size_t need  = small/n_expert*(4 + 1);
    setenv("LLAMA_MOE_CACHE_MIN_ONCE", "0", 1);
    const size_t every = llama_model_moe_cache_min_size(model.get());
    setenv("LLAMA_MOE_CACHE_MIN_ONCE", "1", 1); // the mock GPU is not a CUDA device
    const size_t once  = llama_model_moe_cache_min_size(model.get());
    printf("test-moe-cache-loop-logits: smallest cache %zu bytes, %zu when every visit counts, a token of the small layer %zu\n", once, every, need);
    if (once != 7*need + 1 || every != 15*need + 1) {
        fprintf(stderr, "FAIL: expected 7 and 15 times the experts of a token of the small layer\n");
        return false;
    }

    bool ok = true;
    const char * const names[] = { "chats, ubatch 64", "two sequences, ubatch 2048", "chats, misses on the CPU" };
    for (int run = 0; run < 3; ++run) {
        const bool two   = run == 1;
        const bool share = run == 2; // each group needs the slots of one more token, they stay zero for the misses that the CPU computes
        llama_context_params cp = llama_context_default_params();
        cp.moe_cache_cpu_share = share ? 1.0f : 0.0f;
        cp.n_ctx           = two ? 4096 : 256;
        cp.n_batch         = two ? 2048 : 64;
        cp.n_ubatch        = two ? 2048 : 64;
        cp.n_seq_max       = two ? 2 : 1;
        cp.n_threads       = 4;
        cp.n_threads_batch = 4;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

        // all experts, the size from which --moe-cache-mib auto starts (twice the minimum), the minimum itself: it has no room for
        // the biases and the lookup tables beside the slots, so the small layer may stay on the host there
        const size_t sizes[] = { 0, 8*small, 2*once, once };
        std::vector<float> ref;
        for (const size_t size : sizes) {
            cp.moe_cache_size = size;
            g_log.clear();
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            GGML_ASSERT(ctx != nullptr && (ctx->moe_cache != nullptr) == (size > 0));
            const std::vector<float> cur = two ? run_two_sequences(ctx.get()) : run_chats(ctx.get(), 6);
            ctx.reset();
            if (size == 0) {
                ref = cur;
                continue;
            }
            size_t n_diff = cur.size() != ref.size();
            float  d_max  = 0.0f;
            for (size_t i = 0; i < std::min(ref.size(), cur.size()); ++i) {
                n_diff += memcmp(&ref[i], &cur[i], sizeof(float)) != 0;
                d_max   = std::max(d_max, std::fabs(ref[i] - cur[i]));
            }
            const bool same = share ? cur.size() == ref.size() && d_max < 1e-3f : n_diff == 0; // the CPU part is a sum of its own
            unsigned long long n_hits = 0;
            for (size_t q = g_log.find(": hits = "); q != std::string::npos; q = g_log.find(": hits = ", q + 1)) {
                n_hits += strtoull(g_log.c_str() + q + strlen(": hits = "), nullptr, 10);
            }
            const bool no_slots = g_log.find("budget is too small") != std::string::npos;
            printf("test-moe-cache-loop-logits: %s, cache of %zu bytes: %zu of %zu logits differ (at most by %g), %llu hits%s\n",
                names[run], size, n_diff, ref.size(), (double) d_max, n_hits, no_slots ? ", a layer stays on the host" : "");
            if (!same || n_hits == 0 || (no_slots && size != once)) {
                fprintf(stderr, "FAIL: %s\n", !same ? "the size of the cache changes the logits" :
                    n_hits == 0 ? "the cache was not used" : "a group of layers got no slots");
                ok = false;
            }
        }
    }
    g_log.clear();
    return ok;
}

static bool test_prompt_copies(const llama_model_params & mp) {
    const char * env     = getenv("LLAMA_MOE_CACHE_LOOP_COPY");
    const bool loop_copy = env != nullptr && atoi(env) != 0;

    const char * env_stage  = getenv("LLAMA_MOE_PROMPT_STAGE_LOOP");
    const bool   stage_loop = env_stage != nullptr && atoi(env_stage) != 0;

    // experts of 4 + 2 MiB: single experts are large enough to be copied without the batched call
    const uint32_t n_expert = 8;
    const uint32_t n_ff     = 8192;
    ggml_context_ptr stubs;
    gguf_context_ptr meta = make_inkling2_loop_scaled_meta(stubs, n_expert, n_ff);
    llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_deterministic_tensor, nullptr, mp));
    GGML_ASSERT(model != nullptr);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 256;
    cp.n_batch         = 64;
    cp.n_ubatch        = 64;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    const int    n_chats     = 6;
    const size_t expert_size = (size_t) 64*2*n_ff*sizeof(float) + (size_t) n_ff*64*sizeof(float);
    g_metrics.expert_min_size = (size_t) n_ff*64*sizeof(float);

    std::vector<float> ref;
    {
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        GGML_ASSERT(ctx != nullptr && ctx->moe_cache == nullptr);
        ref = run_chats(ctx.get(), n_chats);
    }

    bool ok = true;
    const char * names[] = { "single copies", "batched, device only", "batched, with uploads" };
    // 8 and 20 of 32 experts: with few slots a prompt evicts experts of a layer that its next visit uses
    for (int k = 0; k < 6; ++k) {
        const int mode    = k % 3;
        const int n_slots = k < 3 ? 8 : 20;
        g_regions = (mock_regions_mode) mode;
        cp.moe_cache_size = n_slots*expert_size;
        g_log.clear();
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        GGML_ASSERT(ctx != nullptr && ctx->moe_cache != nullptr);
        g_metrics.expert_h2d_bytes = 0;
        const std::vector<float> cur = run_chats(ctx.get(), n_chats);
        const uint64_t uploaded = g_metrics.expert_h2d_bytes;
        ctx.reset();
        g_regions = MOCK_REGIONS_NONE;

        size_t n_diff = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            n_diff += memcmp(&ref[i], &cur[i], sizeof(float)) != 0;
        }
        double n_calls = -1.0;
        const size_t p = g_log.find("batched calls");
        if (p != std::string::npos) {
            sscanf(g_log.c_str() + g_log.rfind(" in ", p), " in %lf", &n_calls);
        }
        printf("test-moe-cache-loop-logits: prompts, %d slots, %s: %zu of %zu logits differ, %.1f MiB of experts uploaded, %.1f batched calls per large batch\n",
            n_slots, names[mode], n_diff, ref.size(), uploaded/1024.0/1024.0, n_calls);
        if (n_diff != 0) {
            fprintf(stderr, "FAIL: the cached experts change the logits\n");
            ok = false;
        }
        // LLAMA_MOE_PROMPT_STAGE_LOOP=1: with batched uploads the down experts are staged while the product before them runs
        double n_staged = 0.0;
        for (size_t q = g_log.find("routed prompt up used "); q != std::string::npos; q = g_log.find("routed prompt up used ", q + 1)) {
            n_staged += atof(g_log.c_str() + q + strlen("routed prompt up used "));
        }
        const bool stage = stage_loop && mode == MOCK_REGIONS_ALL;
        printf("test-moe-cache-loop-logits: %.1f MiB of down experts staged (LLAMA_MOE_PROMPT_STAGE_LOOP=%d)\n", n_staged, stage_loop);
        if (stage != (n_staged > 0.0)) {
            fprintf(stderr, "FAIL: expected %s staged experts\n", stage ? "some" : "no");
            ok = false;
        }
        // 2 expert tensors per visit
        if (loop_copy && mode == MOCK_REGIONS_ALL && n_slots == 20 && n_calls != 2*8) {
            fprintf(stderr, "FAIL: expected a batched copy for each of the 8 visits\n");
            ok = false;
        }
    }
    return ok;
}

int main() {
    ggml_backend_load_all();
    llama_backend_init();
    init_mock_gpu();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        g_log += text;
        if (level >= GGML_LOG_LEVEL_WARN || getenv("LLAMA_TEST_VERBOSE")) {
            fputs(text, stderr);
        }
    }, nullptr);

    ggml_backend_dev_t devs[] = { g_mock_dev, nullptr };
    const llama_model_tensor_buft_override overrides[] = {
        { "blk\\.[0-9]+\\.ffn_(up|down|gate|gate_up)_exps\\.weight", &g_mock_host_buft },
        { nullptr, nullptr },
    };
    llama_model_params mp = llama_model_default_params();
    mp.devices               = devs;
    mp.tensor_buft_overrides = overrides;

    if (!test_smallest_cache(mp)) {
        return 1;
    }

    ggml_context_ptr ink_stubs;
    gguf_context_ptr ink_meta = make_inkling2_loop_scaled_meta(ink_stubs);
    llama_model_ptr model(llama_model_init_from_user(ink_meta.get(), fill_deterministic_tensor, nullptr, mp));
    GGML_ASSERT(model != nullptr);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 256;
    cp.n_batch         = 64;
    cp.n_ubatch        = 64;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.moe_cache_size  = 36 * (64 * 192 * sizeof(float) + 96 * 64 * sizeof(float));
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx != nullptr && ctx->moe_cache != nullptr);

    // every visit looks its experts up in the cache: single-token decodes, 4 experts per visit, 8 visits per token
    // (a looped visit whose view has no binding skips the lookup and reads the host experts)
    const int n_steps = 6;
    for (int i = 0; i < n_steps; ++i) {
        llama_token tok = (llama_token) (3 + 7*i) % 64;
        GGML_ASSERT(llama_decode(ctx.get(), llama_batch_get_one(&tok, 1)) == 0);
    }
    ctx.reset();
    unsigned long long n_lookups = 0;
    for (size_t q = g_log.find("llama_moe_cache: ubatch"); q != std::string::npos; q = g_log.find("llama_moe_cache: ubatch", q + 1)) {
        const size_t r = g_log.find(": hits = ", q);
        unsigned long long h = 0, m = 0;
        if (r != std::string::npos && sscanf(g_log.c_str() + r, ": hits = %llu, misses = %llu", &h, &m) == 2) {
            n_lookups += h + m;
        }
    }
    printf("test-moe-cache-loop-logits: %llu expert lookups in %d single-token decodes (want %d)\n", n_lookups, n_steps, n_steps*8*4);
    if (n_lookups != (unsigned long long) (n_steps*8*4)) {
        fprintf(stderr, "FAIL: a looped visit did not look its experts up in the cache\n");
        return 1;
    }

    const char * want = "MoE cache for 4 layers (8 visits)";
    const size_t p = g_log.find("MoE cache for ");
    printf("test-moe-cache-loop-logits: %s\n", p == std::string::npos ? "(no looped layers shared)" : g_log.substr(p, g_log.find('\n', p) - p).c_str());
    if (g_log.find(want) == std::string::npos) {
        fprintf(stderr, "FAIL: expected \"%s\"\n", want);
        return 1;
    }
    if (!test_prompt_copies(mp)) {
        return 1;
    }
    printf("OK\n");
    return 0;
}
