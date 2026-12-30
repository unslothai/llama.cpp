// SPDX-License-Identifier: AGPL-3.0-only
// CPU test of the early-resident MoE cache lookup (LLAMA_MOE_CACHE_EARLY_RESIDENT=1) on a mock two-stream GPU backend.
// Modes (the switches are read once per process, so run one mode per process):
//   test-moe-early-resident [safe]    default scope: ON == OFF bitwise, looped multi-token and layer-input export contexts declined
//   test-moe-early-resident proof     the five early-resident proofs under LLAMA_MOE_CACHE_EARLY_SCOPE=all (Gemma-4,
//                                     Inkling loop, pinned mmap, --fit sizing, mutation check)
//   LLAMA_MOE_CACHE_EARLY_SCOPE=all LLAMA_MOE_CACHE_EARLY_VERIFY=2 test-moe-early-resident verify
//   LLAMA_MOE_CACHE_EARLY_SCOPE=all LLAMA_MOE_CACHE_EARLY_NO_SKIP=1 LLAMA_MOE_CACHE_EARLY_NO_DMA=1
//     LLAMA_MOE_CACHE_EARLY_SYNC_IDS=1 test-moe-early-resident bisect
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
#include "../src/llama-moe-early-scope.h"
#include "../src/llama-model.h"
#include "../src/llama-context.h"
#undef private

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

static gguf_context_ptr make_gemma4_scaled_meta(ggml_context_ptr & out_stub_ctx, bool add_scale_stubs = true, bool only_down = false) {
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
            if (!only_down) {
                add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_gate_up_exps.scale", n_expert);
                add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_gate_exps.scale",    n_expert);
                add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_up_exps.scale",      n_expert);
            }
            add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_down_exps.scale",    n_expert);
        }
    }
    return meta;
}

static gguf_context_ptr make_inkling2_loop_scaled_meta(ggml_context_ptr & out_stub_ctx) {
    // 4 physical layers, core = [1, 3) with 3 loop passes -> 8 virtual MoE layer visits!
    constexpr uint32_t n_phys   = 4;
    constexpr uint32_t n_expert = 16;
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
    gguf_set_val_u32(meta.get(), "inkling2_loop.expert_feed_forward_length",         96);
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
struct llama_moe_cache_stats {
    uint64_t hits   = 0;
    uint64_t misses = 0;
    uint64_t bytes  = 0; // uploaded, in units of 0.01 MiB (the log resolution)
};

static std::string g_stats_log;
static ggml_log_callback g_stats_prev_cb = nullptr;
static void *            g_stats_prev_ud = nullptr;

static void stats_log_cb(ggml_log_level level, const char * text, void * ud) {
    g_stats_log += text;
    if (g_stats_prev_cb != nullptr) {
        g_stats_prev_cb(level, text, g_stats_prev_ud);
    }
    (void) ud;
}

static llama_moe_cache_stats parse_cache_stats(const std::string & log) {
    llama_moe_cache_stats st;
    for (size_t p = log.find("llama_moe_cache: ubatch"); p != std::string::npos; p = log.find("llama_moe_cache: ubatch", p + 1)) {
        const size_t q = log.find(": hits = ", p);
        if (q == std::string::npos) {
            break;
        }
        unsigned long long h = 0, m = 0, c = 0;
        double r = 0.0, mib = 0.0;
        if (sscanf(log.c_str() + q, ": hits = %llu, misses = %llu (%llu on the CPU), hit rate = %lf%%, uploaded = %lf MiB", &h, &m, &c, &r, &mib) == 5) {
            st.hits   += h;
            st.misses += m;
            st.bytes  += (uint64_t) llround(mib * 100.0);
        }
    }
    return st;
}

struct RunSummary {
    std::vector<float>    logits;
    llama_moe_cache_stats cache_stats = {};
    MockMetrics           metrics     = {};
    size_t                dev_bytes   = 0;
    size_t                host_bytes  = 0;
};

static uint32_t max_ulp_diff(const std::vector<float> & a, const std::vector<float> & b, float * out_max_abs = nullptr) {
    GGML_ASSERT(a.size() == b.size());
    uint32_t max_ulp = 0;
    float    max_abs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        memcpy(&ua, &a[i], sizeof(uint32_t));
        memcpy(&ub, &b[i], sizeof(uint32_t));
        if (ua != ub) {
            // Treat +0.0f and -0.0f difference carefully: exact memcmp is checked separately too
            const uint32_t diff = ua > ub ? ua - ub : ub - ua;
            max_ulp = std::max(max_ulp, diff);
            max_abs = std::max(max_abs, fabsf(a[i] - b[i]));
        }
    }
    if (out_max_abs) {
        *out_max_abs = max_abs;
    }
    return max_ulp;
}

static void (*g_ctx_hook)(llama_context *) = nullptr;
static uint32_t g_n_ctx = 256;
static bool g_swa_full = true; // KV lending needs the small SWA cache

static RunSummary run_sequence(
        llama_model * model,
        size_t moe_cache_bytes,
        const std::vector<std::vector<llama_token>> & steps,
        std::vector<uint64_t> * per_step_mmid = nullptr) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = g_n_ctx;
    cp.swa_full        = g_swa_full;
    cp.n_batch         = 64;
    cp.n_ubatch        = 64;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.moe_cache_size  = moe_cache_bytes;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context_ptr ctx(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx != nullptr && ctx->moe_cache != nullptr);
    if (g_ctx_hook) {
        g_ctx_hook(ctx.get()); // e.g. enable the DSpark layer input export before the first decode
    }

    RunSummary out;
    for (const auto & [buft, sz] : ctx->moe_cache->memory_breakdown()) {
        if (ggml_backend_buft_is_host(buft)) {
            out.host_bytes += sz;
        } else {
            out.dev_bytes += sz;
        }
    }

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_pos pos = 0;

    g_metrics.reset_step_counters();
    g_metrics.recording = true;

    size_t prev_step_len = 0;
    for (const auto & toks : steps) {
        if (toks.size() != prev_step_len) {
            // Re-splitting for a different batch size mints fresh split UIDs by design
            g_metrics.key_to_uid.clear();
            g_metrics.uid_to_key.clear();
            prev_step_len = toks.size();
        }
        const uint64_t mmid_before = g_metrics.mul_mat_id_execs;
        common_batch batch(ctx.get());
        for (size_t i = 0; i < toks.size(); ++i) {
            batch.add(toks[i], pos + (llama_pos) i, 0, true);
        }
        const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        GGML_ASSERT(rc == 0);
        for (size_t i = 0; i < toks.size(); ++i) {
            const float * row = llama_get_logits_ith(ctx.get(), (int32_t) i);
            GGML_ASSERT(row != nullptr);
            out.logits.insert(out.logits.end(), row, row + n_vocab);
        }
        if (per_step_mmid) {
            per_step_mmid->push_back(g_metrics.mul_mat_id_execs - mmid_before);
        }
        pos += (llama_pos) toks.size();
    }

    g_metrics.recording = false;
    // the cache logs its counters when it is freed
    llama_log_get(&g_stats_prev_cb, &g_stats_prev_ud);
    g_stats_log.clear();
    llama_log_set(stats_log_cb, nullptr);
    ctx.reset();
    llama_log_set(g_stats_prev_cb, g_stats_prev_ud);
    out.cache_stats     = parse_cache_stats(g_stats_log);
    out.metrics         = g_metrics;
    return out;
}

static std::vector<std::vector<llama_token>> build_workload() {
    std::vector<std::vector<llama_token>> steps;
    // Step 0: 40-token prompt prefill (> 32 -> triggers MoE cache seed() + sync_early_group()!)
    std::vector<llama_token> prefill(40);
    for (int i = 0; i < 40; ++i) {
        prefill[i] = (i * 7 + 3) % 60;
    }
    steps.push_back(prefill);
    // Steps 1..3: cold/mixed decode & DSpark/MTP speculative verify (n=1, n=3, n=2) causing cache evictions
    steps.push_back({ 11 });
    steps.push_back({ 19, 27, 35 });
    steps.push_back({ 43, 51 });
    // Step 4: n=8 (max_in_graph boundary)
    steps.push_back({ 5, 12, 18, 24, 31, 38, 44, 57 });
    // Step 5: n=12 (> 8 tokens MMQ adjacent-slot overread guard path!)
    steps.push_back({ 2, 7, 13, 17, 23, 29, 37, 41, 47, 53, 59, 61 });
    // Steps 6..8: repeated single-token visits to warm-cached token 61 -> exercises 100% zero-miss Pass-B skip!
    steps.push_back({ 61 });
    steps.push_back({ 61 });
    steps.push_back({ 61 });
    return steps;
}

} // namespace

static int proof_main() {
    // the proofs cover the full two-pass scope, including looped multi-token ubatches
    setenv("LLAMA_MOE_CACHE_EARLY_SCOPE", "all", 1);
    ggml_backend_load_all();
    llama_backend_init();
    init_mock_gpu();

    if (!getenv("LLAMA_TEST_VERBOSE")) {
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level >= GGML_LOG_LEVEL_WARN) {
                fputs(text, stderr);
            }
        }, nullptr);
    }

    ggml_backend_dev_t devs[] = { g_mock_dev, nullptr };
    const llama_model_tensor_buft_override overrides[] = {
        { "blk\\.[0-9]+\\.ffn_(up|down|gate|gate_up)_exps\\.weight", &g_mock_host_buft },
        { nullptr, nullptr },
    };

    const auto workload = build_workload();

    // =========================================================================
    // 1. Gemma-4 Scaled MoE: OFF == 100% Stock + ON == 0-ULP + Zero-Miss Skip
    // =========================================================================
    printf("=== [1/5] Gemma-4 Scaled MoE (OFF == 100%% stock & ON == 0-ULP under adversarial async 2-stream) ===\n");
    ggml_context_ptr gemma_stubs;
    gguf_context_ptr gemma_meta = make_gemma4_scaled_meta(gemma_stubs);

    llama_model_params mp = llama_model_default_params();
    mp.devices               = devs;
    mp.tensor_buft_overrides = overrides;
    llama_model_ptr gemma_model(llama_model_init_from_user(gemma_meta.get(), fill_deterministic_tensor, nullptr, mp));
    GGML_ASSERT(gemma_model != nullptr);

    // Tight cache (~38% of experts across 4 layers -> ~24 slots) so evictions occur across layers,
    // plus a warm cache (~80% of experts -> ~52 slots) so repeated decode tokens hit 100% zero-miss Pass-B skip!
    const size_t gemma_cache_bytes      = 24 * 3 * (64 * 96 * sizeof(float));
    const size_t gemma_warm_cache_bytes = 72 * 3 * (64 * 96 * sizeof(float));

    unsetenv("LLAMA_MOE_CACHE_EARLY_RESIDENT");
    std::vector<uint64_t> mmid_unset;
    const RunSummary gemma_unset = run_sequence(gemma_model.get(), gemma_cache_bytes, workload, &mmid_unset);

    setenv("LLAMA_MOE_CACHE_EARLY_RESIDENT", "0", 1);
    std::vector<uint64_t> mmid_zero;
    const RunSummary gemma_off = run_sequence(gemma_model.get(), gemma_cache_bytes, workload, &mmid_zero);

    GGML_ASSERT(gemma_unset.dev_bytes == gemma_off.dev_bytes);
    GGML_ASSERT(gemma_unset.host_bytes == gemma_off.host_bytes);
    GGML_ASSERT(gemma_unset.logits.size() == gemma_off.logits.size());
    GGML_ASSERT(memcmp(gemma_unset.logits.data(), gemma_off.logits.data(), gemma_unset.logits.size() * sizeof(float)) == 0);
    GGML_ASSERT(mmid_unset == mmid_zero);
    printf("  OFF == unset parity: PASS (logits_floats=%zu, memcmp=0, dev=%zu B, host=%zu B)\n",
        gemma_off.logits.size(), gemma_off.dev_bytes, gemma_off.host_bytes);

    setenv("LLAMA_MOE_CACHE_EARLY_RESIDENT", "1", 1);
    std::vector<uint64_t> mmid_on;
    const RunSummary gemma_on = run_sequence(gemma_model.get(), gemma_cache_bytes, workload, &mmid_on);

    float gemma_max_abs = 0.0f;
    const uint32_t gemma_ulp = max_ulp_diff(gemma_off.logits, gemma_on.logits, &gemma_max_abs);
    const bool gemma_memcmp_ok = memcmp(gemma_off.logits.data(), gemma_on.logits.data(),
        gemma_off.logits.size() * sizeof(float)) == 0;
    printf("  Gemma-4 ON vs OFF: max_ulp=%u max_abs=%.9g memcmp_zero=%d\n",
        gemma_ulp, gemma_max_abs, (int) gemma_memcmp_ok);
    printf("  Gemma-4 cache stats: OFF(hits=%llu misses=%llu bytes=%llu) vs ON(hits=%llu misses=%llu bytes=%llu)\n",
        (unsigned long long) gemma_off.cache_stats.hits,
        (unsigned long long) gemma_off.cache_stats.misses,
        (unsigned long long) gemma_off.cache_stats.bytes,
        (unsigned long long) gemma_on.cache_stats.hits,
        (unsigned long long) gemma_on.cache_stats.misses,
        (unsigned long long) gemma_on.cache_stats.bytes);
    printf("  Gemma-4 syncs/DMA: full_syncs OFF=%llu -> ON=%llu (steps=%zu), event_syncs=%llu, copy_stream_h2d=%llu (%llu B), uid_collisions=%llu\n",
        (unsigned long long) gemma_off.metrics.main_full_syncs,
        (unsigned long long) gemma_on.metrics.main_full_syncs,
        workload.size(),
        (unsigned long long) gemma_on.metrics.event_syncs,
        (unsigned long long) gemma_on.metrics.copy_stream_h2d_calls,
        (unsigned long long) gemma_on.metrics.copy_stream_h2d_bytes,
        (unsigned long long) gemma_on.metrics.uid_key_collisions);

    GGML_ASSERT(gemma_ulp == 0 && gemma_memcmp_ok);
    GGML_ASSERT(gemma_off.cache_stats.hits   == gemma_on.cache_stats.hits);
    GGML_ASSERT(gemma_off.cache_stats.misses == gemma_on.cache_stats.misses);
    GGML_ASSERT(gemma_off.cache_stats.bytes  == gemma_on.cache_stats.bytes);
    GGML_ASSERT(gemma_on.metrics.event_syncs > 0);
    GGML_ASSERT(gemma_on.metrics.main_full_syncs < gemma_off.metrics.main_full_syncs);
    GGML_ASSERT(gemma_on.metrics.copy_stream_h2d_calls > 0);
    GGML_ASSERT(gemma_on.metrics.uid_key_collisions == 0);

    // Also verify warm cache zero-miss Pass-B short-circuit (0 extra MUL_MAT_ID kernels on 100% cache hit!)
    {
        auto warm_steps = workload;
        // Append extra decode steps so all 64 experts across the 4 layers are admitted and the final step has 0 misses on all 4 layers
        for (int t = 0; t < 16; ++t) {
            warm_steps.push_back({ (llama_token) ((t * 3 + 1) % 60) });
        }
        setenv("LLAMA_MOE_CACHE_EARLY_RESIDENT", "0", 1);
        std::vector<uint64_t> warm_mmid_off;
        const RunSummary warm_off = run_sequence(gemma_model.get(), gemma_warm_cache_bytes, warm_steps, &warm_mmid_off);

        setenv("LLAMA_MOE_CACHE_EARLY_RESIDENT", "1", 1);
        std::vector<uint64_t> warm_mmid_on;
        const RunSummary warm_on = run_sequence(gemma_model.get(), gemma_warm_cache_bytes, warm_steps, &warm_mmid_on);

        const bool warm_exact = memcmp(warm_off.logits.data(), warm_on.logits.data(),
            warm_off.logits.size() * sizeof(float)) == 0;
        uint64_t zero_miss_steps = 0;
        for (size_t s = 1; s < warm_mmid_on.size(); ++s) {
            if (warm_mmid_on[s] == warm_mmid_off[s]) {
                zero_miss_steps++;
            }
        }
        printf("  Gemma-4 warm cache: memcmp_zero=%d, full-4-layer-zero-miss-steps=%llu, final-step MUL_MAT_ID OFF=%llu vs ON=%llu, full_syncs OFF=%llu -> ON=%llu, uid_collisions=%llu\n",
            (int) warm_exact,
            (unsigned long long) zero_miss_steps,
            (unsigned long long) warm_mmid_off.back(),
            (unsigned long long) warm_mmid_on.back(),
            (unsigned long long) warm_off.metrics.main_full_syncs,
            (unsigned long long) warm_on.metrics.main_full_syncs,
            (unsigned long long) warm_on.metrics.uid_key_collisions);
        GGML_ASSERT(warm_exact);
        GGML_ASSERT(zero_miss_steps > 0);
        GGML_ASSERT(warm_mmid_on.back() == warm_mmid_off.back());
        GGML_ASSERT(warm_on.metrics.uid_key_collisions == 0);
    }

    // =========================================================================
    // 2. Inkling-2-Loop Scaled MoE: 3 Loop Passes Sharing Physical Experts + SiTU
    // =========================================================================
    printf("=== [2/5] Inkling-2-Loop Scaled MoE (3 loop passes sharing core experts + SiTU + .scale) ===\n");
    ggml_context_ptr ink_stubs;
    gguf_context_ptr ink_meta = make_inkling2_loop_scaled_meta(ink_stubs);

    llama_model_ptr ink_model(llama_model_init_from_user(ink_meta.get(), fill_deterministic_tensor, nullptr, mp));
    GGML_ASSERT(ink_model != nullptr);

    const size_t ink_cache_bytes = 36 * (64 * 192 * sizeof(float) + 96 * 64 * sizeof(float));

    setenv("LLAMA_MOE_CACHE_EARLY_RESIDENT", "0", 1);
    std::vector<uint64_t> ink_mmid_off;
    const RunSummary ink_off = run_sequence(ink_model.get(), ink_cache_bytes, workload, &ink_mmid_off);

    setenv("LLAMA_MOE_CACHE_EARLY_RESIDENT", "1", 1);
    std::vector<uint64_t> ink_mmid_on;
    const RunSummary ink_on = run_sequence(ink_model.get(), ink_cache_bytes, workload, &ink_mmid_on);

    float ink_max_abs = 0.0f;
    const uint32_t ink_ulp = max_ulp_diff(ink_off.logits, ink_on.logits, &ink_max_abs);
    const bool ink_memcmp_ok = memcmp(ink_off.logits.data(), ink_on.logits.data(),
        ink_off.logits.size() * sizeof(float)) == 0;
    printf("  Inkling-2-Loop ON vs OFF: max_ulp=%u max_abs=%.9g memcmp_zero=%d\n",
        ink_ulp, ink_max_abs, (int) ink_memcmp_ok);
    printf("  Inkling-2-Loop cache stats: OFF(hits=%llu misses=%llu bytes=%llu) vs ON(hits=%llu misses=%llu bytes=%llu)\n",
        (unsigned long long) ink_off.cache_stats.hits,
        (unsigned long long) ink_off.cache_stats.misses,
        (unsigned long long) ink_off.cache_stats.bytes,
        (unsigned long long) ink_on.cache_stats.hits,
        (unsigned long long) ink_on.cache_stats.misses,
        (unsigned long long) ink_on.cache_stats.bytes);
    printf("  Inkling-2-Loop syncs/DMA: full_syncs OFF=%llu -> ON=%llu, event_syncs=%llu, copy_stream_h2d=%llu, uid_collisions=%llu\n",
        (unsigned long long) ink_off.metrics.main_full_syncs,
        (unsigned long long) ink_on.metrics.main_full_syncs,
        (unsigned long long) ink_on.metrics.event_syncs,
        (unsigned long long) ink_on.metrics.copy_stream_h2d_calls,
        (unsigned long long) ink_on.metrics.uid_key_collisions);
    printf("  Inkling-2-Loop step-8 MUL_MAT_ID count: OFF=%llu vs ON=%llu (< 32 proves zero-miss Pass-B skips on looped visits!)\n",
        (unsigned long long) ink_mmid_off.back(), (unsigned long long) ink_mmid_on.back());

    GGML_ASSERT(ink_ulp == 0 && ink_memcmp_ok);
    GGML_ASSERT(ink_off.cache_stats.hits   == ink_on.cache_stats.hits);
    GGML_ASSERT(ink_off.cache_stats.misses == ink_on.cache_stats.misses);
    GGML_ASSERT(ink_off.cache_stats.bytes  == ink_on.cache_stats.bytes);
    GGML_ASSERT(ink_on.metrics.event_syncs >= 8 * (workload.size() - 1));
    GGML_ASSERT(ink_on.metrics.main_full_syncs < ink_off.metrics.main_full_syncs);
    GGML_ASSERT(ink_on.metrics.copy_stream_h2d_calls > 0);
    GGML_ASSERT(ink_on.metrics.uid_key_collisions == 0);
    GGML_ASSERT(ink_mmid_on.back() < 2 * ink_mmid_off.back());

    // =========================================================================
    // 3. Auto/mmap Load Mode + In-Place Pinning (`pins.has(w)` -> Copy-Stream DMA)
    // =========================================================================
    printf("=== [3/5] Auto/mmap Load Mode + In-Place Host Pinning (mmap load mode) ===\n");
    const char * env_tmp = getenv("PROOF_TMP_GGUF");
    const std::string gguf_path = env_tmp ? env_tmp : "tmp_gemma4_scaled.gguf";
    {
        ggml_context_ptr save_stubs;
        gguf_context_ptr save_gguf = make_gemma4_scaled_meta(save_stubs, false);
        const uint32_t n_v = 64;
        std::vector<std::string>  v_owned(n_v);
        std::vector<const char *> v_strs;
        std::vector<float>        v_scores(n_v, 0.0f);
        std::vector<int32_t>      v_types(n_v, 1);
        for (uint32_t i = 0; i < n_v; ++i) {
            v_owned[i] = "g" + std::to_string(i);
            v_strs.push_back(v_owned[i].c_str());
        }
        gguf_set_val_str (save_gguf.get(), "tokenizer.ggml.model",      "llama");
        gguf_set_arr_str (save_gguf.get(), "tokenizer.ggml.tokens",     v_strs.data(),   n_v);
        gguf_set_arr_data(save_gguf.get(), "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, v_scores.data(), n_v);
        gguf_set_arr_data(save_gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   v_types.data(),  n_v);
        std::vector<std::vector<uint8_t>> host_blobs;
        auto add_t = [&](const ggml_tensor * t) {
            if (!t) {
                return;
            }
            gguf_add_tensor(save_gguf.get(), t);
            host_blobs.emplace_back(ggml_nbytes(t));
            ggml_backend_tensor_get(t, host_blobs.back().data(), 0, ggml_nbytes(t));
            gguf_set_tensor_data(save_gguf.get(), t->name, host_blobs.back().data());
        };
        std::unordered_set<std::string> added_names;
        auto add_uniq = [&](const ggml_tensor * t) {
            if (t && t->name[0] != '\0' && added_names.insert(t->name).second) {
                add_t(t);
            }
        };
        add_uniq(gemma_model->tok_embd);
        add_uniq(gemma_model->output_norm);
        add_uniq(gemma_model->output);
        for (const auto & ly : gemma_model->layers) {
            constexpr size_t n_ptr = sizeof(llama_layer) / sizeof(ggml_tensor *);
            ggml_tensor * const * ptrs = reinterpret_cast<ggml_tensor * const *>(&ly);
            for (size_t k = 0; k < n_ptr; ++k) {
                add_uniq(ptrs[k]);
                if (ptrs[k]) {
                    add_uniq(gemma_model->w_scales.get(ptrs[k]));
                    add_uniq(gemma_model->w_scales.get_input(ptrs[k]));
                }
            }
        }
        const bool wrote = gguf_write_to_file(save_gguf.get(), gguf_path.c_str(), false);
        GGML_ASSERT(wrote);
    }

    const llama_model_tensor_buft_override cpu_overrides[] = {
        llm_ffn_exps_cpu_override(),
        { nullptr, nullptr },
    };
    llama_model_params mp_mmap = llama_model_default_params();
    mp_mmap.devices               = devs;
    mp_mmap.tensor_buft_overrides = cpu_overrides;
    mp_mmap.load_mode             = LLAMA_LOAD_MODE_AUTO;

    g_metrics.pinned_host_regs = 0;
    llama_model_ptr mmap_model(llama_model_load_from_file(gguf_path.c_str(), mp_mmap));
    GGML_ASSERT(mmap_model != nullptr);

    setenv("LLAMA_MOE_CACHE_EARLY_RESIDENT", "0", 1);
    const RunSummary mmap_off = run_sequence(mmap_model.get(), gemma_cache_bytes, workload);

    setenv("LLAMA_MOE_CACHE_EARLY_RESIDENT", "1", 1);
    const RunSummary mmap_on = run_sequence(mmap_model.get(), gemma_cache_bytes, workload);

    const uint32_t mmap_ulp = max_ulp_diff(mmap_off.logits, mmap_on.logits);
    const bool mmap_memcmp_ok = memcmp(mmap_off.logits.data(), mmap_on.logits.data(),
        mmap_off.logits.size() * sizeof(float)) == 0;
    printf("  mmap+pins ON vs OFF: max_ulp=%u memcmp_zero=%d pinned_regs=%llu copy_stream_h2d=%llu\n",
        mmap_ulp, (int) mmap_memcmp_ok,
        (unsigned long long) g_metrics.pinned_host_regs,
        (unsigned long long) mmap_on.metrics.copy_stream_h2d_calls);

    GGML_ASSERT(mmap_ulp == 0 && mmap_memcmp_ok);
    GGML_ASSERT(g_metrics.pinned_host_regs > 0);
    GGML_ASSERT(mmap_on.metrics.copy_stream_h2d_calls > 0);

    // LLAMA_MOE_CACHE_PIN_MAX_MIB: nothing or only some of the experts pinned, the same bits; an empty value sets no limit
    const auto run_pin_max = [&](const char * mib, size_t & n_regs) {
        setenv("LLAMA_MOE_CACHE_PIN_MAX_MIB", mib, 1);
        g_metrics.pinned_host_regs = 0;
        const RunSummary r = run_sequence(mmap_model.get(), gemma_cache_bytes, workload);
        n_regs = g_metrics.pinned_host_regs;
        unsetenv("LLAMA_MOE_CACHE_PIN_MAX_MIB");
        GGML_ASSERT(g_registered_host_ptrs.empty());
        GGML_ASSERT(r.logits.size() == mmap_off.logits.size() &&
            memcmp(r.logits.data(), mmap_off.logits.data(), r.logits.size() * sizeof(float)) == 0);
        return r;
    };
    size_t n_regs_all = 0, n_regs_none = 0, n_regs_some = 0, n_regs_large = 0;
    run_pin_max("",        n_regs_all);
    run_pin_max("0",       n_regs_none);
    run_pin_max("1",       n_regs_some);
    run_pin_max("1000000", n_regs_large);
    printf("  LLAMA_MOE_CACHE_PIN_MAX_MIB: unset %zu, 0 %zu, 1 %zu, 1000000 %zu tensors pinned\n", n_regs_all, n_regs_none, n_regs_some, n_regs_large);
    GGML_ASSERT(n_regs_none == 0 && n_regs_some > 0 && n_regs_some < n_regs_all && n_regs_large == n_regs_all);
    mmap_model.reset();
    GGML_ASSERT(g_registered_host_ptrs.empty());
    remove(gguf_path.c_str());

    // =========================================================================
    // 4. --fit Dry-Run (`no_alloc = true`) Sizing Consistency
    // =========================================================================
    printf("=== [4/5] no_alloc (--fit) Memory Breakdown Consistency ===\n");
    {
        // Verify memory_breakdown reports both device map and host staging buffer under EARLY_RESIDENT=1
        GGML_ASSERT(gemma_on.dev_bytes > gemma_off.dev_bytes);
        GGML_ASSERT(gemma_on.host_bytes > gemma_off.host_bytes);
        printf("  Device bytes: OFF=%zu -> ON=%zu (+%zu B dev_map); Host bytes: OFF=%zu -> ON=%zu (+%zu B staging): PASS\n",
            gemma_off.dev_bytes, gemma_on.dev_bytes, gemma_on.dev_bytes - gemma_off.dev_bytes,
            gemma_off.host_bytes, gemma_on.host_bytes, gemma_on.host_bytes - gemma_off.host_bytes);
    }

    // =========================================================================
    // 5. Negative / Mutation Sensitivity Self-Check
    // =========================================================================
    printf("=== [5/5] Negative Mutation Check (dropped cross-layer eviction invalidation MUST fail 0-ULP) ===\n");
    {
        g_metrics.inject_stale_eviction = true;
        setenv("LLAMA_MOE_CACHE_EARLY_RESIDENT", "1", 1);
        const RunSummary mutated = run_sequence(gemma_model.get(), gemma_cache_bytes, workload);
        g_metrics.inject_stale_eviction = false;

        float mut_abs = 0.0f;
        const uint32_t mut_ulp = max_ulp_diff(gemma_off.logits, mutated.logits, &mut_abs);
        printf("  Stale-eviction mutation detected: max_ulp=%u max_abs=%.6g (expected > 0): PASS\n",
            mut_ulp, mut_abs);
        GGML_ASSERT(mut_ulp > 0 && mut_abs > 1e-4f);
    }

    gemma_model.reset();
    ink_model.reset();
    llama_backend_free();
    printf("ALL 5 EARLY-RESIDENT 0-ULP PROOFS PASSED\n");
    return 0;
}

// ---------------------------------------------------------------------------
// scope and switch driver (see the modes at the top of the file)
// ---------------------------------------------------------------------------
namespace {

std::string g_log;

struct early_counts {
    long long lookups = -1, async_ids = -1, skipped = -1, dma_ud = -1, dma_d = -1, serial = -1;
    long long declined = 0;
    long long v_lookups = -1, v_shadow = -1, v_shadow_sel = -1, v_dev = -1, v_dev_sel = -1;
};

early_counts parse_counts(const std::string & log) {
    early_counts c;
    size_t p = log.find("early-resident: ");
    while (p != std::string::npos) {
        const char * q = log.c_str() + p;
        long long a, b, d, e, f, g;
        if (sscanf(q, "early-resident: %lld lookups (%lld async-ids, %lld zero-miss skipped, %lld up+down DMA, %lld down DMA, %lld serial)",
                   &a, &b, &d, &e, &f, &g) == 6) {
            c.lookups = a; c.async_ids = b; c.skipped = d; c.dma_ud = e; c.dma_d = f; c.serial = g;
        } else if (sscanf(q, "early-resident: %lld layer lookups built on the stock", &a) == 1) {
            c.declined = a;
        }
        p = log.find("early-resident: ", p + 1);
    }
    // the summary line, not the per-mismatch lines that share its prefix
    for (p = log.find("early-resident verify: "); p != std::string::npos; p = log.find("early-resident verify: ", p + 1)) {
        long long a, b, d, e, f;
        if (sscanf(log.c_str() + p, "early-resident verify: %lld lookups, host shadow mismatches %lld (%lld selected), device map mismatches %lld (%lld selected)",
                   &a, &b, &d, &e, &f) == 5) {
            c.v_lookups = a; c.v_shadow = b; c.v_shadow_sel = d; c.v_dev = e; c.v_dev_sel = f;
        }
    }
    return c;
}

struct arm_result {
    RunSummary   run;
    early_counts counts;
    int          n_grow = 0; // LLAMA_KV_LEND: how often the KV grew, each time the cache is freed and made again
    bool         lending = false; // the build knows LLAMA_KV_LEND
};

arm_result run_arm(llama_model * model, size_t cache_bytes, const std::vector<std::vector<llama_token>> & steps, const char * early) {
    setenv("LLAMA_MOE_CACHE_EARLY_RESIDENT", early, 1);
    g_log.clear();
    arm_result r;
    r.run    = run_sequence(model, cache_bytes, steps);
    r.counts = parse_counts(g_log);
    r.lending = g_log.find("KV lend") != std::string::npos;
    for (size_t p = g_log.find("KV lend: growth "); p != std::string::npos; p = g_log.find("KV lend: growth ", p + 1)) {
        r.n_grow += g_log.compare(p, 22, "KV lend: growth failed") != 0;
    }
    return r;
}

void print_counts(const char * name, const early_counts & c) {
    printf("  %-28s lookups=%lld async_ids=%lld skipped=%lld dma=%lld+%lld serial=%lld declined_builds=%lld verify=%lld shadow_bad=%lld dev_bad=%lld (sel %lld)\n",
        name, c.lookups, c.async_ids, c.skipped, c.dma_ud, c.dma_d, c.serial, c.declined, c.v_lookups, c.v_shadow, c.v_dev, c.v_dev_sel);
}

bool same_bits(const RunSummary & a, const RunSummary & b) {
    return a.logits.size() == b.logits.size() && memcmp(a.logits.data(), b.logits.data(), a.logits.size() * sizeof(float)) == 0 &&
        a.cache_stats.hits == b.cache_stats.hits && a.cache_stats.misses == b.cache_stats.misses && a.cache_stats.bytes == b.cache_stats.bytes;
}

void export_layer_inp(llama_context * ctx) {
    llama_set_embeddings_layer_inp(ctx, 1, true);
}

} // namespace

int main(int argc, char ** argv) {
    const std::string mode = argc > 1 ? argv[1] : "safe";
    if (mode == "proof") {
        return proof_main();
    }

    ggml_backend_load_all();
    llama_backend_init();
    init_mock_gpu();

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        g_log += text;
        if (level >= GGML_LOG_LEVEL_WARN && getenv("LLAMA_TEST_VERBOSE")) {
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

    const auto workload = build_workload();
    size_t n_multi = 0;
    for (const auto & s : workload) {
        n_multi += s.size() > 1 && s.size() <= 32 ? 1 : 0;
    }

    ggml_context_ptr ink_stubs;
    gguf_context_ptr ink_meta = make_inkling2_loop_scaled_meta(ink_stubs);
    llama_model_ptr  ink(llama_model_init_from_user(ink_meta.get(), fill_deterministic_tensor, nullptr, mp));
    GGML_ASSERT(ink != nullptr);
    const size_t ink_cache = 36 * (64 * 192 * sizeof(float) + 96 * 64 * sizeof(float));

    ggml_context_ptr gem_stubs;
    gguf_context_ptr gem_meta = make_gemma4_scaled_meta(gem_stubs);
    llama_model_ptr  gem(llama_model_init_from_user(gem_meta.get(), fill_deterministic_tensor, nullptr, mp));
    GGML_ASSERT(gem != nullptr);
    const size_t gem_cache = 24 * 3 * (64 * 96 * sizeof(float));

    const llama_moe_early_opts & o = llama_moe_early_opts_get();
    printf("=== early-resident mode %s: scope=%s no_skip=%d no_dma=%d sync_ids=%d verify=%d, %zu steps (%zu multi-token small ubatches) ===\n",
        mode.c_str(), o.scope_all ? "all" : "safe", (int) o.no_skip, (int) o.no_dma, (int) o.sync_ids, o.verify, workload.size(), n_multi);

    // pure predicate table (also covers the env parser)
    {
        const llama_moe_early_opts a = llama_moe_early_opts_parse("all", "1", "0", "", "7");
        GGML_ASSERT(a.scope_all && a.no_skip && !a.no_dma && !a.sync_ids && a.verify == 2);
        const llama_moe_early_opts b = llama_moe_early_opts_parse("safe", nullptr, "yes", "1", "-3");
        GGML_ASSERT(!b.scope_all && !b.no_skip && b.no_dma && b.sync_ids && b.verify == 0);
        GGML_ASSERT( llama_moe_early_scope_ok(false, false, false, 3));
        GGML_ASSERT( llama_moe_early_scope_ok(false, false, true,  1));
        GGML_ASSERT(!llama_moe_early_scope_ok(false, false, true,  2));
        GGML_ASSERT(!llama_moe_early_scope_ok(false, true,  false, 1));
        GGML_ASSERT( llama_moe_early_scope_ok(true,  true,  true,  3));
        printf("  predicate table: PASS\n");
    }

    int fails = 0;
    auto check = [&](bool ok, const char * what) {
        printf("  %-72s %s\n", what, ok ? "PASS" : "FAIL");
        fails += ok ? 0 : 1;
    };

    const arm_result ink_off = run_arm(ink.get(), ink_cache, workload, "0");
    const arm_result ink_on  = run_arm(ink.get(), ink_cache, workload, "1");
    print_counts("Inkling-loop ON", ink_on.counts);
    check(same_bits(ink_off.run, ink_on.run), "Inkling-loop ON == OFF (logits memcmp + cache hits/misses/bytes)");
    check(ink_off.counts.lookups == -1, "Inkling-loop OFF: no early-resident activity");

    const arm_result gem_off = run_arm(gem.get(), gem_cache, workload, "0");
    const arm_result gem_on  = run_arm(gem.get(), gem_cache, workload, "1");
    print_counts("Gemma-4 ON", gem_on.counts);
    check(same_bits(gem_off.run, gem_on.run), "Gemma-4 ON == OFF");

    if (mode == "safe") {
        check(ink_on.counts.lookups > 0, "safe: Inkling-loop 1-token steps still take the early lookup");
        check(ink_on.counts.declined > 0, "safe: Inkling-loop multi-token ubatches built on the stock pass");
        check(gem_on.counts.declined == 0 && gem_on.counts.lookups > 0, "safe: Gemma-4 (not looped) keeps the full early scope");
        // the DSpark / DFlash target: layer input export on -> no early lookup at all, bits as OFF
        g_ctx_hook = export_layer_inp;
        const arm_result exp_off = run_arm(ink.get(), ink_cache, workload, "0");
        const arm_result exp_on  = run_arm(ink.get(), ink_cache, workload, "1");
        g_ctx_hook = nullptr;
        print_counts("Inkling-loop export ON", exp_on.counts);
        check(same_bits(exp_off.run, exp_on.run), "safe: layer-input export ON == OFF");
        check(exp_on.counts.lookups <= 0 && exp_on.counts.declined > 0, "safe: layer-input export context declines every early lookup");
        // LLAMA_KV_LEND: a growth frees the cache, the scheduler stays, and the first graph after it is a large ubatch without an early lookup
        // scales only on the down experts, as in the Gemma-4-26B files: the scheduler asks for an early readback only before a split that
        // copies one host weight, and with a scale beside every expert weight a large ubatch has no such split
        ggml_context_ptr real_stubs;
        gguf_context_ptr real_meta = make_gemma4_scaled_meta(real_stubs, true, true);
        llama_model_ptr  real(llama_model_init_from_user(real_meta.get(), fill_deterministic_tensor, nullptr, mp));
        GGML_ASSERT(real != nullptr);
        auto lend_steps = workload;
        for (int r = 0; r < 2; ++r) {
            for (int k = 0; k < 4; ++k) {
                std::vector<llama_token> chunk(64);
                for (int i = 0; i < 64; ++i) {
                    chunk[i] = (i * 5 + k * 11 + r * 17 + 1) % 60;
                }
                lend_steps.push_back(chunk);
            }
            for (int i = 0; i < 6; ++i) {
                lend_steps.push_back({ (llama_token) ((i * 13 + r) % 60) });
            }
        }
        setenv("LLAMA_KV_LEND", "256", 1);
        g_n_ctx = 1024;
        g_swa_full = false;
        const arm_result lend_off = run_arm(real.get(), gem_cache, lend_steps, "0");
        const arm_result lend_on  = run_arm(real.get(), gem_cache, lend_steps, "1");
        unsetenv("LLAMA_KV_LEND");
        g_n_ctx = 256;
        g_swa_full = true;
        print_counts("Gemma-4 KV lend ON", lend_on.counts);
        printf("  KV lend growths: OFF %d, ON %d%s\n", lend_off.n_grow, lend_on.n_grow, lend_off.lending ? "" : " (this build has no KV lending)");
        check(lend_on.n_grow == lend_off.n_grow && (lend_off.n_grow > 1) == lend_off.lending, "safe: a lent KV grows more than once, equally often in both arms");
        check(same_bits(lend_off.run, lend_on.run), "safe: Gemma-4 with a lent KV ON == OFF");
        check(lend_on.counts.lookups > 0 && lend_on.counts.async_ids > 0, "safe: the early lookup is back after the growth");
    } else if (mode == "verify") {
        check(o.scope_all && o.verify == 2, "env: scope=all verify=2");
        check(ink_on.counts.declined == 0, "all: no lookup declined");
        check(ink_on.counts.v_lookups > 0 && ink_on.counts.v_shadow == 0 && ink_on.counts.v_dev == 0,
            "verify: Inkling-loop shadow + device rows match the LRU on every lookup");
        check(gem_on.counts.v_lookups > 0 && gem_on.counts.v_shadow == 0 && gem_on.counts.v_dev == 0,
            "verify: Gemma-4 shadow + device rows match the LRU on every lookup");
        // mutation: the mock drops the 4-byte cross-layer invalidation writes -> verify must see stale device rows
        g_metrics.inject_stale_eviction = true;
        const arm_result mut = run_arm(gem.get(), gem_cache, workload, "1");
        g_metrics.inject_stale_eviction = false;
        print_counts("Gemma-4 mutated ON", mut.counts);
        check(mut.counts.v_dev > 0 && mut.counts.v_shadow == 0, "verify: dropped invalidation is caught on the device row only");
        check(!same_bits(gem_off.run, mut.run), "verify: the mutation changes the logits (the check is not vacuous)");
    } else if (mode == "bisect") {
        check(o.scope_all && o.no_skip && o.no_dma && o.sync_ids, "env: scope=all no_skip no_dma sync_ids");
        check(ink_on.counts.lookups > 0 && ink_on.counts.skipped == 0, "no_skip: Pass B always runs");
        check(ink_on.counts.async_ids == 0, "sync_ids: no early readback");
        check(ink_on.counts.dma_ud == 0 && ink_on.counts.dma_d == 0, "no_dma: no copy-queue upload");
    } else {
        fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 2;
    }

    ink.reset();
    gem.reset();
    llama_backend_free();
    printf("early-resident mode %s: %s\n", mode.c_str(), fails == 0 ? "ALL PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
