// SPDX-License-Identifier: AGPL-3.0-only
// Resident KV window (--kv-resident): a CUDA buffer type for KV tensors that keeps only some pages in VRAM.
//
// The buffer is one reserved virtual address range of n_pages pages (the VMM granularity, 2 MiB). Every page has a
// pinned host allocation (CU_MEM_LOCATION_TYPE_HOST_NUMA) and n_dev of them are backed by a device allocation instead.
// A page is mapped into the range from wherever it lives, so kernels (set_rows, flash attention, copies) address the
// tensors exactly as in a plain device buffer: a VRAM page is read at VRAM speed, a host page over PCIe. The values and
// the kernels are the same as with a plain device buffer, only the placement of the bytes differs.
//
// The owner (llama_kv_cache) tells the buffer which pages to keep in VRAM (set_hot); a page that moves is copied through
// two permanent views of the physical allocations (host pages at va_host, device pages at va_dev) and then remapped.
// Moves happen between graphs, after a device synchronization, so no kernel sees a page in flight. The virtual addresses
// never change, so captured CUDA graphs stay valid.

#include "kv-resident.cuh"

#include "ggml-backend-impl.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <mutex>
#include <string>
#include <vector>

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_KV_RESIDENT_AVAILABLE
#endif

// the CUDA device behind a ggml device id (virtual devices of one physical GPU map to it)
static int kv_resident_phys(int device) {
    return ggml_cuda_info().devices[device].physical_device;
}

struct ggml_backend_cuda_kv_resident_buft_context {
    int         device;
    size_t      dev_bytes;
    size_t      granularity;
    std::string name;
};

static const char * ggml_backend_cuda_kv_resident_buft_get_name(ggml_backend_buffer_type_t buft) {
    return ((ggml_backend_cuda_kv_resident_buft_context *) buft->context)->name.c_str();
}

bool ggml_backend_buft_is_cuda_kv_resident(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_kv_resident_buft_get_name;
}

#ifdef GGML_CUDA_KV_RESIDENT_AVAILABLE

struct ggml_backend_cuda_kv_resident_buffer_context {
    int    device;
    int    phys;
    size_t gran;
    size_t size;
    int    n_pages;
    int    n_dev;

    CUdeviceptr va      = 0; // the tensors' range
    CUdeviceptr va_host = 0; // every host page, always mapped here
    CUdeviceptr va_dev  = 0; // every device page, always mapped here

    std::vector<CUmemGenericAllocationHandle> h_host; // [n_pages], empty when every page fits in VRAM
    std::vector<CUmemGenericAllocationHandle> h_dev;  // [n_dev]
    std::vector<int> page_slot; // device slot of each page, -1 on the host
    std::vector<int> slot_page; // page of each device slot, -1 free

    uint64_t n_in = 0, n_out = 0, n_moves = 0;

    std::string name;

    ~ggml_backend_cuda_kv_resident_buffer_context() {
        release();
    }

    void release() {
        if (va) {
            for (int p = 0; p < n_pages; ++p) {
                if (page_mapped(p)) {
                    cuMemUnmap(va + (size_t) p*gran, gran);
                }
            }
            cuMemAddressFree(va, (size_t) n_pages*gran);
            va = 0;
        }
        if (va_host) {
            cuMemUnmap(va_host, (size_t) n_pages*gran);
            cuMemAddressFree(va_host, (size_t) n_pages*gran);
            va_host = 0;
        }
        if (va_dev) {
            cuMemUnmap(va_dev, (size_t) n_dev*gran);
            cuMemAddressFree(va_dev, (size_t) n_dev*gran);
            va_dev = 0;
        }
        for (auto h : h_host) {
            cuMemRelease(h);
        }
        for (auto h : h_dev) {
            cuMemRelease(h);
        }
        h_host.clear();
        h_dev.clear();
    }

    bool page_mapped(int p) const {
        return page_slot[p] >= 0 || !h_host.empty();
    }

    CUmemAccessDesc access() const {
        CUmemAccessDesc acc = {};
        acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        acc.location.id   = phys;
        acc.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        return acc;
    }

    CUresult map_page(int p) {
        const CUmemAccessDesc acc = access();
        const CUmemGenericAllocationHandle h = page_slot[p] >= 0 ? h_dev[page_slot[p]] : h_host[p];
        CUresult r = cuMemMap(va + (size_t) p*gran, gran, 0, h, 0);
        if (r == CUDA_SUCCESS) {
            r = cuMemSetAccess(va + (size_t) p*gran, gran, &acc, 1);
        }
        return r;
    }
};

static bool kv_resident_host_prop(int phys, CUmemAllocationProp & prop) {
    int numa_id = -1;
    cuDeviceGetAttribute(&numa_id, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, phys);
    prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.location.id   = numa_id < 0 ? 0 : numa_id;
    return true;
}

static CUmemAllocationProp kv_resident_dev_prop(int phys) {
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = phys;
    return prop;
}

// the page size, 0 when host pages cannot be mapped on this device
static size_t kv_resident_granularity(int device) {
    static std::mutex mutex;
    static std::vector<long long> cache(GGML_CUDA_MAX_DEVICES, -1);
    std::lock_guard<std::mutex> lock(mutex);
    if (cache[device] >= 0) {
        return (size_t) cache[device];
    }
    cache[device] = 0;

    const char * env = getenv("GGML_CUDA_KV_RESIDENT");
    if (env && atoi(env) == 0) {
        return 0;
    }

    const int phys = kv_resident_phys(device);
    int vmm = 0;
    int host_numa_vmm = 0;
    cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, phys);
    // CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, by number for older headers
    if (cuDeviceGetAttribute(&host_numa_vmm, (CUdevice_attribute) 141, phys) != CUDA_SUCCESS) {
        host_numa_vmm = 0;
    }
    if (!vmm || !host_numa_vmm) {
        GGML_LOG_INFO("%s: device %d cannot map host memory into a virtual range (vmm %d, host numa vmm %d), no resident KV window\n",
                __func__, device, vmm, host_numa_vmm);
        return 0;
    }

    size_t g_dev  = 0;
    size_t g_host = 0;
    const CUmemAllocationProp pd = kv_resident_dev_prop(phys);
    CUmemAllocationProp ph;
    kv_resident_host_prop(phys, ph);
    if (cuMemGetAllocationGranularity(&g_dev, &pd, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS ||
        cuMemGetAllocationGranularity(&g_host, &ph, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS || g_dev == 0 || g_host == 0) {
        (void) cudaGetLastError();
        return 0;
    }
    size_t g = std::max(g_dev, g_host);
    if (g % g_dev != 0 || g % g_host != 0) {
        g = g_dev*g_host;
    }
    cache[device] = (long long) g;
    return g;
}

static void ggml_backend_cuda_kv_resident_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_cuda_kv_resident_buffer_context *) buffer->context;
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    delete ctx;
}

static void * ggml_backend_cuda_kv_resident_buffer_get_base(ggml_backend_buffer_t buffer) {
    return (void *) ((ggml_backend_cuda_kv_resident_buffer_context *) buffer->context)->va;
}

static enum ggml_status ggml_backend_cuda_kv_resident_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    auto * ctx = (ggml_backend_cuda_kv_resident_buffer_context *) buffer->context;

    if (tensor->view_src != NULL) {
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type)) {
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size   = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);
        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_kv_resident_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_cuda_kv_resident_buffer_context *) buffer->context;
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_kv_resident_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_cuda_kv_resident_buffer_context *) buffer->context;
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyDefault, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_kv_resident_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_cuda_kv_resident_buffer_context *) buffer->context;
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDefault, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_kv_resident_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_UNUSED_VARS(buffer, src, dst);
    return false;
}

static void ggml_backend_cuda_kv_resident_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (ggml_backend_cuda_kv_resident_buffer_context *) buffer->context;
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((void *) ctx->va, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_kv_resident_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_kv_resident_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_kv_resident_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_kv_resident_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_kv_resident_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_kv_resident_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_kv_resident_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cuda_kv_resident_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_kv_resident_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static ggml_backend_buffer_t ggml_backend_cuda_kv_resident_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * bctx = (ggml_backend_cuda_kv_resident_buft_context *) buft->context;
    ggml_cuda_set_device(bctx->device);

    auto * ctx = new ggml_backend_cuda_kv_resident_buffer_context();
    ctx->device  = bctx->device;
    ctx->phys    = kv_resident_phys(bctx->device);
    ctx->gran    = bctx->granularity;
    ctx->n_pages = (int) ((size + ctx->gran - 1) / ctx->gran);
    ctx->size    = (size_t) ctx->n_pages*ctx->gran;
    ctx->n_dev   = (int) std::min<size_t>(ctx->n_pages, (bctx->dev_bytes + ctx->gran - 1) / ctx->gran);
    ctx->name    = bctx->name;
    ctx->page_slot.assign(ctx->n_pages, -1);
    ctx->slot_page.assign(ctx->n_dev, -1);

    const bool all_dev = ctx->n_dev == ctx->n_pages;

    auto fail = [&](const char * what, CUresult r) -> ggml_backend_buffer_t {
        const char * s = nullptr;
        cuGetErrorString(r, &s);
        GGML_LOG_ERROR("%s: %s failed for %.2f MiB (%d pages, %d in VRAM): %s\n", __func__, what, size/1024.0/1024.0, ctx->n_pages, ctx->n_dev, s ? s : "?");
        delete ctx;
        (void) cudaGetLastError();
        return nullptr;
    };

    CUresult r = cuMemAddressReserve(&ctx->va, ctx->size, ctx->gran, 0, 0);
    if (r != CUDA_SUCCESS) {
        ctx->va = 0;
        return fail("cuMemAddressReserve", r);
    }

    const CUmemAllocationProp pd = kv_resident_dev_prop(ctx->phys);
    CUmemAllocationProp ph;
    kv_resident_host_prop(ctx->phys, ph);
    const CUmemAccessDesc acc = ctx->access();

    if (ctx->n_dev > 0) {
        r = cuMemAddressReserve(&ctx->va_dev, (size_t) ctx->n_dev*ctx->gran, ctx->gran, 0, 0);
        if (r != CUDA_SUCCESS) {
            ctx->va_dev = 0;
            return fail("cuMemAddressReserve", r);
        }
        ctx->h_dev.reserve(ctx->n_dev);
        for (int k = 0; k < ctx->n_dev; ++k) {
            CUmemGenericAllocationHandle h;
            r = cuMemCreate(&h, ctx->gran, &pd, 0);
            if (r != CUDA_SUCCESS) {
                return fail("cuMemCreate (device)", r);
            }
            ctx->h_dev.push_back(h);
            r = cuMemMap(ctx->va_dev + (size_t) k*ctx->gran, ctx->gran, 0, h, 0);
            if (r != CUDA_SUCCESS) {
                return fail("cuMemMap (device)", r);
            }
        }
        r = cuMemSetAccess(ctx->va_dev, (size_t) ctx->n_dev*ctx->gran, &acc, 1);
        if (r != CUDA_SUCCESS) {
            return fail("cuMemSetAccess (device)", r);
        }
    }

    if (!all_dev) {
        r = cuMemAddressReserve(&ctx->va_host, ctx->size, ctx->gran, 0, 0);
        if (r != CUDA_SUCCESS) {
            ctx->va_host = 0;
            return fail("cuMemAddressReserve", r);
        }
        ctx->h_host.reserve(ctx->n_pages);
        for (int p = 0; p < ctx->n_pages; ++p) {
            CUmemGenericAllocationHandle h;
            r = cuMemCreate(&h, ctx->gran, &ph, 0);
            if (r != CUDA_SUCCESS) {
                return fail("cuMemCreate (host)", r);
            }
            ctx->h_host.push_back(h);
            r = cuMemMap(ctx->va_host + (size_t) p*ctx->gran, ctx->gran, 0, h, 0);
            if (r != CUDA_SUCCESS) {
                return fail("cuMemMap (host)", r);
            }
        }
        r = cuMemSetAccess(ctx->va_host, ctx->size, &acc, 1);
        if (r != CUDA_SUCCESS) {
            return fail("cuMemSetAccess (host)", r);
        }
    }

    // start with the first pages in VRAM, the owner moves them where it needs them
    for (int k = 0; k < ctx->n_dev; ++k) {
        ctx->page_slot[k] = k;
        ctx->slot_page[k] = k;
    }
    for (int p = 0; p < ctx->n_pages; ++p) {
        r = ctx->map_page(p);
        if (r != CUDA_SUCCESS) {
            return fail("cuMemMap (window)", r);
        }
    }

    GGML_LOG_INFO("%s: %s: %.2f MiB in %d pages of %zu KiB, %d in VRAM (%.2f MiB), the rest in pinned host memory\n", __func__,
            ctx->name.c_str(), ctx->size/1024.0/1024.0, ctx->n_pages, ctx->gran/1024, ctx->n_dev, (double) ctx->n_dev*ctx->gran/1024.0/1024.0);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_kv_resident_buffer_interface, ctx, size);
}

int ggml_backend_cuda_kv_resident_set_hot(ggml_backend_buffer_t buffer, const int32_t * pages, int n_req) {
    if (buffer == nullptr || buffer->iface.free_buffer != ggml_backend_cuda_kv_resident_buffer_free_buffer) {
        return -1;
    }
    auto * ctx = (ggml_backend_cuda_kv_resident_buffer_context *) buffer->context;
    if (ctx->n_dev == ctx->n_pages) {
        return 0;
    }

    // the wanted pages, in order, up to the VRAM page count
    std::vector<char> want(ctx->n_pages, 0);
    std::vector<int>  incoming;
    int n_want = 0;
    for (int i = 0; i < n_req && n_want < ctx->n_dev; ++i) {
        const int p = pages[i];
        if (p < 0 || p >= ctx->n_pages || want[p]) {
            continue;
        }
        want[p] = 1;
        n_want++;
        if (ctx->page_slot[p] < 0) {
            incoming.push_back(p);
        }
    }
    if (incoming.empty()) {
        return 0;
    }

    // the slots to fill: free ones, then the ones of resident pages nobody wants
    std::vector<int> slots;
    for (int k = 0; k < ctx->n_dev && slots.size() < incoming.size(); ++k) {
        if (ctx->slot_page[k] < 0) {
            slots.push_back(k);
        }
    }
    for (int k = 0; k < ctx->n_dev && slots.size() < incoming.size(); ++k) {
        const int q = ctx->slot_page[k];
        if (q >= 0 && !want[q]) {
            slots.push_back(k);
        }
    }
    GGML_ASSERT(slots.size() == incoming.size());

    ggml_cuda_set_device(ctx->device);
    // no kernel of an earlier graph may touch a page while it moves
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaStream_t stream = cudaStreamPerThread;
    std::vector<int> evicted;
    for (size_t i = 0; i < incoming.size(); ++i) {
        const int k = slots[i];
        const int q = ctx->slot_page[k];
        char * dev_page = (char *) ctx->va_dev + (size_t) k*ctx->gran;
        if (q >= 0) {
            // the evicted page goes home first, then the slot takes the incoming page
            CUDA_CHECK(cudaMemcpyAsync((char *) ctx->va_host + (size_t) q*ctx->gran, dev_page, ctx->gran, cudaMemcpyDefault, stream));
            evicted.push_back(q);
        }
        const int p = incoming[i];
        CUDA_CHECK(cudaMemcpyAsync(dev_page, (char *) ctx->va_host + (size_t) p*ctx->gran, ctx->gran, cudaMemcpyDefault, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (const int q : evicted) {
        CU_CHECK(cuMemUnmap(ctx->va + (size_t) q*ctx->gran, ctx->gran));
        ctx->slot_page[ctx->page_slot[q]] = -1;
        ctx->page_slot[q] = -1;
    }
    for (size_t i = 0; i < incoming.size(); ++i) {
        const int p = incoming[i];
        CU_CHECK(cuMemUnmap(ctx->va + (size_t) p*ctx->gran, ctx->gran));
        ctx->page_slot[p] = slots[i];
        ctx->slot_page[slots[i]] = p;
    }
    for (const int q : evicted) {
        CU_CHECK(ctx->map_page(q));
    }
    for (const int p : incoming) {
        CU_CHECK(ctx->map_page(p));
    }

    ctx->n_in    += incoming.size();
    ctx->n_out   += evicted.size();
    ctx->n_moves += 1;

    return (int) incoming.size();
}

bool ggml_backend_cuda_kv_resident_in_vram(ggml_backend_buffer_t buffer, const void * data, size_t size) {
    if (buffer == nullptr || size == 0 || buffer->iface.free_buffer != ggml_backend_cuda_kv_resident_buffer_free_buffer) {
        return false;
    }
    const auto * ctx = (const ggml_backend_cuda_kv_resident_buffer_context *) buffer->context;
    const size_t offs = (size_t) data - (size_t) ctx->va;
    if ((size_t) data < (size_t) ctx->va || offs + size > ctx->size) {
        return false;
    }
    for (size_t p = offs/ctx->gran; p <= (offs + size - 1)/ctx->gran; ++p) {
        if (ctx->page_slot[p] < 0) {
            return false;
        }
    }
    return true;
}

void ggml_backend_cuda_kv_resident_stats(ggml_backend_buffer_t buffer, uint64_t * out) {
    for (int i = 0; i < 5; ++i) {
        out[i] = 0;
    }
    if (buffer == nullptr || buffer->iface.free_buffer != ggml_backend_cuda_kv_resident_buffer_free_buffer) {
        return;
    }
    auto * ctx = (ggml_backend_cuda_kv_resident_buffer_context *) buffer->context;
    out[0] = ctx->n_dev;
    out[1] = ctx->n_pages;
    out[2] = ctx->n_in;
    out[3] = ctx->n_out;
    out[4] = ctx->n_moves;
}

#else

int ggml_backend_cuda_kv_resident_set_hot(ggml_backend_buffer_t buffer, const int32_t * pages, int n_pages) {
    GGML_UNUSED_VARS(buffer, pages, n_pages);
    return -1;
}

bool ggml_backend_cuda_kv_resident_in_vram(ggml_backend_buffer_t buffer, const void * data, size_t size) {
    GGML_UNUSED_VARS(buffer, data, size);
    return false;
}

void ggml_backend_cuda_kv_resident_stats(ggml_backend_buffer_t buffer, uint64_t * out) {
    GGML_UNUSED(buffer);
    for (int i = 0; i < 5; ++i) {
        out[i] = 0;
    }
}

#endif // GGML_CUDA_KV_RESIDENT_AVAILABLE

static size_t ggml_backend_cuda_kv_resident_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    return ((ggml_backend_cuda_kv_resident_buft_context *) buft->context)->granularity;
}

static size_t ggml_backend_cuda_kv_resident_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    size_t size = ggml_nbytes(tensor);
    const int64_t ne0 = tensor->ne[0];
    if (ggml_is_quantized(tensor->type) && ne0 % MATRIX_ROW_PADDING != 0) {
        size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
    }
    return size;
}

static ggml_backend_buffer_t ggml_backend_cuda_kv_resident_buft_alloc_buffer_any(ggml_backend_buffer_type_t buft, size_t size) {
#ifdef GGML_CUDA_KV_RESIDENT_AVAILABLE
    return ggml_backend_cuda_kv_resident_buft_alloc_buffer(buft, size);
#else
    GGML_UNUSED_VARS(buft, size);
    return nullptr;
#endif
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_kv_resident_buft_interface = {
    /* .get_name         = */ ggml_backend_cuda_kv_resident_buft_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_kv_resident_buft_alloc_buffer_any,
    /* .alloc_buffer_n   = */ NULL,
    /* .get_alignment    = */ ggml_backend_cuda_kv_resident_buft_get_alignment,
    /* .get_max_size     = */ NULL,
    /* .get_alloc_size   = */ ggml_backend_cuda_kv_resident_buft_get_alloc_size,
    /* .get_alloc_size_n = */ NULL,
    /* .is_host          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_kv_resident_buffer_type(ggml_backend_dev_t dev, size_t dev_bytes) {
#ifdef GGML_CUDA_KV_RESIDENT_AVAILABLE
    static std::mutex mutex;
    static std::vector<ggml_backend_buffer_type *> bufts; // one per (device, VRAM bytes), kept for the process lifetime
    std::lock_guard<std::mutex> lock(mutex);

    if (dev == nullptr || ggml_backend_dev_backend_reg(dev) != ggml_backend_cuda_reg()) {
        return nullptr;
    }
    int device = -1;
    for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
        if (ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i) == dev) {
            device = i;
            break;
        }
    }
    if (device < 0) {
        return nullptr;
    }
    const size_t g = kv_resident_granularity(device);
    if (g == 0) {
        return nullptr;
    }
    for (auto * b : bufts) {
        auto * c = (ggml_backend_cuda_kv_resident_buft_context *) b->context;
        if (c->device == device && c->dev_bytes == dev_bytes) {
            return b;
        }
    }
    auto * b = new ggml_backend_buffer_type{
        /* .iface   = */ ggml_backend_cuda_kv_resident_buft_interface,
        /* .device  = */ dev,
        /* .context = */ new ggml_backend_cuda_kv_resident_buft_context{device, dev_bytes, g, GGML_CUDA_NAME + std::to_string(device) + "_KVRes"},
    };
    bufts.push_back(b);
    return b;
#else
    GGML_UNUSED_VARS(dev, dev_bytes);
    return nullptr;
#endif
}
