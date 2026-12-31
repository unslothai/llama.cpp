// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "batch-copy.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "ggml-cpp.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <utility>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct ggml_cuda_batch_copy_descriptor {
    const unsigned char * src;
    unsigned char * dst;
    size_t size;
};

static __global__ void ggml_cuda_batch_copy_kernel(const ggml_cuda_batch_copy_descriptor * copies, size_t count) {
    // Blocks along y cooperate on each descriptor.
    const size_t index = blockIdx.x;
    if (index >= count) {
        return;
    }
    const size_t first = (size_t) blockIdx.y * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.y * blockDim.x;
    const auto copy = copies[index];
    // Use 16-, 8-, 4-, or 2-byte copies when both pointers meet that alignment; threads copy separate chunks.
    const uintptr_t alignment = (uintptr_t) copy.src | (uintptr_t) copy.dst;
    size_t tail = 0;
    if (alignment % 16 == 0) {
        for (size_t i = first; i < copy.size / 16; i += stride) {
            ggml_cuda_memcpy_1<16>(copy.dst + 16*i, copy.src + 16*i);
        }
        tail = copy.size / 16 * 16;
    } else if (alignment % 8 == 0) {
        for (size_t i = first; i < copy.size / 8; i += stride) {
            ggml_cuda_memcpy_1<8>(copy.dst + 8*i, copy.src + 8*i);
        }
        tail = copy.size / 8 * 8;
    } else if (alignment % 4 == 0) {
        for (size_t i = first; i < copy.size / 4; i += stride) {
            ggml_cuda_memcpy_1<4>(copy.dst + 4*i, copy.src + 4*i);
        }
        tail = copy.size / 4 * 4;
    } else if (alignment % 2 == 0) {
        for (size_t i = first; i < copy.size / 2; i += stride) {
            ggml_cuda_memcpy_1<2>(copy.dst + 2*i, copy.src + 2*i);
        }
        tail = copy.size / 2 * 2;
    }
    // Copy trailing bytes, or the entire range when no wider alignment is available.
    for (size_t i = tail + first; i < copy.size; i += stride) {
        ggml_cuda_memcpy_1<1>(copy.dst + i, copy.src + i);
    }
}

struct ggml_cuda_batch_copy_mapping {
    void * host = nullptr;
    unsigned char * device = nullptr;

    ggml_cuda_batch_copy_mapping(void * host, size_t size) {
        const cudaError_t err = cudaHostRegister(host, size, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
            return;
        }
        this->host = host;
        if (cudaHostGetDevicePointer((void **) &device, host, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            device = nullptr;
            return;
        }
    }

    ggml_cuda_batch_copy_mapping(const ggml_cuda_batch_copy_mapping &) = delete;
    ggml_cuda_batch_copy_mapping & operator=(const ggml_cuda_batch_copy_mapping &) = delete;

    ~ggml_cuda_batch_copy_mapping() {
        if (host) {
            // Release only the registration acquired by this object.
            CUDA_CHECK(cudaHostUnregister(host));
        }
    }
};

// One read, or a part of a large one: all of it lies in one piece of CPU memory.
struct ggml_cuda_batch_copy_part {
    unsigned char * host;
    unsigned char * tensor;
    size_t size;
};

// GGML_CUDA_BATCH_COPY_PIN_MIB: the most CPU memory that is pinned at a time (default 256). 0 pins all of it at once.
// Windows counts pinned memory as shared GPU memory: saving a chat of 4.5 GiB took 4.5 GiB of it for a moment.
static size_t ggml_cuda_batch_copy_pin_bytes() {
    static const size_t bytes = [] {
        const char * env = getenv("GGML_CUDA_BATCH_COPY_PIN_MIB");
        const long long mib = env && *env ? atoll(env) : 256;
        return mib > 0 ? (size_t) mib << 20 : SIZE_MAX;
    }();
    return bytes;
}
#endif

static bool ggml_cuda_copy_tensor_n(int device, cudaMemcpyKind direction,
        const ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    GGML_UNUSED(direction);
    GGML_UNUSED(tensors);
    GGML_UNUSED(data);
    GGML_UNUSED(offsets);
    GGML_UNUSED(sizes);
    GGML_UNUSED(n_tensors);
    return false;
#else
    const bool to_host = direction == cudaMemcpyDeviceToHost;
    // Provisional dispatch values based on experiments.
    constexpr size_t min_batch_reads = 128;
    constexpr size_t max_kernel_read_bytes = 128 * 1024;
    // Collect destination ranges; repeated sources are allowed.
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    ranges.reserve(n_tensors);
    size_t payload_bytes = 0;
    uintptr_t begin = UINTPTR_MAX;
    uintptr_t end = 0;
    // Number of non-empty reads whose size is at most max_kernel_read_bytes.
    size_t n_reads_small = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] == 0) {
            continue;
        }
        const uintptr_t address = (uintptr_t) data[i];
        GGML_ASSERT(address <= UINTPTR_MAX - sizes[i]);
        GGML_ASSERT(payload_bytes <= SIZE_MAX - sizes[i]);
        payload_bytes += sizes[i];
        n_reads_small += sizes[i] <= max_kernel_read_bytes;
        begin = std::min(begin, address);
        end = std::max(end, address + sizes[i]);
        const uintptr_t destination = to_host ? address : (uintptr_t) tensors[i]->data + offsets[i];
        GGML_ASSERT(destination <= UINTPTR_MAX - sizes[i]);
        ranges.emplace_back(destination, destination + sizes[i]);
    }
    if (ranges.empty()) {
        return true;
    }
    // Total number of non-empty reads.
    const size_t n_reads = ranges.size();
    if (n_reads > SIZE_MAX / sizeof(ggml_cuda_batch_copy_descriptor) || n_reads > INT_MAX) {
        return false;
    }
    if (n_reads < 2 || (n_reads < min_batch_reads && n_reads_small == n_reads)) {
        return false;
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        // Preserve the ordered copy path when destinations overlap.
        if (ranges[i].first < ranges[i - 1].second) {
            return false;
        }
    }
    // Limit gaps in the CPU span without underflow when sources overlap.
    if (end - begin > payload_bytes && end - begin - payload_bytes > payload_bytes) {
        return false;
    }
    // SPDX-SnippetBegin
    // Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
    // SPDX-License-Identifier: AGPL-3.0-only
    // SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
    // Reads in the order of their CPU memory, large ones cut where a piece ends.
    const size_t pin_bytes = ggml_cuda_batch_copy_pin_bytes();
    std::vector<size_t> order;
    order.reserve(n_reads);
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i]) {
            order.push_back(i);
        }
    }
    std::vector<ggml_cuda_batch_copy_part> parts;
    std::vector<size_t> pieces; // first part of each piece
    parts.reserve(n_reads);
    if (pin_bytes == SIZE_MAX || end - begin <= pin_bytes) {
        pieces.push_back(0);
        for (const size_t i : order) {
            parts.push_back({ (unsigned char *) const_cast<void *>(data[i]), (unsigned char *) tensors[i]->data + offsets[i], sizes[i] });
        }
    } else {
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return (uintptr_t) data[a] < (uintptr_t) data[b]; });
        uintptr_t start = 0;
        uintptr_t limit = 0;
        for (const size_t i : order) {
            auto * host   = (unsigned char *) const_cast<void *>(data[i]);
            auto * tensor = (unsigned char *) tensors[i]->data + offsets[i];
            size_t left = sizes[i];
            while (left) {
                const uintptr_t address = (uintptr_t) host;
                // Small reads stay whole: the kernel takes them as one copy.
                // A source that is read twice starts again at a lower address.
                if (pieces.empty() || address < start || address >= limit || (left <= max_kernel_read_bytes && left <= pin_bytes && address + left > limit)) {
                    pieces.push_back(parts.size());
                    start = address;
                    limit = address > UINTPTR_MAX - pin_bytes ? UINTPTR_MAX : address + pin_bytes;
                }
                const size_t size = std::min<size_t>(left, limit - address);
                parts.push_back({ host, tensor, size });
                host += size;
                tensor += size;
                left -= size;
            }
        }
    }
    pieces.push_back(parts.size());
    const auto span = [&](size_t piece) {
        uintptr_t first = UINTPTR_MAX;
        uintptr_t last = 0;
        for (size_t i = pieces[piece]; i < pieces[piece + 1]; ++i) {
            first = std::min(first, (uintptr_t) parts[i].host);
            last = std::max(last, (uintptr_t) parts[i].host + parts[i].size);
        }
        return std::make_pair(first, last);
    };
    // SPDX-SnippetEnd
    // Keep descriptor storage alive until the final stream synchronization.
    constexpr size_t max_batch_descriptors = 128 * 1024;
    // SPDX-SnippetBegin
    // Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
    // SPDX-License-Identifier: AGPL-3.0-only
    // SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
    size_t bytes = 0;
    ggml_backend_buffer_ptr descriptors;
    ggml_backend_buffer_ptr host_descriptors;
    bool use_kernel = false;
    bool is_pinned = true;
    for (size_t piece = 0; piece + 1 < pieces.size(); ++piece) {
        const auto [first_byte, last_byte] = span(piece);
        // Register and map this piece for direct kernel access. When that fails, the rest is copied without it.
        std::unique_ptr<ggml_cuda_batch_copy_mapping> mapping;
        if (is_pinned) {
            mapping.reset(new ggml_cuda_batch_copy_mapping((void *) first_byte, last_byte - first_byte));
            is_pinned = mapping->host != nullptr;
        }
        if (!is_pinned && piece == 0) {
            return false;
        }
        if (piece == 0 && mapping->device && n_reads_small >= min_batch_reads) {
            bytes = std::min(n_reads_small, max_batch_descriptors) * sizeof(ggml_cuda_batch_copy_descriptor);
            descriptors.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(device), bytes));
            const auto host_type = ggml_backend_cuda_host_buffer_type();
            host_descriptors.reset(descriptors ? ggml_backend_buft_alloc_buffer(host_type, bytes) : nullptr);
            use_kernel = host_descriptors && ggml_backend_buffer_get_type(host_descriptors.get()) == host_type;
        }
        // Reads selected for the kernel; zero means that DMA copies all of them.
        size_t n_kernel = 0;
        if (use_kernel && is_pinned && mapping->device) {
            for (size_t i = pieces[piece]; i < pieces[piece + 1]; ++i) {
                n_kernel += parts[i].size <= max_kernel_read_bytes;
            }
        }
        if (n_kernel) {
            auto * copies = static_cast<ggml_cuda_batch_copy_descriptor *>(ggml_backend_buffer_get_base(host_descriptors.get()));
            auto * device_copies = static_cast<ggml_cuda_batch_copy_descriptor *>(ggml_backend_buffer_get_base(descriptors.get()));
            const int threads = 256;
            const size_t nsm = ggml_cuda_info().devices[device].nsm;
            const size_t n_descriptors = bytes / sizeof(ggml_cuda_batch_copy_descriptor);
            size_t i = pieces[piece];
            for (size_t first = 0; first < n_kernel; first += n_descriptors) {
                const size_t n_batch = std::min(n_kernel - first, n_descriptors);
                size_t count = 0;
                for (; i < pieces[piece + 1] && count < n_batch; ++i) {
                    if (parts[i].size > max_kernel_read_bytes) {
                        continue;
                    }
                    auto * host = mapping->device + ((uintptr_t) parts[i].host - first_byte);
                    copies[count++] = { to_host ? parts[i].tensor : host, to_host ? host : parts[i].tensor, parts[i].size };
                }
                const size_t blocks_per_copy = std::min<size_t>(UINT16_MAX, std::max<size_t>(1, (nsm + n_batch - 1) / n_batch));
                const dim3 blocks((unsigned int) n_batch, (unsigned int) blocks_per_copy);
                // Stream ordering keeps each kernel ahead of the next descriptor overwrite.
                CUDA_CHECK(cudaMemcpyAsync(device_copies, copies, n_batch * sizeof(copies[0]), cudaMemcpyHostToDevice, cudaStreamPerThread));
                ggml_cuda_batch_copy_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(device_copies, n_batch);
                CUDA_CHECK(cudaGetLastError());
                if (first + n_batch < n_kernel) {
                    // Wait before refilling the pinned host descriptor buffer.
                    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
                }
            }
        }
        // Keep the CPU span pinned for DMA too; overlapping destinations already declined above.
        for (size_t i = pieces[piece]; i < pieces[piece + 1]; ++i) {
            if (!n_kernel || parts[i].size > max_kernel_read_bytes) {
                CUDA_CHECK(cudaMemcpyAsync(to_host ? parts[i].host : parts[i].tensor, to_host ? parts[i].tensor : parts[i].host, parts[i].size, direction, cudaStreamPerThread));
            }
        }
        // Wait for transfers before releasing the CPU mapping and refilling the descriptor buffers.
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
    // SPDX-SnippetEnd
    return true;
#endif
}

bool ggml_cuda_get_tensor_n(int device,
        const ggml_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyDeviceToHost, tensors, data, offsets, sizes, n_tensors);
}

bool ggml_cuda_set_tensor_n(int device,
        ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyHostToDevice, tensors, data, offsets, sizes, n_tensors);
}
