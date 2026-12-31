// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common.cuh"
#include "common-context.cuh"

// resident KV window: a device buffer type whose pages live either in VRAM or in pinned host memory behind one
// virtual address range, so every kernel reads and writes it as ordinary device memory; see kv-resident.cu

bool ggml_backend_buft_is_cuda_kv_resident(ggml_backend_buffer_type_t buft);

// the buffer type for device `dev` with at most `dev_bytes` of it in VRAM, nullptr if the device or driver cannot map
// host memory into a virtual range (no VMM, no host NUMA allocations, Windows, GGML_CUDA_KV_RESIDENT=0)
ggml_backend_buffer_type_t ggml_backend_cuda_kv_resident_buffer_type(ggml_backend_dev_t dev, size_t dev_bytes);

// make the listed pages (buffer offset / page size, the buffer type's alignment) device resident, first ones first while
// VRAM pages last; every other page moves to host memory. Synchronizes the device when a page moves.
// returns the number of pages moved into VRAM, -1 for a buffer of another type
int ggml_backend_cuda_kv_resident_set_hot(ggml_backend_buffer_t buffer, const int32_t * pages, int n_pages);

// whether every page of [data, data + size) is in VRAM. False for memory outside the buffer or a buffer of another type
bool ggml_backend_cuda_kv_resident_in_vram(ggml_backend_buffer_t buffer, const void * data, size_t size);

// counters: [0] pages in VRAM, [1] pages total, [2] pages moved in, [3] pages moved out, [4] calls that moved pages
void ggml_backend_cuda_kv_resident_stats(ggml_backend_buffer_t buffer, uint64_t * out);
