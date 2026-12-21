// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common.cuh"

// the device side of the CPU expert pool (see ggml-cpu-experts.h): internal ops that pass a layer's CPU experts to the host
// through a mailbox in pinned host memory and add the rows the host computed
bool ggml_cuda_internal_cpu_experts_send_supported(const ggml_tensor * op);
void ggml_cuda_internal_cpu_experts_send(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_internal_cpu_experts_recv_supported(const ggml_tensor * op);
void ggml_cuda_internal_cpu_experts_recv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// HIP: the send / receive ops and the CPU-share device lookup are compiled for HIP but only reported as supported with
// GGML_HIP_CPU_EXPERTS=1 (default off: HIP keeps the host lookups of a CPU share, as before). Always true on CUDA.
bool ggml_cuda_cpu_experts_enabled();
