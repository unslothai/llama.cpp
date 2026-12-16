// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common.cuh"

// the device side of the CPU expert pool (see ggml-cpu-experts.h): internal ops that pass a layer's CPU experts to the host
// through a mailbox in pinned host memory and add the rows the host computed
bool ggml_cuda_internal_cpu_experts_send_supported(const ggml_tensor * op);
void ggml_cuda_internal_cpu_experts_send(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_internal_cpu_experts_recv_supported(const ggml_tensor * op);
void ggml_cuda_internal_cpu_experts_recv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
