#pragma once

// Host-only decision logic for the MMQ src1 (activation) precision of the FP4 types.
// Kept free of CUDA headers so that tests/test-cuda-mmq-prec.cpp can check it on the CPU.

#include "ggml.h"

#include <cctype>
#include <string>

// Parses a GGML_CUDA_MMQ_PREC style value: "q4" -> Q4, "q8" -> Q8, nullptr / "auto" -> UNDEFINED.
// Any other value sets *unknown (when given) and returns UNDEFINED.
static inline ggml_prec ggml_cuda_mmq_parse_prec(const char * value, bool * unknown = nullptr) {
    if (unknown) {
        *unknown = false;
    }
    if (value == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string s = value;
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    if (s == "q4") {
        return GGML_PREC_Q4;
    }
    if (s == "q8") {
        return GGML_PREC_Q8;
    }
    if (s != "auto" && unknown) {
        *unknown = true;
    }
    return GGML_PREC_UNDEFINED;
}

// The src1 precision of MMQ for one weight type.
//   prec_env       : GGML_CUDA_MMQ_PREC (UNDEFINED when unset or "auto")
//   prec_env_nvfp4 : GGML_CUDA_MMQ_PREC_NVFP4 (UNDEFINED when unset or "auto"), the NVFP4 default
//   prec_requested : the precision requested by the graph (GGUF general.tensor_extra.prec_a4 = false requests Q8)
//   blackwell      : whether the native FP4 MMA is available
// Order: GGML_CUDA_MMQ_PREC > graph request > per-type default.
// The per-type default is 8-bit activations (Q8_1, W4A8) for MXFP4, and GGML_CUDA_MMQ_PREC_NVFP4 (else Q8_1) for NVFP4.
// 4-bit activations (W4A4) are used only when asked for. Non-FP4 types and pre-Blackwell GPUs always use Q8_1.
static inline ggml_prec ggml_cuda_mmq_decide_prec_src1(
        const ggml_type type, const ggml_prec prec_env, const ggml_prec prec_env_nvfp4, const ggml_prec prec_requested, const bool blackwell) {
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell;
    if (!can_use_q4) {
        return GGML_PREC_Q8;
    }

    ggml_prec prec = prec_env != GGML_PREC_UNDEFINED ? prec_env : prec_requested;
    if (prec == GGML_PREC_UNDEFINED) {
        prec = type == GGML_TYPE_NVFP4 && prec_env_nvfp4 != GGML_PREC_UNDEFINED ? prec_env_nvfp4 : GGML_PREC_Q8;
    }
    return prec == GGML_PREC_Q4 ? GGML_PREC_Q4 : GGML_PREC_Q8;
}
