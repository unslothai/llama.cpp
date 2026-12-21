// CUDA MMQ src1 (activation) precision of the FP4 types: the host-side decision only, runs without a GPU.
// W4A8 (Q8_1 activations) is the default; W4A4 only with GGML_CUDA_MMQ_PREC=q4 or, for NVFP4, GGML_CUDA_MMQ_PREC_NVFP4=q4.

#include "../ggml/src/ggml-cuda/mmq-prec.cuh"

#include <cstdio>

static int n_fail = 0;

static const char * name(ggml_prec p) {
    switch (p) {
        case GGML_PREC_Q4:        return "q4";
        case GGML_PREC_Q8:        return "q8";
        case GGML_PREC_UNDEFINED: return "undefined";
        default:                  return "other";
    }
}

static void check(const char * what, ggml_prec got, ggml_prec want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: got %s, want %s\n", what, name(got), name(want));
        n_fail++;
    }
}

int main() {
    const ggml_prec U  = GGML_PREC_UNDEFINED;
    const ggml_prec Q4 = GGML_PREC_Q4;
    const ggml_prec Q8 = GGML_PREC_Q8;

    // parsing
    bool unknown = true;
    check("parse null",  ggml_cuda_mmq_parse_prec(nullptr, &unknown), U); if (unknown) { n_fail++; }
    check("parse q4",    ggml_cuda_mmq_parse_prec("q4"),   Q4);
    check("parse Q8",    ggml_cuda_mmq_parse_prec("Q8"),   Q8);
    check("parse auto",  ggml_cuda_mmq_parse_prec("auto", &unknown), U); if (unknown) { n_fail++; }
    check("parse bogus", ggml_cuda_mmq_parse_prec("fp4",  &unknown), U); if (!unknown) { n_fail++; fprintf(stderr, "FAIL parse bogus: not flagged\n"); }

    for (ggml_type t : {GGML_TYPE_MXFP4, GGML_TYPE_NVFP4}) {
        const bool nv = t == GGML_TYPE_NVFP4;
        // default: W4A8 on Blackwell for both FP4 types
        check("default", ggml_cuda_mmq_decide_prec_src1(t, U, U, U, true), Q8);
        // GGML_CUDA_MMQ_PREC=q4 restores W4A4, also over a graph Q8 request (as before) and over GGML_CUDA_MMQ_PREC_NVFP4=q8
        check("env q4",            ggml_cuda_mmq_decide_prec_src1(t, Q4, U,  U,  true), Q4);
        check("env q4 + graph q8", ggml_cuda_mmq_decide_prec_src1(t, Q4, U,  Q8, true), Q4);
        check("env q4 + nvfp4 q8", ggml_cuda_mmq_decide_prec_src1(t, Q4, Q8, U,  true), Q4);
        // GGML_CUDA_MMQ_PREC=q8 forces W4A8, also over a graph Q4 request
        check("env q8 + graph q4", ggml_cuda_mmq_decide_prec_src1(t, Q8, U,  Q4, true), Q8);
        check("env q8 + nvfp4 q4", ggml_cuda_mmq_decide_prec_src1(t, Q8, Q4, U,  true), Q8);
        // auto/unset keeps the graph request: GGUF prec_a4 = false requests Q8, a graph may request Q4
        check("graph q8",            ggml_cuda_mmq_decide_prec_src1(t, U, U,  Q8, true), Q8);
        check("graph q4",            ggml_cuda_mmq_decide_prec_src1(t, U, U,  Q4, true), Q4);
        check("graph q8 + nvfp4 q4", ggml_cuda_mmq_decide_prec_src1(t, U, Q4, Q8, true), Q8);
        // GGML_CUDA_MMQ_PREC_NVFP4 sets the NVFP4 default only; MXFP4 ignores it
        check("nvfp4 q4", ggml_cuda_mmq_decide_prec_src1(t, U, Q4, U, true), nv ? Q4 : Q8);
        check("nvfp4 q8", ggml_cuda_mmq_decide_prec_src1(t, U, Q8, U, true), Q8);
        // pre-Blackwell: always Q8
        check("pre-Blackwell env q4",   ggml_cuda_mmq_decide_prec_src1(t, Q4, Q4, Q4, false), Q8);
        check("pre-Blackwell default",  ggml_cuda_mmq_decide_prec_src1(t, U,  U,  U,  false), Q8);
    }

    // non-FP4 types never use 4-bit activations
    for (ggml_type t : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0}) {
        check("non-FP4 env q4",   ggml_cuda_mmq_decide_prec_src1(t, Q4, Q4, Q4, true), Q8);
        check("non-FP4 default",  ggml_cuda_mmq_decide_prec_src1(t, U,  U,  U,  true), Q8);
    }

    if (n_fail) {
        fprintf(stderr, "%d check(s) failed\n", n_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
