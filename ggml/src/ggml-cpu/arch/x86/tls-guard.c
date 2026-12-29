// SPDX-License-Identifier: AGPL-3.0-only
// clang keeps values in XMM16-31 and in the mask registers over the call of __tls_get_addr that finds a thread local variable of a
// shared library. The call may overwrite them: the first one of a thread allocates memory. The linker sends every such call of this
// library through this function (--wrap=__tls_get_addr, see CMakeLists.txt), which saves them. It is one call per read of a thread
// local variable, and only in the variants with AVX-512.

#if defined(__clang__) && defined(__linux__) && defined(__x86_64__)

__asm__(
    ".text\n"
    ".p2align 4\n"
    ".globl __wrap___tls_get_addr\n"
    ".hidden __wrap___tls_get_addr\n"
    ".type __wrap___tls_get_addr, @function\n"
    "__wrap___tls_get_addr:\n"
    ".cfi_startproc\n"
#if defined(__AVX512F__)
    "push %rbp\n"
    ".cfi_def_cfa_offset 16\n"
    ".cfi_offset %rbp, -16\n"
    "mov %rsp, %rbp\n"
    ".cfi_def_cfa_register %rbp\n"
    "sub $1088, %rsp\n" // 16 x 64 for ZMM16-31, 8 x 8 for the masks
    "and $-64, %rsp\n"
#define GGML_TLS_SAVE(r, at) "vmovdqa64 %zmm" #r ", " #at "(%rsp)\n"
#define GGML_TLS_LOAD(r, at) "vmovdqa64 " #at "(%rsp), %zmm" #r "\n"
#define GGML_TLS_VECTORS(X) \
    X(16,   0) X(17,  64) X(18, 128) X(19, 192) X(20, 256) X(21, 320) X(22, 384) X(23, 448) \
    X(24, 512) X(25, 576) X(26, 640) X(27, 704) X(28, 768) X(29, 832) X(30, 896) X(31, 960)
#if defined(__AVX512BW__)
#define GGML_TLS_KMOV "kmovq "
#else
#define GGML_TLS_KMOV "kmovw "
#endif
#define GGML_TLS_KSAVE(r, at) GGML_TLS_KMOV "%k" #r ", " #at "(%rsp)\n"
#define GGML_TLS_KLOAD(r, at) GGML_TLS_KMOV #at "(%rsp), %k" #r "\n"
#define GGML_TLS_MASKS(X) \
    X(0, 1024) X(1, 1032) X(2, 1040) X(3, 1048) X(4, 1056) X(5, 1064) X(6, 1072) X(7, 1080)
    GGML_TLS_VECTORS(GGML_TLS_SAVE)
    GGML_TLS_MASKS(GGML_TLS_KSAVE)
    "call __real___tls_get_addr@PLT\n"
    GGML_TLS_VECTORS(GGML_TLS_LOAD)
    GGML_TLS_MASKS(GGML_TLS_KLOAD)
    "leave\n"
    ".cfi_def_cfa %rsp, 8\n"
    "ret\n"
#else
    "jmp __real___tls_get_addr@PLT\n"
#endif
    ".cfi_endproc\n"
    ".size __wrap___tls_get_addr, .-__wrap___tls_get_addr\n"
);

#else
typedef int ggml_tls_guard_not_needed;
#endif
