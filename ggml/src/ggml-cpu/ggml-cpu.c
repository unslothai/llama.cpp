// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "traits.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "quants.h"
#include "ggml-threading.h"
#include "unary-ops.h"
#include "binary-ops.h"
#include "vec.h"
#include "ops.h"
#include "ggml.h"
#include "common.h"
#include "tiled/tiled.h"

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h> // using malloc.h with MSC/MINGW
#elif !defined(__FreeBSD__) && !defined(__NetBSD__) && !defined(__OpenBSD__)
#include <alloca.h>
#endif

#include <assert.h>
#include <errno.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <signal.h>
#if defined(__gnu_linux__)
#include <syscall.h>
#endif

#ifdef GGML_USE_OPENMP
#include <omp.h>
#endif

#if defined(__linux__)
#include <fcntl.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(SYS_futex)
#define GGML_CPU_SHARED_CORES // see ggml_barrier_shared
#endif
#endif

#if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_MATMUL_INT8)
#undef GGML_USE_LLAMAFILE
#endif

#ifdef GGML_USE_LLAMAFILE
#include "llamafile/sgemm.h"
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

// Note: once we move threading into a separate C++ file
// will use std::hardware_destructive_interference_size instead of hardcoding it here
// and we'll use C++ attribute syntax.
#define GGML_CACHE_LINE  64

#if defined(__clang__) || defined(__GNUC__)
#define GGML_CACHE_ALIGN __attribute__((aligned(GGML_CACHE_LINE)))
#endif

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GGML_TSAN_ENABLED 1
#endif
#else  // __has_feature
#if defined(__SANITIZE_THREAD__)
#define GGML_TSAN_ENABLED 1
#endif
#endif // __has_feature

#define UNUSED GGML_UNUSED
#define SWAP(x, y, T) do { T SWAP = x; (x) = y; (y) = SWAP; } while (0)

// precomputed f32 table for f16 (256 KB) (simd-mappings.h)
float ggml_table_f32_f16[1 << 16];

// precomputed f32 table for e8m0 half (1 KB) (simd-mappings.h)
float ggml_table_f32_e8m0_half[1 << 8];

// precomputed f32 table for ue4m3 (1 KB) (simd-mappings.h)
float ggml_table_f32_ue4m3[1 << 8];

// Signed FP8 needs its own table: UE4M3 ignores the sign, halves values for NVFP4, and maps NaN to zero.
float ggml_table_f32_f8_e4m3[1 << 8];

#if defined(__ARM_ARCH)
struct ggml_arm_arch_features_type {
    int sve_cnt;
} ggml_arm_arch_features = { 0 };
#endif

#if defined(__riscv)
struct ggml_riscv_arch_features_type {
    int rvv_vlen;
} ggml_riscv_arch_features = { 0 };
#endif

#if defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define GGML_CACHE_ALIGN __declspec(align(GGML_CACHE_LINE))

typedef volatile LONG atomic_int;
typedef atomic_int atomic_bool;
typedef atomic_int atomic_flag;

#define ATOMIC_FLAG_INIT 0

typedef enum {
    memory_order_relaxed,
    memory_order_consume,
    memory_order_acquire,
    memory_order_release,
    memory_order_acq_rel,
    memory_order_seq_cst
} memory_order;

static void atomic_store(atomic_int * ptr, LONG val) {
    InterlockedExchange(ptr, val);
}
static void atomic_store_explicit(atomic_int * ptr, LONG val, memory_order mo) {
    // TODO: add support for explicit memory order
    InterlockedExchange(ptr, val);
}
static LONG atomic_load(atomic_int * ptr) {
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_load_explicit(atomic_int * ptr, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_fetch_add(atomic_int * ptr, LONG inc) {
    return InterlockedExchangeAdd(ptr, inc);
}
static LONG atomic_fetch_add_explicit(atomic_int * ptr, LONG inc, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedExchangeAdd(ptr, inc);
}
static atomic_bool atomic_flag_test_and_set(atomic_flag * ptr) {
    return InterlockedExchange(ptr, 1);
}
static void atomic_flag_clear(atomic_flag * ptr) {
    InterlockedExchange(ptr, 0);
}
static void atomic_thread_fence(memory_order mo) {
    MemoryBarrier();
}
#else // clang
#include <stdatomic.h>
#endif

typedef HANDLE pthread_t;

typedef DWORD thread_ret_t;
static int pthread_create(pthread_t * out, void * unused, thread_ret_t(*func)(void *), void * arg) {
    (void) unused;
    HANDLE handle = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE) func, arg, 0, NULL);
    if (handle == NULL)
    {
        return EAGAIN;
    }

    *out = handle;
    return 0;
}

static int pthread_join(pthread_t thread, void * unused) {
    (void) unused;
    int ret = (int) WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return ret;
}

static int sched_yield (void) {
    Sleep (0);
    return 0;
}
#else

#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#if defined(__FreeBSD__)
#include <pthread_np.h>
#endif

typedef void * thread_ret_t;

#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>

#endif

typedef pthread_t ggml_thread_t;

#define GGML_THREADPOOL_N_THREADS_MASK (0x7fffU) // the bit above is GGML_CPU_SHARED_FLAG
#define GGML_THREADPOOL_N_THREADS_BITS (16)

#if defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <TargetConditionals.h>
#endif

static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {
    [GGML_TYPE_F32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp32,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_F16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f16_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q1_0] = {
        .from_float               = quantize_row_q1_0,
        .vec_dot                  = ggml_vec_dot_q1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_0] = {
        .from_float               = quantize_row_q2_0,
        .vec_dot                  = ggml_vec_dot_q2_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_0] = {
        .from_float               = quantize_row_q4_0,
        .vec_dot                  = ggml_vec_dot_q4_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q4_1] = {
        .from_float               = quantize_row_q4_1,
        .vec_dot                  = ggml_vec_dot_q4_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_0] = {
        .from_float               = quantize_row_q5_0,
        .vec_dot                  = ggml_vec_dot_q5_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q5_1] = {
        .from_float               = quantize_row_q5_1,
        .vec_dot                  = ggml_vec_dot_q5_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_0] = {
        .from_float               = quantize_row_q8_0,
        .vec_dot                  = ggml_vec_dot_q8_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q8_1] = {
        .from_float               = quantize_row_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_MXFP4] = {
        .from_float               = quantize_row_mxfp4,
        .vec_dot                  = ggml_vec_dot_mxfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_NVFP4] = {
        .from_float               = quantize_row_nvfp4,
        .vec_dot                  = ggml_vec_dot_nvfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_F8_E4M3] = {
        .from_float               = quantize_row_f8_e4m3,
        .vec_dot                  = ggml_vec_dot_f8_e4m3_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_K] = {
        .from_float               = quantize_row_q2_K,
        .vec_dot                  = ggml_vec_dot_q2_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q3_K] = {
        .from_float               = quantize_row_q3_K,
        .vec_dot                  = ggml_vec_dot_q3_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_K] = {
        .from_float               = quantize_row_q4_K,
        .vec_dot                  = ggml_vec_dot_q4_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_K] = {
        .from_float               = quantize_row_q5_K,
        .vec_dot                  = ggml_vec_dot_q5_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q6_K] = {
        .from_float               = quantize_row_q6_K,
        .vec_dot                  = ggml_vec_dot_q6_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_IQ2_XXS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_XS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_XXS] = {
        // NOTE: from_float for iq3 and iq2_s was removed because these quants require initialization in ggml_quantize_init
        //.from_float               = quantize_row_iq3_xxs,
        .vec_dot                  = ggml_vec_dot_iq3_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_S] = {
        //.from_float               = quantize_row_iq3_s,
        .vec_dot                  = ggml_vec_dot_iq3_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_S] = {
        //.from_float               = quantize_row_iq2_s,
        .vec_dot                  = ggml_vec_dot_iq2_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_S] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_M] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_m_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_XS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_XXS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_XXXS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_xxxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_NL] = {
        .from_float               = quantize_row_iq4_nl,
        .vec_dot                  = ggml_vec_dot_iq4_nl_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_XS] = {
        .from_float               = quantize_row_iq4_xs,
        .vec_dot                  = ggml_vec_dot_iq4_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_K] = {
        .from_float               = quantize_row_q8_K,
    },
    [GGML_TYPE_BF16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_bf16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_bf16,
        .vec_dot_type             = GGML_TYPE_BF16,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ1_0] = {
        .from_float               = quantize_row_tq1_0,
        .vec_dot                  = ggml_vec_dot_tq1_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ2_0] = {
        .from_float               = quantize_row_tq2_0,
        .vec_dot                  = ggml_vec_dot_tq2_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_PTQ1_0] = {
        .from_float               = quantize_row_ptq1_0,
        .vec_dot                  = ggml_vec_dot_ptq1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_I32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_i32,
    },
};

const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type) {
    return &type_traits_cpu[type];
}

//
// Threading defs
//

typedef pthread_t          ggml_thread_t;

#if defined(_WIN32)

typedef CONDITION_VARIABLE ggml_cond_t;
typedef SRWLOCK            ggml_mutex_t;

#define ggml_mutex_init(m)   InitializeSRWLock(m)
#define ggml_mutex_destroy(m)
#define ggml_mutex_lock(m)   AcquireSRWLockExclusive(m)
#define ggml_mutex_unlock(m) ReleaseSRWLockExclusive(m)
#define ggml_mutex_lock_shared(m)   AcquireSRWLockShared(m)
#define ggml_mutex_unlock_shared(m) ReleaseSRWLockShared(m)

#define ggml_cond_init(c)    InitializeConditionVariable(c)
#define ggml_cond_destroy(c)
#define ggml_cond_wait(c, m) SleepConditionVariableSRW(c, m, INFINITE, CONDITION_VARIABLE_LOCKMODE_SHARED)
#define ggml_cond_broadcast(c) WakeAllConditionVariable(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#else

typedef pthread_cond_t     ggml_cond_t;
typedef pthread_mutex_t    ggml_mutex_t;

#define ggml_mutex_init(m)          pthread_mutex_init(m, NULL)
#define ggml_mutex_destroy(m)       pthread_mutex_destroy(m)
#define ggml_mutex_lock(m)          pthread_mutex_lock(m)
#define ggml_mutex_unlock(m)        pthread_mutex_unlock(m)
#define ggml_mutex_lock_shared(m)   pthread_mutex_lock(m)
#define ggml_mutex_unlock_shared(m) pthread_mutex_unlock(m)

#define ggml_lock_init(x)    UNUSED(x)
#define ggml_lock_destroy(x) UNUSED(x)
#if defined(__x86_64__) || (defined(_MSC_VER) && defined(_M_AMD64) && !defined(_M_ARM64EC))
#define ggml_lock_lock(x)    _mm_pause()
#else
#define ggml_lock_lock(x)    UNUSED(x)
#endif
#define ggml_lock_unlock(x)  UNUSED(x)

#define GGML_LOCK_INITIALIZER 0
#define ggml_cond_init(c)      pthread_cond_init(c, NULL)
#define ggml_cond_destroy(c)   pthread_cond_destroy(c)
#define ggml_cond_wait(c, m)   pthread_cond_wait(c, m)
#define ggml_cond_broadcast(c) pthread_cond_broadcast(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#endif

// Threadpool def
// GGML_CPU_MOE_ONE_PASS (see ggml_cpu_moe_one_pass): the counters of one expert job
#define GGML_MOE1_MAX_PAIRS 64 // selected experts x tokens
#define GGML_MOE1_MAX_TOK   8

struct ggml_moe1_ctr {
    atomic_int GGML_CACHE_ALIGN v;
};

struct ggml_moe1_state {
    struct ggml_moe1_ctr x_claim, x_done;           // input rows
    struct ggml_moe1_ctr a_claim, c_claim;          // gate/up tasks, down tasks
    struct ggml_moe1_ctr a_done[GGML_MOE1_MAX_PAIRS]; // finished gate/up tasks of an expert
    struct ggml_moe1_ctr ready [GGML_MOE1_MAX_PAIRS]; // 1 once the input of the down matrix is there
};

struct ggml_threadpool {
    struct ggml_moe1_state moe1[2]; // used in turns, thread 0 clears the one that no thread can be in

    ggml_mutex_t mutex;       // mutex for cond.var
    ggml_cond_t  cond;        // cond.var for waiting for new work

    struct ggml_cgraph * cgraph;
    struct ggml_cplan  * cplan;

    // synchronization primitives
    atomic_int n_graph;       // updated when there is work to be done (i.e each graph) holds graph and active thread counts.
    atomic_int GGML_CACHE_ALIGN n_barrier;
    atomic_int GGML_CACHE_ALIGN n_barrier_passed;
    atomic_int GGML_CACHE_ALIGN current_chunk; // currently processing chunk during Mat_Mul, shared between all the threads.

    // these are atomic as an annotation for thread-sanitizer
    atomic_bool stop;         // Used for stopping the threadpool altogether
    atomic_bool pause;        // Used for pausing the threadpool or individual threads
    atomic_int  abort;        // Used for aborting processing of a graph

    struct ggml_compute_state * workers;   // per thread state
    int          n_threads;   // Number of threads in the pool
    int32_t      prio;        // Scheduling priority
    uint32_t     poll;        // Polling level (0 - no polling)

    enum ggml_status ec;

    // only for GGML_CPU_SHARED_CORES
    bool sleeps; // the threads of the graph sleep while they wait
    bool looks;  // ... and ask whether other programs still use the cores
    atomic_int GGML_CACHE_ALIGN n_asleep; // threads that sleep in the barrier
};

// Per-thread state
struct ggml_compute_state {
#ifndef GGML_USE_OPENMP
    ggml_thread_t thrd;
    int  last_graph;
    bool pending;
    uint16_t dispatch_count; // caller only, for graphs of width ith + 1
#endif
    bool cpumask[GGML_MAX_N_THREADS];
    struct ggml_threadpool * threadpool;
    int ith;
};

// Helpers for polling loops
#if defined(__aarch64__) && ( defined(__clang__) || defined(__GNUC__) )
static inline void ggml_thread_cpu_relax(void) {
    __asm__ volatile("yield" ::: "memory");
}
#elif defined(__x86_64__)
static inline void ggml_thread_cpu_relax(void) {
    _mm_pause();
}
#elif defined(__riscv)
static inline void ggml_thread_cpu_relax(void) {
    #ifdef __riscv_zihintpause
        __asm__ __volatile__ ("pause");
    #else
        /* Encoding of the pause instruction */
        __asm__ __volatile__ (".4byte 0x100000F");
    #endif
}
#else
static inline void ggml_thread_cpu_relax(void) {;}
#endif

//
// NUMA support
//

#define GGML_NUMA_MAX_NODES 8
#define GGML_NUMA_MAX_CPUS 512

struct ggml_numa_node {
    uint32_t cpus[GGML_NUMA_MAX_CPUS]; // hardware threads on this node
    uint32_t n_cpus;
};

struct ggml_numa_nodes {
    enum ggml_numa_strategy numa_strategy;
    struct ggml_numa_node nodes[GGML_NUMA_MAX_NODES];
    uint32_t n_nodes;
    uint32_t total_cpus; // hardware threads on system
    uint32_t current_node; // node on which main process is execting
#if defined(__gnu_linux__)
    cpu_set_t cpuset; // cpuset from numactl
#else
    uint32_t cpuset; // no NUMA support outside of Linux at this time. Use a portable datatype
#endif
};

//
// ggml state
//

struct ggml_state {
    struct ggml_numa_nodes numa;
};

static struct ggml_state g_state = {0};

#if defined(GGML_CPU_SHARED_CORES)
// GGML_CPU_SHARED_CORES=1: threads that wait for each other sleep while other programs use the cores and sleeping is faster. 2: they always do (for tests)
//
// A thread that waits keeps its core: on a free machine that takes microseconds, sleeping and waking up would cost more. When more threads want a core than
// there are cores, the one that is waited for may have none, and the threads that wait take it from it: each barrier lasts for a time slice then.
// Beside programs that work in short bursts sleeping loses, and nothing the kernel says separates the two for sure. So while more threads want a core than
// there are cores, and only then, the same graph runs once this way and once the other, and the faster way stays. A graph that does not sleep runs what it runs
// without the switch
static int ggml_cpu_shared_mode = 0;

#define GGML_CPU_SHARED_FLAG 0x8000U // in ggml_threadpool.n_graph, above the number of threads: the threads of this graph sleep, see ggml_barrier

#define GGML_CPU_SHARED_SPIN_US     20       // sleep after waiting for so long
#define GGML_CPU_SHARED_LOOK_US     20000    // so often the kernel is asked how many threads want a core
#define GGML_CPU_SHARED_LOOK_MAX_US 600000   // one answer stands for at most this time
#define GGML_CPU_SHARED_PAUSE_US    1000000  // no graph for so long: the old answers say nothing
#define GGML_CPU_SHARED_LOAD_ON_US  600000   // other programs use the cores: answers for so much time said it. An answer that does not takes 4 times its time away
#define GGML_CPU_SHARED_LOAD_OFF_US 400000   // they do not any more
#define GGML_CPU_SHARED_LOAD_MAX_US 1000000
#define GGML_CPU_SHARED_PAIRS       8        // compare so many pairs of graphs, less when it is clear
#define GGML_CPU_SHARED_SURE_US     50000    // one pair is enough when it is this long and very clear
#define GGML_CPU_SHARED_RETRY_US    1000000  // sleeping was not faster: compare again after computing for so long, twice as long each time ...
#define GGML_CPU_SHARED_RETRY_MAX   8000000  // ... up to this
#define GGML_CPU_SHARED_CHECK_US    4000000  // sleeping was faster: the same
#define GGML_CPU_SHARED_CHECK_MAX   16000000
#define GGML_CPU_SHARED_SHARE       20       // comparisons take at most about one part in so many of the time

enum ggml_cpu_shared_phase {
    GGML_CPU_SHARED_AWAKE,
    GGML_CPU_SHARED_COMPARE,
    GGML_CPU_SHARED_ASLEEP,
};

// a graph on its way
struct ggml_cpu_shared_run {
    bool     sleeps;
    bool     timed;   // it holds the lock
    uint64_t key;     // the same for graphs that do the same work
    int64_t  t_begin;
};

static int         ggml_cpu_shared_fd    = -1; // /proc/loadavg
static int         ggml_cpu_shared_cores = 0;
static atomic_int  ggml_cpu_shared_state = GGML_CPU_SHARED_AWAKE;
static atomic_flag ggml_cpu_shared_lock  = ATOMIC_FLAG_INIT; // a graph that runs beside another one does what the last comparison said and is not timed

static _Atomic int64_t ggml_cpu_shared_t_look = 0;          // of the last answer
static atomic_flag ggml_cpu_shared_looks = ATOMIC_FLAG_INIT; // a thread asks

// only for the graph that holds the lock
static struct {
    int64_t t_end;     // of the last graph
    int64_t t_load;    // the time for which other programs used the cores
    bool    loaded;
    int64_t t_active;  // time spent in graphs: the clock of the next two
    int64_t t_compare; // when to compare
    int64_t t_retry;
    int64_t t_check;
    bool    slept;     // before the comparison
    bool    waits;     // a graph waits for its second half
    int     n_pairs;
    int     n_faster;
    int64_t t_awake;
    int64_t t_asleep;
    struct {
        uint64_t key;
        int64_t  t;
    } first[16];       // graphs that ran without sleeping and wait for their second half
} ggml_cpu_shared = {
    .t_retry = GGML_CPU_SHARED_RETRY_US,
    .t_check = GGML_CPU_SHARED_CHECK_US,
};

static void ggml_cpu_shared_init(void) {
    const char * env = getenv("GGML_CPU_SHARED_CORES");
    const int mode = env == NULL ? 0 : MAX(0, MIN(2, atoi(env)));
    if (mode != 0) {
        ggml_cpu_shared_cores = (int) sysconf(_SC_NPROCESSORS_ONLN);
        ggml_cpu_shared_fd    = open("/proc/loadavg", O_RDONLY | O_CLOEXEC);
    }
    ggml_cpu_shared_mode = mode;
}

static inline int64_t ggml_cpu_shared_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec*1000000 + ts.tv_nsec/1000;
}

static inline bool ggml_cpu_shared_is(void) {
    return ggml_cpu_shared_mode == 2 || atomic_load_explicit(&ggml_cpu_shared_state, memory_order_relaxed) == GGML_CPU_SHARED_ASLEEP;
}

// how many threads want a core on the whole machine ("0.50 0.40 0.30 9/1234 5678", the 9). Takes about 3 us
static int ggml_cpu_shared_n_run(void) {
    char buf[64];
    const ssize_t n = pread(ggml_cpu_shared_fd, buf, sizeof(buf) - 1, 0);
    if (n <= 0) {
        return 0;
    }
    buf[n] = 0;
    const char * p = buf;
    for (int i = 0; i < 3 && p != NULL; i++) {
        p = strchr(p, ' ');
        p = p == NULL ? NULL : p + 1;
    }
    return p == NULL ? 0 : atoi(p);
}

// Do more threads want a core than there are? In a graph that does not sleep its first thread asks when all the others have been started, so that they are
// counted. In one that sleeps a thread that waits asks and adds those that sleep
static void ggml_cpu_shared_look(struct ggml_threadpool * tp, int64_t now) {
    if (now - atomic_load_explicit(&ggml_cpu_shared_t_look, memory_order_relaxed) < GGML_CPU_SHARED_LOOK_US || ggml_cpu_shared_fd < 0 ||
        atomic_flag_test_and_set_explicit(&ggml_cpu_shared_looks, memory_order_acquire)) {
        return;
    }
    const int64_t dt = now - atomic_load_explicit(&ggml_cpu_shared_t_look, memory_order_relaxed);
    if (dt >= GGML_CPU_SHARED_LOOK_US) {
        atomic_store_explicit(&ggml_cpu_shared_t_look, now, memory_order_relaxed);
        bool over = ggml_cpu_shared_n_run() + atomic_load_explicit(&tp->n_asleep, memory_order_relaxed) > ggml_cpu_shared_cores;
        if (!over && ggml_cpu_shared.t_load > 0) {
            // threads that are just being woken up are not counted for a moment: ask again
            while (ggml_cpu_shared_now() - now < GGML_CPU_SHARED_SPIN_US) {
                ggml_thread_cpu_relax();
            }
            over = ggml_cpu_shared_n_run() + atomic_load_explicit(&tp->n_asleep, memory_order_relaxed) > ggml_cpu_shared_cores;
        }
        const int64_t t = MIN(dt, GGML_CPU_SHARED_LOOK_MAX_US);
        ggml_cpu_shared.t_load += over ? t : -4*t;
        ggml_cpu_shared.t_load  = MAX(0, MIN(GGML_CPU_SHARED_LOAD_MAX_US, ggml_cpu_shared.t_load));
        ggml_cpu_shared.loaded  = ggml_cpu_shared.t_load >= (ggml_cpu_shared.loaded ? GGML_CPU_SHARED_LOAD_OFF_US : GGML_CPU_SHARED_LOAD_ON_US);
    }
    atomic_flag_clear_explicit(&ggml_cpu_shared_looks, memory_order_release);
}

static uint64_t ggml_cpu_shared_key(const struct ggml_cgraph * cgraph, int n_threads) {
    uint64_t key = 1469598103934665603ull;
#define GGML_CPU_SHARED_MIX(x) key = (key ^ (uint64_t) (x))*1099511628211ull
    GGML_CPU_SHARED_MIX(n_threads);
    GGML_CPU_SHARED_MIX(cgraph->n_nodes);
    if (cgraph->n_nodes > 0) {
        const struct ggml_tensor * ends[2] = { cgraph->nodes[0], cgraph->nodes[cgraph->n_nodes - 1] };
        for (int i = 0; i < 2; i++) {
            GGML_CPU_SHARED_MIX(ends[i]->op);
            for (int d = 0; d < GGML_MAX_DIMS; d++) {
                GGML_CPU_SHARED_MIX(ends[i]->ne[d]);
            }
        }
    }
#undef GGML_CPU_SHARED_MIX
    return key == 0 ? 1 : key;
}

static void ggml_cpu_shared_compared(bool faster) {
    int64_t * wait = faster ? &ggml_cpu_shared.t_check : &ggml_cpu_shared.t_retry;
    ggml_cpu_shared.t_compare = ggml_cpu_shared.t_active + MAX(*wait, GGML_CPU_SHARED_SHARE*(ggml_cpu_shared.t_awake + ggml_cpu_shared.t_asleep));
    *wait = MIN(2**wait, faster ? GGML_CPU_SHARED_CHECK_MAX : GGML_CPU_SHARED_RETRY_MAX);
    if (faster && ggml_cpu_shared.slept) { // for the second time
        ggml_cpu_shared.t_retry = GGML_CPU_SHARED_RETRY_US;
    } else if (!faster) {
        ggml_cpu_shared.t_check = GGML_CPU_SHARED_CHECK_US;
    }
    atomic_store_explicit(&ggml_cpu_shared_state, faster ? GGML_CPU_SHARED_ASLEEP : GGML_CPU_SHARED_AWAKE, memory_order_relaxed);
}

static struct ggml_cpu_shared_run ggml_cpu_shared_begin(const struct ggml_cgraph * cgraph, int n_threads) {
    struct ggml_cpu_shared_run run = { false, false, 0, 0 };
    if (ggml_cpu_shared_mode == 0 || n_threads == 1) {
        return run;
    }
    run.sleeps = ggml_cpu_shared_is();
    if (ggml_cpu_shared_mode == 2 || atomic_flag_test_and_set_explicit(&ggml_cpu_shared_lock, memory_order_acquire)) {
        return run;
    }
    run.timed   = true;
    run.t_begin = ggml_cpu_shared_now();
    if (run.t_begin - ggml_cpu_shared.t_end > GGML_CPU_SHARED_PAUSE_US) {
        atomic_store_explicit(&ggml_cpu_shared_t_look, run.t_begin, memory_order_relaxed);
        ggml_cpu_shared.t_load = 0;
        ggml_cpu_shared.loaded = false;
    }

    int phase = atomic_load_explicit(&ggml_cpu_shared_state, memory_order_relaxed);
    if (!ggml_cpu_shared.loaded) {
        if (phase == GGML_CPU_SHARED_COMPARE && !ggml_cpu_shared.slept) {
            ggml_cpu_shared_compared(false);
        } else if (phase != GGML_CPU_SHARED_AWAKE) {
            ggml_cpu_shared.t_compare = ggml_cpu_shared.t_active + ggml_cpu_shared.t_retry;
        }
        phase = GGML_CPU_SHARED_AWAKE;
        atomic_store_explicit(&ggml_cpu_shared_state, phase, memory_order_relaxed);
    } else if (phase != GGML_CPU_SHARED_COMPARE && ggml_cpu_shared.t_active >= ggml_cpu_shared.t_compare) {
        ggml_cpu_shared.slept    = phase == GGML_CPU_SHARED_ASLEEP;
        ggml_cpu_shared.waits    = false;
        ggml_cpu_shared.n_pairs  = 0;
        ggml_cpu_shared.n_faster = 0;
        ggml_cpu_shared.t_awake  = 0;
        ggml_cpu_shared.t_asleep = 0;
        memset(ggml_cpu_shared.first, 0, sizeof(ggml_cpu_shared.first));
        phase = GGML_CPU_SHARED_COMPARE;
        atomic_store_explicit(&ggml_cpu_shared_state, phase, memory_order_relaxed);
    }

    run.sleeps = phase == GGML_CPU_SHARED_ASLEEP;
    if (phase == GGML_CPU_SHARED_COMPARE) {
        run.key    = ggml_cpu_shared_key(cgraph, n_threads);
        run.sleeps = ggml_cpu_shared.first[run.key % 16].key == run.key;
        if (!run.sleeps && ggml_cpu_shared.slept && ggml_cpu_shared.waits) {
            // one graph at a time tries to do without sleeping, whose work comes again
            run.sleeps = true;
            run.key    = 0;
        }
    }
    return run;
}

static void ggml_cpu_shared_end(const struct ggml_cpu_shared_run * run) {
    if (!run->timed) {
        return;
    }
    ggml_cpu_shared.t_end = ggml_cpu_shared_now();
    const int64_t t = ggml_cpu_shared.t_end - run->t_begin;
    ggml_cpu_shared.t_active += t;
    if (run->key != 0) { // of a comparison
        const int i = run->key % 16;
        if (!run->sleeps) {
            ggml_cpu_shared.first[i].key = run->key;
            ggml_cpu_shared.first[i].t   = t;
            ggml_cpu_shared.waits        = true;
        } else {
            const int64_t t_awake = ggml_cpu_shared.first[i].t;
            ggml_cpu_shared.first[i].key = 0;
            ggml_cpu_shared.waits        = false;
            ggml_cpu_shared.t_awake  += t_awake;
            ggml_cpu_shared.t_asleep += t;
            const int     n  = ++ggml_cpu_shared.n_pairs;
            const int     nf = ggml_cpu_shared.n_faster += 10*t_awake > 11*t ? 1 : 0;
            const int64_t ta = ggml_cpu_shared.t_awake;
            const int64_t ts = ggml_cpu_shared.t_asleep;
            if ((n == 1 && ta > (ggml_cpu_shared.slept ? 2 : 4)*ts && ta > GGML_CPU_SHARED_SURE_US) || (n == 3 && nf == n && 2*ta > 3*ts) || (n == GGML_CPU_SHARED_PAIRS && nf >= n - 2 && 20*ta > 23*ts)) {
                ggml_cpu_shared_compared(true);
            } else if (n - nf > 2 || n == GGML_CPU_SHARED_PAIRS) {
                ggml_cpu_shared_compared(false);
            }
        }
    }
    atomic_flag_clear_explicit(&ggml_cpu_shared_lock, memory_order_release);
}

// waits until the last thread has entered the barrier
static void ggml_barrier_shared_wait(struct ggml_threadpool * tp, int n_passed) {
    int64_t t_begin = 0;
    for (uint32_t i = 1; atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed; i++) {
        ggml_thread_cpu_relax();
        if (i % 64 != 0) {
            continue;
        }
        const int64_t now = ggml_cpu_shared_now();
        if (tp->looks) {
            ggml_cpu_shared_look(tp, now);
        }
        if (t_begin == 0) {
            t_begin = now;
            continue;
        }
        if (now - t_begin >= GGML_CPU_SHARED_SPIN_US) {
            // the last thread changes n_barrier_passed first and looks at n_asleep then, the kernel compares n_barrier_passed again
            atomic_fetch_add_explicit(&tp->n_asleep, 1, memory_order_seq_cst);
            while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_seq_cst) == n_passed) {
                syscall(SYS_futex, &tp->n_barrier_passed, FUTEX_WAIT_PRIVATE, n_passed, NULL, NULL, 0);
            }
            atomic_fetch_sub_explicit(&tp->n_asleep, 1, memory_order_relaxed);
            return;
        }
    }
}

// ggml_barrier of a graph whose threads sleep. is_end: the end of a graph. With OpenMP only thread 0 has to wait there, the others wait for the next graph
static __attribute__((noinline)) void ggml_barrier_shared(struct ggml_threadpool * tp, bool is_end) {
    const int n_threads = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_threads == 1) {
        return;
    }
#ifdef GGML_USE_OPENMP
    is_end = is_end && omp_get_thread_num() != 0;
#else
    is_end = false;
#endif

    const int n_passed = atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed);

    // enter barrier (full seq-cst fence)
    const int n_barrier = atomic_fetch_add_explicit(&tp->n_barrier, 1, memory_order_seq_cst);

    if (n_barrier == (n_threads - 1)) {
        // last thread
        atomic_store_explicit(&tp->n_barrier, 0, memory_order_relaxed);

        // exit barrier (full seq-cst fence)
        atomic_fetch_add_explicit(&tp->n_barrier_passed, 1, memory_order_seq_cst);
        if (atomic_load_explicit(&tp->n_asleep, memory_order_seq_cst) > 0) {
            syscall(SYS_futex, &tp->n_barrier_passed, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
        }
        return;
    }

    if (is_end) {
        return;
    }

    ggml_barrier_shared_wait(tp, n_passed);

    // exit barrier (full seq-cst fence)
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&tp->n_barrier_passed, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
}
#endif

void ggml_barrier(struct ggml_threadpool * tp) {
#if defined(GGML_CPU_SHARED_CORES)
    // the flag makes this number negative: without it, a barrier runs what it ran before the switch existed
    const int16_t n_threads = (int16_t) atomic_load_explicit(&tp->n_graph, memory_order_relaxed);
    if (n_threads <= 1) {
        if (n_threads != 1) {
            ggml_barrier_shared(tp, false);
        }
        return;
    }
#else
    int n_threads = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_threads == 1) {
        return;
    }
#endif

#ifdef GGML_USE_OPENMP
    #pragma omp barrier
#else
    int n_passed = atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed);

    // enter barrier (full seq-cst fence)
    int n_barrier = atomic_fetch_add_explicit(&tp->n_barrier, 1, memory_order_seq_cst);

    if (n_barrier == (n_threads - 1)) {
        // last thread
        atomic_store_explicit(&tp->n_barrier, 0, memory_order_relaxed);

        // exit barrier (full seq-cst fence)
        atomic_fetch_add_explicit(&tp->n_barrier_passed, 1, memory_order_seq_cst);
        return;
    }

    // wait for other threads
    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_thread_cpu_relax();
    }

    // exit barrier (full seq-cst fence)
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&tp->n_barrier_passed, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
#endif
}

void ggml_threadpool_chunk_set(struct ggml_threadpool * tp, int value) {
    atomic_store_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

int ggml_threadpool_chunk_add(struct ggml_threadpool * tp, int value) {
    return atomic_fetch_add_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

#if defined(__gnu_linux__)
static cpu_set_t ggml_get_numa_affinity(void) {
    cpu_set_t cpuset;
    pthread_t thread;
    thread = pthread_self();
    CPU_ZERO(&cpuset);
    pthread_getaffinity_np(thread, sizeof(cpu_set_t), &cpuset);
    return cpuset;
}
#else
static uint32_t ggml_get_numa_affinity(void) {
    return 0; // no NUMA support
}
#endif

void ggml_numa_init(enum ggml_numa_strategy numa_flag) {
    if (g_state.numa.n_nodes > 0) {
        fprintf(stderr, "ggml_numa_init: NUMA already initialized\n");

        return;
    }

#if defined(__gnu_linux__)
    struct stat st;
    char path[256];
    int rv;

    // set numa scheme
    g_state.numa.numa_strategy = numa_flag;

    GGML_PRINT_DEBUG("numa strategy %u\n",g_state.numa.numa_strategy);

    g_state.numa.cpuset = ggml_get_numa_affinity();

    // enumerate nodes
    while (g_state.numa.n_nodes < GGML_NUMA_MAX_NODES) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u", g_state.numa.n_nodes);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.n_nodes;
    }

    // enumerate CPUs
    while (g_state.numa.total_cpus < GGML_NUMA_MAX_CPUS) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u", g_state.numa.total_cpus);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.total_cpus;
    }

    GGML_PRINT_DEBUG("found %u numa nodes, %u CPUs\n", g_state.numa.n_nodes, g_state.numa.total_cpus);

    // figure out which node we're on
    uint current_cpu;
    int getcpu_ret = 0;
#if __GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ > 33) || defined(__COSMOPOLITAN__)
    getcpu_ret = getcpu(&current_cpu, &g_state.numa.current_node);
#else
    // old glibc doesn't have a wrapper for this call. Fall back on direct syscall
#   if !defined(SYS_getcpu) && defined(SYS_get_cpu)
#       define SYS_getcpu SYS_get_cpu // some older glibc versions use this name
#   endif
    getcpu_ret = syscall(SYS_getcpu, &current_cpu, &g_state.numa.current_node);
#endif

    if (g_state.numa.n_nodes < 1 || g_state.numa.total_cpus < 1 || getcpu_ret != 0) {
        g_state.numa.n_nodes = 0;
        return;
    }

    GGML_PRINT_DEBUG("found our process on numa node %u, CPU %u\n", g_state.numa.current_node, current_cpu);

    for (uint32_t n = 0; n < g_state.numa.n_nodes; ++n) {
        struct ggml_numa_node * node = &g_state.numa.nodes[n];
        GGML_PRINT_DEBUG("CPUs on node %u:", n);
        node->n_cpus = 0;
        for (uint32_t c = 0; c < g_state.numa.total_cpus; ++c) {
            rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/cpu%u", n, c);
            GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
            if (stat(path, &st) == 0) {
                node->cpus[node->n_cpus++] = c;
                GGML_PRINT_DEBUG(" %u", c);
            }
        }
        GGML_PRINT_DEBUG("\n");
    }

    if (ggml_is_numa()) {
        FILE *fptr = fopen("/proc/sys/kernel/numa_balancing", "r");
        if (fptr != NULL) {
            char buf[42];
            if (fgets(buf, sizeof(buf), fptr) && strncmp(buf, "0\n", sizeof(buf)) != 0) {
                GGML_LOG_WARN("/proc/sys/kernel/numa_balancing is enabled, this has been observed to impair performance\n");
            }
            fclose(fptr);
        }
    }
#else
    UNUSED(numa_flag);
    // TODO
#endif
}

bool ggml_is_numa(void) {
    return g_state.numa.n_nodes > 1;
}

#if defined(__ARM_ARCH)
#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
static void ggml_init_arm_arch_features(void) {
    ggml_arm_arch_features.sve_cnt = svcntb();
}
#else
static void ggml_init_arm_arch_features(void) {}
#endif
#endif // __ARM_ARCH

#if defined(__riscv) && defined(__riscv_v)
#include <riscv_vector.h>
static void ggml_init_riscv_arch_features(void) {
    ggml_riscv_arch_features.rvv_vlen = __riscv_vlenb();
}
#else
static void ggml_init_riscv_arch_features(void) {}
#endif

struct ggml_tensor * ggml_new_i32(struct ggml_context * ctx, int32_t value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

    ggml_set_i32(result, value);

    return result;
}

struct ggml_tensor * ggml_new_f32(struct ggml_context * ctx, float value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    ggml_set_f32(result, value);

    return result;
}

struct ggml_tensor * ggml_set_i32 (struct ggml_tensor * tensor, int32_t value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

struct ggml_tensor * ggml_set_f32(struct ggml_tensor * tensor, float value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_bf16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

int32_t ggml_get_i32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_i32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_i32_1d(const struct ggml_tensor * tensor, int i, int32_t value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_i32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

int32_t ggml_get_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_f32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_f32_1d(const struct ggml_tensor * tensor, int i, float value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_f32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, float value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

////////////////////////////////////////////////////////////////////////////////

static inline void ggml_deinterleave_f32(
        float * GGML_RESTRICT dst0,
        float * GGML_RESTRICT dst1,
        const float * GGML_RESTRICT src,
        int64_t n,
        size_t bs,
        int nrc) {
    GGML_ASSERT(nrc >= 1 && nrc <= 2);

    if (nrc == 1) {
        memcpy(dst0, src, n * sizeof(float));
        return;
    }

    for (int64_t i = 0; i < n; ++i) {
        dst0[i     ] = src[2*i + 0     ];
        dst1[i     ] = src[2*i + 1     ];
        dst0[bs + i] = src[2*i + 0 + 16];
        dst1[bs + i] = src[2*i + 1 + 16];
    }
}

// ggml_compute_forward_mul_mat

#if defined(__AVX2__) || defined(__ARM_NEON)
// GGML_CPU_FP4_ROWS4: 4-row FP4 x Q8_0 dot that loads each activation block once for 4 weight rows
// (NVFP4 on x86 AVX2 and newer; NVFP4 and MXFP4 on ARM NEON). Read once per process, off by default.
//   0 / unset: off
//   1: every MUL_MAT / MUL_MAT_ID with the native body (512-bit on AVX-512 VNNI + BW builds)
//   2: as 1, except that AVX-512 VNNI + BW builds skip single-column (decode) ops
//   3: every op with the 256-bit body (x86; ARM as 1)
//   4: single-column ops with the 256-bit body, the others with the native body (x86; ARM as 1)
//   any other value: 1
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
#define GGML_CPU_FP4_ROWS4_HAS_ZMM 1
#else
#define GGML_CPU_FP4_ROWS4_HAS_ZMM 0
#endif
static int ggml_cpu_fp4_rows4_state = -1;

static int ggml_cpu_fp4_rows4_config(void) {
    const char * env = getenv("GGML_CPU_FP4_ROWS4");
    const int st = env != NULL ? atoi(env) : 0;
    return st < 0 || st > 4 ? 1 : st;
}

static GGML_CPU_TLS_READER int ggml_cpu_fp4_rows4_first_use(void) {
#if defined(_MSC_VER)
    static __declspec(thread) int local_mode = -1;
#else
    static _Thread_local int local_mode = -1;
#endif
    if (local_mode < 0) {
        local_mode = ggml_cpu_fp4_rows4_config();
    }
    return local_mode;
}

// 0 = keep the 1-row dot, 1 = 4-row native body, 2 = 4-row 256-bit body
static int ggml_cpu_fp4_rows4_mode(enum ggml_type type, bool single_col) {
#if defined(__ARM_NEON)
    const bool type_ok = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4);
#else
    const bool type_ok = (type == GGML_TYPE_NVFP4);
#endif
    if (!type_ok) {
        return 0;
    }
    int st = ggml_cpu_fp4_rows4_state;
    if (st < 0) {
        st = ggml_cpu_fp4_rows4_first_use();
    }
    switch (st) {
        case 0: return 0;
        case 2: return (GGML_CPU_FP4_ROWS4_HAS_ZMM && single_col) ? 0 : 1;
#if defined(__AVX2__)
        case 3: return type == GGML_TYPE_NVFP4 ? 2 : 1;
        case 4: return (type == GGML_TYPE_NVFP4 && single_col) ? 2 : 1;
#endif
        default: return 1;
    }
}

static inline void ggml_cpu_fp4_rows4_dot(int body, enum ggml_type type, int64_t n, float * s, const char * x, size_t bx, const void * y) {
#if defined(__ARM_NEON)
    if (type == GGML_TYPE_MXFP4) {
        ggml_vec_dot_mxfp4_q8_0_rows4(n, s, x, bx, y);
        return;
    }
#endif
#if defined(__AVX2__)
    if (body == 2) {
        ggml_vec_dot_nvfp4_q8_0_rows4_ymm(n, s, x, bx, y);
        return;
    }
#endif
    (void) body; (void) type;
    ggml_vec_dot_nvfp4_q8_0_rows4(n, s, x, bx, y);
}
#endif

// GGML_CPU_DOT_ROWS=0 turns the kernels for many weight rows per column off; read once in ggml_cpu_init()
static bool ggml_cpu_dot_rows = true;

static void ggml_compute_forward_mul_mat_one_chunk(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst,
    const enum ggml_type type,
    const int64_t num_rows_per_vec_dot,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const bool src1_cont = ggml_is_contiguous(src1);

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;
    // stores a BF16 result; an F32 result is stored by ggml_deinterleave_f32
    ggml_from_float_t const from_float_dst = type_traits_cpu[dst->type].from_float;
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || num_rows_per_vec_dot == 1);

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    //printf("ir0_start = %6lld, ir0_end = %6lld, ir1_start = %6lld, ir1_end = %6lld\n", ir0_start, ir0_end, ir1_start, ir1_end);

    // threads with no work simply yield (not sure if it helps)
    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }

    const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);

    assert(ne12 % ne02 == 0);
    assert(ne13 % ne03 == 0);

    // block-tiling attempt
    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;

    // attempt to reduce false-sharing (does not seem to make a difference)
    // 16 * 2, accounting for mmla kernels
    float tmp[32];

    const int64_t nr0_split = (ir0_end - ir0_start) / num_rows_per_vec_dot; // rows per stream
    const int64_t ir0_end_split = ir0_start + nr0_split;
    const int64_t blck_0_split = blck_0 / num_rows_per_vec_dot;

#if defined(__AVX2__) || defined(__ARM_NEON)
    // GGML_CPU_FP4_ROWS4 (off by default): 0 = the 1-row dot below, else the 4-row body to use
    const int fp4_rows4 = !params->use_ref && num_rows_per_vec_dot == 1 && vec_dot_type == GGML_TYPE_Q8_0
        ? ggml_cpu_fp4_rows4_mode(type, ne11 * ne12 * ne13 == 1) : 0;
#endif
#if defined(__AVX2__)
    // one column times many weight rows per call, bit-identical to the loop below
    const ggml_vec_dot_rows_t vdr = ggml_cpu_dot_rows && !params->use_ref && num_rows_per_vec_dot == 1 && dst->type == GGML_TYPE_F32
        ? ggml_cpu_vec_dot_rows(type, ne00) : NULL;
    if (vdr != NULL) {
        const int64_t nrows = ir1_end - ir1_start == 1 ? ir0_end - ir0_start : 64;
        for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
            for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += nrows) {
                for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ++ir1) {
                    const int64_t i13 = ir1 / (ne12 * ne1);
                    const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
                    const int64_t i11 = ir1 - i13 * ne12 * ne1 - i12 * ne1;

                    const char * src0_row = (const char *) src0->data + iir0 * nb01 + (i12 / r2) * nb02 + (i13 / r3) * nb03;
                    const char * src1_col = (const char *) wdata +
                        (src1_cont || src1->type != vec_dot_type
                            ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                            : (i11 * nb11 + i12 * nb12 + i13 * nb13));
                    float * dst_col = (float *) ((char *) dst->data + i11 * nb1 + i12 * nb2 + i13 * nb3);

                    vdr((int) ne00, dst_col + iir0, src0_row, nb01, src1_col, (int) MIN(nrows, ir0_end - iir0));
                }
            }
        }
        return;
    }
#endif

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end_split; iir0 += blck_0_split) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ir1 += num_rows_per_vec_dot) {
                const int64_t i13 = (ir1 / (ne12 * ne1));
                const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
                const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);

                // broadcast src0 into src1
                const int64_t i03 = i13 / r3;
                const int64_t i02 = i12 / r2;

                const int64_t i1 = i11;
                const int64_t i2 = i12;
                const int64_t i3 = i13;

                const char * src0_row = (const char*)src0->data + (0 + i02 * nb02 + i03 * nb03);

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char*)wdata +
                    (src1_cont || src1->type != vec_dot_type
                        ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                        : (i11 * nb11 + i12 * nb12 + i13 * nb13));
                char * dst_col = (char *) dst->data + (i1 * nb1 + i2 * nb2 + i3 * nb3);

                //for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                //    vec_dot(ne00, &dst_col[ir0], src0_row + ir0*nb01, src1_col);
                //}

                const int64_t ir0_lim = MIN(iir0 + blck_0_split, ir0_end_split);
                int64_t ir0 = iir0;
#if defined(__AVX2__) || defined(__ARM_NEON)
                if (fp4_rows4) {
                    for (; ir0 + 3 < ir0_lim; ir0 += 4) {
                        ggml_cpu_fp4_rows4_dot(fp4_rows4, type, ne00, &tmp[ir0 - iir0], src0_row + ir0 * nb01, nb01, src1_col);
                    }
                }
#endif
                for (; ir0 < ir0_lim; ++ir0) {
                    vec_dot(ne00, &tmp[(ir0 - iir0) * num_rows_per_vec_dot], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 * nr0_split : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);
                }

                const int64_t n = MIN(iir0 + blck_0_split, ir0_end_split) - iir0;
                if (dst->type == GGML_TYPE_F32) {
                    float * dst0 = (float *) dst_col + iir0;
                    ggml_deinterleave_f32(dst0, dst0 + nr0_split, tmp, n, nb1 / nb0, num_rows_per_vec_dot);
                } else {
                    from_float_dst(tmp, dst_col + iir0 * nb0, n);
                }
            }
        }
    }
}

// converts n BF16 values (whole blocks of vec_dot_type) to vec_dot_type: widened directly to F32, otherwise via F32 in chunks
static void ggml_cpu_bf16_to_vec_dot_type(const ggml_bf16_t * x, void * y, int64_t n, enum ggml_type vec_dot_type) {
    if (vec_dot_type == GGML_TYPE_F32) {
        ggml_cpu_bf16_to_fp32(x, (float *) y, n);
        return;
    }

    ggml_from_float_t const from_float = type_traits_cpu[vec_dot_type].from_float;
    const int64_t bs = ggml_blck_size(vec_dot_type);

    float tmp[1024];
    const int64_t chunk = (1024/bs)*bs;
    for (int64_t i = 0; i < n; i += chunk) {
        const int64_t nc = MIN(chunk, n - i);
        ggml_cpu_bf16_to_fp32(x + i, tmp, nc);
        from_float(tmp, (char *) y + (i/bs)*ggml_type_size(vec_dot_type), nc);
    }
}

// apply the scale of a (src[2]) carried by ggml_mul_mat_ext, broadcast over dst
static void ggml_compute_forward_mul_mat_scale(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * scale = dst->src[2];
    if (!scale) {
        return;
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const size_t  nb1 = dst->nb[1], nb2 = dst->nb[2], nb3 = dst->nb[3];

    ggml_barrier(params->threadpool);

    const char * sd = (const char *) scale->data;
    const int64_t sne0 = scale->ne[0], sne1 = scale->ne[1], sne2 = scale->ne[2], sne3 = scale->ne[3];
    const int64_t nr = ne1 * ne2 * ne3;
    for (int64_t ir = ith; ir < nr; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1 * ne2);
        const size_t so = (i1 % sne1)*scale->nb[1] + (i2 % sne2)*scale->nb[2] + (i3 % sne3)*scale->nb[3];
        if (dst->type == GGML_TYPE_BF16) {
            ggml_bf16_t * dp = (ggml_bf16_t *) ((char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3);
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                dp[i0] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(dp[i0]) * *(const float *) (sd + (i0 % sne0)*scale->nb[0] + so));
            }
            continue;
        }
        float * dp = (float *) ((char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3);
        for (int64_t i0 = 0; i0 < ne0; i0++) {
            dp[i0] *= *(const float *) (sd + (i0 % sne0)*scale->nb[0] + so);
        }
    }
}

void ggml_compute_forward_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    // the FWHT writes F32 only, a BF16 dst takes the general path
    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && !params->use_ref && dst->type == GGML_TYPE_F32) {
        ggml_compute_forward_fwht(params, dst);
        return;
    }

    // If tiled is supported, it will execute the full op here and we return
    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    enum ggml_type    const vec_dot_type     = type_traits_cpu[src0->type].vec_dot_type;
    ggml_from_float_t const from_float       = type_traits_cpu[vec_dot_type].from_float;
    int64_t           const vec_dot_num_rows = type_traits_cpu[src0->type].nrows;

    // TODO: a more efficient F16 x F16 path can be used here if ggml_prec_get_src(dst, 1) allows converting src1 to F16
    //       the code needs to be refactored to enable this (src1 is currently converted based on vec_dot_type alone)

    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne1 == ne11);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    // TODO: extract to "extra_op"
#if GGML_USE_LLAMAFILE
    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const bool src1_cont = ggml_is_contiguous(src1);

    if (!params->use_ref && src1_cont) {
        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)src1->data + i12*nb12 + i13*nb13,
                                     nb11/ggml_type_size(src1->type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     src1->type,
                                     dst->type))
                    goto UseGgmlGemm1;
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
UseGgmlGemm1:;
#endif

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        // src1 is either packed from F32 or BF16 into vec_dot_type, or widened from F16 or BF16 into the F32 work buffer
        GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 ||
                    (src1->type == GGML_TYPE_F16 && vec_dot_type == GGML_TYPE_F32));

    #if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                                ne10);
                }
            }
        }
    #else
        const int64_t bs = ggml_blck_size(vec_dot_type);

        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    const void * src1_row  = (const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10;
                    void       * wdata_row =                    wdata  + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0;

                    const int64_t ne10_block_size = (ne10_block_end - ne10_block_start) * bs;

                    if (src1->type == GGML_TYPE_F16) {
                        ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) src1_row, (float *) wdata_row, ne10_block_size);
                    } else if (src1->type == GGML_TYPE_BF16) {
                        ggml_cpu_bf16_to_vec_dot_type((const ggml_bf16_t *) src1_row, wdata_row, ne10_block_size, vec_dot_type);
                    } else {
                        from_float((const float *) src1_row, wdata_row, ne10_block_size);
                    }
                }
            }
        }
    #endif
    }

    if (ith == 0) {
        // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
        atomic_store_explicit(&params->threadpool->current_chunk, nth, memory_order_relaxed);
    }

    ggml_barrier(params->threadpool);

#if GGML_USE_LLAMAFILE
    if (!params->use_ref && src1->type != vec_dot_type) {
        const void* wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)wdata + (i12*ne11 + i13*ne12*ne11)*row_size,
                                     row_size/ggml_type_size(vec_dot_type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     vec_dot_type,
                                     dst->type))
                    goto UseGgmlGemm2;
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
UseGgmlGemm2:;
#endif

    // This is the size of the first dimension of the result, so we can iterate that way. (see the ASSERT above, these are the same numbers)
    const int64_t nr0 = ne0;

    // This is the size of the rest of the dimensions of the result
    const int64_t nr1 = ne1 * ne2 * ne3;

    // Now select a reasonable chunk size.
    int chunk_size = 16;

    // We need to step up the size if it's small
    if (nr0 == 1 || nr1 == 1) {
#if defined(__s390x__)
        chunk_size = 1024;
#else
        chunk_size = 64;
#endif
    }

    // distribute the work across the inner or outer loop based on which one is larger
    // The number of chunks in the 0/1 dim.
    // CEIL(nr0/chunk_size)
    int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
    int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

    // If the chunking is poor for the number of threads on this setup, scrap the whole plan.  Re-chunk it by thread.
    //   Also, chunking by thread was measured to have perform better on NUMA systems.  See https://github.com/ggml-org/llama.cpp/pull/6915
    //   In theory, chunking should be just as useful on NUMA and non NUMA systems, but testing disagreed with that.
    if (nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {
        // distribute the thread work across the inner or outer loop based on which one is larger
        nchunk0 = nr0 > nr1 ? nth : 1; // parallelize by src0 rows
        nchunk1 = nr0 > nr1 ? 1 : nth; // parallelize by src1 rows
    }

    // The number of elements in each chunk
    const int64_t dr0 = GGML_PAD((nr0 + nchunk0 - 1) / nchunk0, vec_dot_num_rows);
    const int64_t dr1 = GGML_PAD((nr1 + nchunk1 - 1) / nchunk1, vec_dot_num_rows);

    // The first chunk comes from our thread_id, the rest will get auto-assigned.
    int current_chunk = ith;

    while (current_chunk < nchunk0 * nchunk1) {
        const int64_t ith0 = current_chunk % nchunk0;
        const int64_t ith1 = current_chunk / nchunk0;

        const int64_t ir0_start = dr0 * ith0;
        const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

        const int64_t ir1_start = dr1 * ith1;
        const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

        // dot kernels can handle 1 row and col at a time, but mmla kernels can process 2 rows and cols
        int64_t num_rows_per_vec_dot = vec_dot_num_rows;

        // these checks are needed to avoid crossing dim1 boundaries
        // can be optimized, but the logic would become more complicated, so keeping it like this for simplicity
        if ((nr0 % 2 != 0) || (ne11 % 2 != 0) || ((ir0_end - ir0_start) % 2 != 0) || ((ir1_end - ir1_start) % 2 != 0)) {
            num_rows_per_vec_dot = 1;
        }
        // the 2-row (mmla) store de-interleaves F32 values, a BF16 dst is stored one row at a time
        if (dst->type != GGML_TYPE_F32) {
            num_rows_per_vec_dot = 1;
        }
        ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, num_rows_per_vec_dot, ir0_start, ir0_end, ir1_start, ir1_end);

        if (nth >= nchunk0 * nchunk1) {
            break;
        }

        current_chunk = atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed);
    }

    ggml_compute_forward_mul_mat_scale(params, dst);
}

// ggml_compute_forward_mul_mat_id

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id)*ids->ne[0]*ids->ne[1] + (i1)]

struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

// GGML_CPU_MMID_MULTI=0 turns the multi-row path off; read once in ggml_cpu_init()
static bool ggml_cpu_mmid_multi = true;

static void ggml_compute_forward_mul_mat_id_one_chunk(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    const int64_t cur_a,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const char * src0_cur,
    const struct mmid_row_mapping * matrix_rows,
    const size_t row_size,
    const bool src1_cont,
    const void * wdata,
    const bool use_ref) {

    GGML_TENSOR_BINARY_OP_LOCALS

    const enum ggml_type type = src0->type;

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;
    // stores the result: F32 is copied, BF16 is rounded
    ggml_from_float_t const from_float_dst = type_traits_cpu[dst->type].from_float;

    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    float tmp[16];

    GGML_UNUSED(use_ref);

#if defined(__AVX2__)
    // decode each weight row once for up to 8 rows of this expert, bit-identical to the loop below; use_ref takes the loop
    const ggml_vec_dot_multi_t vdm = ggml_cpu_mmid_multi && !use_ref && dst->type == GGML_TYPE_F32 && ir1_end - ir1_start >= 2 ? ggml_cpu_vec_dot_multi(type) : NULL;
    // all weight rows of the chunk for a single row of this expert, bit-identical too
    const ggml_vec_dot_rows_t  vdr = ggml_cpu_dot_rows && !use_ref && dst->type == GGML_TYPE_F32 ? ggml_cpu_vec_dot_rows(type, ne00) : NULL;
    if (vdm != NULL || (vdr != NULL && ir1_end - ir1_start == 1)) {
        for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += 8) {
            const int nc = (int) MIN(8, ir1_end - iir1);
            const void * cols[8];
            float      * dsts[8];
            for (int c = 0; c < nc; ++c) {
                const struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, iir1 + c);
                const int     id  = row_mapping.i1;
                const int64_t i11 = id % ne11;
                const int64_t i12 = row_mapping.i2;
                cols[c] = (const char *) wdata +
                    (src1_cont || src1->type != vec_dot_type
                    ? (i11      + i12*ne11)*row_size
                    : (i11*nb11 + i12*nb12));
                dsts[c] = (float *) ((char *) dst->data + ((int64_t) id*nb1 + i12*nb2));
            }
            if (nc == 1 && vdr != NULL) {
                vdr((int) ne00, dsts[0] + ir0_start, src0_cur + ir0_start*nb01, nb01, cols[0], (int) (ir0_end - ir0_start));
                continue;
            }
            for (int64_t ir0 = ir0_start; ir0 < ir0_end; ++ir0) {
                float r[8];
                vdm((int) ne00, r, src0_cur + ir0*nb01, cols, nc);
                for (int c = 0; c < nc; ++c) {
                    dsts[c][ir0] = r[c];
                }
            }
        }
        return;
    }
#endif

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ++ir1) {
                const int64_t _i12 = ir1; // logical row index for this expert

                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, _i12);
                const int id       = row_mapping.i1; // selected expert index

                const int64_t  i11 = id % ne11;
                const int64_t  i12 = row_mapping.i2; // row index in src1

                const int64_t  i1 = id;  // selected expert index
                const int64_t  i2 = i12; // row

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char *) wdata +
                    (src1_cont || src1->type != vec_dot_type
                    ? (i11      + i12*ne11)*row_size
                    : (i11*nb11 + i12*nb12));

                char * dst_col = (char *) dst->data + (i1*nb1 + i2*nb2);

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                    vec_dot(ne00, &tmp[ir0 - iir0], 0, src0_cur + ir0*nb01, 0, src1_col, 0, 1);
                }

                from_float_dst(tmp, dst_col + iir0*nb0, MIN(iir0 + blck_0, ir0_end) - iir0);
            }
        }
    }
}

#if defined(__AVX2__) || defined(__ARM_NEON)
// ggml_compute_forward_mul_mat_id_one_chunk with the GGML_CPU_FP4_ROWS4 4-row dot (body from ggml_cpu_fp4_rows4_mode)
static void ggml_compute_forward_mul_mat_id_one_chunk_fp4_rows4(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    const int64_t cur_a,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const char * src0_cur,
    const struct mmid_row_mapping * matrix_rows,
    const size_t row_size,
    const bool src1_cont,
    const void * wdata,
    const int body) {

    GGML_TENSOR_BINARY_OP_LOCALS

    const enum ggml_type type = src0->type;

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;
    ggml_from_float_t const from_float_dst = type_traits_cpu[dst->type].from_float;

    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    float tmp[16];

    GGML_UNUSED(ids);

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ++ir1) {
                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);
                const int id       = row_mapping.i1; // selected expert index

                const int64_t  i11 = id % ne11;
                const int64_t  i12 = row_mapping.i2; // row index in src1

                const char * src1_col = (const char *) wdata +
                    (src1_cont || src1->type != vec_dot_type
                    ? (i11      + i12*ne11)*row_size
                    : (i11*nb11 + i12*nb12));

                char * dst_col = (char *) dst->data + (id*nb1 + i12*nb2);

                const int64_t ir0_lim = MIN(iir0 + blck_0, ir0_end);
                int64_t ir0 = iir0;
                for (; ir0 + 3 < ir0_lim; ir0 += 4) {
                    ggml_cpu_fp4_rows4_dot(body, type, ne00, &tmp[ir0 - iir0], src0_cur + ir0*nb01, nb01, src1_col);
                }
                for (; ir0 < ir0_lim; ++ir0) {
                    vec_dot(ne00, &tmp[ir0 - iir0], 0, src0_cur + ir0*nb01, 0, src1_col, 0, 1);
                }

                from_float_dst(tmp, dst_col + iir0*nb0, ir0_lim - iir0);
            }
        }
    }
}
#endif

static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {

    void * ptr = *p;
    ptr = (void *) GGML_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}

// apply the scale of as (src[3]) carried by ggml_mul_mat_id_ext: per-tensor [1],
// per-expert [n_expert] or per-channel-per-expert [n_out, n_expert], indexed via ids
static void ggml_compute_forward_mul_mat_id_scale(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * scale = dst->src[3];
    if (!scale) {
        return;
    }

    const struct ggml_tensor * ids = dst->src[2];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2];
    const int64_t ne02 = dst->src[0]->ne[2];
    const size_t  nb1 = dst->nb[1], nb2 = dst->nb[2];

    ggml_barrier(params->threadpool);

    const char * sd = (const char *) scale->data;
    const bool per_ch_exp = scale->ne[0] == ne0 && scale->ne[1] == ne02;
    const bool per_expert = ggml_nelements(scale) == ne02;
    const int64_t nr = ne1 * ne2;
    for (int64_t ir = ith; ir < nr; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = ir / ne1;
        const int32_t expert = *(const int32_t *) ((const char *) ids->data + i1*ids->nb[0] + i2*ids->nb[1]);
        if (expert < 0) {
            continue;
        }
        if (dst->type == GGML_TYPE_BF16) {
            ggml_bf16_t * dp = (ggml_bf16_t *) ((char *) dst->data + i1*nb1 + i2*nb2);
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                const float s = *(const float *) (sd + (per_ch_exp ? expert*scale->nb[1] + i0*scale->nb[0] : per_expert ? expert*scale->nb[0] : 0));
                dp[i0] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(dp[i0]) * s);
            }
            continue;
        }
        float * dp = (float *) ((char *) dst->data + i1*nb1 + i2*nb2);
        if (per_ch_exp) {
            const char * sp = sd + expert*scale->nb[1];
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                dp[i0] *= *(const float *) (sp + i0*scale->nb[0]);
            }
        } else {
            const float s = *(const float *) (sd + (per_expert ? expert*scale->nb[0] : 0));
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                dp[i0] *= s;
            }
        }
    }
}

// GGML_CPU_MMID_LOCAL=1 opts in. Use trace to check dispatch in a separate process.
static bool ggml_cpu_mmid_local = false;
static bool ggml_cpu_mmid_local_trace = false;

// One token, eight distinct routes. Up/gate broadcast one activation,
// down has a separate activation for each route.
// Give each worker an interval of the concatenated outputs. Quantize just
// the routes it touches locally, without publishing a shared activation.
static bool ggml_cpu_mmid_try_local(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * w = dst->src[0];
    const struct ggml_tensor * x = dst->src[1];
    const struct ggml_tensor * ids = dst->src[2];
    const int64_t rows = w->ne[1];
    const int nth = params->nth;
    const int64_t k = w->ne[0];
    const bool down = k == 512 && rows == 2048 && x->ne[1] == 8 &&
        (w->type == GGML_TYPE_Q5_K || w->type == GGML_TYPE_Q6_K);
    const bool broadcast = k == 2048 && rows == 512 && x->ne[1] == 1 &&
        (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K);
    if ((!down && !broadcast) || params->use_ref || nth < 2 || ggml_is_numa() ||
            dst->src[3] || dst->src[4] || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            ids->ne[0] != 8 || ids->ne[1] != 1 ||
            type_traits_cpu[w->type].vec_dot_type != GGML_TYPE_Q8_K) {
        return false;
    }

    // All workers must make the same fallback decision before anyone writes.
    int32_t expert[8];
    for (int i = 0; i < 8; ++i) {
        memcpy(&expert[i], (const char *) ids->data + i*ids->nb[0], sizeof(int32_t));
        if (expert[i] < 0 || expert[i] >= w->ne[2]) {
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (expert[j] == expert[i]) {
                return false;
            }
        }
    }

    if (ggml_cpu_mmid_local_trace && params->ith == 0) {
        GGML_LOG_INFO("mmid-local %s %s k=%d nth=%d\n", w->name, ggml_type_name(w->type), (int) k, nth);
    }

    // 16 floats per line. Halve the grain when needed to stay within
    // the original static split's maximum of 8*ceil(rows/nth) outputs.
    const int step = ((rows + nth - 1)/nth) % 2 == 0 ? 16 : 8;
    const int64_t begin = (8*rows/step * params->ith      / nth)*step;
    const int64_t end   = (8*rows/step * (params->ith + 1)/ nth)*step;
    const ggml_vec_dot_t dot = type_traits_cpu[w->type].vec_dot;
    const ggml_from_float_t pack = type_traits_cpu[GGML_TYPE_Q8_K].from_float;
    block_q8_K packed[2048/QK_K] = {0};
    if (broadcast) {
        pack((const float *) x->data, packed, k);
    }
    for (int64_t pos = begin; pos < end; ) {
        const int slot = (int) (pos/rows);
        const int64_t stop = MIN(end, (slot + 1)*rows);
        if (down) {
            pack((const float *) ((const char *) x->data + slot*x->nb[1]), packed, k);
        }
        const char * weight = (const char *) w->data + expert[slot]*w->nb[2];
        float * out = (float *) ((char *) dst->data + slot*dst->nb[1]);
        for (; pos < stop; ++pos) {
            const int64_t row = pos - slot*rows;
            dot(k, out + row, 0, weight + row*w->nb[1], 0, packed, 0, 1);
        }
    }
    return true;
}

// GGML_CPU_MMID_LOCAL_WIDE=1 opts in (or "trace" to log dispatches from worker 0).
// Generalized local-prep barrierless MUL_MAT_ID covering all quant types, F32/BF16 src1/dst,
// optional src[3] scales (inline), sparse -1 masks (parallel zeroing, dead-slot quantize skip),
// and multi-token batches n_tok = 1..4 (expert-grouped L1 weight reuse).
static int ggml_cpu_mmid_local_wide = 0;

struct mmid_local_entry {
    int32_t expert;
    int32_t slot;
    int32_t tok;
};

static const void * ggml_cpu_mmid_local_prep_src1(
        const struct ggml_tensor * src1,
        enum ggml_type vec_dot_type,
        ggml_from_float_t from_float,
        int64_t i11,
        int64_t i12,
        void * buf) {
    const char * src1_row = (const char *) src1->data + i11 * src1->nb[1] + i12 * src1->nb[2];
    if (src1->type == vec_dot_type) {
        return src1_row;
    }
    if (src1->type == GGML_TYPE_BF16) {
        ggml_cpu_bf16_to_vec_dot_type((const ggml_bf16_t *) src1_row, buf, src1->ne[0], vec_dot_type);
    } else {
        from_float((const float *) src1_row, buf, src1->ne[0]);
    }
    return buf;
}

static void ggml_cpu_mmid_local_store(
        struct ggml_tensor * dst,
        ggml_from_float_t from_float_dst,
        char * dst_col,
        int64_t row0,
        int64_t len,
        float * tmp,
        const struct ggml_tensor * scale,
        int32_t expert,
        bool per_ch_exp,
        bool per_expert) {
    if (!scale) {
        from_float_dst(tmp, dst_col + row0 * dst->nb[0], len);
        return;
    }
    const char * sd = (const char *) scale->data;
    if (dst->type == GGML_TYPE_BF16) {
        from_float_dst(tmp, dst_col + row0 * dst->nb[0], len);
        ggml_bf16_t * dp = (ggml_bf16_t *) dst_col + row0;
        if (per_ch_exp) {
            const char * sp = sd + expert * scale->nb[1];
            for (int64_t m = 0; m < len; ++m) {
                const float s = *(const float *) (sp + (row0 + m) * scale->nb[0]);
                dp[m] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(dp[m]) * s);
            }
        } else {
            const float s = *(const float *) (sd + (per_expert ? expert * scale->nb[0] : 0));
            for (int64_t m = 0; m < len; ++m) {
                dp[m] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(dp[m]) * s);
            }
        }
    } else {
        float * dp = (float *) dst_col + row0;
        if (per_ch_exp) {
            const char * sp = sd + expert * scale->nb[1];
            for (int64_t m = 0; m < len; ++m) {
                dp[m] = tmp[m] * *(const float *) (sp + (row0 + m) * scale->nb[0]);
            }
        } else {
            const float s = *(const float *) (sd + (per_expert ? expert * scale->nb[0] : 0));
            for (int64_t m = 0; m < len; ++m) {
                dp[m] = tmp[m] * s;
            }
        }
    }
}

static bool ggml_cpu_mmid_try_local_wide(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * src0  = dst->src[0];
    const struct ggml_tensor * src1  = dst->src[1];
    const struct ggml_tensor * ids   = dst->src[2];
    const struct ggml_tensor * scale = dst->src[3];

    const int ith = params->ith;
    const int nth = params->nth;

    if (params->use_ref || ggml_is_numa() || dst->src[4] || src0->ne[3] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (scale && scale->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_ids = ids->ne[0];
    const int64_t n_tok = ids->ne[1];
    if (n_ids < 1 || n_ids > 16 || n_tok < 1 || n_tok > 4 || n_ids * n_tok > 32) {
        return false;
    }

    const enum ggml_type type         = src0->type;
    const enum ggml_type vec_dot_type = type_traits_cpu[type].vec_dot_type;
    const ggml_vec_dot_t vec_dot      = type_traits_cpu[type].vec_dot;
    const ggml_from_float_t from_float     = type_traits_cpu[vec_dot_type].from_float;
    const ggml_from_float_t from_float_dst = type_traits_cpu[dst->type].from_float;

    if (!vec_dot || !from_float_dst) {
        return false;
    }
    if (src1->type != vec_dot_type && src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) {
        return false;
    }
    if (src1->type == GGML_TYPE_F32 && vec_dot_type != GGML_TYPE_F32 && !from_float) {
        return false;
    }

    const int64_t k    = src0->ne[0];
    const int64_t rows = src0->ne[1];
    const int64_t n_as = src0->ne[2];
    const size_t  row_size = ggml_row_size(vec_dot_type, k);
    const size_t  k_buf_cap = 16384;
    if (row_size > k_buf_cap) {
        return false;
    }

    struct mmid_local_entry live[32];
    struct mmid_local_entry dead[32];
    int n_live = 0;
    int n_dead = 0;

    for (int64_t tok = 0; tok < n_tok; ++tok) {
        for (int64_t slot = 0; slot < n_ids; ++slot) {
            int32_t e = -1;
            memcpy(&e, (const char *) ids->data + slot * ids->nb[0] + tok * ids->nb[1], sizeof(int32_t));
            if (e == -1) {
                dead[n_dead++] = (struct mmid_local_entry) { -1, (int32_t) slot, (int32_t) tok };
            } else if (e >= 0 && e < n_as) {
                live[n_live++] = (struct mmid_local_entry) { e, (int32_t) slot, (int32_t) tok };
            } else {
                return false;
            }
        }
    }

    // Check whether all live experts are distinct (fast single-token path) or need grouping.
    bool all_distinct = (n_tok == 1);
    if (all_distinct) {
        for (int i = 0; i < n_live; ++i) {
            for (int j = 0; j < i; ++j) {
                if (live[j].expert == live[i].expert) {
                    all_distinct = false;
                    break;
                }
            }
            if (!all_distinct) {
                break;
            }
        }
    }

    // Group by expert for n_tok > 1 or duplicate experts, and verify stack/tiled limits BEFORE any write.
    int n_grp = 0;
    int grp_off[32];
    int grp_cnt[32];
    int32_t grp_exp[32];
    if (!all_distinct && n_live > 0) {
        // Stable insertion sort by expert id
        for (int i = 1; i < n_live; ++i) {
            struct mmid_local_entry key = live[i];
            int j = i - 1;
            while (j >= 0 && live[j].expert > key.expert) {
                live[j + 1] = live[j];
                --j;
            }
            live[j + 1] = key;
        }
        int max_cnt = 0;
        for (int i = 0; i < n_live; ) {
            int j = i + 1;
            while (j < n_live && live[j].expert == live[i].expert) {
                ++j;
            }
            int cnt = j - i;
            if (cnt > max_cnt) {
                max_cnt = cnt;
            }
            grp_exp[n_grp] = live[i].expert;
            grp_off[n_grp] = i;
            grp_cnt[n_grp] = cnt;
            ++n_grp;
            i = j;
        }
        // Leave cne1 >= 8 to tiled; require local stack buffer to hold max_cnt rows when quantizing.
        if (max_cnt >= 8) {
            return false;
        }
        if (src1->type != vec_dot_type && (size_t) max_cnt * row_size > k_buf_cap) {
            return false;
        }
    }

    if (ggml_cpu_mmid_local_wide > 1 && ith == 0) {
        GGML_LOG_INFO("mmid-local-wide %s %s k=%d rows=%d n_ids=%d n_tok=%d live=%d dead=%d scale=%d nth=%d\n",
                src0->name, ggml_type_name(type), (int) k, (int) rows, (int) n_ids, (int) n_tok,
                n_live, n_dead, scale ? 1 : 0, nth);
    }

    const size_t nb0  = dst->nb[0];
    const size_t nb1  = dst->nb[1];
    const size_t nb2  = dst->nb[2];
    const size_t nb01 = src0->nb[1];
    const size_t nb02 = src0->nb[2];

    const bool per_ch_exp = scale && (scale->ne[0] == dst->ne[0] && scale->ne[1] == n_as);
    const bool per_expert = scale && !per_ch_exp && (ggml_nelements(scale) == n_as);

    // Zero dead (-1) output rows in parallel across workers (64-byte cache-line grain when possible).
    if (n_dead > 0) {
        const int64_t zstep = (rows >= 16 && (rows % 16) == 0) ? 16 : 1;
        const int64_t n_zunits = ((int64_t) n_dead * rows) / zstep;
        const int64_t zbegin = (n_zunits * ith       / nth) * zstep;
        const int64_t zend   = (n_zunits * (ith + 1) / nth) * zstep;
        for (int64_t pos = zbegin; pos < zend; ) {
            const int di = (int) (pos / rows);
            const int64_t r0 = pos - (int64_t) di * rows;
            const int64_t stop = MIN(zend, (int64_t) (di + 1) * rows);
            const int64_t len = stop - pos;
            char * dst_col = (char *) dst->data + dead[di].slot * nb1 + dead[di].tok * nb2;
            memset(dst_col + r0 * nb0, 0, (size_t) len * nb0);
            pos = stop;
        }
    }

    if (n_live == 0) {
        return true;
    }

    GGML_CACHE_ALIGN uint8_t packed_buf[16384];
    float tmp[16];

    if (all_distinct) {
        const int64_t step = (rows >= 16 && (rows % 16) == 0)
            ? ((((rows + nth - 1) / nth) % 2 == 0) ? 16 : 8)
            : 1;
        const int64_t n_units = ((int64_t) n_live * rows) / step;
        const int64_t begin   = (n_units * ith       / nth) * step;
        const int64_t end     = (n_units * (ith + 1) / nth) * step;

        if (begin >= end) {
            return true;
        }

        const bool broadcast = (src1->ne[1] == 1);
        const void * src1_col = NULL;
        if (broadcast) {
            src1_col = ggml_cpu_mmid_local_prep_src1(src1, vec_dot_type, from_float, 0, 0, packed_buf);
        }

        for (int64_t pos = begin; pos < end; ) {
            const int li = (int) (pos / rows);
            const int64_t stop = MIN(end, (int64_t) (li + 1) * rows);
            const int32_t slot   = live[li].slot;
            const int32_t expert = live[li].expert;

            if (!broadcast) {
                src1_col = ggml_cpu_mmid_local_prep_src1(src1, vec_dot_type, from_float, slot % src1->ne[1], 0, packed_buf);
            }

            const char * weight = (const char *) src0->data + expert * nb02;
            char * dst_col = (char *) dst->data + slot * nb1;

            int64_t row = pos - (int64_t) li * rows;
            const int64_t row_end = stop - (int64_t) li * rows;
            while (row < row_end) {
                const int64_t blck = MIN(16, row_end - row);
                for (int64_t m = 0; m < blck; ++m) {
                    vec_dot(k, &tmp[m], 0, weight + (row + m) * nb01, 0, src1_col, 0, 1);
                }
                ggml_cpu_mmid_local_store(dst, from_float_dst, dst_col, row, blck, tmp, scale, expert, per_ch_exp, per_expert);
                row += blck;
            }
            pos = stop;
        }
        return true;
    }

    // Multi-token / grouped-expert path: split (group, 16-row block) weighted by grp_cnt[g]
    // so each worker computes equal dot products while sharing 16 weight rows in L1 across tokens.
    const int64_t blck_0 = 16;
    const int64_t n_rblk = (rows + blck_0 - 1) / blck_0;
    int64_t cum_w[33];
    cum_w[0] = 0;
    for (int g = 0; g < n_grp; ++g) {
        cum_w[g + 1] = cum_w[g] + n_rblk * grp_cnt[g];
    }
    const int64_t total_w = cum_w[n_grp];
    const int64_t w_begin = (total_w * ith)       / nth;
    const int64_t w_end   = (total_w * (ith + 1)) / nth;

    if (w_begin >= w_end) {
        return true;
    }

    // When src1 broadcasts across slots (src1->ne[1] == 1, e.g. gate/up/gate_up),
    // quantize each distinct token row [0..n_tok-1] at most once per worker.
    const bool broadcast = (src1->ne[1] == 1);
    const void * bcast_cols[4] = { NULL, NULL, NULL, NULL };
    if (broadcast && (src1->type == vec_dot_type || (size_t) n_tok * row_size <= k_buf_cap)) {
        for (int64_t t = 0; t < n_tok; ++t) {
            bcast_cols[t] = ggml_cpu_mmid_local_prep_src1(src1, vec_dot_type, from_float, 0, t,
                                                          packed_buf + (size_t) t * row_size);
        }
    }

    for (int g = 0; g < n_grp; ++g) {
        const int64_t gw0 = cum_w[g];
        const int64_t gw1 = cum_w[g + 1];
        if (gw1 <= w_begin || gw0 >= w_end) {
            continue;
        }
        const int cnt = grp_cnt[g];
        // Map weighted interval back to disjoint 16-row blocks [rb0, rb1) for this group.
        int64_t rb0 = (w_begin > gw0) ? ((w_begin - gw0 + cnt - 1) / cnt) : 0;
        int64_t rb1 = (w_end   < gw1) ? ((w_end   - gw0 + cnt - 1) / cnt) : n_rblk;
        if (rb0 >= rb1) {
            continue;
        }

        const int32_t expert = grp_exp[g];
        const int off = grp_off[g];
        const void * src1_cols[8];
        for (int c = 0; c < cnt; ++c) {
            const int64_t i12 = live[off + c].tok;
            if (broadcast && bcast_cols[i12] != NULL) {
                src1_cols[c] = bcast_cols[i12];
            } else {
                const int64_t i11 = live[off + c].slot % src1->ne[1];
                src1_cols[c] = ggml_cpu_mmid_local_prep_src1(src1, vec_dot_type, from_float, i11, i12,
                                                             packed_buf + (size_t) c * row_size);
            }
        }

        const char * weight = (const char *) src0->data + expert * nb02;
        for (int64_t rb = rb0; rb < rb1; ++rb) {
            const int64_t row0 = rb * blck_0;
            const int64_t len  = MIN(blck_0, rows - row0);
            for (int c = 0; c < cnt; ++c) {
                for (int64_t m = 0; m < len; ++m) {
                    vec_dot(k, &tmp[m], 0, weight + (row0 + m) * nb01, 0, src1_cols[c], 0, 1);
                }
                char * dst_col = (char *) dst->data + live[off + c].slot * nb1 + live[off + c].tok * nb2;
                ggml_cpu_mmid_local_store(dst, from_float_dst, dst_col, row0, len, tmp, scale, expert, per_ch_exp, per_expert);
            }
        }
    }

    return true;
}

static void ggml_compute_forward_mul_mat_id(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids = dst->src[2];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const enum ggml_type type = src0->type;

    const bool src1_cont = ggml_is_contiguous(src1);

    enum ggml_type    const vec_dot_type = type_traits_cpu[type].vec_dot_type;
    ggml_from_float_t const from_float   = type_traits_cpu[vec_dot_type].from_float;

    // TODO: a more efficient F16 x F16 path can be used here if ggml_prec_get_src(dst, 1) allows converting src1 to F16
    //       the code needs to be refactored to enable this (src1 is currently converted based on vec_dot_type alone)

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    if (ggml_cpu_mmid_local && ggml_cpu_mmid_try_local(params, dst)) {
        return;
    }

    if (ggml_cpu_mmid_local_wide && ggml_cpu_mmid_try_local_wide(params, dst)) {
        return;
    }

    // row groups
    const int n_ids = ids->ne[0]; // n_expert_used
    const int n_as  = ne02;       // n_expert

    void * wdata_cur = params->wdata;

    if (src1->type != vec_dot_type) {
        incr_ptr_aligned(&wdata_cur, ggml_row_size(vec_dot_type, ggml_nelements(src1)), sizeof(int64_t));
    }

    int64_t * matrix_row_counts = // [n_as]
        incr_ptr_aligned(&wdata_cur, n_as*sizeof(int64_t), sizeof(int64_t));

    struct mmid_row_mapping * matrix_rows = // [n_as][ids->ne[0]*ids->ne[1]]
        incr_ptr_aligned(&wdata_cur, n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping), sizeof(int64_t));

    char (*atomic_current_chunk)[CACHE_LINE_SIZE] = // [n_as]
        incr_ptr_aligned(&wdata_cur, CACHE_LINE_SIZE * n_as, CACHE_LINE_SIZE);

    // Tiled matmul (see tiled.h); per-thread work buffers, 0 bytes when disabled. The
    // reservation is unconditional, the per expert eligibility is decided at dispatch time
    char * tiled_scratch = incr_ptr_aligned(&wdata_cur, ggml_tiled_wdata_size(nth, dst), 64);

    GGML_ASSERT(params->wsize >= (size_t)((char *) wdata_cur - (char *) params->wdata));

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);

#if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = ith; i12 < ne12; i12 += nth) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                               ne10);
                }
            }
        }
#else
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    const void * src1_row  = (const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10;
                    void       * wdata_row =                    wdata  + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0;
                    if (src1->type == GGML_TYPE_BF16) {
                        ggml_cpu_bf16_to_vec_dot_type((const ggml_bf16_t *) src1_row, wdata_row, (ne10_block_end - ne10_block_start) * bs, vec_dot_type);
                    } else {
                        from_float((const float *) src1_row, wdata_row, (ne10_block_end - ne10_block_start) * bs);
                    }
                }
            }
        }
#endif
    }

    if (ith == 0) {
        // initialize matrix_row_counts
        memset(matrix_row_counts, 0, n_as*sizeof(int64_t));

        // group rows by src0 matrix
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
            for (int id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);

                GGML_ASSERT(i02 == -1 || (i02 >= 0 && i02 < n_as));

                if (i02 == -1) {
                    memset((char *) dst->data + id*nb1 + iid1*nb2, 0, ne0*nb0);
                    continue;
                }

                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};
                matrix_row_counts[i02] += 1;
            }
        }
    }

    // reset current_chunk
    for (int cur_a = ith; cur_a < n_as; cur_a += nth) {
        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);
        *current_chunk_ctr = nth;
    }

    ggml_barrier(params->threadpool);

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];

        if (cne1 == 0) {
            continue;
        }

        // tiled takes over if profitable for this expert (see tiled.h)
        if (ggml_compute_forward_mul_mat_id_tiled(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {
            continue;
        }

        const char * src0_cur = (const char *) src0->data + cur_a * nb02;
        const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);
#if defined(__AVX2__) || defined(__ARM_NEON)
        // GGML_CPU_FP4_ROWS4 (off by default): 0 = the chunk loop below, else the 4-row body to use
        const int fp4_rows4 = params->use_ref || vec_dot_type != GGML_TYPE_Q8_0 ? 0 : ggml_cpu_fp4_rows4_mode(type, ids->ne[1] == 1);
#endif

        const int64_t nr0 = ne01;
        const int64_t nr1 = cne1;

        int chunk_size = 16;
        if (nr0 == 1 || nr1 == 1) {
            chunk_size = 64;
        }

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
        int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

        if (nchunk0 * nchunk1 < nth * 4 || disable_chunking) {
            nchunk0 = nr0 > nr1 ? nth : 1;
            nchunk1 = nr0 > nr1 ? 1 : nth;
        }

        const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

        int current_chunk = ith;

        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);

        while (current_chunk < nchunk0 * nchunk1) {
            const int64_t ith0 = current_chunk % nchunk0;
            const int64_t ith1 = current_chunk / nchunk0;

            const int64_t ir0_start = dr0 * ith0;
            const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

            const int64_t ir1_start = dr1 * ith1;
            const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

#if defined(__AVX2__) || defined(__ARM_NEON)
            if (fp4_rows4) {
                ggml_compute_forward_mul_mat_id_one_chunk_fp4_rows4(
                    dst, src0, src1, ids, cur_a,
                    ir0_start, ir0_end, ir1_start, ir1_end,
                    src0_cur, matrix_rows, row_size, src1_cont, wdata, fp4_rows4
                );
            } else
#endif
            ggml_compute_forward_mul_mat_id_one_chunk(
                dst, src0, src1, ids, cur_a,
                ir0_start, ir0_end, ir1_start, ir1_end,
                src0_cur, matrix_rows, row_size, src1_cont, wdata, params->use_ref
            );

            if (nth >= nchunk0 * nchunk1) {
                break;
            }

            current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);
        }
    }

    ggml_compute_forward_mul_mat_id_scale(params, dst);
}

/////////////////////////////////

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2027 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// A MUL_MAT of quantized weights that asks for src1 in F16 (ggml_prec_set_src): every src1 column becomes two, its 8-bit form and what that form
// leaves out, which goes through the same 8-bit kernels with a scale of its own. The sum of the two products has the error of about 15 bits, in
// every weight layout (repack, AMX, KleidiAI). It is on for up to 8 columns: with the long batches of prompts it takes about 5 % more time.
// GGML_CPU_SRC1_F16=1: for every batch, 0: off, read once in ggml_cpu_init().
#define GGML_CPU_SRC1_F16_COLS  32
#define GGML_CPU_SRC1_F16_MAX_K 1024
static int64_t ggml_cpu_src1_f16_max_ncols = 8;

static bool ggml_cpu_src1_f16(const struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (dst->op != GGML_OP_MUL_MAT || ggml_prec_get_src(dst, 1) != GGML_PREC_F16 || ggml_cpu_src1_f16_max_ncols == 0) {
        return false;
    }
    if (!ggml_is_quantized(src0->type) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || dst->src[2] != NULL || dst->src[3] != NULL ||
        ggml_get_op_params_i32(dst, 1) != GGML_HINT_NONE || !ggml_is_matrix(src0) || !ggml_is_matrix(src1) || src1->nb[0] != sizeof(float) ||
        dst->nb[0] != sizeof(float) || src0->ne[0] > GGML_CPU_SRC1_F16_MAX_K) {
        return false;
    }
    const enum ggml_type vec_dot_type = type_traits_cpu[src0->type].vec_dot_type;
    return vec_dot_type == GGML_TYPE_Q8_0 || vec_dot_type == GGML_TYPE_Q8_K;
}

// the product over the columns of both forms, src1 and dst in the work buffer
static void ggml_cpu_src1_f16_inner(const struct ggml_tensor * dst, const int64_t ncols, void * wdata, struct ggml_tensor * src1_2, struct ggml_tensor * dst_2) {
    *src1_2 = *dst->src[1];
    *dst_2  = *dst;
    src1_2->data  = wdata;
    dst_2->data   = (char *) wdata + GGML_PAD(2*GGML_CPU_SRC1_F16_COLS*src1_2->ne[0]*sizeof(float), 64);
    dst_2->src[1] = src1_2;
    ggml_prec_set_src(dst_2, GGML_PREC_UNDEFINED, 1);
    struct ggml_tensor * ts[2] = { src1_2, dst_2 };
    for (int i = 0; i < 2; ++i) {
        ts[i]->ne[1]     = 2*ncols;
        ts[i]->nb[1]     = ts[i]->ne[0]*sizeof(float);
        ts[i]->nb[2]     = ts[i]->nb[1]*ts[i]->ne[1];
        ts[i]->nb[3]     = ts[i]->nb[2];
        ts[i]->view_src  = NULL;
        ts[i]->view_offs = 0;
    }
}

static size_t ggml_cpu_src1_f16_wsize(const struct ggml_tensor * dst) {
    return GGML_PAD(2*GGML_CPU_SRC1_F16_COLS*dst->src[1]->ne[0]*sizeof(float), 64) + GGML_PAD(2*GGML_CPU_SRC1_F16_COLS*dst->ne[0]*sizeof(float), 64);
}

static void ggml_compute_forward_mul_mat_src1_f16(struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src1 = dst->src[1];
    const int64_t K = src1->ne[0], M = dst->ne[0], N = dst->ne[1];
    const int ith = params->ith, nth = params->nth;

    const enum ggml_type    vec_dot_type = type_traits_cpu[dst->src[0]->type].vec_dot_type;
    ggml_from_float_t const from_float   = type_traits_cpu[vec_dot_type].from_float;

    struct ggml_compute_params inner = *params;
    inner.wdata = (char *) params->wdata + ggml_cpu_src1_f16_wsize(dst);
    inner.wsize = params->wsize - ggml_cpu_src1_f16_wsize(dst);

    for (int64_t j0 = 0; j0 < N; j0 += GGML_CPU_SRC1_F16_COLS) {
        const int64_t nc = MIN(GGML_CPU_SRC1_F16_COLS, N - j0);
        struct ggml_tensor src1_2, dst_2;
        ggml_cpu_src1_f16_inner(dst, nc, params->wdata, &src1_2, &dst_2);

        for (int64_t j = ith; j < nc; j += nth) {
            const float * x  = (const float *) ((const char *) src1->data + (j0 + j)*src1->nb[1]);
            float       * hi = (float *) src1_2.data + j*K;
            float       * lo = (float *) src1_2.data + (nc + j)*K;
            union {
                block_q8_0 q8_0[GGML_CPU_SRC1_F16_MAX_K/QK8_0];
                block_q8_K q8_K[GGML_CPU_SRC1_F16_MAX_K/QK_K];
            } q;
            from_float(x, &q, K);
            for (int64_t k = 0; k < K; ++k) {
                hi[k] = vec_dot_type == GGML_TYPE_Q8_0 ? GGML_CPU_FP16_TO_FP32(q.q8_0[k/QK8_0].d)*q.q8_0[k/QK8_0].qs[k%QK8_0]
                                                       : q.q8_K[k/QK_K].d*q.q8_K[k/QK_K].qs[k%QK_K];
                lo[k] = x[k] - hi[k];
            }
        }
        ggml_barrier(params->threadpool);

        if (!ggml_cpu_extra_compute_forward(&inner, &dst_2)) {
            ggml_compute_forward_mul_mat(&inner, &dst_2);
        }
        ggml_barrier(params->threadpool);

        const int64_t i0 = GGML_PAD(M*ith/nth, 16), i1 = MIN(M, GGML_PAD(M*(ith + 1)/nth, 16));
        for (int64_t j = 0; j < nc && i0 < i1; ++j) {
            const float * a = (const float *) dst_2.data + j*M;
            const float * b = (const float *) dst_2.data + (nc + j)*M;
            float       * d = (float *) ((char *) dst->data + (j0 + j)*dst->nb[1]);
            for (int64_t i = i0; i < i1; ++i) {
                d[i] = a[i] + b[i];
            }
        }
        if (j0 + nc < N) {
            ggml_barrier(params->threadpool);
        }
    }
}
// SPDX-SnippetEnd

static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {
    GGML_ASSERT(params);

    if (tensor->op == GGML_OP_NONE || ggml_is_empty(tensor)) {
        return;
    }

    if (ggml_cpu_src1_f16(tensor) && (tensor->ne[1] <= ggml_cpu_src1_f16_max_ncols || params->use_ref)) {
        ggml_compute_forward_mul_mat_src1_f16(params, tensor);
        return;
    }

    // extra_buffer op?
    if (ggml_cpu_extra_compute_forward(params, tensor)) {
        if (tensor->op == GGML_OP_MUL_MAT) {
            ggml_compute_forward_mul_mat_scale(params, tensor);
        } else if (tensor->op == GGML_OP_MUL_MAT_ID) {
            ggml_compute_forward_mul_mat_id_scale(params, tensor);
        }
        return;
    }

    switch (tensor->op) {
        case GGML_OP_DUP:
            {
                ggml_compute_forward_dup(params, tensor);
            } break;
        case GGML_OP_ADD:
            {
                ggml_compute_forward_add(params, tensor);
            } break;
        case GGML_OP_ADD_ID:
            {
                ggml_compute_forward_add_id(params, tensor);
            } break;
        case GGML_OP_ACC:
            {
                ggml_compute_forward_acc(params, tensor);
            } break;
        case GGML_OP_SUB:
            {
                ggml_compute_forward_sub(params, tensor);
            } break;
        case GGML_OP_MUL:
            {
                ggml_compute_forward_mul(params, tensor);
            } break;
        case GGML_OP_DIV:
            {
                ggml_compute_forward_div(params, tensor);
            } break;
        case GGML_OP_SQR:
            {
                ggml_compute_forward_sqr(params, tensor);
            } break;
        case GGML_OP_SQRT:
            {
                ggml_compute_forward_sqrt(params, tensor);
            } break;
        case GGML_OP_LOG:
            {
                ggml_compute_forward_log(params, tensor);
            } break;
        case GGML_OP_SIN:
            {
                ggml_compute_forward_sin(params, tensor);
            } break;
        case GGML_OP_COS:
            {
                ggml_compute_forward_cos(params, tensor);
            } break;
        case GGML_OP_SUM:
            {
                ggml_compute_forward_sum(params, tensor);
            } break;
        case GGML_OP_SUM_ROWS:
            {
                ggml_compute_forward_sum_rows(params, tensor);
            } break;
        case GGML_OP_CUMSUM:
            {
                ggml_compute_forward_cumsum(params, tensor);
            } break;
        case GGML_OP_MEAN:
            {
                ggml_compute_forward_mean(params, tensor);
            } break;
        case GGML_OP_ARGMAX:
            {
                ggml_compute_forward_argmax(params, tensor);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                ggml_compute_forward_count_equal(params, tensor);
            } break;
        case GGML_OP_REPEAT:
            {
                ggml_compute_forward_repeat(params, tensor);
            } break;
        case GGML_OP_REPEAT_BACK:
            {
                ggml_compute_forward_repeat_back(params, tensor);
            } break;
        case GGML_OP_CONCAT:
            {
                ggml_compute_forward_concat(params, tensor);
            } break;
        case GGML_OP_SILU_BACK:
            {
                ggml_compute_forward_silu_back(params, tensor);
            } break;
        case GGML_OP_SIGMOID_BACK:
            {
                ggml_compute_forward_sigmoid_back(params, tensor);
            } break;
        case GGML_OP_NORM:
            {
                ggml_compute_forward_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM:
            {
                ggml_compute_forward_rms_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM_BACK:
            {
                ggml_compute_forward_rms_norm_back(params, tensor);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                ggml_compute_forward_group_norm(params, tensor);
            } break;
        case GGML_OP_L2_NORM:
            {
                ggml_compute_forward_l2_norm(params, tensor);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_compute_forward_mul_mat(params, tensor);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                ggml_compute_forward_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_OUT_PROD:
            {
                ggml_compute_forward_out_prod(params, tensor);
            } break;
        case GGML_OP_SCALE:
            {
                ggml_compute_forward_scale(params, tensor);
            } break;
        case GGML_OP_SET:
            {
                ggml_compute_forward_set(params, tensor);
            } break;
        case GGML_OP_CPY:
            {
                ggml_compute_forward_cpy(params, tensor);
            } break;
        case GGML_OP_CONT:
            {
                ggml_compute_forward_cont(params, tensor);
            } break;
        case GGML_OP_GET_ROWS:
            {
                ggml_compute_forward_get_rows(params, tensor);
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                ggml_compute_forward_get_rows_back(params, tensor);
            } break;
        case GGML_OP_SET_ROWS:
            {
                ggml_compute_forward_set_rows(params, tensor);
            } break;
        case GGML_OP_DIAG:
            {
                ggml_compute_forward_diag(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                ggml_compute_forward_soft_max(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX_BACK:
            {
                ggml_compute_forward_soft_max_ext_back(params, tensor);
            } break;
        case GGML_OP_ROPE:
            {
                ggml_compute_forward_rope(params, tensor);
            } break;
        case GGML_OP_ROPE_BACK:
            {
                ggml_compute_forward_rope_back(params, tensor);
            } break;
        case GGML_OP_CLAMP:
            {
                ggml_compute_forward_clamp(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_compute_forward_conv_transpose_1d(params, tensor);
            } break;
        case GGML_OP_IM2COL:
            {
                ggml_compute_forward_im2col(params, tensor);
            } break;
        case GGML_OP_IM2COL_BACK:
            {
                ggml_compute_forward_im2col_back_f32(params, tensor);
            } break;
        case GGML_OP_IM2COL_3D:
            {
                ggml_compute_forward_im2col_3d(params, tensor);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_compute_forward_col2im_1d(params, tensor);
            } break;
        case GGML_OP_CONV_2D:
            {
                ggml_compute_forward_conv_2d(params, tensor);
            } break;
        case GGML_OP_CONV_3D:
            {
                ggml_compute_forward_conv_3d(params, tensor);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                ggml_compute_forward_conv_2d_dw(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                ggml_compute_forward_conv_transpose_2d(params, tensor);
            } break;
        case GGML_OP_POOL_1D:
            {
                ggml_compute_forward_pool_1d(params, tensor);
            } break;
        case GGML_OP_POOL_2D:
            {
                ggml_compute_forward_pool_2d(params, tensor);
            } break;
        case GGML_OP_POOL_2D_BACK:
            {
                ggml_compute_forward_pool_2d_back(params, tensor);
            } break;
        case GGML_OP_UPSCALE:
            {
                ggml_compute_forward_upscale(params, tensor);
            } break;
        case GGML_OP_PAD:
            {
                ggml_compute_forward_pad(params, tensor);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                ggml_compute_forward_pad_reflect_1d(params, tensor);
            } break;
        case GGML_OP_ROLL:
            {
                ggml_compute_forward_roll(params, tensor);
            } break;
        case GGML_OP_ARANGE:
            {
                ggml_compute_forward_arange(params, tensor);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                ggml_compute_forward_timestep_embedding(params, tensor);
            } break;
        case GGML_OP_ARGSORT:
            {
                ggml_compute_forward_argsort(params, tensor);
            } break;
        case GGML_OP_TOP_K:
            {
                ggml_compute_forward_top_k(params, tensor);
            } break;
        case GGML_OP_LEAKY_RELU:
            {
                ggml_compute_forward_leaky_relu(params, tensor);
            } break;
        case GGML_OP_TRI:
            {
                ggml_compute_forward_tri(params, tensor);
            } break;
        case GGML_OP_FILL:
            {
                ggml_compute_forward_fill(params, tensor);
            } break;
        case GGML_OP_SLEEP:
            {
                ggml_compute_forward_sleep(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_FLASH_ATTN_EXT_BANDED:
            {
                ggml_compute_forward_flash_attn_ext(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_BACK:
            {
                int32_t t = ggml_get_op_params_i32(tensor, 0);
                GGML_ASSERT(t == 0 || t == 1);
                bool masked = t != 0;
                ggml_compute_forward_flash_attn_back(params, masked, tensor);
            } break;
        case GGML_OP_SSM_CONV:
            {
                ggml_compute_forward_ssm_conv(params, tensor);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                ggml_compute_forward_ssm_scan(params, tensor);
            } break;
        case GGML_OP_WIN_PART:
            {
                ggml_compute_forward_win_part(params, tensor);
            } break;
        case GGML_OP_WIN_UNPART:
            {
                ggml_compute_forward_win_unpart(params, tensor);
            } break;
        case GGML_OP_UNARY:
            {
                ggml_compute_forward_unary(params, tensor);
            } break;
        case GGML_OP_GLU:
            {
                ggml_compute_forward_glu(params, tensor);
            } break;
        case GGML_OP_GET_REL_POS:
            {
                ggml_compute_forward_get_rel_pos(params, tensor);
            } break;
        case GGML_OP_ADD_REL_POS:
            {
                ggml_compute_forward_add_rel_pos(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                ggml_compute_forward_rwkv_wkv6(params, tensor);
            } break;
        case GGML_OP_GATED_LINEAR_ATTN:
            {
                ggml_compute_forward_gla(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV7:
            {
                ggml_compute_forward_rwkv_wkv7(params, tensor);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                ggml_compute_forward_solve_tri(params, tensor);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                ggml_compute_forward_gated_delta_net(params, tensor);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                ggml_compute_forward_lightning_indexer(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_COMB:
            {
                ggml_compute_forward_dsv4_hc_comb(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                ggml_compute_forward_dsv4_hc_pre(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                ggml_compute_forward_dsv4_hc_post(params, tensor);
            } break;
        case GGML_OP_TOP_K_MASK:
            {
                ggml_compute_forward_top_k_mask(params, tensor);
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                ggml_compute_forward_map_custom1(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM2:
            {
                ggml_compute_forward_map_custom2(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM3:
            {
                ggml_compute_forward_map_custom3(params, tensor);
            }
            break;
        case GGML_OP_CUSTOM:
            {
                ggml_compute_forward_custom(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            {
                ggml_compute_forward_cross_entropy_loss(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            {
                ggml_compute_forward_cross_entropy_loss_back(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                ggml_compute_forward_opt_step_adamw(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_SGD:
            {
                ggml_compute_forward_opt_step_sgd(params, tensor);
            }
            break;
        case GGML_OP_NONE:
            {
                // nop
            } break;
        case GGML_OP_RESHAPE:
            {
                // nop
            } break;
        case GGML_OP_PERMUTE:
            {
                // nop
            } break;
        case GGML_OP_VIEW:
            {
                // nop
            } break;
        case GGML_OP_TRANSPOSE:
            {
                // nop
            } break;
        case GGML_OP_MOE_CACHE_LOOKUP:
            {
                GGML_ABORT("%s: not supported by the CPU backend", ggml_op_name(tensor->op));
            }
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Android's libc implementation "bionic" does not support setting affinity
#if defined(__gnu_linux__)
static void set_numa_thread_affinity(int thread_n) {
    if (!ggml_is_numa()) {
        return;
    }

    int node_num;
    int rv;
    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    switch(g_state.numa.numa_strategy) {
        case GGML_NUMA_STRATEGY_DISTRIBUTE:
            // run thread on node_num thread_n / (threads per node)
            node_num = thread_n % g_state.numa.n_nodes;
            break;
        case GGML_NUMA_STRATEGY_ISOLATE:
            // run thread on current_node
            node_num = g_state.numa.current_node;
            break;
        case GGML_NUMA_STRATEGY_NUMACTL:
            // use the cpuset that numactl gave us
            rv = pthread_setaffinity_np(pthread_self(), setsize, &g_state.numa.cpuset);
            if (rv) {
                fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n",strerror(rv));
            }
            return;
        default:
            return;
    }

    struct ggml_numa_node * node = &g_state.numa.nodes[node_num];

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (size_t i = 0; i < node->n_cpus; ++i) {
        CPU_SET_S(node->cpus[i], setsize, cpus);
    }

    rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
            fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}

static void clear_numa_thread_affinity(void) {
    if (!ggml_is_numa()) {
        return;
    }

    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (unsigned i = 0; i < g_state.numa.total_cpus; ++i) {
        CPU_SET_S(i, setsize, cpus);
    }

    int rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
        fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}
#else
// TODO: Windows etc.
// (the linux implementation may also work on BSD, someone should test)
static void set_numa_thread_affinity(int thread_n) { UNUSED(thread_n);  }
static void clear_numa_thread_affinity(void) {}
#endif

static int ggml_get_n_tasks(struct ggml_tensor * node, int n_threads) {
    int n_tasks = 0;

    if (ggml_is_empty(node)) {
        // no need to multi-thread a no-op
        n_tasks = 1;
        return n_tasks;
    }

    switch (node->op) {
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
            {
                // as for GET_ROWS: waking threads costs more than a small copy (e.g. DSpark anchor ids per draft step)
                n_tasks = ggml_nelements(node) >= 4096 ? n_threads : 1;
            } break;
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ACC:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_FILL:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_SUB:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
        case GGML_OP_TOP_K_MASK:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_REPEAT:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_SLEEP:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(node)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    {
                        n_tasks = 1;
                    } break;

                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_XIELU:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(node)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_L2_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_CONCAT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_OUT_PROD:
        case GGML_OP_SET_ROWS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_GET_ROWS:
            {
                // waking the other threads costs more than a small lookup, e.g. when this is the only CPU node of an offloaded model
                n_tasks = ggml_nelements(node) >= 262144 ? n_threads : 1;
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_SET:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_GET_ROWS_BACK:
        case GGML_OP_DIAG:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_SOFT_MAX_BACK:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_ADD_REL_POS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_CLAMP:
            {
                n_tasks = 1; //TODO
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_tasks = MIN(n_threads, ggml_nrows(node->src[0]));
            } break;
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_BACK:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_COL2IM_1D:
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_2D_BACK:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ROLL:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_FLASH_ATTN_EXT_BANDED:
        case GGML_OP_FLASH_ATTN_BACK:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SSM_SCAN:
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            {
                const int64_t n_heads = node->src[1]->ne[1];
                n_tasks = MIN(n_threads, n_heads);
            } break;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_GET_REL_POS:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                struct ggml_map_custom1_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM2:
            {
                struct ggml_map_custom2_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM3:
            {
                struct ggml_map_custom3_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CUSTOM:
            {
                struct ggml_custom_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_NONE:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
        default:
            {
                fprintf(stderr, "%s: op not implemented: ", __func__);
                if (node->op < GGML_OP_COUNT) {
                    fprintf(stderr, "%s\n", ggml_op_name(node->op));
                } else {
                    fprintf(stderr, "%d\n", node->op);
                }
                GGML_ABORT("fatal error");
            }
    }

    assert(n_tasks > 0);

    return n_tasks;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data);

#if defined(_WIN32)
#include "windows.h"

// TODO: support > 64 CPUs
static bool ggml_thread_apply_affinity(bool * mask) {
    HANDLE    h = GetCurrentThread();
    uint64_t  bitmask = 0ULL;

    assert(GGML_MAX_N_THREADS >= 64);

    for (int32_t i = 0; i < 8; i++) {
        int32_t idx = i * 8;
        uint8_t val = 0;
        val |= mask[idx + 0] << 0;
        val |= mask[idx + 1] << 1;
        val |= mask[idx + 2] << 2;
        val |= mask[idx + 3] << 3;
        val |= mask[idx + 4] << 4;
        val |= mask[idx + 5] << 5;
        val |= mask[idx + 6] << 6;
        val |= mask[idx + 7] << 7;
        bitmask |= (uint64_t)val << idx;
    }

    for (int32_t i = 64; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            fprintf(stderr, "warn: setting thread-affinity for > 64 CPUs isn't supported on windows!\n");
            break;
        }
    }

    DWORD_PTR m = (DWORD_PTR)bitmask;

    m = SetThreadAffinityMask(h, m);

    return m != 0;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    // Note that on Windows the Process Priority Class must be updated in order to set Thread priority.
    // This is up to the applications.
    DWORD p = THREAD_PRIORITY_NORMAL;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = THREAD_PRIORITY_BELOW_NORMAL;  break;
        case GGML_SCHED_PRIO_NORMAL:   p = THREAD_PRIORITY_NORMAL;        break;
        case GGML_SCHED_PRIO_MEDIUM:   p = THREAD_PRIORITY_ABOVE_NORMAL;  break;
        case GGML_SCHED_PRIO_HIGH:     p = THREAD_PRIORITY_HIGHEST;       break;
        case GGML_SCHED_PRIO_REALTIME: p = THREAD_PRIORITY_TIME_CRITICAL; break;
    }

    if (prio != GGML_SCHED_PRIO_LOW) {
        // Tell Windows that this thread should not be throttled (needs its own CPU core).
        // Newer Windows 11 versions aggressively park (offline) CPU cores and often place
        // all our threads onto the first 4 cores which results in terrible performance with
        // n_threads > 4
        #if _WIN32_WINNT >= 0x0602
        THREAD_POWER_THROTTLING_STATE t;
        ZeroMemory(&t, sizeof(t));
        t.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
        t.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
        t.StateMask   = 0;

        if (!SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &t, sizeof(t))) {
            GGML_LOG_DEBUG("failed to disable thread power throttling %d : (%d)\n", prio, (int) GetLastError());
            return false;
        }
        #endif
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    if (!SetThreadPriority(GetCurrentThread(), p)) {
        fprintf(stderr, "warn: failed to set thread priority %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/resource.h>

static bool ggml_thread_apply_affinity(const bool * mask) {
    // Not supported on Apple platforms
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        // TODO: there seems to be no way to set lower prio on Apple platforms
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#elif defined(__linux__)
// TODO: this may not work on BSD, to be verified

static bool ggml_thread_apply_affinity(const bool * mask) {
    cpu_set_t cpuset;
    int err;

    CPU_ZERO(&cpuset);

    for (uint32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            GGML_PRINT_DEBUG("Thread %lx: adding %d to cpuset\n", pthread_self(), i);
            CPU_SET(i, &cpuset);
        }
    }

#ifdef __ANDROID__
    err = sched_setaffinity(0, sizeof(cpuset), &cpuset);
    if (err < 0) {
        err = errno;
    }
#else
    err = pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
#endif
    if (err != 0) {
        fprintf(stderr, "warn: failed to set affinity mask 0x%llx : %s (%d)\n", (unsigned long long)mask, strerror(err), err);
        return false;
    }

    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_BATCH; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#else // unsupported platforms

static bool ggml_thread_apply_affinity(const bool * mask) {
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    UNUSED(prio);
    return true;
}

#endif

static bool ggml_thread_cpumask_is_valid(const bool * mask) {
    for (int i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) { return true; }
    }
    return false;
}

static void ggml_thread_cpumask_next(const bool * global_mask, bool * local_mask, bool strict, int32_t* iter) {
    if (!strict) {
        memcpy(local_mask, global_mask, GGML_MAX_N_THREADS);
        return;
    } else {
        memset(local_mask, 0, GGML_MAX_N_THREADS);
        int32_t base_idx = *iter;
        for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
            int32_t idx = base_idx + i;
            if (idx >= GGML_MAX_N_THREADS) {
                // Just a cheaper modulo
                idx -= GGML_MAX_N_THREADS;
            }
            if (global_mask[idx]) {
                local_mask[idx] = 1;
                *iter = idx + 1;
                return;
            }
        }
    }
}

// On partial startup only [1, n_started) have handles. Keep the allocation
// width intact: ggml_aligned_free needs the original byte count on macOS.
static void ggml_threadpool_free_impl(struct ggml_threadpool * threadpool, int n_started) {
#ifdef GGML_USE_OPENMP
    UNUSED(n_started);
#else
    struct ggml_compute_state* workers = threadpool->workers;

    ggml_mutex_lock(&threadpool->mutex);

    threadpool->stop = true;
    threadpool->pause = false;

    ggml_cond_broadcast(&threadpool->cond);
    ggml_mutex_unlock(&threadpool->mutex);

    for (int j = 1; j < n_started; j++) {
        int32_t rc = ggml_thread_join(workers[j].thrd, NULL);
        GGML_ASSERT(rc == GGML_EXIT_SUCCESS || rc == GGML_EXIT_ABORTED);
        UNUSED(rc);
    }

    ggml_mutex_destroy(&threadpool->mutex);
    ggml_cond_destroy(&threadpool->cond);
#endif // GGML_USE_OPENMP

    const size_t workers_size = sizeof(struct ggml_compute_state) * threadpool->n_threads;
    ggml_aligned_free(threadpool->workers, workers_size);
    ggml_aligned_free(threadpool, sizeof(struct ggml_threadpool));
}

void ggml_threadpool_free(struct ggml_threadpool * threadpool) {
    if (threadpool) {
        ggml_threadpool_free_impl(threadpool, threadpool->n_threads);
    }
}

#ifndef GGML_USE_OPENMP
// pause/resume must be called under mutex
static void ggml_threadpool_pause_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Pausing threadpool\n");
    threadpool->pause = true;
    ggml_cond_broadcast(&threadpool->cond);
}

static void ggml_threadpool_resume_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Resuming threadpool\n");
    threadpool->pause = false;
    ggml_cond_broadcast(&threadpool->cond);
}
#endif

void ggml_threadpool_pause(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (!threadpool->pause) {
       ggml_threadpool_pause_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

void ggml_threadpool_resume(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (threadpool->pause) {
       ggml_threadpool_resume_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

static size_t ggml_cpu_moe_one_pass_wsize(const struct ggml_tensor * node);

struct ggml_cplan ggml_graph_plan(
          const struct ggml_cgraph * cgraph,
                               int   n_threads,
            struct ggml_threadpool * threadpool) {

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
    }
    if (n_threads <= 0) {
        n_threads = threadpool ? threadpool->n_threads : GGML_DEFAULT_N_THREADS;
    }

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    // Emscripten without pthreads support can only use a single thread
    n_threads = 1;
#endif

#if defined(__wasi__)
    // WASI doesn't support parallelism yet
    n_threads = 1;
#endif

    size_t work_size = 0;
    bool   src1_f16  = false;

    struct ggml_cplan cplan;
    memset(&cplan, 0, sizeof(struct ggml_cplan));

    int max_tasks = 1;

    // thread scheduling for the different operations + work buffer size estimation
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        // skipped nodes should not wake threads or grow the work buffer
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        const int n_tasks = ggml_get_n_tasks(node, n_threads);

        max_tasks = MAX(max_tasks, n_tasks);

        size_t cur = 0;

        // a node that may take the two forms of src1 is measured twice, the second time as it is
        src1_f16 = !src1_f16 && ggml_cpu_src1_f16(node);
        size_t src1_f16_size = 0;
        struct ggml_tensor src1_2, dst_2;
        if (src1_f16) {
            src1_f16_size = ggml_cpu_src1_f16_wsize(node);
            ggml_cpu_src1_f16_inner(node, MIN(GGML_CPU_SRC1_F16_COLS, node->ne[1]), NULL, &src1_2, &dst_2);
            node = &dst_2;
        }

        if (!ggml_cpu_extra_work_size(n_threads, node, &cur)) {
            switch (node->op) {
                case GGML_OP_CPY:
                case GGML_OP_DUP:
                    {
                        if (ggml_is_quantized(node->type) ||
                            // F16 -> BF16 and BF16 -> F16 copies go through intermediate F32
                            (node->src[0]->type == GGML_TYPE_F16  && node->src[1] && node->src[1]->type == GGML_TYPE_BF16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->src[1] && node->src[1]->type == GGML_TYPE_F16) ||
                            // conversion between F32 and I32
                            (node->src[0]->type == GGML_TYPE_F32 && node->src[1] && node->src[1]->type == GGML_TYPE_I32) ||
                            (node->src[0]->type == GGML_TYPE_I32 && node->src[1] && node->src[1]->type == GGML_TYPE_F32)) {
                            // all graph threads run the copy, even when a small copy plans one task
                            cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_threads;
                        }
                    } break;
                case GGML_OP_ADD:
                case GGML_OP_ADD_ID:
                    {
                        if (ggml_is_quantized(node->src[0]->type) || ggml_needs_scale(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ACC:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[1]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_COUNT_EQUAL:
                    {
                        cur = ggml_type_size(node->type)*n_tasks;
                    } break;
                case GGML_OP_MUL_MAT:
                    {
                        const enum ggml_type vec_dot_type = type_traits_cpu[node->src[0]->type].vec_dot_type;
                        if (node->src[1]->type != vec_dot_type) {
                            cur = ggml_row_size(vec_dot_type, ggml_nelements(node->src[1]));
                        }
                        // Workspace for tiled (see tiled.h)
                        cur = GGML_PAD(cur, 64);
                        cur += ggml_tiled_wdata_size(n_tasks, node);
                    } break;
                case GGML_OP_MUL_MAT_ID:
                    {
                        cur = 0;
                        const struct ggml_tensor * src0 = node->src[0];
                        const struct ggml_tensor * src1 = node->src[1];
                        const struct ggml_tensor * ids = node->src[2];
                        const enum ggml_type vec_dot_type = type_traits_cpu[src0->type].vec_dot_type;
                        const int n_as = src0->ne[2];
                        // src1
                        if (src1->type != vec_dot_type) {
                            cur += ggml_row_size(vec_dot_type, ggml_nelements(src1)) + sizeof(int64_t);
                        }
                        // matrix_row_counts
                        cur += n_as * sizeof(int64_t) + sizeof(int64_t);
                        // matrix_rows
                        cur += n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping) + sizeof(int64_t);
                        // atomic_current_chunk
                        cur += CACHE_LINE_SIZE*n_as + CACHE_LINE_SIZE;
                        // Workspace for tiled (see tiled.h)
                        cur = GGML_PAD(cur, 64);
                        cur += ggml_tiled_wdata_size(n_tasks, node);
                        cur = MAX(cur, ggml_cpu_moe_one_pass_wsize(node));
                    } break;
                case GGML_OP_OUT_PROD:
                    {
                        if (ggml_is_quantized(node->src[0]->type) || ggml_needs_scale(node->src[0]->type) ||
                            node->src[0]->type == GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SET_ROWS:
                    {
                        if ((node->src[0]->type == GGML_TYPE_F16  && node->type != GGML_TYPE_F16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->type != GGML_TYPE_BF16)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ROPE:
                case GGML_OP_ROPE_BACK:
                    {
                        cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_1D:
                    {
                        GGML_ASSERT(node->src[0]->ne[3] == 1);
                        GGML_ASSERT(node->src[1]->ne[2] == 1);
                        GGML_ASSERT(node->src[1]->ne[3] == 1);

                        const int64_t ne00 = node->src[0]->ne[0];  // K
                        const int64_t ne01 = node->src[0]->ne[1];  // Cout
                        const int64_t ne02 = node->src[0]->ne[2];  // Cin
                        const int64_t ne10 = node->src[1]->ne[0];  // L
                        const int64_t ne11 = node->src[1]->ne[1];  // Cin

                        if ((node->src[0]->type == GGML_TYPE_F16 ||
                             node->src[0]->type == GGML_TYPE_BF16) &&
                            node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(float)*ne10*ne11;
                            cur += sizeof(ggml_fp16_t)*ne00*ne01*ne02;
                        } else if (node->src[0]->type == GGML_TYPE_F32 &&
                                   node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(float)*ne00*ne01*ne02;
                            cur += sizeof(float)*ne10*ne11;
                        } else {
                            GGML_ABORT("fatal error");
                        }
                    } break;
                case GGML_OP_CONV_2D:
                case GGML_OP_CONV_3D:
                    {
                        cur = GGML_IM2COL_WORK_SIZE;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_2D:
                    {
                        const int64_t ne00 = node->src[0]->ne[0]; // W
                        const int64_t ne01 = node->src[0]->ne[1]; // H
                        const int64_t ne02 = node->src[0]->ne[2]; // Channels Out
                        const int64_t ne03 = node->src[0]->ne[3]; // Channels In

                        const int64_t ne10 = node->src[1]->ne[0]; // W
                        const int64_t ne11 = node->src[1]->ne[1]; // H
                        const int64_t ne12 = node->src[1]->ne[2]; // Channels In
                        const int64_t ne13 = node->src[1]->ne[3]; // Batch

                        GGML_ASSERT(node->src[0]->type == GGML_TYPE_F16 || node->src[0]->type == GGML_TYPE_F32);
                        GGML_ASSERT(node->src[1]->type == GGML_TYPE_F32);

                        cur += sizeof(float) * ne10 * ne11 * ne12 * ne13;
                        cur += ggml_type_size(node->src[0]->type) * ne00 * ne01 * ne02 * ne03;

                    } break;
                case GGML_OP_TOP_K:
                    {
                        cur += sizeof(int32_t)*node->src[0]->ne[0]*n_tasks;
                    } break;
                case GGML_OP_FLASH_ATTN_EXT:
                case GGML_OP_FLASH_ATTN_EXT_BANDED:
                    {
                        const int64_t neq2 = node->src[0]->ne[2]; // number of query heads
                        const int64_t DK = node->src[1]->ne[0];
                        const int64_t DV = node->src[2]->ne[0];

                        // Tiled flash attention scratch (tile sizes defined in common.h)
                        // Per-thread: Q_q + KQ + mask + VKQ32 + V32 + K_f32 + k_tmp + padding
                        size_t prefill  = sizeof(float)*(GGML_FA_TILE_Q*DK + 2*GGML_FA_TILE_Q*GGML_FA_TILE_KV + GGML_FA_TILE_Q*DV + GGML_FA_TILE_KV*DV + GGML_FA_TILE_KV*DK + DK)*n_tasks;

                        // Decode path: n_kv_chunks = n_tasks (one chunk per thread)
                        // Per-thread: VKQ accmulator (DV), partial M, partial S + intra-thread scratch for V, Q and VKQ
                        size_t n_chunks = n_tasks;
                        size_t decode   = sizeof(float)*(neq2*n_chunks*(2+DV) + n_tasks*(DK + 2*DV));

                        cur += MAX(prefill, decode);
                    } break;
                case GGML_OP_FLASH_ATTN_BACK:
                    {
                        const int64_t    D = node->src[0]->ne[0];
                        const int64_t ne11 = ggml_up(node->src[1]->ne[1], GGML_SOFT_MAX_UNROLL);
                        const int64_t mxDn = MAX(D, ne11) * 2; // *2 because of S and SM in ggml_compute_forward_flash_attn_back
                        if (node->src[1]->type == GGML_TYPE_F32) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_F16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_BF16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        }
                    } break;

                case GGML_OP_CROSS_ENTROPY_LOSS:
                    {
                        cur = ggml_type_size(node->type)*(n_tasks + node->src[0]->ne[0]*n_tasks);
                    } break;
                case GGML_OP_GATED_DELTA_NET:
                    {
                        const int64_t S_v  = node->src[2]->ne[0];
                        const int64_t K    = ggml_get_op_params_i32(node, 0);
                        const bool    keep = node->src[6] && ggml_get_op_params_i32(node, 2) != 0;
                        const int64_t per_thread = S_v + (K > 1 || keep ? S_v * S_v : 0) + (node->src[0]->type != GGML_TYPE_F32 ? 3 * S_v : 0);
                        cur = per_thread * sizeof(float) * n_tasks;
                    } break;
                case GGML_OP_COUNT:
                    {
                        GGML_ABORT("fatal error");
                    }
                case GGML_OP_LIGHTNING_INDEXER:
                    {
                        // temp buffer for dequantizing lightning indexer keys
                        const int64_t ne10 = node->src[1]->ne[0];
                        cur += sizeof(float)*ne10*n_tasks;
                    } break;
                default:
                    break;
            }
        }

        work_size = MAX(work_size, cur + src1_f16_size);
        if (src1_f16) {
            --i;
        }
    }

    if (work_size > 0) {
        work_size += CACHE_LINE_SIZE*(n_threads);
    }

    cplan.threadpool = threadpool;
    cplan.n_threads  = MIN(max_tasks, n_threads);
    cplan.work_size  = work_size;
    cplan.work_data  = NULL;

    return cplan;
}


// Try to fuse the current node with subsequent nodes for better performance.
// Returns the number of nodes skipped by fusion (>=1), or 0 if no fusion was applied.
static bool ggml_cpu_disable_fusion = false;  // initialized once in ggml_cpu_init(), read-only afterwards

static int ggml_cpu_try_fuse_ops(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_compute_params * params,
        const struct ggml_cplan * cplan) {

    if (ggml_cpu_disable_fusion || cplan->use_ref) {
        return 0;
    }

    struct ggml_tensor * node = cgraph->nodes[node_n];

    if (node->op == GGML_OP_RMS_NORM) {
        // RMS_NORM + MUL fusion
        const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse(cgraph, node_n, fuse_ops, 2)) {
            struct ggml_tensor * mul_node = cgraph->nodes[node_n + 1];
            const struct ggml_tensor * mul_w = (mul_node->src[0] == node)
                ? mul_node->src[1] : mul_node->src[0];
            if (node->src[0]->type  == GGML_TYPE_F32 &&
                mul_node->type      == GGML_TYPE_F32 &&
                mul_w->type         == GGML_TYPE_F32 &&
                mul_w->ne[0]        == node->ne[0]   &&
                mul_w->nb[0]        == sizeof(float)) {

                ggml_compute_forward_rms_norm_mul_fused(params, node, mul_node);
                return 1;
            }
        }
    }

    return 0;
}

// GGML_CPU_MOE_ONE_PASS=1 (or "trace"): MUL_MAT_ID gate + up (or merged gate_up), the gated activation and MUL_MAT_ID down of a
// small batch run as one job. The threads take tasks from counters, the thread that finishes the last gate/up task of an expert
// computes its activation, and the down tasks of an expert wait for that expert only. The separate ops have a barrier after the
// input of each matmul and after each op. Every value comes from the same dot product, so the result has the same bits.
// Only steps of one token: with more, the separate ops can use dot products of one row with several inputs.
// The gate, up and activation tensors are not written: only graphs that read them nowhere else take this path.
// GGML_CPU_MOE_ONE_PASS_TASKS: tasks per thread and phase (3), GGML_CPU_MOE_ONE_PASS_PF: weight rows to prefetch ahead (0)
static int ggml_cpu_moe_one_pass_mode  = 0; // initialized once in ggml_cpu_init()
static int ggml_cpu_moe_one_pass_pf    = 0;
static int ggml_cpu_moe_one_pass_tasks = 3;

struct ggml_moe1_group {
    int32_t expert;
    int32_t n;
    int16_t pair[GGML_MOE1_MAX_TOK]; // slot + tok*n_ids
};

// the most that a job starting at this MUL_MAT_ID needs
static size_t ggml_cpu_moe_one_pass_wsize(const struct ggml_tensor * node) {
    const struct ggml_tensor * ids = node->src[2];
    const int64_t n_pairs = ids->ne[0]*ids->ne[1];
    if (ggml_cpu_moe_one_pass_mode == 0 || ids->ne[1] != 1 || n_pairs > GGML_MOE1_MAX_PAIRS) {
        return 0;
    }
    const size_t row_x  = node->src[1]->ne[0]*sizeof(float) + 512;
    const size_t row_ff = node->src[0]->ne[1]*sizeof(float) + 512;
    return 64 + ids->ne[1]*row_x + n_pairs*4*row_ff;
}

static void ggml_moe1_rows(
        const struct ggml_tensor * w, int32_t expert, int64_t r0, int64_t r1,
        const void * const * cols, int nc, float * const * out, int64_t out_r0, const struct ggml_tensor * scale) {
    const enum ggml_type type = w->type;
    const ggml_vec_dot_t vec_dot = type_traits_cpu[type].vec_dot;
    const int    n    = (int) w->ne[0];
    const size_t nb1  = w->nb[1];
    const char * base = (const char *) w->data + expert*w->nb[2];
    const int    pf   = ggml_cpu_moe_one_pass_pf;

    for (int64_t b0 = r0; b0 < r1; b0 += 16) {
        const int64_t b1 = MIN(b0 + 16, r1);
        for (int c = 0; c < nc; ++c) {
            for (int64_t r = b0; r < b1; ++r) {
                if (pf > 0 && c == 0 && r + pf < r1) {
                    const char * p = base + (r + pf)*nb1;
                    for (size_t o = 0; o < nb1; o += 64) {
#if defined(__x86_64__) || defined(_M_X64)
                        _mm_prefetch(p + o, _MM_HINT_T0);
#elif defined(__GNUC__)
                        __builtin_prefetch(p + o);
#endif
                    }
                }
                vec_dot(n, &out[c][r - out_r0], 0, base + r*nb1, 0, cols[c], 0, 1);
            }
        }
    }

    if (scale) {
        const bool per_ch_exp = scale->ne[0] == w->ne[1] && scale->ne[1] == w->ne[2];
        const bool per_expert = !per_ch_exp && ggml_nelements(scale) == w->ne[2];
        const char * sd = (const char *) scale->data + (per_ch_exp ? expert*scale->nb[1] : per_expert ? expert*scale->nb[0] : 0);
        for (int c = 0; c < nc; ++c) {
            for (int64_t r = r0; r < r1; ++r) {
                out[c][r - out_r0] *= *(const float *) (sd + (per_ch_exp ? r*scale->nb[0] : 0));
            }
        }
    }
}

static int ggml_moe1_next(const struct ggml_cgraph * cgraph, int i) {
    for (++i; i < cgraph->n_nodes && ggml_op_is_empty(cgraph->nodes[i]->op); ++i) {}
    return i < cgraph->n_nodes && (cgraph->nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) ? i : -1;
}

static bool ggml_moe1_mmid_ok(const struct ggml_tensor * t) {
    const struct ggml_tensor * w = t->src[0];
    const struct ggml_tensor * s = t->src[3];
    return t->op == GGML_OP_MUL_MAT_ID && t->type == GGML_TYPE_F32 && t->src[4] == NULL && w->extra == NULL && w->ne[3] == 1 &&
        t->src[1]->ne[3] == 1 && w->nb[0] == ggml_type_size(w->type) && t->nb[0] == sizeof(float) &&
        type_traits_cpu[w->type].vec_dot != NULL && (s == NULL || s->type == GGML_TYPE_F32);
}

// returns the number of nodes after node_n that are done too, 0 if the separate ops have to run
static int ggml_cpu_moe_one_pass(const struct ggml_cgraph * cgraph, int node_n, const struct ggml_compute_params * params, int * n_jobs) {
    if (params->use_ref || ggml_is_numa()) {
        return 0;
    }
    struct ggml_tensor * m0 = cgraph->nodes[node_n];
    const struct ggml_tensor * ids = m0->src[2];
    const int64_t n_ids   = ids->ne[0];
    const int64_t n_tok   = ids->ne[1];
    const int64_t n_pairs = n_ids*n_tok;
    if (n_tok != 1 || n_pairs > GGML_MOE1_MAX_PAIRS || ids->ne[2] != 1 || !ggml_moe1_mmid_ok(m0) || m0->src[1]->ne[1] != 1) {
        return 0;
    }

    // the chain
    const int i1 = ggml_moe1_next(cgraph, node_n);
    if (i1 < 0) {
        return 0;
    }
    struct ggml_tensor * m1 = cgraph->nodes[i1]->op == GGML_OP_MUL_MAT_ID ? cgraph->nodes[i1] : NULL;
    const int ig = m1 ? ggml_moe1_next(cgraph, i1) : i1;
    const int id = ig < 0 ? -1 : ggml_moe1_next(cgraph, ig);
    if (id < 0) {
        return 0;
    }
    struct ggml_tensor * glu  = cgraph->nodes[ig];
    struct ggml_tensor * down = cgraph->nodes[id];
    if (glu->op != GGML_OP_GLU || glu->type != GGML_TYPE_F32 || glu->src[0] == NULL || glu->src[1] == NULL ||
            !ggml_moe1_mmid_ok(down) || down->src[1] != glu || down->src[2] != ids || !ggml_node_has_n_uses(cgraph, ig, 1)) {
        return 0;
    }
    const enum ggml_glu_op glu_op = ggml_get_glu_op(glu);
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU && glu_op != GGML_GLU_OP_REGLU && glu_op != GGML_GLU_OP_GEGLU_QUICK) {
        return 0;
    }

    const int64_t n_ff = glu->ne[0];
    const struct ggml_tensor * w[2];  // of the gate and of the up rows
    const struct ggml_tensor * sc[2];
    int64_t row0[2];                  // the first row of the part in w
    if (m1) {
        if (!ggml_moe1_mmid_ok(m1) || m1->src[1] != m0->src[1] || m1->src[2] != ids || m0->ne[0] != n_ff || m1->ne[0] != n_ff ||
                type_traits_cpu[m0->src[0]->type].vec_dot_type != type_traits_cpu[m1->src[0]->type].vec_dot_type ||
                !ggml_node_has_n_uses(cgraph, node_n, 1) || !ggml_node_has_n_uses(cgraph, i1, 1)) {
            return 0;
        }
        const struct ggml_tensor * gate = glu->src[0] == m0 && glu->src[1] == m1 ? m0 : glu->src[0] == m1 && glu->src[1] == m0 ? m1 : NULL;
        if (gate == NULL) {
            return 0;
        }
        const struct ggml_tensor * up = gate == m0 ? m1 : m0;
        w[0] = gate->src[0]; sc[0] = gate->src[3]; row0[0] = 0;
        w[1] = up->src[0];   sc[1] = up->src[3];   row0[1] = 0;
        for (int i = node_n + 1; i < i1; ++i) {
            if (cgraph->nodes[i]->view_src == m0 || cgraph->nodes[i]->view_src == m1) {
                return 0;
            }
        }
    } else {
        // the two halves are views of the merged result, and nothing else reads it
        if (m0->ne[0] != 2*n_ff || (m0->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, node_n) != 2) {
            return 0;
        }
        for (int k = 0; k < 2; ++k) {
            const struct ggml_tensor * v = glu->src[k];
            if (v->op != GGML_OP_VIEW || v->view_src != m0 || (v->flags & GGML_TENSOR_FLAG_OUTPUT) || v->ne[0] != n_ff || v->ne[1] != n_ids || v->ne[2] != n_tok ||
                    v->nb[1] != m0->nb[1] || v->nb[2] != m0->nb[2] || (v->view_offs != 0 && v->view_offs != n_ff*sizeof(float))) {
                return 0;
            }
            w[k] = m0->src[0]; sc[k] = m0->src[3]; row0[k] = v->view_offs/sizeof(float);
        }
        for (int i = node_n + 1; i < ig; ++i) {
            if (cgraph->nodes[i] != glu->src[0] && cgraph->nodes[i] != glu->src[1]) {
                return 0;
            }
            if (ggml_node_get_use_count(cgraph, i) != 1) {
                return 0;
            }
        }
    }
    const struct ggml_tensor * x  = m0->src[1];
    const struct ggml_tensor * wd = down->src[0];
    const enum ggml_type vt_x = type_traits_cpu[w[0]->type].vec_dot_type;
    const enum ggml_type vt_d = type_traits_cpu[wd->type].vec_dot_type;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || glu->ne[1] != n_ids || glu->ne[2] != n_tok || x->ne[2] != n_tok || wd->ne[0] != n_ff ||
            (vt_x != GGML_TYPE_F32 && !type_traits_cpu[vt_x].from_float) || (vt_d != GGML_TYPE_F32 && !type_traits_cpu[vt_d].from_float)) {
        return 0;
    }

    const size_t row_x  = GGML_PAD(ggml_row_size(vt_x, x->ne[0]), 64);
    const size_t row_ff = GGML_PAD(n_ff*sizeof(float), 64);
    const size_t row_d  = GGML_PAD(ggml_row_size(vt_d, n_ff), 64);
    if (params->wsize < 64 + n_tok*row_x + n_pairs*(3*row_ff + row_d)) {
        return 0;
    }

    // the experts, in the order in which they appear; the same on every thread
    struct ggml_moe1_group grp[GGML_MOE1_MAX_PAIRS];
    int16_t dead[GGML_MOE1_MAX_PAIRS];
    int n_grp  = 0;
    int n_dead = 0;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_ids; ++s) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + s*ids->nb[0]);
            const int16_t pair = (int16_t) (t*n_ids + s);
            if (e < 0) {
                dead[n_dead++] = pair;
                continue;
            }
            if (e >= wd->ne[2]) {
                return 0; // the ops report it
            }
            int g = 0;
            while (g < n_grp && grp[g].expert != e) {
                ++g;
            }
            if (g == n_grp) {
                grp[n_grp++] = (struct ggml_moe1_group) { e, 0, { 0 } };
            }
            if (grp[g].n == GGML_MOE1_MAX_TOK - 1) {
                return 0; // 8 rows of an expert go to the tiled kernels
            }
            grp[g].pair[grp[g].n++] = pair;
        }
    }

    const int ith = params->ith;
    const int nth = params->nth;
    struct ggml_moe1_state * st = &params->threadpool->moe1[*n_jobs & 1];
    if (ith == 0) {
        memset(&params->threadpool->moe1[(*n_jobs + 1) & 1], 0, sizeof(*st)); // all threads have left the previous job
        if (ggml_cpu_moe_one_pass_mode == 2) {
            GGML_LOG_INFO("moe-one-pass %s %s %s n_tok=%d experts=%d pairs=%d dead=%d merged=%d nth=%d\n", down->name, ggml_type_name(w[0]->type),
                    ggml_type_name(wd->type), (int) n_tok, n_grp, (int) n_pairs - n_dead, n_dead, m1 == NULL, nth);
        }
    }
    ++*n_jobs;

    char * qx = (char *) GGML_PAD((uintptr_t) params->wdata, 64);
    char * ff = qx + n_tok*row_x;          // [pair][gate, up, act]
    char * qd = ff + n_pairs*3*row_ff;     // [pair]

    if (n_grp > 0) {
        // the input rows; every one is read before a down task writes, dst may reuse the memory of x
        for (int t; (t = atomic_fetch_add_explicit(&st->x_claim.v, 1, memory_order_relaxed)) < n_tok; ) {
            const float * src = (const float *) ((const char *) x->data + t*x->nb[2]);
            if (vt_x == GGML_TYPE_F32) {
                memcpy(qx + t*row_x, src, x->ne[0]*sizeof(float));
            } else {
                type_traits_cpu[vt_x].from_float(src, qx + t*row_x, x->ne[0]);
            }
            atomic_fetch_add_explicit(&st->x_done.v, 1, memory_order_release);
        }
        while (atomic_load_explicit(&st->x_done.v, memory_order_acquire) < n_tok) {
            ggml_thread_cpu_relax();
        }

        // gate and up
        const int n_a = (int) MAX(1, MIN((ggml_cpu_moe_one_pass_tasks*nth + n_grp - 1)/n_grp, n_ff/8));
        for (int i; (i = atomic_fetch_add_explicit(&st->a_claim.v, 1, memory_order_relaxed)) < n_a*n_grp; ) {
            const int g = i/n_a;
            const struct ggml_moe1_group * gr = &grp[g];
            const int64_t r0 = n_ff*(i%n_a    )/n_a;
            const int64_t r1 = n_ff*(i%n_a + 1)/n_a;
            const void * cols[GGML_MOE1_MAX_TOK];
            float      * out [GGML_MOE1_MAX_TOK];
            for (int k = 0; k < 2; ++k) {
                for (int c = 0; c < gr->n; ++c) {
                    cols[c] = qx + gr->pair[c]/n_ids*row_x;
                    out [c] = (float *) (ff + (gr->pair[c]*3 + k)*row_ff);
                }
                ggml_moe1_rows(w[k], gr->expert, row0[k] + r0, row0[k] + r1, cols, gr->n, out, row0[k], sc[k]);
            }
            if (atomic_fetch_add_explicit(&st->a_done[g].v, 1, memory_order_acq_rel) == n_a - 1) {
                for (int c = 0; c < gr->n; ++c) {
                    char  * p   = ff + gr->pair[c]*3*row_ff;
                    float * act = (float *) (p + 2*row_ff);
                    switch (glu_op) {
                        case GGML_GLU_OP_SWIGLU: ggml_vec_swiglu_f32     ((int) n_ff, act, (const float *) p, (const float *) (p + row_ff)); break;
                        case GGML_GLU_OP_GEGLU:  ggml_vec_geglu_f32      ((int) n_ff, act, (const float *) p, (const float *) (p + row_ff)); break;
                        case GGML_GLU_OP_REGLU:  ggml_vec_reglu_f32      ((int) n_ff, act, (const float *) p, (const float *) (p + row_ff)); break;
                        default:                 ggml_vec_geglu_quick_f32((int) n_ff, act, (const float *) p, (const float *) (p + row_ff)); break;
                    }
                    if (vt_d != GGML_TYPE_F32) {
                        type_traits_cpu[vt_d].from_float(act, qd + gr->pair[c]*row_d, n_ff);
                    }
                }
                atomic_store_explicit(&st->ready[g].v, 1, memory_order_release);
            }
        }
    }

    // down, then the zeros of the slots without an expert
    const int64_t n_out = wd->ne[1];
    const int n_c = n_grp == 0 ? 0 : (int) MAX(1, MIN((ggml_cpu_moe_one_pass_tasks*nth + n_grp - 1)/n_grp, n_out/16));
    for (int i; (i = atomic_fetch_add_explicit(&st->c_claim.v, 1, memory_order_relaxed)) < n_c*n_grp + n_dead; ) {
        if (i >= n_c*n_grp) {
            const int pair = dead[i - n_c*n_grp];
            memset((char *) down->data + pair%n_ids*down->nb[1] + pair/n_ids*down->nb[2], 0, n_out*sizeof(float));
            continue;
        }
        const int g = i/n_c;
        const struct ggml_moe1_group * gr = &grp[g];
        while (!atomic_load_explicit(&st->ready[g].v, memory_order_acquire)) {
            ggml_thread_cpu_relax();
        }
        const int64_t r0 = n_out*(i%n_c    )/n_c;
        const int64_t r1 = n_out*(i%n_c + 1)/n_c;
        const void * cols[GGML_MOE1_MAX_TOK];
        float      * out [GGML_MOE1_MAX_TOK];
        for (int c = 0; c < gr->n; ++c) {
            const int pair = gr->pair[c];
            cols[c] = vt_d == GGML_TYPE_F32 ? ff + (pair*3 + 2)*row_ff : qd + pair*row_d;
            out [c] = (float *) ((char *) down->data + pair%n_ids*down->nb[1] + pair/n_ids*down->nb[2]);
        }
        ggml_moe1_rows(wd, gr->expert, r0, r1, cols, gr->n, out, 0, down->src[3]);
    }

    return id - node_n;
}

static thread_ret_t ggml_graph_compute_thread(void * data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool    * tp    = state->threadpool;

    const struct ggml_cgraph * cgraph = tp->cgraph;
    const struct ggml_cplan  * cplan  = tp->cplan;

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_set_numa_thread_affinity(state->ith);
#else
    set_numa_thread_affinity(state->ith);
#endif

    struct ggml_compute_params params = {
        /*.ith        =*/ state->ith,
        /*.nth        =*/ atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK,
        /*.wsize      =*/ cplan->work_size,
        /*.wdata      =*/ cplan->work_data,
        /*.threadpool =*/ tp,
        /*.use_ref    =*/ cplan->use_ref,
    };

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    int n_one_pass = 0; // expert jobs of this graph so far, the same on every thread

    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {
            // skip NOPs
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
        // Try fused ops, fall back to normal compute
        int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused == 0 && node->op == GGML_OP_MUL_MAT_ID && ggml_cpu_moe_one_pass_mode != 0) {
            n_fused = ggml_cpu_moe_one_pass(cgraph, node_n, &params, &n_one_pass);
        }
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }

        if (state->ith == 0 && cplan->abort_callback &&
                cplan->abort_callback(cplan->abort_callback_data)) {
            atomic_store_explicit(&tp->abort, node_n + 1, memory_order_relaxed);
            tp->ec    = GGML_STATUS_ABORTED;
        }

        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
    }

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

#if defined(GGML_CPU_SHARED_CORES)
    if (atomic_load_explicit(&state->threadpool->n_graph, memory_order_relaxed) & GGML_CPU_SHARED_FLAG) {
        ggml_barrier_shared(state->threadpool, true);
    } else
#endif
    ggml_barrier(state->threadpool);

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
#endif

    return 0;
}

#ifndef GGML_USE_OPENMP

// check if thread is ready to proceed (exit from polling or sleeping)
// returns true if loops should exit, sets state->pending to indicate new work
static inline bool ggml_graph_compute_thread_ready(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (state->pending || threadpool->stop || threadpool->pause) { return true; }

    // check for new graph/work
    int n_graph   = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed);
    int n_threads = n_graph & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_graph != state->last_graph) {
        state->pending    = (state->ith < n_threads);
        state->last_graph = n_graph;
        return true;
    }

    return false;
}

// sync thread state after polling
static inline void ggml_graph_compute_thread_sync(struct ggml_compute_state * state) {
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&state->threadpool->n_graph, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
    UNUSED(state);
}

static inline bool ggml_graph_compute_poll_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    // This seems to make 0 ... 100 a decent range for polling level across modern processors.
    // Perhaps, we can adjust it dynamically based on load and things.
    const uint64_t n_rounds = 1024UL * 128 * threadpool->poll;

#if defined(GGML_CPU_SHARED_CORES)
    if (ggml_cpu_shared_mode != 0) {
        for (uint64_t i=0; !ggml_graph_compute_thread_ready(state) && i < n_rounds; i++) {
            ggml_thread_cpu_relax();
            if (i % 1024 == 1023 && ggml_cpu_shared_is()) {
                break; // other programs use the cores: sleep
            }
        }
        return state->pending;
    }
#endif

    for (uint64_t i=0; !ggml_graph_compute_thread_ready(state) && i < n_rounds; i++) {
        // No new work. Keep polling.
        ggml_thread_cpu_relax();
    }

    return state->pending;
}

static inline bool ggml_graph_compute_check_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (ggml_graph_compute_poll_for_work(state)) {
        ggml_graph_compute_thread_sync(state);
        return state->pending;
    }

    ggml_mutex_lock_shared(&threadpool->mutex);
    while (!ggml_graph_compute_thread_ready(state)) {
        // No new work. Wait for the signal.
        GGML_PRINT_DEBUG("thread #%d waiting for work (sleeping)\n", state->ith);
        ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
    }
    ggml_mutex_unlock_shared(&threadpool->mutex);

    return state->pending;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool * threadpool = state->threadpool;

    ggml_thread_apply_priority(threadpool->prio);
    if (ggml_thread_cpumask_is_valid(state->cpumask)) {
        ggml_thread_apply_affinity(state->cpumask);
    }

    while (true) {
        // Check if we need to sleep
        while (threadpool->pause) {
            GGML_PRINT_DEBUG("thread #%d inside pause loop\n", state->ith);
            ggml_mutex_lock_shared(&threadpool->mutex);
            if (threadpool->pause) {
                ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
            }
            GGML_PRINT_DEBUG("thread #%d resuming after wait\n", state->ith);
            ggml_mutex_unlock_shared(&threadpool->mutex);
        }

        // This needs to be checked for after the cond_wait
        if (threadpool->stop) break;

        // Check if there is new work
        // The main thread is the only one that can dispatch new work

        ggml_graph_compute_check_for_work(state);
        if (state->pending) {
            state->pending = false;
            ggml_graph_compute_thread(state);
        }
    }

    return (thread_ret_t) 0;
}

static bool ggml_cpu_width_generations = true;

// A parked worker can miss any number of narrower graphs. A single 16-bit
// counter can then reproduce its last (generation, width) and strand the barrier.
// Count each width separately: all workers needed at that width must have
// joined its previous barrier, so even a wrapping increment is distinguishable.
static inline int ggml_threadpool_next_graph(struct ggml_threadpool * tp, int n_threads) {
    const int slot = ggml_cpu_width_generations ? n_threads - 1 : 0;
    const uint32_t generation = ++tp->workers[slot].dispatch_count;
    uint32_t n_graph = (generation << GGML_THREADPOOL_N_THREADS_BITS) | (n_threads & GGML_THREADPOOL_N_THREADS_MASK);
#if defined(GGML_CPU_SHARED_CORES)
    if (tp->sleeps) {
        n_graph |= GGML_CPU_SHARED_FLAG;
    }
#endif
    return (int) n_graph;
}

// Start processing new graph
static void ggml_graph_compute_kickoff(struct ggml_threadpool * threadpool, int n_threads)
{
    // Always take the mutex here because the worker threads are doing hybrid poll/wait

    ggml_mutex_lock(&threadpool->mutex);

    // Update the number of active threads and the graph count
    const int n_graph = ggml_threadpool_next_graph(threadpool, n_threads);

    GGML_PRINT_DEBUG("compute-kickoff: n_threads %d n_graph %d\n", n_threads, n_graph);

    // Indicate the graph is ready to be processed
    // We need the full seq-cst fence here because of the polling threads (used in thread_sync)
    atomic_store_explicit(&threadpool->n_graph, n_graph, memory_order_seq_cst);

    if (threadpool->pause) {
       // Update main thread prio and affinity to match the threadpool settings
       ggml_thread_apply_priority(threadpool->prio);
       if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
           ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
       }

       // resume does cond broadcast
       ggml_threadpool_resume_locked(threadpool);
    } else {
       ggml_cond_broadcast(&threadpool->cond);
    }

    ggml_mutex_unlock(&threadpool->mutex);
}

#endif // GGML_USE_OPENMP

// A caller may create a pool before ggml_cpu_init. Read the switch only
// on the first failure, without adding a lock to successful graph launches.
static struct ggml_threadpool * ggml_threadpool_start_failed(int n_threads, int rc) {
    static int recover = -1;
    ggml_critical_section_start();
    if (recover < 0) {
        const char * env = getenv("GGML_CPU_POOL_RECOVER");
        recover = !env || strcmp(env, "0") != 0;
    }
    ggml_critical_section_end();
    if (!recover) {
        GGML_ABORT("cannot start CPU pool of %d threads (error %d)", n_threads, rc);
    }
    GGML_LOG_ERROR("%s: cannot start CPU pool of %d threads (error %d)\n", __func__, n_threads, rc);
    return NULL;
}

static struct ggml_threadpool * ggml_threadpool_new_impl(
    struct ggml_threadpool_params * tpp,
               struct ggml_cgraph * cgraph,
                struct ggml_cplan * cplan) {

    struct ggml_threadpool * threadpool =
        ggml_aligned_malloc(sizeof(struct ggml_threadpool));
    if (!threadpool) {
        return ggml_threadpool_start_failed(tpp->n_threads, ENOMEM);
    }
    {
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->n_graph          = 0;
        threadpool->n_barrier        = 0;
        threadpool->n_barrier_passed = 0;
        threadpool->n_asleep         = 0;
        threadpool->sleeps           = false;
        threadpool->looks            = false;
        threadpool->current_chunk    = 0;
        threadpool->stop             = false;
        threadpool->pause            = tpp->paused;
        threadpool->abort            = -1;
        threadpool->workers          = NULL;
        threadpool->n_threads        = tpp->n_threads;
        threadpool->poll             = tpp->poll;
        threadpool->prio             = tpp->prio;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

    // Allocate and init workers state
    const size_t workers_size = sizeof(struct ggml_compute_state) * tpp->n_threads;
    struct ggml_compute_state * workers = ggml_aligned_malloc(workers_size);

    if (!workers) {
        ggml_aligned_free(threadpool, sizeof(struct ggml_threadpool));
        return ggml_threadpool_start_failed(tpp->n_threads, ENOMEM);
    }
    memset(workers, 0, workers_size);
    for (int j = 0; j < tpp->n_threads; j++) {
        workers[j].threadpool = threadpool;
        workers[j].ith        = j;
    }

    threadpool->workers = workers;

#ifdef GGML_USE_OPENMP
    int32_t cpumask_iter = 0;

    // Compute CPU masks for each thread
    for (int j = 0; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);
    }
#else // GGML_USE_OPENMP
    ggml_mutex_init(&threadpool->mutex);
    ggml_cond_init(&threadpool->cond);

    // Spin the threads for all workers, and update CPU placements.
    // Place the main thread last (towards the higher numbered CPU cores).

    int32_t cpumask_iter = 0;

    for (int j = 1; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);

        int32_t rc = ggml_thread_create(&workers[j].thrd, NULL, ggml_graph_compute_secondary_thread, &workers[j]);
        if (rc != 0) {
            ggml_threadpool_free_impl(threadpool, j);
            return ggml_threadpool_start_failed(tpp->n_threads, rc);
        }
    }

    ggml_thread_cpumask_next(tpp->cpumask, workers[0].cpumask, tpp->strict_cpu, &cpumask_iter);

    if (!threadpool->pause) {
        // Update main thread prio and affinity at the start, otherwise we'll do it in resume
        ggml_thread_apply_priority(threadpool->prio);
        if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
            ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
        }
    }
#endif // GGML_USE_OPENMP

    return threadpool;
}

struct ggml_threadpool * ggml_threadpool_new(struct ggml_threadpool_params * tpp) {
    return ggml_threadpool_new_impl(tpp, NULL, NULL);
}

enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {
    ggml_cpu_init();

    GGML_ASSERT(cplan);
    GGML_ASSERT(cplan->n_threads > 0);
    GGML_ASSERT(cplan->work_size == 0 || cplan->work_data != NULL);

    int n_threads                               = cplan->n_threads;
    struct ggml_threadpool * threadpool = cplan->threadpool;

    bool disposable_threadpool = false;

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
        disposable_threadpool = true;

        struct ggml_threadpool_params ttp = ggml_threadpool_params_default(n_threads);
        threadpool = ggml_threadpool_new_impl(&ttp, cgraph, cplan);
        if (!threadpool) {
            return GGML_STATUS_FAILED;
        }
    } else {
        // Reset some of the parameters that need resetting
        // No worker threads should be accessing the parameters below at this stage
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->current_chunk    = 0;
        threadpool->abort            = -1;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

    if (ggml_cpu_moe_one_pass_mode != 0) {
        memset(threadpool->moe1, 0, sizeof(threadpool->moe1)); // no worker reads them between graphs
    }

#if defined(GGML_CPU_SHARED_CORES)
    const struct ggml_cpu_shared_run shared = ggml_cpu_shared_begin(cgraph, n_threads);
    threadpool->sleeps = shared.sleeps;
    threadpool->looks  = shared.sleeps && shared.timed;
#endif

#ifdef GGML_USE_OPENMP
    if (n_threads > 1) {
        #pragma omp parallel num_threads(n_threads)
        {
#if defined(GGML_CPU_SHARED_CORES)
            if (shared.timed && !shared.sleeps && omp_get_thread_num() == 0) {
                ggml_cpu_shared_look(threadpool, ggml_cpu_shared_now());
            }
            if (shared.sleeps) {
                // each thread writes the same number, nobody has to wait for the others here
                atomic_store_explicit(&threadpool->n_graph, omp_get_num_threads() | GGML_CPU_SHARED_FLAG, memory_order_relaxed);
            } else
#endif
            #pragma omp single
            {
                // update the number of threads from the actual number of threads that we got from OpenMP
                n_threads = omp_get_num_threads();
                atomic_store_explicit(&threadpool->n_graph, n_threads, memory_order_relaxed);
            }

            // Apply thread CPU mask and priority
            int ith = omp_get_thread_num();

            ggml_thread_apply_priority(threadpool->prio);
            if (ggml_thread_cpumask_is_valid(threadpool->workers[ith].cpumask)) {
                ggml_thread_apply_affinity(threadpool->workers[ith].cpumask);
            }
            ggml_graph_compute_thread(&threadpool->workers[ith]);
        }
    } else {
        atomic_store_explicit(&threadpool->n_graph, 1, memory_order_relaxed);
        ggml_graph_compute_thread(&threadpool->workers[0]);
    }
#else
    if (n_threads > threadpool->n_threads) {
        GGML_LOG_WARN("cplan requested more threads (%d) than available (%d)\n", n_threads, threadpool->n_threads);
        n_threads = threadpool->n_threads;
    }

    if (n_threads == 1) {
        // no worker runs this graph: publish it without waking (or resuming) the pool
        if (threadpool->pause) {
            // what resume would apply to the calling thread
            ggml_thread_apply_priority(threadpool->prio);
            if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
                ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
            }
        }
        const int n_graph = ggml_threadpool_next_graph(threadpool, 1);
        atomic_store_explicit(&threadpool->n_graph, n_graph, memory_order_seq_cst);
    } else {
        ggml_graph_compute_kickoff(threadpool, n_threads);
#if defined(GGML_CPU_SHARED_CORES)
        if (shared.timed && !shared.sleeps) {
            ggml_cpu_shared_look(threadpool, ggml_cpu_shared_now());
        }
#endif
    }

    // This is a work thread too
    ggml_graph_compute_thread(&threadpool->workers[0]);
#endif

#if defined(GGML_CPU_SHARED_CORES)
    ggml_cpu_shared_end(&shared);
#endif

    // don't leave affinity set on the main thread
    clear_numa_thread_affinity();

    enum ggml_status ret = threadpool->ec;

    if (disposable_threadpool) {
        ggml_threadpool_free(threadpool);
    }

    return ret;
}

enum ggml_status ggml_graph_compute_with_ctx(struct ggml_context * ctx, struct ggml_cgraph * cgraph, int n_threads) {
    struct ggml_cplan cplan = ggml_graph_plan(cgraph, n_threads, NULL);

    cplan.work_data = (uint8_t *)ggml_new_buffer(ctx, cplan.work_size);

    return ggml_graph_compute(cgraph, &cplan);
}

void ggml_cpu_fp32_to_fp32(const float * x, float * y, int64_t n) {
    memcpy(y, x, n * sizeof(float));
}

void ggml_cpu_fp32_to_fp16(const float * x, ggml_fp16_t * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m512 x_vec = _mm512_loadu_ps(x + i);
        __m256i y_vec = _mm512_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256((__m256i *)(y + i), y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(x + i);
        __m128i y_vec = _mm256_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(y + i), y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128 x_vec = _mm_loadu_ps(x + i);
        __m128i y_vec = _mm_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64((__m128i *)(y + i), y_vec);
    }
#elif defined(__riscv_zvfh)
    for (int vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t vx = __riscv_vle32_v_f32m2(&x[i], vl);
        vfloat16m1_t vy = __riscv_vfncvt_f_f_w_f16m1(vx, vl);
        __riscv_vse16_v_f16m1((ggml_riscv_f16_t *)&y[i], vy, vl);
    }
#elif defined(__VXE__) || defined(__VXE2__)
    for (; i + 7 < n; i += 8) {
        const uint32x4_t v_yl = __lzs_f32cx4_to_f16(vec_xl(0, x + i + 0));
        const uint32x4_t v_yh = __lzs_f32cx4_to_f16(vec_xl(0, x + i + 4));
        vec_xst(vec_pack(v_yl, v_yh), 0, (uint16_t *)(y + i));
    }
#endif
    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP32_TO_FP16(x[i]);
    }
}

void ggml_cpu_fp16_to_fp32(const ggml_fp16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m256i x_vec = _mm256_loadu_si256((const __m256i *)(x + i));
        __m512 y_vec = _mm512_cvtph_ps(x_vec);
        _mm512_storeu_ps(y + i, y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m128i x_vec = _mm_loadu_si128((const __m128i *)(x + i));
        __m256 y_vec = _mm256_cvtph_ps(x_vec);
        _mm256_storeu_ps(y + i, y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128i x_vec = _mm_loadl_epi64((const __m128i *)(x + i));
        __m128 y_vec = _mm_cvtph_ps(x_vec);
        _mm_storeu_ps(y + i, y_vec);
    }

#elif defined(__riscv_v) && defined(__riscv_zvfhmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const ggml_riscv_f16_t*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vfloat16m2_t ax1 = __riscv_vle16_v_f16m2((const ggml_riscv_f16_t*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvt_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const ggml_riscv_f16_t*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }

#endif

    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP16_TO_FP32(x[i]);
    }
}

void ggml_cpu_fp32_to_bf16(const float * x, ggml_bf16_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = GGML_FP32_TO_BF16(x[i]);
    }
}

void ggml_cpu_fp32_to_i32(const float * x, int32_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = x[i];
    }
}

void ggml_cpu_bf16_to_fp32(const ggml_bf16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__AVX2__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i,
                        _mm512_castsi512_ps(
                            _mm512_slli_epi32(
                                _mm512_cvtepu16_epi32(
                                    _mm256_loadu_si256(
                                        (const __m256i *)(x + i))),
                                16)));
    }
#endif
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i,
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(
                                _mm256_cvtepu16_epi32(
                                    _mm_loadu_si128(
                                        (const __m128i *)(x + i))),
                                16)));
    }
#elif defined(__riscv_v) && defined(__riscv_zvfbfmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vbfloat16m2_t ax1 = __riscv_vle16_v_bf16m2((const __bf16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }
#endif
    for (; i < n; i++) {
        y[i] = GGML_BF16_TO_FP32(x[i]);
    }
}

int ggml_cpu_has_avx(void) {
#if defined(__AVX__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx_vnni(void) {
#if defined(__AVXVNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx2(void) {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512(void) {
#if defined(__AVX512F__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vbmi(void) {
#if defined(__AVX512VBMI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vnni(void) {
#if defined(__AVX512VNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_bf16(void) {
#if defined(__AVX512BF16__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_amx_int8(void) {
#if defined(__AMX_INT8__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_bmi2(void) {
#if defined(__BMI2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fma(void) {
#if defined(__FMA__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_arm_fma(void) {
#if defined(__ARM_FEATURE_FMA)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_riscv_v(void) {
#if defined(__riscv_v)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_rvv_vlen(void) {
#if defined(__riscv) && defined(__riscv_v)
    return ggml_riscv_arch_features.rvv_vlen;
#else
    return 0;
#endif
}

int ggml_cpu_has_f16c(void) {
#if defined(__F16C__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fp16_va(void) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_wasm_simd(void) {
#if defined(__wasm_simd128__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_llamafile(void) {
#if defined(GGML_USE_LLAMAFILE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sse3(void) {
#if defined(__SSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_ssse3(void) {
#if defined(__SSSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vsx(void) {
#if defined(__POWER9_VECTOR__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vxe(void) {
#if defined(__VXE__) || defined(__VXE2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_neon(void) {
#if defined(__ARM_ARCH) && defined(__ARM_NEON)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_dotprod(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_DOTPROD)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sve(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_matmul_int8(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_MATMUL_INT8)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_sve_cnt(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return ggml_arm_arch_features.sve_cnt;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme2(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME2)
    return 1;
#else
    return 0;
#endif
}

void ggml_cpu_init(void) {
    // needed to initialize ggml_time
    {
        struct ggml_init_params params = { 0, NULL, false };
        struct ggml_context * ctx = ggml_init(params);
        ggml_free(ctx);
    }

    ggml_critical_section_start();

    static bool is_first_call = true;

    if (is_first_call) {
#if defined(__AVX2__) || defined(__ARM_NEON)
        // Publish the dot options under the CPU init lock, before graph workers start.
        // With eager reads disabled, cache on first use per worker instead.
        const char * dot_init = getenv("GGML_CPU_DOT_INIT");
        if (!dot_init || strcmp(dot_init, "0") != 0) {
            ggml_cpu_fp4_rows4_state = ggml_cpu_fp4_rows4_config();
#if defined(__AVX2__)
            ggml_cpu_init_iq2_s_gather();
#endif
        }
#endif
#if defined(__AVX2__)
        ggml_cpu_init_vec_dot_rows();
#endif
        {
            const char * env = getenv("GGML_CPU_MMID_LOCAL");
            if (env && !getenv("GGML_CPU_TILED_MM_FORCE")) {
                ggml_cpu_mmid_local_trace = strcmp(env, "trace") == 0;
                ggml_cpu_mmid_local = ggml_cpu_mmid_local_trace || strcmp(env, "1") == 0;
            }
        }

        // initialize GELU, Quick GELU, SILU and EXP F32 tables
        {
            const uint64_t t_start = ggml_time_us(); UNUSED(t_start);

            for (int i = 0; i < (1 << 16); ++i) {
                union {
                    uint16_t u16;
                    ggml_fp16_t fp16;
                } u = {i};
                float f = GGML_COMPUTE_FP16_TO_FP32(u.fp16);
                ggml_table_f32_f16[i] = f;
                ggml_table_gelu_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_f32(f));
                ggml_table_gelu_quick_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_quick_f32(f));
            }

            // initialize E8M0 half table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_e8m0_half[i] = GGML_E8M0_TO_FP32_HALF(i);
            }

            // initialize UE4M3 table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_ue4m3[i] = ggml_ue4m3_to_fp32(i);
                ggml_table_f32_f8_e4m3[i] = ggml_f8_e4m3_to_fp32(i);
            }

            const uint64_t t_end = ggml_time_us(); UNUSED(t_end);

            GGML_PRINT_DEBUG("%s: GELU, Quick GELU, SILU and EXP tables initialized in %f ms\n", __func__, (t_end - t_start)/1000.0);

#ifdef GGML_USE_OPENMP
            //if (!getenv("OMP_WAIT_POLICY")) {
            //    // set the wait policy to active, so that OpenMP threads don't sleep
            //    setenv("OMP_WAIT_POLICY", "active", 0)
            //}

            if (!getenv("KMP_BLOCKTIME")) {
                // set the time to wait before sleeping a thread
                // this is less aggressive than setting the wait policy to active, but should achieve similar results in most cases
#ifdef _WIN32
                _putenv_s("KMP_BLOCKTIME", "200"); // 200ms
#else
                setenv("KMP_BLOCKTIME", "200", 0); // 200ms
#endif
            }
#endif
        }

#if defined(__ARM_ARCH)
        ggml_init_arm_arch_features();
#endif

#if defined(__riscv)
        ggml_init_riscv_arch_features();
#endif

#ifndef GGML_USE_OPENMP
        {
            const char * env = getenv("GGML_CPU_WIDTH_GENERATIONS");
            ggml_cpu_width_generations = !env || strcmp(env, "0") != 0;
        }
#endif
#if defined(GGML_CPU_SHARED_CORES)
        ggml_cpu_shared_init();
#endif
        {
            const char * env = getenv("GGML_CPU_DISABLE_FUSION");
            ggml_cpu_disable_fusion = (env != NULL && atoi(env) == 1);
        }
        {
            const char * env = getenv("GGML_CPU_MOE_ONE_PASS");
            ggml_cpu_moe_one_pass_mode = env == NULL ? 0 : strcmp(env, "trace") == 0 ? 2 : atoi(env) != 0;
            env = getenv("GGML_CPU_MOE_ONE_PASS_PF");
            ggml_cpu_moe_one_pass_pf = env != NULL ? MAX(0, MIN(64, atoi(env))) : 0;
            env = getenv("GGML_CPU_MOE_ONE_PASS_TASKS");
            ggml_cpu_moe_one_pass_tasks = env != NULL ? MAX(1, MIN(16, atoi(env))) : 3;
        }
        {
            const char * env = getenv("GGML_CPU_MMID_MULTI");
            ggml_cpu_mmid_multi = env == NULL || atoi(env) != 0;
            env = getenv("GGML_CPU_DOT_ROWS");
            ggml_cpu_dot_rows = env == NULL || atoi(env) != 0;
            env = getenv("GGML_CPU_SRC1_F16");
            if (env != NULL && *env != '\0') {
                ggml_cpu_src1_f16_max_ncols = atoi(env) != 0 ? INT64_MAX : 0;
            }
        }

        {
            const char * env = getenv("GGML_CPU_MMID_LOCAL_WIDE");
            if (env != NULL && getenv("GGML_CPU_TILED_MM_FORCE") == NULL) {
                if (strcmp(env, "trace") == 0) {
                    ggml_cpu_mmid_local_wide = 2;
                } else if (strcmp(env, "1") == 0) {
                    ggml_cpu_mmid_local_wide = 1;
                }
            }
        }

        is_first_call = false;
    }

    ggml_critical_section_end();
}
