# SPDX-License-Identifier: AGPL-3.0-only AND MIT
# Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
find_package(Threads REQUIRED)

llama_add_compile_flags()

# llama_decode and llama_batch_init are marked as deprecated (ggml-org #32306): a warning, not an error with LLAMA_FATAL_WARNINGS=ON
if (NOT MSVC)
    add_compile_options(-Wno-error=deprecated-declarations)
endif()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# a draft context in the compute buffers of its target
llama_build_and_test(test-share-compute.cpp)
llama_build(test-cpu-shared-cores.cpp)
llama_test(test-cpu-shared-cores NAME test-cpu-shared-cores-0 ARGS 0)
llama_test(test-cpu-shared-cores NAME test-cpu-shared-cores-1 ARGS 1)
llama_test(test-cpu-shared-cores NAME test-cpu-shared-cores-2 ARGS 2)
llama_build_and_test(test-state-alloc.cpp)
llama_build_and_test(test-meta-one-device.cpp)
llama_test(test-state-alloc NAME test-state-alloc-hidden ARGS hidden)
llama_test(test-state-alloc NAME test-state-alloc-stall ARGS stall)
llama_test(test-state-alloc NAME test-state-alloc-stall-all ARGS stall-all)
llama_test(test-state-alloc NAME test-state-alloc-stall-old ARGS stall-old)
llama_test(test-state-alloc NAME test-state-alloc-node ARGS node)
llama_test(test-state-alloc NAME test-state-alloc-gone ARGS gone)
llama_test(test-state-alloc NAME test-state-alloc-rest ARGS rest)
llama_test(test-state-alloc NAME test-state-alloc-unasked ARGS unasked)
llama_test(test-state-alloc NAME test-state-alloc-files ARGS files)

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)
llama_build(test-kv-lend.cpp)
# KV lending and shared compute buffers exclude each other
llama_build_and_test(test-kv-lend-share.cpp)
llama_build_and_test(test-embd-host.cpp)

# the weight scale of an NVFP4 token embedding (token_embd.scale)
llama_build_and_test(test-nvfp4-token-embd.cpp)

# an RPC server that is gone when the client ends
llama_build_and_test(test-rpc-lost-server.cpp)

# KV lending keeps the host experts page-locked while it makes the MoE cache again (on the mock GPU of test-moe-cache-loop-logits)
# the mock GPU calls the CPU backend directly: not buildable with dynamic loading
if (GGML_CPU AND NOT GGML_BACKEND_DL AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/test-moe-cache-loop-logits.cpp)
    llama_build_and_test(test-kv-lend-locks.cpp)
    # a KV growth that keeps the MoE cache (LLAMA_KV_LEND_KEEP)
    llama_build_and_test(test-kv-lend-keep.cpp)
    # its own process, because LLAMA_MOE_PROMPT_LEND is read once
    llama_test(test-kv-lend-keep NAME test-kv-lend-keep-idle)
    set_tests_properties(test-kv-lend-keep-idle PROPERTIES ENVIRONMENT "LLAMA_TEST_ONLY=idle")
    # its own process, because LLAMA_LOGITS_TOPK is read once: logits rows on the device when a growth frees the compute buffers
    llama_test(test-kv-lend-keep NAME test-kv-lend-keep-logits)
    set_tests_properties(test-kv-lend-keep-logits PROPERTIES ENVIRONMENT "LLAMA_TEST_ONLY=logits")
    # its own process: compute buffers that a lent KV keeps free in steps (LLAMA_KV_LEND_COMPUTE_STEPS)
    llama_test(test-kv-lend-keep NAME test-kv-lend-keep-compute)
    set_tests_properties(test-kv-lend-keep-compute PROPERTIES ENVIRONMENT "LLAMA_TEST_ONLY=compute")
    # the graphs of small ubatches with the MoE cache: kept, and with LLAMA_GRAPH_SMALL_CACHE_MOE=0 (read once) built each time
    llama_test(test-kv-lend-keep NAME test-moe-cache-kept-graphs)
    set_tests_properties(test-moe-cache-kept-graphs PROPERTIES ENVIRONMENT "LLAMA_TEST_ONLY=kept;LLAMA_GRAPH_SMALL_CACHE_MOE=1")
    llama_test(test-kv-lend-keep NAME test-moe-cache-kept-graphs-off)
    set_tests_properties(test-moe-cache-kept-graphs-off PROPERTIES ENVIRONMENT "LLAMA_TEST_ONLY=kept;LLAMA_GRAPH_SMALL_CACHE_MOE=0")
endif()

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

llama_build_and_test(test-fa-wmma512.cpp LABEL behavior)
target_include_directories(test-fa-wmma512 PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)

llama_build_and_test(test-hc-prompt-gate.cpp LABEL main)
llama_build_and_test(test-hc-upmix-tile.cpp LABEL main)

llama_build_and_test(test-fit-loop.cpp  LABEL behavior)

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    llama_build_and_test(test-grammar-radix.cpp LABEL behavior LINK llama ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf)
    set_tests_properties(test-grammar-radix PROPERTIES ENVIRONMENT "LLAMA_GRAMMAR_INDEX=1;LLAMA_GRAMMAR_PAIR=0")
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-grammar-slices.cpp LABEL behavior LINK llama ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf)
    set_tests_properties(test-grammar-slices PROPERTIES ENVIRONMENT "LLAMA_GRAMMAR_SLICES=1")
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama  ARGS ${PROJECT_SOURCE_DIR}/tests/pre-tokenizer)
    llama_build_and_test(test-sampler-draw-bsum.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-pair.cpp LABEL behavior LINK llama ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf)
    set_tests_properties(test-grammar-pair PROPERTIES ENVIRONMENT "LLAMA_GRAMMAR_PAIR=1")
    llama_build_and_test(test-sampling.cpp  LABEL behavior)
    llama_build_and_test(test-penalty-scan.cpp  LABEL behavior)
    llama_build_and_test(test-server-argmax-reattach.cpp  LABEL behavior)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
    set_tests_properties(test-reasoning-budget PROPERTIES ENVIRONMENT "LLAMA_REASONING_BUDGET_UTF8=1")
    llama_build_and_test(test-grammar-state.cpp LABEL behavior LINK llama ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf)
    set_tests_properties(test-grammar-state PROPERTIES ENVIRONMENT "LLAMA_GRAMMAR_STATE_MASK=1")
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-piece.cpp LABEL behavior LINK llama ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf)
    llama_test(test-grammar-piece NAME test-grammar-piece-off LABEL behavior ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf)
    set_tests_properties(test-grammar-piece-off PROPERTIES ENVIRONMENT "LLAMA_GRAMMAR_PIECE_FILTER=0")
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-ascii.cpp LABEL behavior LINK llama ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf)
    set_tests_properties(test-grammar-ascii PROPERTIES ENVIRONMENT "LLAMA_GRAMMAR_ASCII_MASK=1")
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-ubatch-stride.cpp LABEL behavior LINK llama)
    llama_build_and_test(test-ubatch-cut.cpp   LABEL behavior  LINK llama)
    llama_build_and_test(test-ubatch-cut-balance.cpp LABEL behavior LINK llama)
    llama_build_and_test(test-kv-row-pack.cpp  LABEL behavior)
    llama_build_and_test(test-mmap-populate-budget.cpp LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    llama_build_and_test(test-moe-down-plan.cpp LABEL behavior LINK ggml)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-kv-swa-prepare-holes.cpp LABEL behavior)
    target_include_directories(test-kv-swa-prepare-holes PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-kv-draft-window.cpp LABEL behavior)
    target_include_directories(test-kv-draft-window PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-grammar-tiles.cpp  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    llama_build_and_test(test-server-step-plan.cpp  LABEL behavior)
    llama_build_and_test(test-server-prompt-cache.cpp  LABEL behavior)
    target_include_directories(test-server-prompt-cache PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-prompt-cache PRIVATE server-context)
    llama_build_and_test(test-server-host-ram.cpp  LABEL behavior)
    target_include_directories(test-server-host-ram PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-host-ram PRIVATE server-context)
    llama_test(test-server-host-ram NAME test-server-host-ram-off LABEL behavior ARGS off)
    llama_test(test-server-host-ram NAME test-server-host-ram-drive LABEL behavior ARGS drive)
    llama_test(test-server-host-ram NAME test-server-host-ram-rocm LABEL behavior ARGS rocm)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)
    llama_build_and_test(test-hip-mmq-fill.cpp LABEL behavior LINK ggml)
    target_include_directories(test-hip-mmq-fill PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    llama_build_and_test(test-fa-pos-mask-rows.cpp LABEL behavior)
    target_include_directories(test-fa-pos-mask-rows PRIVATE ${PROJECT_SOURCE_DIR}/src)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

endif()

llama_build(test-llama-archs.cpp)
llama_build(test-kv-window.cpp)
if (NOT WIN32) # internal symbols of the library
    llama_build_and_test(test-kv-window-shrink.cpp)
endif()
if (NOT WIN32) # fork
    llama_build_and_test(test-ngram-seeded.cpp)
    llama_build_and_test(test-dflash2-tree-rows.cpp)
    llama_test(test-dflash2-tree-rows NAME test-dflash2-tree-rows-12 ARGS 12) # a tree smaller than the block
endif()
llama_build_and_test(test-q4u.cpp)
llama_build(test-tree.cpp)
llama_build(test-tree-sampling.cpp)
llama_build(test-tree-real.cpp)
llama_build(test-tree-indep.cpp)
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

llama_test(test-llama-archs NAME test-swa-batch LABEL "main behavior" ARGS -a "^(gemma2|gemma3|gemma4|gpt-oss|cohere2|inkling2)$" -s 1 --swa-batch)

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# which samplers remember the token they drew themselves (LLAMA_SPEC_STATEFUL_MATCH), and a copy keeps the state of every sampler
llama_build_and_test(test-sampler-draw-history.cpp ARGS "${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf")

# rejection verify across checkpoint restores (LLAMA_SPEC_REJECT_RNG_CARRY): the emitted tokens follow the target
llama_build_and_test(test-spec-reject-rng-carry.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-spec-reject-rng-carry PROPERTIES FIXTURES_REQUIRED speculative-model)

# a state saved or loaded while a seq_cp between separate caches is still pending: plain, sliding window, hybrid and recurrent memory
set(STATE_SEQ_CP_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-state-seq-cp")
file(MAKE_DIRECTORY "${STATE_SEQ_CP_MODEL_DIR}")
llama_test(test-llama-archs NAME test-generate-state-seq-cp-models LABEL main
    ARGS -a "^(llama|gemma3|mamba|qwen35|qwen4exp)$" -s 1 -o "${STATE_SEQ_CP_MODEL_DIR}")
set_tests_properties(test-generate-state-seq-cp-models PROPERTIES FIXTURES_SETUP state-seq-cp-models)
llama_build_and_test(test-state-seq-cp.cpp LINK llama ARGS "${STATE_SEQ_CP_MODEL_DIR}")
set_tests_properties(test-state-seq-cp PROPERTIES FIXTURES_REQUIRED state-seq-cp-models)

# LLAMA_QSA_ALLFIT_MAX_TOKENS: the largest step that takes the all-fit graph of qwen4exp
llama_build(test-qsa-allfit-limit.cpp LINK llama ggml)
foreach(ALLFIT_MAX "" 0 32 64)
    llama_test(test-qsa-allfit-limit NAME "test-qsa-allfit-limit-${ALLFIT_MAX}" ARGS "${STATE_SEQ_CP_MODEL_DIR}")
    set_tests_properties("test-qsa-allfit-limit-${ALLFIT_MAX}" PROPERTIES FIXTURES_REQUIRED state-seq-cp-models ENVIRONMENT "LLAMA_QSA_ALLFIT_MAX_TOKENS=${ALLFIT_MAX}")
endforeach()
if (UNIX AND NOT APPLE AND BUILD_SHARED_LIBS)
    # a failed state size query in the server: the test replaces the function of the shared library with its own
    llama_build_and_test(test-server-state-size-zero.cpp ARGS "${STATE_SEQ_CP_MODEL_DIR}")
    target_include_directories(test-server-state-size-zero PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-state-size-zero PRIVATE server-context ${CMAKE_DL_LIBS})
    set_tests_properties(test-server-state-size-zero PROPERTIES FIXTURES_REQUIRED state-seq-cp-models)
endif()

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# DFlash2 with --spec-draft-adaptive: chats of one batch draft different lengths
llama_build_and_test(test-dflash2-batch-lengths.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-dflash2-batch-lengths PROPERTIES FIXTURES_REQUIRED speculative-model)

# lookup extension after a model draft (LLAMA_SPEC_EXTEND): the lookup and the row policy, off and on
llama_build_and_test(test-dflash-prompt-tail.cpp LABEL behavior)
llama_build_and_test(test-speculative-extend.cpp LABEL behavior)
llama_test(test-speculative-extend NAME test-speculative-extend-on ARGS on)
set_tests_properties(test-speculative-extend-on PROPERTIES ENVIRONMENT "LLAMA_SPEC_EXTEND=16")

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # the host output buffers of backend samplers: rows only for what a graph returns, no growth at the first draft
    # (internal functions, not exported with LLAMA_API on Windows)
    llama_build_and_test(test-output-reserve.cpp LABEL behavior ARGS "${SPEC_TARGET_DIR}/llama-dense.gguf")
    set_tests_properties(test-output-reserve PROPERTIES FIXTURES_REQUIRED speculative-model)
    llama_test(test-output-reserve NAME test-output-reserve-off ARGS "${SPEC_TARGET_DIR}/llama-dense.gguf" off)
    set_tests_properties(test-output-reserve-off PROPERTIES FIXTURES_REQUIRED speculative-model
        ENVIRONMENT "LLAMA_OUTPUT_LAZY=0;LLAMA_OUTPUT_RESERVE_SEQ=0")
endif()

# the greedy argmax of common_sampler_sample selects what the sampler chain selects, also with its kill switches set
llama_build_and_test(test-sampling-greedy-argmax.cpp ARGS "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-sampling-greedy-argmax PROPERTIES FIXTURES_REQUIRED speculative-model)
foreach(GA_ENV "LLAMA_SAMPLE_GREEDY_FAST=0" "LLAMA_SAMPLE_GREEDY_PENALTY=0")
    string(REGEX REPLACE "^LLAMA_SAMPLE_([A-Z_]+)=([0-9])$" "\\1_\\2" GA_SUFFIX "${GA_ENV}")
    string(TOLOWER "${GA_SUFFIX}" GA_SUFFIX)
    llama_test(test-sampling-greedy-argmax NAME test-sampling-greedy-argmax-${GA_SUFFIX} ARGS "${SPEC_TARGET_DIR}/llama-dense.gguf")
    set_tests_properties(test-sampling-greedy-argmax-${GA_SUFFIX} PROPERTIES FIXTURES_REQUIRED speculative-model ENVIRONMENT "${GA_ENV}")
endforeach()

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

# the same with kept plans: they are off by default, and each state operation must give the same result with them
llama_test(
    test-llama-context
    NAME test-llama-context-alloc-plans
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}" --test "swa_window_rows|rf|clear|rollback_beside"
)
set_tests_properties(test-llama-context-alloc-plans PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1;GGML_ALLOC_PLANS=1;GGML_ALLOC_PLANS_COMPACT=64"
)

llama_build(test-fusion.cpp)

# resident KV window equivalence, needs a CUDA device and a model: test-kv-resident MODEL.gguf [f16|q8_0|q4_0]
llama_build(test-kv-resident.cpp LINK llama)

# LLAMA_KV_RESIDENT_DSA: when the rows are gathered, and gathered attention against masked attention (CPU)
llama_build_and_test(test-kv-resident-dsa.cpp LINK llama)
target_include_directories(test-kv-resident-dsa PRIVATE ${PROJECT_SOURCE_DIR}/src)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_build_and_test(test-draft-head-budget.cpp  LABEL behavior) # header-only decision of the MTP draft head copy
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-conversion-nvfp4-mixed
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_nvfp4_mixed.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-fit-fine.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-fit-host-budget.cpp  LABEL behavior)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(test-fit-uma.cpp)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

# [TAG_PREEMPT] the occupancy the server's preemption planner reads: shared cells counted once, and the cells only given sequences hold
llama_build_and_test(test-memory-cells-used.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-memory-cells-used PROPERTIES FIXTURES_REQUIRED test-download-model)

# [TAG_PREEMPT] a park frees the sequence's cells, another sequence may use them, and the restore continues bit for bit
llama_build_and_test(test-memory-park.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-memory-park PROPERTIES FIXTURES_REQUIRED test-download-model)

# [TAG_PREEMPT_DSV4_POOL] park / refused restore / byte-exact restore on the unified DeepSeek V4 row pools; needs a model made by
# test-llama-archs -a deepseek41 (or deepseek4); run as is and with LLAMA_DSV4_PREEMPT_POOL=0
llama_build(test-dsv4-preempt-pool.cpp)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-mlock-budget.cpp  LABEL behavior)
llama_build_and_test(test-quantize-target.cpp  LABEL quantize  LINK llama)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
    # GGML_METAL_MM_F16_ACT predicate (host only, no device needed)
    llama_build_and_test(test-metal-f16-act.cpp  LABEL "main"  LINK ggml ggml-metal)
    target_include_directories(test-metal-f16-act PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

set(LLAMA_TEST_NAME test-backend-ops)
llama_build(test-backend-ops/main.cpp
            test-backend-ops/common.cpp
            test-backend-ops/gemm.cpp
            test-backend-ops/conv.cpp
            test-backend-ops/attention.cpp
            test-backend-ops/recurrent.cpp
            test-backend-ops/fusion.cpp
            test-backend-ops/other.cpp
            test-backend-ops/example.cpp
            LINK ggml Threads::Threads)
# every test case must be registered from the file of its group
llama_test(test-backend-ops NAME test-backend-ops-groups ARGS --check-groups)
unset(LLAMA_TEST_NAME)
llama_build(test-backend-allreduce.cpp LINK ggml)
llama_build_and_test(test-moe-scale-reduce.cpp LABEL "main behavior" LINK ggml)

# needs a qwen4exp model and a device, see tests/test-qsa-view-device.cpp
llama_build(test-qsa-view-device.cpp LINK llama ggml)

# needs a qwen4exp model, see tests/test-qsa-compact-indexer.sh
llama_build(test-qsa-compact-indexer.cpp)

# needs a discrete AMD card with Vulkan under Linux and fills it, see tests/test-vk-free-wait.cpp
llama_build(test-vk-free-wait.cpp LINK ggml)

# GGML_CUDA_POOL_CROSS_FLUSH bookkeeping (ggml/src/ggml-cuda/pool-peers.h), header only, no GPU needed
llama_build_and_test(test-cuda-pool-peers.cpp LABEL "main behavior" LINK Threads::Threads)
target_include_directories(test-cuda-pool-peers PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)

# MoE cache internal ops and compute buffer borrowing
llama_build_and_test(test-moe-cache-ops.cpp)
llama_build_and_test(test-moe-expert-block.cpp)
# small kernels of a Qwen4 step on RDNA3 / RDNA4 (GGML_HIP_STEP_FUSE), prints hashes to compare
llama_build(test-hip-step.cpp LINK ggml)
llama_build(test-hip-mul-mat.cpp LINK ggml)
llama_build_and_test(test-staged-copy.cpp LINK ggml)
llama_build_and_test(test-hc-up-layout.cpp LINK ggml)
llama_test(test-staged-copy NAME test-staged-copy-on)
set_property(TEST test-staged-copy-on PROPERTY ENVIRONMENT "GGML_HIP_STAGED_COPY=1;GGML_CUDA_STAGED_COPY=1")
llama_build_and_test(test-pcie-link.cpp)
llama_build_and_test(test-moe-cache-loop-share.cpp)
llama_build_and_test(test-lm-loop-groups.cpp)
llama_build_and_test(test-moe-cache-loop-logits.cpp)
llama_build_and_test(test-moe-prompt-by-member.cpp)
llama_build_and_test(test-lm-few-rows.cpp)
llama_test(test-lm-few-rows NAME test-lm-few-rows-split ARGS split)
llama_build_and_test(test-moe-prompt-chain.cpp)
llama_build_and_test(test-moe-experts-at.cpp)
llama_build_and_test(test-moe-prompt-layer.cpp)
llama_build_and_test(test-moe-prompt-moved.cpp)
# these four write files of the same names into the same folder, so two of them must not run at once
set_tests_properties(test-moe-prompt-chain test-moe-experts-at test-moe-prompt-layer test-moe-prompt-moved PROPERTIES RESOURCE_LOCK test-moe-prompt-chain-files)
if (NOT WIN32)
    llama_build_and_test(test-moe-prompt-mapped.cpp)
endif()
llama_build_and_test(test-prompt-pace.cpp)
llama_build_and_test(test-cuda-experts-at.cpp LABEL "main behavior" LINK ggml) # does nothing without a CUDA device
llama_build_and_test(test-cuda-hc-upmix.cpp LABEL "main behavior" LINK ggml) # does nothing without a CUDA device
llama_build_and_test(test-cuda-q8-pipe-tma.cpp LABEL "main behavior" LINK ggml) # does nothing without a CUDA device
llama_test(test-moe-cache-loop-logits NAME test-moe-cache-loop-copy)
set_tests_properties(test-moe-cache-loop-copy PROPERTIES ENVIRONMENT "LLAMA_MOE_CACHE_LOOP_COPY=1")
llama_test(test-moe-cache-loop-logits NAME test-moe-cache-loop-no-copy)
set_tests_properties(test-moe-cache-loop-no-copy PROPERTIES ENVIRONMENT "LLAMA_MOE_CACHE_LOOP_COPY=0")
llama_test(test-moe-cache-loop-logits NAME test-moe-cache-loop-stage)
set_tests_properties(test-moe-cache-loop-stage PROPERTIES ENVIRONMENT "LLAMA_MOE_CACHE_LOOP_COPY=1;LLAMA_MOE_PROMPT_STAGE_LOOP=1")
llama_build_and_test(test-moe-cache-dev-share.cpp)
llama_build_and_test(test-cpu-expert-pool.cpp LINK ggml)
if (NOT GGML_BACKEND_DL AND GGML_CPU) # test-moe-host-pool calls the CPU backend directly: not buildable with dynamic loading
llama_build_and_test(test-moe-host-pool.cpp LINK ggml)
target_include_directories(test-moe-host-pool PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
endif()
llama_build_and_test(test-moe-prompt-cpu.cpp)

llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-cpu-limit.cpp LABEL "main behavior")
llama_build_and_test(test-cpu-new-threads.cpp LABEL "main behavior" LINK ggml)
llama_build_and_test(test-cpu-hybrid-cores.cpp LABEL "main behavior")
llama_build_and_test(test-swa-rows-default.cpp LABEL "main behavior")
llama_build_and_test(test-cuda-keepalive-policy.cpp LABEL behavior LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)
llama_build_and_test(test-router-topk-alloc.cpp LINK ggml)
llama_build_and_test(test-convert-scratch-alloc.cpp LINK ggml)
llama_build_and_test(test-fattn-sum.cpp LINK ggml)
llama_build_and_test(test-fattn-skip.cpp LABEL "main behavior" LINK ggml) # host part of GGML_HIP_FA_STEP_SKIP
target_include_directories(test-fattn-skip PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(test-qsa-bit-mask.cpp LINK ggml)
llama_build_and_test(test-qsa-step.cpp LINK ggml)
llama_build_and_test(test-nemochonk-step.cpp LINK ggml)
llama_build_and_test(test-top-k-order.cpp LINK ggml)
llama_build_and_test(test-qsa-groups.cpp LINK ggml)
if (NOT WIN32) # internal symbols of the library, setenv
    llama_build_and_test(test-rows-ahead.cpp)
endif()
if (CMAKE_SYSTEM_NAME STREQUAL "Linux") # replaces pthread_create
    llama_build_and_test(test-helper-threads.cpp)
    target_link_libraries(test-helper-threads PRIVATE ${CMAKE_DL_LIBS})
endif()

llama_build_and_test(test-flash-attn-bias.cpp LINK ggml)
llama_build_and_test(test-flash-attn-generic-hash.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-cpu-fa-decode-rows.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-cpu-fa-v4.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
if (NOT GGML_BACKEND_DL AND GGML_CPU) # test-draft-head-view calls the CPU backend directly: not buildable with dynamic loading
    llama_build_and_test(test-draft-head-view.cpp  LABEL "main" LINK ggml)
endif() # test-draft-head-view
llama_build_and_test(test-draft-head-extra.cpp LABEL "main") # test-draft-head-extra: host-only slot bookkeeping
# needs a k-pool model, see tests/test-qsa-kpool-reuse.sh and tests/test-qsa-pool-lists.sh
llama_build(test-qsa-kpool-reuse.cpp)
# needs a qwen4exp model, see tests/test-qsa-pool-inplace.sh
llama_build(test-qsa-pool-inplace.cpp)
llama_build_and_test(test-draft-chain-cut.cpp LABEL "main") # LLAMA_DFLASH2_P_CUM
target_include_directories(test-draft-chain-cut PRIVATE ${PROJECT_SOURCE_DIR}/common)
llama_build_and_test(test-draft-length.cpp LABEL "main") # --spec-draft-adaptive
target_include_directories(test-draft-length PRIVATE ${PROJECT_SOURCE_DIR}/common)
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")
llama_build_and_test(test-flash-attn-banded-causal.cpp LINK ggml)
# the llama internals (KV cache, graph inputs) are not exported from a Windows DLL
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    llama_build_and_test(test-flash-attn-banded-causal-seqs.cpp LABEL behavior)
    target_include_directories(test-flash-attn-banded-causal-seqs PRIVATE ${PROJECT_SOURCE_DIR}/src)
endif()

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-cpu-moe-one-pass.cpp LABEL behavior LINK ggml)
    set_tests_properties(test-cpu-moe-one-pass PROPERTIES ENVIRONMENT "GGML_CPU_MOE_ONE_PASS=trace;OMP_DYNAMIC=FALSE")
    llama_build_and_test(test-mmid-local.cpp LABEL behavior LINK ggml ARGS --expect-local)
    set_tests_properties(test-mmid-local PROPERTIES ENVIRONMENT "GGML_CPU_MMID_LOCAL=trace;OMP_DYNAMIC=FALSE")
    llama_build_and_test(test-mmid-local-wide.cpp LABEL behavior LINK ggml ARGS --expect-engaged)
    set_tests_properties(test-mmid-local-wide PROPERTIES ENVIRONMENT "GGML_CPU_MMID_LOCAL_WIDE=trace;OMP_DYNAMIC=FALSE")
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-cpu-repack-q51.cpp LABEL "main behavior backend" LINK ggml)
    llama_build_and_test(test-cpu-repack-q4k.cpp LABEL "main behavior backend" LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-mmid-multi.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

llama_build_and_test(test-mtmd-model.cpp  LABEL "behavior backend"  LINK mtmd)

# pictures on the GPU with the projector in host memory (LLAMA_MMPROJ_VISIT), on the mock GPU of test-kv-lend-keep
if (GGML_CPU AND NOT GGML_BACKEND_DL AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/test-kv-lend-keep.cpp)
    llama_build_and_test(test-mmproj-visit.cpp  LABEL "behavior backend"  LINK mtmd llama-common)
endif()

# layer-major batch cap and auto-off decisions (src/llama-lm-batch-cap.h, src/llama-lm-auto-off.h)
llama_build_and_test(test-lm-batch-cap.cpp)
llama_build_and_test(test-lm-auto-off.cpp)
llama_build_and_test(test-moe-cache-lend.cpp)
llama_build_and_test(test-lm-lend-size.cpp)
llama_build_and_test(test-kv-lend-step.cpp)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

llama_build_and_test(test-fa-pos-mask.cpp  LABEL "behavior backend"  LINK ggml)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Need non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)
    llama_build_and_test(test-rope-set-rows-large.cpp  LABEL "behavior backend"  LINK ggml)
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
    llama_build_and_test(test-cuda-graph-oom.cpp  LABEL "behavior backend"  LINK ggml)
    llama_build_and_test(test-cuda-mixer-rot.cpp  LABEL "behavior backend"  LINK ggml)
    llama_build_and_test(test-flash-attn-causal.cpp  LABEL "behavior backend"  LINK ggml)
    llama_build_and_test(test-flash-attn-window.cpp  LABEL "behavior backend"  LINK ggml)
    llama_build_and_test(test-backend-tensor.cpp LINK ggml)
    llama_build_and_test(test-lm-grow-floor.cpp)
    llama_build_and_test(test-lm-reserve.cpp)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU) # test-dflash2-head-view calls the CPU backend directly: not buildable with dynamic loading
    llama_build_and_test(test-dflash2-head-view.cpp  LABEL "model behavior"  LINK ggml)
endif() # test-dflash2-head-view

if (NOT GGML_BACKEND_DL AND GGML_CPU) # test-dflash2-conv-fuse calls the CPU backend directly: not buildable with dynamic loading
    llama_build_and_test(test-dflash2-conv-fuse.cpp  LABEL "model behavior"  LINK ggml)
endif() # test-dflash2-conv-fuse

llama_build_and_test(test-moe-cache-materialize.cpp LINK llama)
if (NOT GGML_BACKEND_DL AND GGML_CPU) # test-moe-early-resident calls the CPU backend directly: not buildable with dynamic loading
llama_build_and_test(test-moe-early-resident.cpp)
endif() # test-moe-early-resident
llama_build_and_test(test-moe-cache-ingraph-mapped.cpp LINK llama)
llama_build_and_test(test-moe-cache-available-memory.cpp LINK llama)
llama_build_and_test(test-inkling-down.cpp LINK ggml)
llama_build_and_test(test-fit-moe-cache-backoff.cpp)

# in-call checkpoints (llama_set_batch_cuts): needs a small hybrid model, run as test-ckpt-incall <model.gguf> [graph]
llama_build(test-ckpt-incall.cpp)

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

# the shader file and the kernel builder of the Vulkan backend: header only, no GPU and no Vulkan needed
llama_build_and_test(test-vk-defaults.cpp)
llama_build_and_test(test-vk-kernels.cpp)
