# SPDX-License-Identifier: AGPL-3.0-only AND MIT
# Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
set(TARGET ggml-rpc-server)
add_executable(${TARGET} rpc-server.cpp)
target_link_libraries(${TARGET} PRIVATE ggml)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if (LLAMA_BUILD_TESTS AND UNIX AND NOT GGML_BACKEND_DL)
    add_executable(test-rpc-multi-server ${PROJECT_SOURCE_DIR}/tests/test-rpc-multi-server.cpp)
    target_link_libraries(test-rpc-multi-server PRIVATE ggml ggml-rpc)
    target_include_directories(test-rpc-multi-server PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    add_test(
        NAME test-rpc-multi-server
        COMMAND bash ${PROJECT_SOURCE_DIR}/tests/test-rpc-multi-server.sh
            $<TARGET_FILE:ggml-rpc-server>
            $<TARGET_FILE:test-rpc-multi-server>)
    set_property(TEST test-rpc-multi-server PROPERTY LABELS main)
    add_executable(test-rpc-unreachable ${PROJECT_SOURCE_DIR}/tests/test-rpc-unreachable.cpp)
    target_link_libraries(test-rpc-unreachable PRIVATE ggml ggml-rpc)
    target_include_directories(test-rpc-unreachable PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    add_test(NAME test-rpc-unreachable COMMAND test-rpc-unreachable)
    set_property(TEST test-rpc-unreachable PROPERTY LABELS main)
    add_executable(test-rpc-moe-cache-lookup ${PROJECT_SOURCE_DIR}/tests/test-rpc-moe-cache-lookup.cpp)
    target_link_libraries(test-rpc-moe-cache-lookup PRIVATE ggml ggml-rpc)
    add_test(NAME test-rpc-moe-cache-lookup COMMAND test-rpc-moe-cache-lookup)
    set_property(TEST test-rpc-moe-cache-lookup PROPERTY LABELS main)
endif()

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
