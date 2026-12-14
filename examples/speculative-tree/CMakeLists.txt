# SPDX-License-Identifier: AGPL-3.0-only
set(TARGET llama-speculative-tree)
add_executable(${TARGET} speculative-tree.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
