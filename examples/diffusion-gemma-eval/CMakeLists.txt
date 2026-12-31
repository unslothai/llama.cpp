# llama_decode and llama_batch_init are marked as deprecated (ggml-org #32306): a warning, not an error with LLAMA_FATAL_WARNINGS=ON
if (NOT MSVC)
    add_compile_options(-Wno-error=deprecated-declarations)
endif()

set(TARGET llama-diffusion-gemma-eval)
add_executable(${TARGET} diffusion-gemma-eval.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
