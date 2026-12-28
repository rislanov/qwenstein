cmake_minimum_required(VERSION 3.22)
project(qwenstein_backend LANGUAGES CXX CUDA)

find_package(CUDAToolkit 13.1 REQUIRED)

set(GGML_CUDA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/ggml-cuda")
include(ggml-kernels.cmake)

add_library(qwenstein_backend SHARED src/ctx.cu src/mmvq.cu src/weights.cu src/k_embed.cu src/k_hc.cu)
target_include_directories(qwenstein_backend PUBLIC include)
target_include_directories(qwenstein_backend PRIVATE "${GGML_CUDA_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(qwenstein_backend PRIVATE CUDA::cudart CUDA::cuda_driver CUDA::nvml)
target_compile_definitions(qwenstein_backend PRIVATE QW_BUILD_DLL)
target_compile_options(qwenstein_backend PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>")
set_target_properties(qwenstein_backend PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "86-real;89-real"
    CUDA_RUNTIME_LIBRARY None
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

option(QW_ADA_ONLY "Build the SM 8.9 control for same-revision comparisons" OFF)
if(QW_ADA_ONLY)
    set_property(TARGET qwenstein_backend PROPERTY CUDA_ARCHITECTURES 89-real)
    target_compile_definitions(qwenstein_backend PRIVATE QW_ADA_ONLY)
endif()

target_sources(qwenstein_backend PRIVATE src/ubench.cu src/ubench_dram.cpp)
target_compile_features(qwenstein_backend PRIVATE cxx_std_20)
set_source_files_properties(src/ubench_dram.cpp PROPERTIES COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:MSVC>:/arch:AVX2>")

target_sources(qwenstein_backend PRIVATE src/moe_route.cu src/moe_shared.cu src/moe_hits.cu src/moe_diagnostic.cu)
target_sources(qwenstein_backend PRIVATE src/gdn.cu src/gdn_chunk.cu)
target_sources(qwenstein_backend PRIVATE src/doorbell.cu)
target_sources(qwenstein_backend PRIVATE src/qsa_prep.cu src/qsa_attn.cu src/qsa_diagnostic.cu src/qsa_depth.cu)
target_sources(qwenstein_backend PRIVATE src/forward.cu src/checkpoint.cu)
target_sources(qwenstein_backend PRIVATE src/phase_profile.cu)
target_sources(qwenstein_backend PRIVATE src/mmq.cu)
target_sources(qwenstein_backend PRIVATE src/prefill.cu)
target_sources(qwenstein_backend PRIVATE src/moe_sort.cu src/prefill_stream.cu)
target_sources(qwenstein_backend PRIVATE src/qsa_batch.cu)

# Monitoring runs outside the inference process and has no CUDA runtime dependency.
if(WIN32)
    add_executable(qwenstein-host src/host_metrics.cpp)
    target_compile_features(qwenstein-host PRIVATE cxx_std_17)
    target_link_libraries(qwenstein-host PRIVATE CUDA::nvml pdh)
    set_target_properties(qwenstein-host PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endif()
