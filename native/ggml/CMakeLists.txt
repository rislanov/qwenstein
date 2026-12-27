cmake_minimum_required(VERSION 3.22)
project(qwenstein_ggml LANGUAGES C CXX)

set(LLAMA_CPP_SOURCE "" CACHE PATH "Path to the pinned llama.cpp Git checkout")
set(LLAMA_CPP_PIN "aa16847d7c49c1094d076dc8e1cdd2413b485a98")
find_package(Git REQUIRED)
execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA_CPP_SOURCE}" rev-parse HEAD
    OUTPUT_VARIABLE LLAMA_CPP_HEAD OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE LLAMA_CPP_STATUS
)
if(NOT LLAMA_CPP_STATUS STREQUAL "0" OR NOT LLAMA_CPP_HEAD STREQUAL LLAMA_CPP_PIN)
    message(FATAL_ERROR "LLAMA_CPP_SOURCE must be the Git checkout at ${LLAMA_CPP_PIN}")
endif()
execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA_CPP_SOURCE}" diff --quiet HEAD -- ggml
    RESULT_VARIABLE LLAMA_CPP_STATUS
)
if(NOT LLAMA_CPP_STATUS STREQUAL "0")
    message(FATAL_ERROR "The pinned GGML source directory has local changes")
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
foreach(option IN ITEMS
    BUILD_SHARED_LIBS GGML_NATIVE GGML_CPU_ALL_VARIANTS GGML_CUDA GGML_OPENMP GGML_CCACHE
    GGML_BLAS GGML_CPU_REPACK GGML_LLAMAFILE GGML_BACKEND_DL GGML_BUILD_TESTS
    GGML_BUILD_EXAMPLES GGML_AVX_VNNI GGML_AVX512
)
    set(${option} OFF CACHE BOOL "Qwenstein fixed AVX2 build" FORCE)
endforeach()
foreach(option IN ITEMS GGML_CPU GGML_AVX2 GGML_F16C GGML_FMA)
    set(${option} ON CACHE BOOL "Qwenstein fixed AVX2 build" FORCE)
endforeach()
add_subdirectory("${LLAMA_CPP_SOURCE}/ggml" ggml EXCLUDE_FROM_ALL)

add_library(qwenstein_ggml SHARED row_kernels.c)
target_include_directories(qwenstein_ggml PRIVATE "${LLAMA_CPP_SOURCE}/ggml/src" "${LLAMA_CPP_SOURCE}/ggml/src/ggml-cpu")
target_link_libraries(qwenstein_ggml PRIVATE ggml-cpu ggml-base)
set_target_properties(qwenstein_ggml PROPERTIES
    C_VISIBILITY_PRESET hidden
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
