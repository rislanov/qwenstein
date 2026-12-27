cmake_minimum_required(VERSION 3.22)
project(qw_ref_capture LANGUAGES CXX)

set(LLAMA_SRC "" CACHE PATH "Clean pinned llama.cpp checkout")
set(LLAMA_BUILD "" CACHE PATH "Shared build of the same pinned llama.cpp checkout")
find_package(Git REQUIRED)
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA_SRC}" rev-parse HEAD
    OUTPUT_VARIABLE head OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE head_status)
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA_SRC}" diff --quiet HEAD -- include src ggml vendor/nlohmann
    RESULT_VARIABLE diff_status)
if(NOT head_status EQUAL 0 OR NOT head STREQUAL "aa16847d7c49c1094d076dc8e1cdd2413b485a98" OR NOT diff_status EQUAL 0)
    message(FATAL_ERROR "Expected clean pinned llama.cpp source")
endif()

find_library(LLAMA_LIBRARY llama PATHS "${LLAMA_BUILD}" PATH_SUFFIXES src bin lib NO_DEFAULT_PATH REQUIRED)
find_library(GGML_LIBRARY ggml PATHS "${LLAMA_BUILD}" PATH_SUFFIXES ggml/src bin lib NO_DEFAULT_PATH REQUIRED)
find_library(GGML_BASE_LIBRARY ggml-base PATHS "${LLAMA_BUILD}" PATH_SUFFIXES ggml/src bin lib NO_DEFAULT_PATH REQUIRED)
find_library(GGML_CPU_LIBRARY ggml-cpu PATHS "${LLAMA_BUILD}" PATH_SUFFIXES ggml/src bin lib NO_DEFAULT_PATH REQUIRED)

add_executable(qw_ref_capture ref_capture.cpp)
target_compile_features(qw_ref_capture PRIVATE cxx_std_20)
target_include_directories(qw_ref_capture PRIVATE "${LLAMA_SRC}/include" "${LLAMA_SRC}/ggml/include" "${LLAMA_SRC}/vendor")
target_link_libraries(qw_ref_capture PRIVATE "${LLAMA_LIBRARY}" "${GGML_LIBRARY}" "${GGML_BASE_LIBRARY}" "${GGML_CPU_LIBRARY}")
