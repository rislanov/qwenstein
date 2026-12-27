# Keep the vendored files byte-identical. Compile only the device templates and
# their launch geometry, avoiding the pinned backend's global dispatch and pools.
function(ggml_span source first after output)
    string(FIND "${source}" "${first}" start)
    string(FIND "${source}" "${after}" end)
    if(start LESS 0 OR end LESS_EQUAL start)
        message(FATAL_ERROR "Pinned GGML CUDA boundaries for ${output} changed")
    endif()
    math(EXPR length "${end} - ${start}")
    string(SUBSTRING "${source}" "${start}" "${length}" span)
    set(${output} "${span}" PARENT_SCOPE)
endfunction()

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${GGML_CUDA_DIR}/mmvq.cu" "${GGML_CUDA_DIR}/quantize.cu")
file(READ "${GGML_CUDA_DIR}/mmvq.cu" mmvq)
ggml_span("${mmvq}" "#include \"mmvq.cuh\"" "int get_mmvq_mmid_max_batch(" mmvq_types)
ggml_span("${mmvq}" "// Device constexpr: returns the max batch size"
    "template<ggml_type type, int c_ncols_dst" mmvq_kernels)
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/ggml-mmvq.inc" CONTENT "${mmvq_types}${mmvq_kernels}")

file(READ "${GGML_CUDA_DIR}/quantize.cu" quantize)
ggml_span("${quantize}" "template <typename src_t>\n__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1)\nstatic __global__ void quantize_q8_1("
    "__device__ __forceinline__ uint8_t compute_e8m0_scale" quantize_kernel)
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/ggml-quantize.inc" CONTENT "${quantize_kernel}")

ggml_span("${quantize}"
    "template <typename src_t, mmq_q8_1_ds_layout ds_layout, bool scatter>\nstatic __global__ void quantize_mmq_q8_1("
    "// calls launch with x as const float * or const nv_bfloat16 *" mmq_quantize_kernel)
ggml_span("${quantize}"
    "// 4 consecutive values of x as float4" "// 2 consecutive values of x as float2"
    quantize_load4)
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/ggml-mmq-quantize.inc" CONTENT "${quantize_load4}${mmq_quantize_kernel}")
