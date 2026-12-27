#include "ggml.h"
#include "ggml-cpu.h"
#include "vec.h"

#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

// The Rust binding validates this layout and the required function pointers
// once, before using a kernel with any borrowed row.
struct row_kernel {
    size_t row_bytes;
    size_t activation_bytes;
    int32_t activation_type;
    ggml_to_float_t decode;
    ggml_from_float_t encode;
    ggml_vec_dot_t dot;
};

static void decode_f32(const void *GGML_RESTRICT src, float *GGML_RESTRICT dst, int64_t count) {
    memcpy(dst, src, (size_t) count * sizeof(float));
}

EXPORT int qwenstein_ggml_init(void) {
    if (!ggml_cpu_has_avx2() || !ggml_cpu_has_fma() || !ggml_cpu_has_f16c()) {
        return 0;
    }
    ggml_cpu_init();
    return 1;
}

EXPORT void qwenstein_ggml_silu(int count, float *values) {
    ggml_vec_silu_f32(count, values, values);
}

EXPORT void qwenstein_ggml_swiglu(int count, float *values, const float *gate) {
    ggml_vec_swiglu_f32(count, values, values, gate);
}

EXPORT float qwenstein_ggml_dot_f32_128(const float *left, const float *right) {
    float result;
    ggml_vec_dot_f32(128, &result, 0, left, 0, right, 0, 1);
    return result;
}

EXPORT float qwenstein_ggml_dot_f16_f32_256(const ggml_fp16_t *left, const float *right) {
    float result;
    ggml_vec_dot_f16_f32(256, &result, 0, left, 0, right, 0, 1);
    return result;
}

EXPORT void qwenstein_ggml_softmax(int count, float *values) {
    float max = values[0];
    for (int i = 1; i < count; ++i) {
        if (values[i] > max) max = values[i];
    }
    const double sum = ggml_vec_soft_max_f32(count, values, values, max);
    const float scale = (float) (1.0 / sum);
    for (int i = 0; i < count; ++i) values[i] *= scale;
}

EXPORT int qwenstein_ggml_row_kernel(int32_t type, int32_t count, struct row_kernel *out) {
    if (!out || type < 0 || type >= GGML_TYPE_COUNT || count <= 0) {
        return 0;
    }
    const struct ggml_type_traits *weight = ggml_get_type_traits((enum ggml_type) type);
    const struct ggml_type_traits_cpu *cpu = ggml_get_type_traits_cpu((enum ggml_type) type);
    if (weight->blck_size <= 0 || count % weight->blck_size || !cpu->vec_dot || cpu->nrows != 1) {
        return 0;
    }
    const enum ggml_type rhs = cpu->vec_dot_type;
    const struct ggml_type_traits *activation = ggml_get_type_traits(rhs);
    if (activation->blck_size <= 0 || count % activation->blck_size) {
        return 0;
    }
    out->row_bytes = ggml_row_size((enum ggml_type) type, count);
    out->activation_bytes = ggml_row_size(rhs, count);
    out->activation_type = (int32_t) rhs;
    out->decode = type == GGML_TYPE_F32 ? decode_f32 : weight->to_float;
    out->encode = ggml_get_type_traits_cpu(rhs)->from_float;
    out->dot = cpu->vec_dot;
    return 1;
}
