/**
 *  @file javascript/types.c
 *  @author Ash Vardanian
 *  @date September 9, 2026
 *  @brief The Node-API vocabulary every modality shares.
 *
 *  Closed-set naming, argument parsing, identities, row viewing, the @c Executor whose threads or
 *  streams every fanned-out verb runs on, the @c Arena every scaling output lands in, and the
 *  @c CompiledDeferred a deferred call answers.
 */
#include <stdio.h>  // `snprintf` - a refusal's words
#include <stdlib.h> // `malloc`, `calloc`, `free` - a call's records
#include <string.h> // `memset`, `strlen` - cleared records & names

#include "usearch/arrow_abi.h" // `ARROW_DEVICE_CUDA` - the device an array names

#include "lib.h" // `usearch_js_throw`, `usearch_js_call_t` - errors & calls in flight

bool usearch_js_throw(napi_env env, usearch_status_t status, char const* message) {
    napi_throw_error(env, usearch_status_name(status), message);
    return false;
}

bool usearch_js_throw_field(napi_env env, char const* field, char const* expectation) {
    char message[usearch_js_message_capacity_k];
    snprintf(message, sizeof(message), "The '%s' argument %s", field, expectation);
    return usearch_js_throw(env, usearch_status_invalid_argument_k, message);
}

bool usearch_js_succeeded(napi_env env, usearch_outcome_t const* outcome) {
    if (outcome->status == usearch_status_success_k) return true;
    return usearch_js_throw(env, outcome->status, outcome->message ? outcome->message : "The operation failed");
}

#pragma region Naming

/** Reads one of a closed set of names through the C reader that parses it, which answers -1 for a
 *  name the library refuses. */
static bool usearch_js_name_from_value(napi_env env, napi_value value, char const* field, int (*parse)(char const*),
                                       int* result) {
    char name[usearch_js_name_capacity_k];
    size_t length = 0;
    napi_valuetype kind = napi_undefined;
    if (napi_typeof(env, value, &kind) != napi_ok || kind != napi_string ||
        napi_get_value_string_utf8(env, value, name, sizeof(name), &length) != napi_ok)
        return usearch_js_throw_field(env, field, "must be a string");
    *result = parse(name);
    if (*result >= 0) return true;
    char message[usearch_js_message_capacity_k];
    snprintf(message, sizeof(message), "The '%s' argument names nothing: '%s'", field, name);
    return usearch_js_throw(env, usearch_status_invalid_argument_k, message);
}

static usearch_bytes_view_t usearch_js_name_view(char const* name) {
    return (usearch_bytes_view_t) {(uint8_t const*)name, strlen(name)};
}

static int usearch_js_metric_parse(char const* name) {
    usearch_dense_metric_t metric = usearch_dense_metric_unknown_k;
    return usearch_dense_metric_from_name(usearch_js_name_view(name), &metric) == usearch_status_success_k ? (int)metric
                                                                                                           : -1;
}

static int usearch_js_traversal_parse(char const* name) {
    usearch_traversal_t traversal = usearch_traversal_unknown_k;
    return usearch_traversal_from_name(usearch_js_name_view(name), &traversal) == usearch_status_success_k
               ? (int)traversal
               : -1;
}

static int usearch_js_cpu_class_parse(char const* name) {
    usearch_cpu_class_t cpu_class = usearch_cpu_class_unknown_k;
    return usearch_cpu_class_from_name(usearch_js_name_view(name), &cpu_class) == usearch_status_success_k
               ? (int)cpu_class
               : -1;
}

static int usearch_js_gpu_class_parse(char const* name) {
    usearch_gpu_class_t gpu_class = usearch_gpu_class_unknown_k;
    return usearch_gpu_class_from_name(usearch_js_name_view(name), &gpu_class) == usearch_status_success_k
               ? (int)gpu_class
               : -1;
}

static int usearch_js_sequence_metric_parse(char const* name) {
    usearch_sequence_metric_t metric = usearch_sequence_metric_unknown_k;
    return usearch_sequence_metric_from_name(usearch_js_name_view(name), &metric) == usearch_status_success_k
               ? (int)metric
               : -1;
}

static int usearch_js_shapes_metric_parse(char const* name) {
    usearch_shapes_metric_t metric = usearch_shapes_metric_unknown_k;
    return usearch_shapes_metric_from_name(usearch_js_name_view(name), &metric) == usearch_status_success_k
               ? (int)metric
               : -1;
}

bool usearch_js_sequence_metric_from_value(napi_env env, napi_value value, char const* field,
                                           usearch_sequence_metric_t* result) {
    int metric = usearch_sequence_metric_unknown_k;
    if (!usearch_js_name_from_value(env, value, field, usearch_js_sequence_metric_parse, &metric)) return false;
    *result = (usearch_sequence_metric_t)metric;
    return true;
}

bool usearch_js_shapes_metric_from_value(napi_env env, napi_value value, char const* field,
                                         usearch_shapes_metric_t* result) {
    int metric = usearch_shapes_metric_unknown_k;
    if (!usearch_js_name_from_value(env, value, field, usearch_js_shapes_metric_parse, &metric)) return false;
    *result = (usearch_shapes_metric_t)metric;
    return true;
}

bool usearch_js_traversal_from_value(napi_env env, napi_value value, char const* field, usearch_traversal_t* result) {
    int traversal = usearch_traversal_walk_k;
    if (!usearch_js_value_absent(env, value) &&
        !usearch_js_name_from_value(env, value, field, usearch_js_traversal_parse, &traversal))
        return false;
    *result = (usearch_traversal_t)traversal;
    return true;
}

bool usearch_js_cpu_class_from_value(napi_env env, napi_value value, usearch_cpu_class_t* result) {
    int cpu_class = usearch_cpu_class_unknown_k;
    if (!usearch_js_value_absent(env, value) &&
        !usearch_js_name_from_value(env, value, "cpuClassCeiling", usearch_js_cpu_class_parse, &cpu_class))
        return false;
    *result = (usearch_cpu_class_t)cpu_class;
    return true;
}

bool usearch_js_gpu_class_from_value(napi_env env, napi_value value, usearch_gpu_class_t* result) {
    int gpu_class = usearch_gpu_class_unknown_k;
    if (!usearch_js_value_absent(env, value) &&
        !usearch_js_name_from_value(env, value, "gpuClassCeiling", usearch_js_gpu_class_parse, &gpu_class))
        return false;
    *result = (usearch_gpu_class_t)gpu_class;
    return true;
}

bool usearch_js_metric_from_value(napi_env env, napi_value value, char const* field, usearch_dense_metric_t* result) {
    int metric = usearch_dense_metric_unknown_k;
    if (!usearch_js_name_from_value(env, value, field, usearch_js_metric_parse, &metric)) return false;
    *result = (usearch_dense_metric_t)metric;
    return true;
}

bool usearch_js_dtype_from_value(napi_env env, napi_value value, char const* field, usearch_dtype_t* result) {
    uint32_t code = 0;
    if (napi_get_value_uint32(env, value, &code) != napi_ok)
        return usearch_js_throw_field(env, field, "must name a dtype");
    *result = (usearch_dtype_t)code;
    return true;
}

napi_value usearch_js_dtypes(napi_env env) {
    static usearch_dtype_t const dtypes[] = {
        usearch_dtype_f64_k,  usearch_dtype_f32_k,  usearch_dtype_bf16_k, usearch_dtype_f16_k,  usearch_dtype_e5m2_k,
        usearch_dtype_e4m3_k, usearch_dtype_e3m2_k, usearch_dtype_e2m3_k, usearch_dtype_i8_k,   usearch_dtype_i4x2_k,
        usearch_dtype_i32_k,  usearch_dtype_u8_k,   usearch_dtype_u4x2_k, usearch_dtype_u1x8_k, usearch_dtype_nvfp4_k,
    };
    napi_value table = NULL;
    bool mapped = napi_create_object(env, &table) == napi_ok;
    for (size_t position = 0; mapped && position != usearch_js_table_size_(dtypes); ++position)
        mapped = napi_set_named_property(env, table, usearch_dtype_name(dtypes[position]),
                                         usearch_js_number(env, dtypes[position])) == napi_ok;
    if (!mapped || napi_object_freeze(env, table) != napi_ok) {
        usearch_js_throw(env, usearch_status_internal_k, "Could not map the dtypes");
        return NULL;
    }
    return table;
}

size_t usearch_js_row_bytes(usearch_dtype_t dtype, size_t columns) {
    switch (dtype) {
    case usearch_dtype_f64_k: return columns * 8;
    case usearch_dtype_f32_k:
    case usearch_dtype_i32_k: return columns * 4;
    case usearch_dtype_bf16_k:
    case usearch_dtype_f16_k: return columns * 2;
    case usearch_dtype_e5m2_k:
    case usearch_dtype_e4m3_k:
    case usearch_dtype_e3m2_k:
    case usearch_dtype_e2m3_k:
    case usearch_dtype_i8_k:
    case usearch_dtype_u8_k: return columns;
    case usearch_dtype_i4x2_k:
    case usearch_dtype_u4x2_k: return (columns + 1) / 2;
    case usearch_dtype_u1x8_k: return (columns + 7) / 8;
    case usearch_dtype_nvfp4_k: return columns % 16 == 0 ? columns / 16 * 9 : 0;
    default: return 0;
    }
}

#pragma endregion Naming

#pragma region Argument Parsing

bool usearch_js_value_absent(napi_env env, napi_value value) {
    napi_valuetype kind = napi_undefined;
    if (!value || napi_typeof(env, value, &kind) != napi_ok) return true;
    return kind == napi_undefined || kind == napi_null;
}

napi_value usearch_js_property(napi_env env, napi_value object, char const* name) {
    napi_value property = NULL;
    napi_valuetype kind = napi_undefined;
    if (!object || napi_typeof(env, object, &kind) != napi_ok || kind != napi_object ||
        napi_get_named_property(env, object, name, &property) != napi_ok)
        return usearch_js_undefined(env);
    return property;
}

bool usearch_js_double_from_value(napi_env env, napi_value value, char const* field, double* result) {
    *result = 0;
    if (usearch_js_value_absent(env, value)) return true;
    if (napi_get_value_double(env, value, result) != napi_ok)
        return usearch_js_throw_field(env, field, "must be a finite real");
    return true;
}

bool usearch_js_size_from_value(napi_env env, napi_value value, char const* field, size_t* result) {
    napi_valuetype kind = napi_undefined;
    if (napi_typeof(env, value, &kind) != napi_ok) return usearch_js_throw_field(env, field, "could not be inspected");
    if (kind == napi_undefined || kind == napi_null) {
        *result = 0;
        return true;
    }
    if (kind == napi_bigint) {
        uint64_t wide = 0;
        bool lossless = false;
        if (napi_get_value_bigint_uint64(env, value, &wide, &lossless) != napi_ok || !lossless || wide > SIZE_MAX)
            return usearch_js_throw_field(env, field, "must be a non-negative integer");
        *result = (size_t)wide;
        return true;
    }
    double number = 0;
    if (kind != napi_number || napi_get_value_double(env, value, &number) != napi_ok)
        return usearch_js_throw_field(env, field, "must be a number or a BigInt");
    // The range check comes first: casting a negative, infinite or oversized double is undefined.
    if (!(number >= 0 && number < 18446744073709551616.0) || (double)(uint64_t)number != number ||
        (uint64_t)number > SIZE_MAX)
        return usearch_js_throw_field(env, field, "must be a non-negative integer");
    *result = (size_t)number;
    return true;
}

char* usearch_js_string_from_value(napi_env env, napi_value value, char const* field, usearch_bytes_view_t* view) {
    napi_valuetype kind = napi_undefined;
    size_t length = 0;
    if (napi_typeof(env, value, &kind) != napi_ok || kind != napi_string ||
        napi_get_value_string_utf8(env, value, NULL, 0, &length) != napi_ok) {
        usearch_js_throw_field(env, field, "must be a string");
        return NULL;
    }
    // Measured first, since a buffer too short is truncated silently rather than refused.
    char* const text = (char*)malloc(length + 1);
    if (!text) {
        usearch_js_throw(env, usearch_status_out_of_memory_k, "Could not copy the string");
        return NULL;
    }
    if (napi_get_value_string_utf8(env, value, text, length + 1, &length) != napi_ok) {
        free(text);
        usearch_js_throw_field(env, field, "must be a string");
        return NULL;
    }
    view->data = (uint8_t const*)text;
    view->length = length;
    return text;
}

bool usearch_js_completion_from_value(napi_env env, napi_value value, usearch_completion_t* result) {
    size_t completion = 0;
    if (!usearch_js_size_from_value(env, value, "completion", &completion)) return false;
    if (completion != usearch_completion_blocking_k && completion != usearch_completion_deferred_k)
        return usearch_js_throw_field(env, "completion", "must be blocking or deferred");
    *result = (usearch_completion_t)completion;
    return true;
}

bool usearch_js_stats_from_value(napi_env env, napi_value sink, usearch_js_call_t* call,
                                 usearch_traversal_stats_t** stats) {
    napi_valuetype kind = napi_undefined;
    *stats = NULL;
    if (usearch_js_value_absent(env, sink)) return true;
    if (napi_typeof(env, sink, &kind) != napi_ok || kind != napi_object)
        return usearch_js_throw_field(env, "stats", "must be a DenseTraversalStats");
    *stats = &call->stats;
    return true;
}

bool usearch_js_ordinals_from_value(napi_env env, napi_value value, char const* field, int32_t** ordinals,
                                    size_t* count) {
    *ordinals = NULL;
    *count = 0;
    if (usearch_js_value_absent(env, value)) return true;

    bool is_array = false;
    uint32_t length = 0;
    if (napi_is_array(env, value, &is_array) != napi_ok || !is_array ||
        napi_get_array_length(env, value, &length) != napi_ok)
        return usearch_js_throw_field(env, field, "must be an array of integers");
    if (!length) return true;

    int32_t* const claimed = (int32_t*)malloc((size_t)length * sizeof(int32_t));
    if (!claimed) return usearch_js_throw(env, usearch_status_out_of_memory_k, "Could not allocate the residency arm");
    for (uint32_t position = 0; position != length; ++position) {
        napi_value entry = NULL;
        if (napi_get_element(env, value, position, &entry) != napi_ok ||
            napi_get_value_int32(env, entry, &claimed[position]) != napi_ok) {
            free(claimed);
            return usearch_js_throw_field(env, field, "must hold integers");
        }
    }
    *ordinals = claimed;
    *count = length;
    return true;
}

bool usearch_js_paths_from_value(napi_env env, napi_value value, char const* field, usearch_js_paths_arena_t* arena) {
    arena->views = NULL;
    arena->count = 0;
    if (usearch_js_value_absent(env, value)) return true;

    bool is_array = false;
    uint32_t length = 0;
    if (napi_is_array(env, value, &is_array) != napi_ok || !is_array ||
        napi_get_array_length(env, value, &length) != napi_ok)
        return usearch_js_throw_field(env, field, "must be an array of strings");
    if (!length) return true;

    // One block: the views the ABI reads contiguously, then the bytes they point at.
    size_t bytes_total = 0;
    size_t* const lengths = (size_t*)malloc((size_t)length * sizeof(size_t));
    if (!lengths) return usearch_js_throw(env, usearch_status_out_of_memory_k, "Could not measure the residency arm");
    for (uint32_t position = 0; position != length; ++position) {
        napi_value entry = NULL;
        size_t spelled = 0;
        if (napi_get_element(env, value, position, &entry) != napi_ok ||
            napi_get_value_string_utf8(env, entry, NULL, 0, &spelled) != napi_ok) {
            free(lengths);
            return usearch_js_throw_field(env, field, "must hold strings");
        }
        lengths[position] = spelled;
        bytes_total += spelled + 1; // One terminator apiece, which the views never span.
    }

    size_t const views_bytes = (size_t)length * sizeof(usearch_bytes_view_t);
    arena->views = (usearch_bytes_view_t*)malloc(views_bytes + bytes_total);
    if (!arena->views) {
        free(lengths);
        return usearch_js_throw(env, usearch_status_out_of_memory_k, "Could not allocate the residency arm");
    }

    char* spelling = usearch_js_advance_bytes_(arena->views, views_bytes);
    for (uint32_t position = 0; position != length; ++position) {
        napi_value entry = NULL;
        size_t written = 0;
        if (napi_get_element(env, value, position, &entry) != napi_ok ||
            napi_get_value_string_utf8(env, entry, spelling, lengths[position] + 1, &written) != napi_ok) {
            free(lengths);
            usearch_js_paths_release(arena);
            return usearch_js_throw_field(env, field, "must hold strings");
        }
        arena->views[position].data = (uint8_t const*)spelling;
        arena->views[position].length = written;
        spelling += written + 1;
    }
    free(lengths);
    arena->count = length;
    return true;
}

void usearch_js_paths_release(usearch_js_paths_arena_t* arena) {
    free(arena->views);
    arena->views = NULL;
    arena->count = 0;
}

/** Bytes one element of a @c TypedArray occupies; zero for a type this binding does not know. */
static size_t usearch_js_typedarray_unit_bytes(napi_typedarray_type type) {
    switch (type) {
    case napi_int8_array:
    case napi_uint8_array:
    case napi_uint8_clamped_array: return 1;
#ifdef NODE_API_HAS_FLOAT16_ARRAY
    case napi_float16_array:
#endif
    case napi_int16_array:
    case napi_uint16_array: return 2;
    case napi_int32_array:
    case napi_uint32_array:
    case napi_float32_array: return 4;
    case napi_float64_array:
    case napi_bigint64_array:
    case napi_biguint64_array: return 8;
    default: return 0;
    }
}

usearch_dtype_t usearch_js_dtype_from_typedarray(napi_typedarray_type type) {
    switch (type) {
    case napi_float64_array: return usearch_dtype_f64_k;
    case napi_float32_array: return usearch_dtype_f32_k;
#ifdef NODE_API_HAS_FLOAT16_ARRAY
    case napi_float16_array: return usearch_dtype_f16_k;
#endif
    case napi_int8_array: return usearch_dtype_i8_k;
    default: return usearch_dtype_unknown_k;
    }
}

bool usearch_js_bytes_from_value(napi_env env, napi_value value, char const* field, void** data, size_t* bytes) {
    napi_typedarray_type type = napi_int8_array;
    napi_value arraybuffer = NULL;
    size_t offset = 0, elements = 0;
    bool is_typedarray = false;
    if (napi_is_typedarray(env, value, &is_typedarray) != napi_ok || !is_typedarray ||
        napi_get_typedarray_info(env, value, &type, &elements, data, &arraybuffer, &offset) != napi_ok ||
        !usearch_js_typedarray_unit_bytes(type))
        return usearch_js_throw_field(env, field, "must be a numeric TypedArray");
    *bytes = elements * usearch_js_typedarray_unit_bytes(type);
    return true;
}

/** Whether @p rows rows of @p row_bytes, @p stride bytes apart, stay inside @p bytes. */
static bool usearch_js_rows_fit(size_t rows, size_t stride, size_t row_bytes, size_t bytes) {
    if (!rows) return true;
    if (row_bytes > bytes) return false;
    return !stride || rows - 1 <= (bytes - row_bytes) / stride;
}

bool usearch_js_rows_from_value(napi_env env, napi_value const* arguments, char const* field, size_t* count,
                                usearch_rows_view_t* view) {
    void* data = NULL;
    size_t bytes = 0;
    if (!usearch_js_bytes_from_value(env, arguments[0], field, &data, &bytes) ||
        !usearch_js_size_from_value(env, arguments[1], "rows", count) ||
        !usearch_js_size_from_value(env, arguments[2], "columns", &view->columns) ||
        !usearch_js_size_from_value(env, arguments[3], "stride", &view->stride) ||
        !usearch_js_dtype_from_value(env, arguments[4], "dtype", &view->dtype))
        return false;
    if (!usearch_js_rows_fit(*count, view->stride, usearch_js_row_bytes(view->dtype, view->columns), bytes))
        return usearch_js_throw(env, usearch_status_shape_mismatch_k, "The rows reach past the end of their array");
    view->data = data;
    return true;
}

bool usearch_js_tape_from_value(napi_env env, napi_value const* arguments, char const* field,
                                size_t scalars_per_element, size_t* count, usearch_tape_view_t* view) {
    void* data = NULL;
    void* offsets = NULL;
    size_t bytes = 0, offsets_count = 0;
    napi_typedarray_type type = napi_int8_array;
    bool is_typedarray = false;
    if (!usearch_js_bytes_from_value(env, arguments[0], field, &data, &bytes) ||
        !usearch_js_dtype_from_value(env, arguments[2], "dtype", &view->dtype))
        return false;
    if (napi_is_typedarray(env, arguments[1], &is_typedarray) != napi_ok || !is_typedarray ||
        napi_get_typedarray_info(env, arguments[1], &type, &offsets_count, &offsets, NULL, NULL) != napi_ok ||
        (type != napi_uint32_array && type != napi_biguint64_array) || !offsets_count)
        return usearch_js_throw_field(env, "offsets", "must be a non-empty Uint32Array or BigUint64Array");
    bool const wide = type == napi_biguint64_array;
    uint64_t const* const offsets_u64 = (uint64_t const*)offsets;
    uint32_t const* const offsets_u32 = (uint32_t const*)offsets;
    uint64_t const last = wide ? offsets_u64[offsets_count - 1] : offsets_u32[offsets_count - 1];
    size_t const element_bytes = usearch_js_row_bytes(view->dtype, scalars_per_element);
    // The tape holds no length, so only this side can see its last offset overrun the array.
    if (!element_bytes || last > bytes / element_bytes)
        return usearch_js_throw(env, usearch_status_shape_mismatch_k, "The offsets reach past the end of their array");
    view->data = data;
    view->layout = wide ? usearch_tape_layout_u64_k : usearch_tape_layout_u32_k;
    if (wide) view->offsets.u64 = offsets_u64;
    else view->offsets.u32 = offsets_u32;
    *count = offsets_count - 1;
    return true;
}

#pragma endregion Argument Parsing

#pragma region Values

/** Parks an integer identity in the trailing eight bytes, most significant first. */
static void usearch_js_key_from_integer(uint64_t integer, usearch_key_t* key) {
    memset(key->bytes, 0, sizeof(key->bytes));
    for (size_t position = 0; position != 8; ++position)
        key->bytes[15 - position] = (uint8_t)(integer >> (position * 8));
}

bool usearch_js_keys_from_value(napi_env env, napi_value value, char const* field, usearch_key_t const** keys,
                                size_t* count, usearch_key_t** gathered) {
    napi_typedarray_type type = napi_int8_array;
    napi_value arraybuffer = NULL;
    size_t offset = 0, elements = 0;
    void* data = NULL;
    bool is_typedarray = false;
    *gathered = NULL;
    if (napi_is_typedarray(env, value, &is_typedarray) != napi_ok || !is_typedarray ||
        napi_get_typedarray_info(env, value, &type, &elements, &data, &arraybuffer, &offset) != napi_ok ||
        (type != napi_biguint64_array && type != napi_uint8_array))
        return usearch_js_throw_field(env, field, "must be a Uint8Array of sixteen bytes per key, or a BigUint64Array");
    if (type == napi_uint8_array) {
        if (elements % usearch_js_key_bytes_k != 0)
            return usearch_js_throw_field(env, field, "must span a whole number of sixteen-byte keys");
        *keys = (usearch_key_t const*)data;
        *count = elements / usearch_js_key_bytes_k;
        return true;
    }
    usearch_key_t* const integers = (usearch_key_t*)malloc((elements ? elements : 1) * sizeof(usearch_key_t));
    if (!integers) return usearch_js_throw(env, usearch_status_out_of_memory_k, "Could not gather the identities");
    for (size_t entry_index = 0; entry_index != elements; ++entry_index)
        usearch_js_key_from_integer(((uint64_t const*)data)[entry_index], &integers[entry_index]);
    *keys = integers;
    *count = elements;
    *gathered = integers;
    return true;
}

bool usearch_js_key_from_value(napi_env env, napi_value value, char const* field, usearch_key_t* key) {
    usearch_key_t const* keys = NULL;
    usearch_key_t* gathered = NULL;
    size_t count = 0;
    if (!usearch_js_keys_from_value(env, value, field, &keys, &count, &gathered)) return false;
    bool const single = count == 1;
    if (single) *key = keys[0];
    free(gathered);
    return single ? true : usearch_js_throw_field(env, field, "must name exactly one key");
}

napi_value usearch_js_buffer(napi_env env, size_t bytes, void** data) {
    napi_value buffer = NULL;
    if (napi_create_arraybuffer(env, bytes ? bytes : 1, data, &buffer) != napi_ok) {
        usearch_js_throw(env, usearch_status_out_of_memory_k, "Could not allocate the output buffer");
        return NULL;
    }
    return buffer;
}

napi_value usearch_js_number(napi_env env, size_t value) {
    napi_value number = NULL;
    napi_create_double(env, (double)value, &number);
    return number;
}

napi_value usearch_js_static_string(napi_env env, char const* text) {
    napi_value string = NULL;
    napi_create_string_utf8(env, text ? text : "", NAPI_AUTO_LENGTH, &string);
    return string;
}

napi_value usearch_js_undefined(napi_env env) {
    napi_value undefined = NULL;
    napi_get_undefined(env, &undefined);
    return undefined;
}

#pragma endregion Values

#pragma region Classes

/** The addon state holding every class constructor; @c NULL with an exception pending. */
static usearch_js_addon_t* usearch_js_addon(napi_env env) {
    usearch_js_addon_t* addon = NULL;
    if (napi_get_instance_data(env, (void**)&addon) != napi_ok || !addon) {
        usearch_js_throw(env, usearch_status_internal_k, "The addon state is missing");
        return NULL;
    }
    return addon;
}

bool usearch_js_sealed(napi_env env, napi_callback_info info, napi_value* self) {
    size_t arguments_count = 1;
    napi_value argument = NULL, seal = NULL;
    bool equal = false;
    usearch_js_addon_t* const addon = usearch_js_addon(env);
    return addon && napi_get_cb_info(env, info, &arguments_count, &argument, self, NULL) == napi_ok &&
           arguments_count == 1 && napi_get_reference_value(env, addon->seal, &seal) == napi_ok &&
           napi_strict_equals(env, argument, seal, &equal) == napi_ok && equal;
}

napi_value usearch_js_instantiate(napi_env env, napi_ref constructor) {
    napi_value constructor_value = NULL, seal = NULL, instance = NULL;
    usearch_js_addon_t* const addon = usearch_js_addon(env);
    if (!addon || napi_get_reference_value(env, constructor, &constructor_value) != napi_ok ||
        napi_get_reference_value(env, addon->seal, &seal) != napi_ok ||
        napi_new_instance(env, constructor_value, 1, &seal, &instance) != napi_ok)
        return NULL;
    return instance;
}

bool usearch_js_disposable(napi_env env, napi_value holder, char const* method) {
    napi_value global = NULL, symbols = NULL, dispose = NULL, function = NULL;
    if (napi_get_global(env, &global) != napi_ok ||
        napi_get_named_property(env, global, "Symbol", &symbols) != napi_ok ||
        napi_get_named_property(env, symbols, "dispose", &dispose) != napi_ok)
        return false;
    // A runtime without explicit resource management has no symbol to key the method by.
    if (usearch_js_value_absent(env, dispose)) return true;
    return napi_get_named_property(env, holder, method, &function) == napi_ok &&
           napi_set_property(env, holder, dispose, function) == napi_ok;
}

/** Gives the instances of @p constructor a @c [Symbol.dispose] calling their @c close. */
static bool usearch_js_class_disposable(napi_env env, napi_value constructor) {
    napi_value prototype = NULL;
    return napi_get_named_property(env, constructor, "prototype", &prototype) == napi_ok &&
           usearch_js_disposable(env, prototype, "close");
}

void* usearch_js_unwrap_instance(napi_env env, napi_value value, napi_ref reference, char const* field,
                                 char const* expectation) {
    napi_value constructor = NULL;
    bool is_instance = false;
    void* wrapped = NULL;
    if (napi_get_reference_value(env, reference, &constructor) != napi_ok ||
        napi_instanceof(env, value, constructor, &is_instance) != napi_ok || !is_instance ||
        napi_unwrap(env, value, &wrapped) != napi_ok || !wrapped) {
        usearch_js_throw_field(env, field, expectation);
        return NULL;
    }
    return wrapped;
}

/** Reads the native state behind the receiver of a method. */
static void* usearch_js_self(napi_env env, napi_callback_info info, size_t* arguments_count, napi_value* arguments,
                             napi_value* self) {
    napi_value receiver = NULL;
    void* wrapped = NULL;
    if (napi_get_cb_info(env, info, arguments_count, arguments, &receiver, NULL) != napi_ok ||
        napi_unwrap(env, receiver, &wrapped) != napi_ok || !wrapped) {
        usearch_js_throw(env, usearch_status_internal_k, "The receiver is not attached");
        return NULL;
    }
    if (self) *self = receiver;
    return wrapped;
}

#pragma endregion Classes

#pragma region GPU Devices

/** @c gpuDevices() → @c [{vendor, vendorOrdinal, gpuClass, computeUnits, memoryBytes, name}],
 *  counted first and then filled. */
napi_value usearch_js_gpu_devices(napi_env env, napi_callback_info info) {
    (void)info;
    usearch_outcome_t outcome = {usearch_status_success_k, NULL};
    size_t count = 0;
    usearch_gpu_devices(&(usearch_gpu_devices_t) {.outcome = &outcome, .devices_count = &count});
    if (!usearch_js_succeeded(env, &outcome)) return NULL;
    usearch_gpu_device_t* const devices = (usearch_gpu_device_t*)calloc(count ? count : 1,
                                                                        sizeof(usearch_gpu_device_t));
    if (!devices) {
        usearch_js_throw(env, usearch_status_out_of_memory_k, "Could not allocate the device listing");
        return NULL;
    }
    size_t const capacity = count;
    usearch_gpu_devices(&(usearch_gpu_devices_t) {.outcome = &outcome,
                                                  .devices = devices,
                                                  .devices_capacity = capacity,
                                                  .devices_count = &count});
    napi_value listing = NULL;
    bool listed = usearch_js_succeeded(env, &outcome) && napi_create_array(env, &listing) == napi_ok;
    if (count > capacity) count = capacity;
    static char const* const names[] = {"vendor", "vendorOrdinal", "gpuClass", "computeUnits", "memoryBytes", "name"};
    for (size_t position = 0; listed && position != count; ++position) {
        usearch_gpu_device_t const* const device = &devices[position];
        napi_value const values[] = {usearch_js_static_string(env, usearch_gpu_vendor_name(device->vendor)),
                                     usearch_js_number(env, device->vendor_ordinal),
                                     usearch_js_static_string(env, usearch_gpu_class_name(device->gpu_class)),
                                     usearch_js_number(env, device->compute_units),
                                     usearch_js_number(env, (size_t)device->memory_bytes),
                                     usearch_js_static_string(env, device->name)};
        napi_value const entry = usearch_js_object(env, sizeof(names) / sizeof(names[0]), names, values);
        listed = entry && napi_set_element(env, listing, (uint32_t)position, entry) == napi_ok;
    }
    free(devices);
    return listed ? listing : NULL;
}

/** @c deviceFromName(name) → the position in the device listing of the GPU its vendor's runtime
 *  calls @c name , like @c "cuda:0" . */
napi_value usearch_js_device_from_name(napi_env env, napi_callback_info info) {
    size_t arguments_count = 1;
    napi_value value = NULL, answer = NULL;
    usearch_bytes_view_t name = {0};
    napi_get_cb_info(env, info, &arguments_count, &value, NULL, NULL);
    char* const text = usearch_js_string_from_value(env, value, "name", &name);
    if (!text) return NULL;
    int32_t position = -1;
    usearch_status_t const status = usearch_device_from_name(name, &position);
    free(text);
    if (status != usearch_status_success_k) {
        usearch_js_throw(env, status, "The name spells no GPU this process drives");
        return NULL;
    }
    napi_create_int32(env, position, &answer);
    return answer;
}

#pragma endregion GPU Devices

#pragma region Executor

static void usearch_js_executor_finalize(napi_env env, void* data, void* hint) {
    usearch_js_executor_t* const executor = (usearch_js_executor_t*)data;
    (void)hint;
    if (!executor) return;
    usearch_executor_free(executor->handle);
    free(executor);
}

/** @c Executor() - refused unless one of the four factories calls it with the addon's seal. */
static napi_value usearch_js_executor_construct(napi_env env, napi_callback_info info) {
    napi_value self = NULL;
    if (!usearch_js_sealed(env, info, &self)) {
        usearch_js_throw(env, usearch_status_invalid_argument_k,
                         "An Executor is made by Executor.forRAM, Executor.forVRAM or Executor.forNVME");
        return NULL;
    }
    return self;
}

/** Wraps the handle a factory just made, or throws its outcome; frees the handle on failure. */
static napi_value usearch_js_executor_adopt(napi_env env, usearch_outcome_t const* outcome, usearch_executor_t handle) {
    if (!usearch_js_succeeded(env, outcome)) return NULL;
    usearch_js_addon_t* const addon = usearch_js_addon(env);
    napi_value const instance = addon ? usearch_js_instantiate(env, addon->executor_class) : NULL;
    usearch_js_executor_t* const executor = (usearch_js_executor_t*)calloc(1, sizeof(usearch_js_executor_t));
    if (!instance || !executor ||
        napi_wrap(env, instance, executor, usearch_js_executor_finalize, NULL, NULL) != napi_ok) {
        free(executor);
        usearch_executor_free(handle);
        usearch_js_throw(env, usearch_status_internal_k, "Could not instantiate the Executor");
        return NULL;
    }
    executor->handle = handle;
    return instance;
}

/** Reads up to @p wanted arguments of a static function; missing ones read as @c undefined. */
static bool usearch_js_arguments(napi_env env, napi_callback_info info, size_t wanted, napi_value* arguments) {
    size_t arguments_count = wanted;
    if (napi_get_cb_info(env, info, &arguments_count, arguments, NULL, NULL) != napi_ok)
        return usearch_js_throw(env, usearch_status_internal_k, "Could not read the arguments");
    for (size_t position = arguments_count; position < wanted; ++position)
        arguments[position] = usearch_js_undefined(env);
    return true;
}

/** <tt>forRAM({memoryDomains, cpuClassCeiling, threads, scratchLimit})</tt> → host workers. */
static napi_value usearch_js_executor_for_ram(napi_env env, napi_callback_info info) {
    napi_value config = NULL;
    usearch_outcome_t outcome = {usearch_status_success_k, NULL};
    usearch_executor_t handle = NULL;
    usearch_executor_for_ram_t for_ram = {.executor = &handle, .outcome = &outcome};
    int32_t* ordinals = NULL;
    if (!usearch_js_arguments(env, info, 1, &config) ||
        !usearch_js_size_from_value(env, usearch_js_property(env, config, "threads"), "threads", &for_ram.threads) ||
        !usearch_js_size_from_value(env, usearch_js_property(env, config, "scratchLimit"), "scratchLimit",
                                    &for_ram.scratch_limit) ||
        !usearch_js_cpu_class_from_value(env, usearch_js_property(env, config, "cpuClassCeiling"),
                                         &for_ram.cpu_class_ceiling) ||
        !usearch_js_ordinals_from_value(env, usearch_js_property(env, config, "memoryDomains"), "memoryDomains",
                                        &ordinals, &for_ram.ram.memory_domains_count))
        return NULL;
    for_ram.ram.memory_domains = ordinals;
    usearch_executor_for_ram(&for_ram);
    free(ordinals);
    return usearch_js_executor_adopt(env, &outcome, handle);
}

/** Reads a foreign pointer, crossing as the @c BigInt of its address; absent reads as @c NULL. */
static bool usearch_js_pointer_from_value(napi_env env, napi_value value, char const* field, void** pointer) {
    *pointer = NULL;
    if (usearch_js_value_absent(env, value)) return true;
    uint64_t address = 0;
    bool lossless = false;
    if (napi_get_value_bigint_uint64(env, value, &address, &lossless) != napi_ok || !lossless)
        return usearch_js_throw_field(env, field, "must be a BigInt address");
    *pointer = (void*)(uintptr_t)address;
    return true;
}

/** <tt>forVRAM({devices, gpuClassCeiling, streams, scratchLimit})</tt> → one stream per device. */
static napi_value usearch_js_executor_for_vram(napi_env env, napi_callback_info info) {
    napi_value config = NULL;
    usearch_outcome_t outcome = {usearch_status_success_k, NULL};
    usearch_executor_t handle = NULL;
    usearch_executor_for_vram_t for_vram = {.executor = &handle, .outcome = &outcome};
    int32_t* ordinals = NULL;
    if (!usearch_js_arguments(env, info, 1, &config) ||
        !usearch_js_size_from_value(env, usearch_js_property(env, config, "scratchLimit"), "scratchLimit",
                                    &for_vram.scratch_limit) ||
        !usearch_js_gpu_class_from_value(env, usearch_js_property(env, config, "gpuClassCeiling"),
                                         &for_vram.gpu_class_ceiling) ||
        !usearch_js_ordinals_from_value(env, usearch_js_property(env, config, "devices"), "devices", &ordinals,
                                        &for_vram.vram.devices_count))
        return NULL;
    for_vram.vram.devices = ordinals;

    // The engine reads one stream per device, a length only this side can check.
    napi_value const streams_value = usearch_js_property(env, config, "streams");
    void** streams = NULL;
    uint32_t streams_count = 0;
    if (!usearch_js_value_absent(env, streams_value)) {
        bool is_array = false;
        if (napi_is_array(env, streams_value, &is_array) != napi_ok || !is_array ||
            napi_get_array_length(env, streams_value, &streams_count) != napi_ok) {
            free(ordinals);
            usearch_js_throw_field(env, "streams", "must be an array of BigInt addresses");
            return NULL;
        }
        if (streams_count != for_vram.vram.devices_count) {
            free(ordinals);
            usearch_js_throw(env, usearch_status_invalid_argument_k, "The streams must name one per device");
            return NULL;
        }
        streams = (void**)calloc(streams_count ? streams_count : 1, sizeof(void*));
        if (!streams) {
            free(ordinals);
            usearch_js_throw(env, usearch_status_out_of_memory_k, "Could not allocate the streams");
            return NULL;
        }
        for (uint32_t position = 0; position != streams_count; ++position) {
            napi_value entry = NULL;
            if (napi_get_element(env, streams_value, position, &entry) != napi_ok ||
                !usearch_js_pointer_from_value(env, entry, "streams", &streams[position])) {
                free(streams);
                free(ordinals);
                return NULL;
            }
        }
        for_vram.streams = (void* const*)streams;
    }
    usearch_executor_for_vram(&for_vram);
    free(streams);
    free(ordinals);
    return usearch_js_executor_adopt(env, &outcome, handle);
}

/** Unwraps an @c Executor that was not freed yet; @c NULL after throwing. */
static usearch_js_executor_t* usearch_js_executor_live(napi_env env, napi_value value) {
    usearch_js_addon_t* const addon = usearch_js_addon(env);
    usearch_js_executor_t* const executor = addon ? (usearch_js_executor_t*)usearch_js_unwrap_instance(
                                                        env, value, addon->executor_class, "executor",
                                                        "must be an Executor")
                                                  : NULL;
    // A freed executor would otherwise read as NULL, silently running on the caller's thread.
    if (executor && !executor->handle) {
        usearch_js_throw(env, usearch_status_uninitialized_k, "The Executor was already freed");
        return NULL;
    }
    return executor;
}

static int usearch_js_nvme_class_parse(char const* name) {
    usearch_nvme_class_t nvme_class = usearch_nvme_class_unknown_k;
    return usearch_nvme_class_from_name(usearch_js_name_view(name), &nvme_class) == usearch_status_success_k
               ? (int)nvme_class
               : -1;
}

static bool usearch_js_nvme_class_from_value(napi_env env, napi_value value, usearch_nvme_class_t* result) {
    int nvme_class = usearch_nvme_class_unknown_k;
    if (!usearch_js_value_absent(env, value) &&
        !usearch_js_name_from_value(env, value, "nvmeClass", usearch_js_nvme_class_parse, &nvme_class))
        return false;
    *result = (usearch_nvme_class_t)nvme_class;
    return true;
}

/** <tt>forNVME({paths, memoryDomains, cpuClassCeiling, threads, nvmeClass, scratchLimit})</tt> → one
 *  submission ring per worker. */
static napi_value usearch_js_executor_for_nvme(napi_env env, napi_callback_info info) {
    napi_value config = NULL;
    usearch_outcome_t outcome = {usearch_status_success_k, NULL};
    usearch_executor_t handle = NULL;
    usearch_executor_for_nvme_t for_nvme = {.executor = &handle, .outcome = &outcome};
    usearch_js_paths_arena_t paths = {NULL, 0};
    int32_t* ordinals = NULL;
    if (!usearch_js_arguments(env, info, 1, &config) ||
        !usearch_js_size_from_value(env, usearch_js_property(env, config, "threads"), "threads", &for_nvme.threads) ||
        !usearch_js_size_from_value(env, usearch_js_property(env, config, "scratchLimit"), "scratchLimit",
                                    &for_nvme.scratch_limit) ||
        !usearch_js_cpu_class_from_value(env, usearch_js_property(env, config, "cpuClassCeiling"),
                                         &for_nvme.cpu_class_ceiling) ||
        !usearch_js_nvme_class_from_value(env, usearch_js_property(env, config, "nvmeClass"), &for_nvme.nvme_class) ||
        !usearch_js_ordinals_from_value(env, usearch_js_property(env, config, "memoryDomains"), "memoryDomains",
                                        &ordinals, &for_nvme.ram.memory_domains_count))
        return NULL;
    if (!usearch_js_paths_from_value(env, usearch_js_property(env, config, "paths"), "paths", &paths)) {
        free(ordinals);
        return NULL;
    }
    for_nvme.nvme = (usearch_nvme_options_t) {paths.views, paths.count};
    for_nvme.ram.memory_domains = ordinals;
    usearch_executor_for_nvme(&for_nvme);
    usearch_js_paths_release(&paths);
    free(ordinals);
    return usearch_js_executor_adopt(env, &outcome, handle);
}

/** @c residency → the canonical name of where the executor's calls compute, once closed too. */
static napi_value usearch_js_executor_residency(napi_env env, napi_callback_info info) {
    usearch_js_executor_t const* const executor = (usearch_js_executor_t const*)usearch_js_self(env, info, NULL, NULL,
                                                                                                NULL);
    if (!executor) return NULL;
    return usearch_js_static_string(env, usearch_residency_name(usearch_executor_residency(executor->handle)));
}

static int usearch_js_mood_parse(char const* name) {
    usearch_mood_t mood = usearch_mood_parked_k;
    return usearch_mood_from_name(usearch_js_name_view(name), &mood) == usearch_status_success_k ? (int)mood : -1;
}

/** @c drain(mood) - waits until no call holds the executor, then idles in @p mood; absent parks. */
static napi_value usearch_js_executor_drain(napi_env env, napi_callback_info info) {
    size_t arguments_count = 1;
    napi_value argument = NULL;
    usearch_js_executor_t* const executor = (usearch_js_executor_t*)usearch_js_self(env, info, &arguments_count,
                                                                                    &argument, NULL);
    if (!executor) return NULL;
    int mood = usearch_mood_parked_k;
    if (arguments_count && !usearch_js_value_absent(env, argument) &&
        !usearch_js_name_from_value(env, argument, "mood", usearch_js_mood_parse, &mood))
        return NULL;
    if (!executor->handle) {
        usearch_js_throw(env, usearch_status_uninitialized_k, "The Executor was already freed");
        return NULL;
    }
    usearch_outcome_t outcome = {usearch_status_success_k, NULL};
    usearch_executor_drain_t drain = {.executor = executor->handle, .outcome = &outcome, .mood = (usearch_mood_t)mood};
    usearch_executor_drain(&drain);
    if (!usearch_js_succeeded(env, &outcome)) return NULL;
    return usearch_js_undefined(env);
}

/** @c close() - refuses every later call, waits out the holding call, and releases the workers at
 *  once, open arenas or not, throwing where a device could not finish its work, the executor closed
 *  all the same, or, with nothing changed, from a callback of the call this thread serves; a repeat
 *  does nothing, and the collector frees it. */
static napi_value usearch_js_executor_close(napi_env env, napi_callback_info info) {
    usearch_js_executor_t* const executor = (usearch_js_executor_t*)usearch_js_self(env, info, NULL, NULL, NULL);
    if (!executor) return NULL;
    usearch_outcome_t outcome = {usearch_status_success_k, NULL};
    usearch_executor_close(&(usearch_executor_close_t) {.executor = executor->handle, .outcome = &outcome});
    if (!usearch_js_succeeded(env, &outcome)) return NULL;
    return usearch_js_undefined(env);
}

bool usearch_js_executor_from_value(napi_env env, napi_value value, usearch_executor_t* handle) {
    *handle = NULL;
    if (usearch_js_value_absent(env, value)) return true;
    usearch_js_executor_t const* const executor = usearch_js_executor_live(env, value);
    if (!executor) return false;
    *handle = executor->handle;
    return true;
}

napi_value usearch_js_executor_define(napi_env env) {
    static napi_property_descriptor const properties[] = {
        {"residency", NULL, NULL, usearch_js_executor_residency, NULL, NULL, napi_enumerable, NULL},
        {"drain", NULL, usearch_js_executor_drain, NULL, NULL, NULL, napi_default_method, NULL},
        {"close", NULL, usearch_js_executor_close, NULL, NULL, NULL, napi_default_method, NULL},
        {"free", NULL, usearch_js_executor_close, NULL, NULL, NULL, napi_default_method, NULL},
        {"forRAM", NULL, usearch_js_executor_for_ram, NULL, NULL, NULL, napi_static, NULL},
        {"forVRAM", NULL, usearch_js_executor_for_vram, NULL, NULL, NULL, napi_static, NULL},
        {"forNVME", NULL, usearch_js_executor_for_nvme, NULL, NULL, NULL, napi_static, NULL},
    };
    napi_value executor_class = NULL;
    if (napi_define_class(env, "Executor", NAPI_AUTO_LENGTH, usearch_js_executor_construct, NULL,
                          usearch_js_table_size_(properties), properties, &executor_class) != napi_ok ||
        !usearch_js_class_disposable(env, executor_class)) {
        usearch_js_throw(env, usearch_status_internal_k, "Could not define the Executor class");
        return NULL;
    }
    return executor_class;
}

#pragma endregion Executor

#pragma region Arena

/** Lets go of the executor a GPU arena held, once the arena's memory is freed. */
static void usearch_js_arena_unbind(napi_env env, usearch_js_arena_t* arena) {
    if (!arena->executor_reference) return;
    napi_delete_reference(env, arena->executor_reference);
    arena->executor_reference = NULL;
}

/** Lets go of every view handed out so far, leaving them as they are. */
static void usearch_js_arena_forget(napi_env env, usearch_js_arena_t* arena) {
    for (size_t view_index = 0; view_index != arena->views_count; ++view_index)
        napi_delete_reference(env, arena->views[view_index]);
    arena->views_count = 0;
}

/** Detaches every view still alive over the arena's outputs, which a rewind or a free is about to
 *  end, so an old view throws on use rather than reading memory that changed. */
static void usearch_js_arena_detach(napi_env env, usearch_js_arena_t* arena) {
    for (size_t view_index = 0; view_index != arena->views_count; ++view_index) {
        napi_value buffer = NULL;
        if (napi_get_reference_value(env, arena->views[view_index], &buffer) == napi_ok && buffer)
            napi_detach_arraybuffer(env, buffer);
    }
    usearch_js_arena_forget(env, arena);
}

static void usearch_js_arena_finalize(napi_env env, void* data, void* hint) {
    usearch_js_arena_t* const arena = (usearch_js_arena_t*)data;
    (void)hint;
    if (!arena) return;
    usearch_js_arena_forget(env, arena);
    free(arena->views);
    // JavaScript opens no export and no view outlives its wrapper, so nothing reads it after this.
    usearch_arena_free(arena->handle);
    usearch_js_arena_unbind(env, arena);
    free(arena);
}

static int usearch_js_residency_parse(char const* name) {
    for (int residency = usearch_residency_ram_k; residency <= usearch_residency_nvme_k; ++residency)
        if (!strcmp(name, usearch_residency_name((usearch_residency_t)residency))) return residency;
    return -1;
}

/** <tt>Arena(executor, residency)</tt> - an empty arena for the executor's calls in the residency
 *  they need named, RAM or VRAM, or host pages for the calling thread without either. */
static napi_value usearch_js_arena_construct(napi_env env, napi_callback_info info) {
    size_t arguments_count = 2;
    napi_value self = NULL, arguments[2] = {NULL, NULL};
    if (napi_get_cb_info(env, info, &arguments_count, arguments, &self, NULL) != napi_ok) {
        usearch_js_throw(env, usearch_status_internal_k, "Could not read the Arena arguments");
        return NULL;
    }
    usearch_js_executor_t* executor = NULL;
    int residency = usearch_residency_unknown_k;
    if ((!usearch_js_value_absent(env, arguments[0]) && !(executor = usearch_js_executor_live(env, arguments[0]))) ||
        (!usearch_js_value_absent(env, arguments[1]) &&
         !usearch_js_name_from_value(env, arguments[1], "residency", usearch_js_residency_parse, &residency)))
        return NULL;
    usearch_js_arena_t* const arena = (usearch_js_arena_t*)calloc(1, sizeof(usearch_js_arena_t));
    if (!arena) {
        usearch_js_throw(env, usearch_status_out_of_memory_k, "Could not allocate the Arena");
        return NULL;
    }
    usearch_outcome_t outcome = {usearch_status_success_k, NULL};
    usearch_arena_init_t init = {.arena = &arena->handle,
                                 .executor = executor ? executor->handle : NULL,
                                 .residency = (usearch_residency_t)residency,
                                 .outcome = &outcome};
    usearch_arena_init(&init);
    if (!usearch_js_succeeded(env, &outcome)) {
        free(arena);
        return NULL;
    }
    if (executor && usearch_executor_residency(executor->handle) == usearch_residency_vram_k)
        arena->vram_executor = executor->handle;
    // An executor is freed after its arenas, so the arena holds it until freed.
    if (executor) {
        if (napi_create_reference(env, arguments[0], 1, &arena->executor_reference) != napi_ok) {
            usearch_arena_free(arena->handle);
            free(arena);
            usearch_js_throw(env, usearch_status_internal_k, "Could not hold the Executor");
            return NULL;
        }
    }
    if (napi_wrap(env, self, arena, usearch_js_arena_finalize, NULL, NULL) != napi_ok) {
        usearch_arena_free(arena->handle);
        usearch_js_arena_unbind(env, arena);
        free(arena);
        usearch_js_throw(env, usearch_status_internal_k, "Could not attach the Arena");
        return NULL;
    }
    return self;
}

/** @c residency → the canonical name of the residency the arena was made with. */
static napi_value usearch_js_arena_residency(napi_env env, napi_callback_info info) {
    usearch_js_arena_t const* const arena = (usearch_js_arena_t const*)usearch_js_self(env, info, NULL, NULL, NULL);
    if (!arena) return NULL;
    if (!arena->handle) {
        usearch_js_throw(env, usearch_status_uninitialized_k, "The Arena was already freed");
        return NULL;
    }
    return usearch_js_static_string(env, usearch_residency_name(usearch_arena_residency(arena->handle)));
}

/** @c free() - detaches every view still held over the outputs, then releases the memory once every
 *  deferred call writing it is final; a second call is a no-op. */
static napi_value usearch_js_arena_release(napi_env env, napi_callback_info info) {
    usearch_js_arena_t* const arena = (usearch_js_arena_t*)usearch_js_self(env, info, NULL, NULL, NULL);
    if (!arena) return NULL;
    if (!arena->handle) return usearch_js_undefined(env);
    usearch_js_arena_detach(env, arena);
    usearch_arena_free(arena->handle);
    usearch_js_arena_unbind(env, arena);
    arena->handle = NULL;
    arena->vram_executor = NULL;
    return usearch_js_undefined(env);
}

/** @c close() - refuses every later call naming the arena, waits out the calls writing it, releases
 *  its memory, and detaches every view still held over the outputs, throwing where some could not
 *  be freed, the arena closed all the same, or, with nothing changed, while its outputs are held;
 *  closing again does nothing, and the collector frees the shell that is left. */
static napi_value usearch_js_arena_close(napi_env env, napi_callback_info info) {
    usearch_js_arena_t* const arena = (usearch_js_arena_t*)usearch_js_self(env, info, NULL, NULL, NULL);
    if (!arena) return NULL;
    if (!arena->handle) return usearch_js_undefined(env);
    usearch_outcome_t outcome = {usearch_status_success_k, NULL};
    usearch_arena_close(&(usearch_arena_close_t) {.arena = arena->handle, .outcome = &outcome});
    if (outcome.status != usearch_status_contended_k) {
        usearch_js_arena_detach(env, arena);
        arena->vram_executor = NULL;
    }
    if (!usearch_js_succeeded(env, &outcome)) return NULL;
    return usearch_js_undefined(env);
}

/** Unwraps an @c Arena, leaving its views alone; @c NULL with an exception pending. */
static usearch_js_arena_t* usearch_js_arena_unwrap(napi_env env, napi_value value) {
    usearch_js_addon_t* const addon = usearch_js_addon(env);
    return addon ? (usearch_js_arena_t*)usearch_js_unwrap_instance(env, value, addon->arena_class, "arena",
                                                                   "must be an Arena")
                 : NULL;
}

bool usearch_js_arena_from_value(napi_env env, napi_value value, usearch_executor_t executor, usearch_arena_t* handle) {
    usearch_js_arena_t* const arena = usearch_js_arena_unwrap(env, value);
    if (!arena) return false;
    if (arena->vram_executor && arena->vram_executor != executor) {
        usearch_js_throw(env, usearch_status_device_k, "the arena serves another executor's calls");
        return false;
    }
    *handle = arena->handle;
    return true;
}

/** Whether host code may read @p arena's outputs; throws @c usearch_status_device_k and answers
 *  @c false over CUDA or ROCm device memory. */
static bool usearch_js_arena_host(napi_env env, napi_value arena) {
    usearch_js_arena_t const* const unwrapped = usearch_js_arena_unwrap(env, arena);
    if (!unwrapped) return false;
    int32_t device_type = ARROW_DEVICE_CPU;
    int64_t device_id = -1;
    usearch_arena_device(unwrapped->handle, &device_type, &device_id);
    if (device_type != ARROW_DEVICE_CUDA && device_type != ARROW_DEVICE_ROCM) return true;
    usearch_js_throw(env, usearch_status_device_k, "the outputs are memory the host may not read");
    return false;
}

/** Views @p buffer as @p elements of @p type; half-precision rows read as their bits on a runtime
 *  without @c Float16Array, which a build against newer headers can still be loaded into. */
static napi_status usearch_js_typedarray(napi_env env, napi_typedarray_type type, size_t elements, napi_value buffer,
                                         napi_value* array) {
    napi_status const created = napi_create_typedarray(env, type, elements, buffer, 0, array);
#ifdef NODE_API_HAS_FLOAT16_ARRAY
    if (created != napi_ok && type == napi_float16_array)
        return napi_create_typedarray(env, napi_uint16_array, elements, buffer, 0, array);
#endif
    return created;
}

napi_value usearch_js_arena_view(napi_env env, napi_value arena, napi_typedarray_type type, void* data, size_t bytes,
                                 size_t elements) {
    napi_value buffer = NULL, array = NULL;
    if (!usearch_js_arena_host(env, arena)) return NULL;
    // The non-enumerable `arena` property is what keeps the memory alive while any view of it is.
    napi_property_descriptor const owner = {"arena", NULL, NULL, NULL, NULL, arena, napi_default, NULL};
    bool const empty = !data || !bytes;
    napi_status const created = empty ? napi_create_arraybuffer(env, 0, NULL, &buffer)
                                      : napi_create_external_arraybuffer(env, data, bytes, NULL, NULL, &buffer);
    if (created != napi_ok || napi_define_properties(env, buffer, 1, &owner) != napi_ok ||
        usearch_js_typedarray(env, type, empty ? 0 : elements, buffer, &array) != napi_ok) {
        usearch_js_throw(env, usearch_status_internal_k, "Could not view the arena");
        return NULL;
    }
    // Remember the buffer, empty ones included, so the call rewinding it or a free detaches it.
    usearch_js_arena_t* const held = usearch_js_arena_unwrap(env, arena);
    if (!held) return NULL;
    held->generation = usearch_arena_generation(held->handle);
    if (held->views_count == held->views_capacity) {
        size_t const capacity = held->views_capacity ? held->views_capacity * 2 : 8;
        napi_ref* const grown = (napi_ref*)realloc(held->views, capacity * sizeof(napi_ref));
        if (!grown) {
            usearch_js_throw(env, usearch_status_out_of_memory_k, "Could not remember the arena's view");
            return NULL;
        }
        held->views = grown, held->views_capacity = capacity;
    }
    if (napi_create_reference(env, buffer, 0, &held->views[held->views_count]) != napi_ok) {
        usearch_js_throw(env, usearch_status_internal_k, "Could not remember the arena's view");
        return NULL;
    }
    ++held->views_count;
    return array;
}

napi_value usearch_js_finish_tape(napi_env env, usearch_js_call_t* call, usearch_js_slots_t const* slots) {
    usearch_js_index_call_t const* const index_call = (usearch_js_index_call_t const*)call;
    usearch_tape_view_t const* const tape = &index_call->tape;
    napi_value const arena = slots->arena;
    // The total length below is read from the arena itself, so the host must be able to.
    if (!usearch_js_arena_host(env, arena)) return NULL;
    size_t const entries = index_call->written;
    bool const wide = tape->layout == usearch_tape_layout_u64_k;
    void const* const offsets = wide ? (void const*)tape->offsets.u64 : (void const*)tape->offsets.u32;
    size_t const offsets_count = offsets ? entries + 1 : 0;
    size_t const elements = !offsets_count ? 0
                            : wide         ? (size_t)tape->offsets.u64[entries]
                                           : (size_t)tape->offsets.u32[entries];
    size_t unit_bytes = 1;
    napi_typedarray_type const type = usearch_js_typedarray_of(index_call->dtype, &unit_bytes);
    size_t const scalars = elements * index_call->count;
    napi_value const data = usearch_js_arena_view(env, arena, type, (void*)tape->data,
                                                  usearch_js_row_bytes(index_call->dtype, scalars),
                                                  usearch_js_row_bytes(index_call->dtype, scalars) / unit_bytes);
    napi_value const offsets_view =
        data ? usearch_js_arena_view(env, arena, wide ? napi_biguint64_array : napi_uint32_array, (void*)offsets,
                                     offsets_count * (wide ? sizeof(uint64_t) : sizeof(uint32_t)), offsets_count)
             : NULL;
    if (!offsets_view) return NULL;
    static char const* const names[] = {"data", "offsets", "entries"};
    napi_value const values[] = {data, offsets_view, usearch_js_number(env, entries)};
    return usearch_js_object(env, usearch_js_table_size_(names), names, values);
}

napi_value usearch_js_arena_define(napi_env env) {
    static napi_property_descriptor const properties[] = {
        {"residency", NULL, NULL, usearch_js_arena_residency, NULL, NULL, napi_enumerable, NULL},
        {"close", NULL, usearch_js_arena_close, NULL, NULL, NULL, napi_default_method, NULL},
        {"free", NULL, usearch_js_arena_release, NULL, NULL, NULL, napi_default_method, NULL},
    };
    napi_value arena_class = NULL;
    if (napi_define_class(env, "Arena", NAPI_AUTO_LENGTH, usearch_js_arena_construct, NULL,
                          usearch_js_table_size_(properties), properties, &arena_class) != napi_ok ||
        !usearch_js_class_disposable(env, arena_class)) {
        usearch_js_throw(env, usearch_status_internal_k, "Could not define the Arena class");
        return NULL;
    }
    return arena_class;
}

#pragma endregion Arena

#pragma region Deferred Calls

/** Takes a strong reference to @p value unless it is absent; false if the engine refused it. */
static bool usearch_js_held_open(napi_env env, napi_value value, napi_ref* held) {
    return usearch_js_value_absent(env, value) || napi_create_reference(env, value, 1, held) == napi_ok;
}

/** Drops the strong reference @p held keeps, if any; safe to repeat. */
static void usearch_js_held_close(napi_env env, napi_ref* held) {
    if (*held) napi_delete_reference(env, *held);
    *held = NULL;
}

/** The value @p held keeps, or @c NULL when it keeps none. */
static napi_value usearch_js_held_value(napi_env env, napi_ref held) {
    napi_value value = NULL;
    if (held) napi_get_reference_value(env, held, &value);
    return value;
}

/** Drops every strong reference @p held keeps; safe to repeat. */
static void usearch_js_held_release(napi_env env, usearch_js_held_t* held) {
    usearch_js_held_close(env, &held->receiver), usearch_js_held_close(env, &held->executor);
    usearch_js_held_close(env, &held->arena), usearch_js_held_close(env, &held->stats);
    usearch_js_held_close(env, &held->plan), usearch_js_held_close(env, &held->rows);
    usearch_js_held_close(env, &held->keys), usearch_js_held_close(env, &held->focus);
    usearch_js_held_close(env, &held->sources), usearch_js_held_close(env, &held->targets);
}

/** Takes a strong reference to every value in @p slots; false if the engine refused one. */
static bool usearch_js_held_take(napi_env env, usearch_js_slots_t const* slots, usearch_js_held_t* held) {
    return usearch_js_held_open(env, slots->receiver, &held->receiver) &&
           usearch_js_held_open(env, slots->executor, &held->executor) &&
           usearch_js_held_open(env, slots->arena, &held->arena) &&
           usearch_js_held_open(env, slots->stats, &held->stats) &&
           usearch_js_held_open(env, slots->plan, &held->plan) && usearch_js_held_open(env, slots->rows, &held->rows) &&
           usearch_js_held_open(env, slots->keys, &held->keys) &&
           usearch_js_held_open(env, slots->focus, &held->focus) &&
           usearch_js_held_open(env, slots->sources, &held->sources) &&
           usearch_js_held_open(env, slots->targets, &held->targets);
}

/** Drops what a final call holds and owns, keeping its outcome readable; safe to repeat. */
static void usearch_js_call_release(napi_env env, usearch_js_call_t* call) {
    if (call->opens && call->opens->opener == call) call->opens->opener = NULL;
    call->opens = NULL;
    usearch_js_held_release(env, &call->held);
    for (size_t block = 0; block != usearch_js_owned_k; ++block) {
        free(call->owned[block]);
        call->owned[block] = NULL;
    }
}

/**
 *  @brief Frees a deferred call once its wrapper is collected.
 *
 *  The wrapper stays reachable until its call is final - the TypeScript @c Deferred re-registers it
 *  with the collector until then - so an unfinished call here is a contract breach, and it is left
 *  to leak rather than be freed under the library's feet.
 */
static void usearch_js_deferred_finalize(napi_env env, void* data, void* hint) {
    usearch_js_call_t* const call = (usearch_js_call_t*)data;
    (void)hint;
    if (!call || usearch_outcome_status(&call->outcome) == usearch_status_deferred_k) return;
    usearch_js_call_release(env, call);
    free(call);
}

/** @c CompiledDeferred() - refused unless a deferred submission calls it with the addon's seal. */
static napi_value usearch_js_deferred_construct(napi_env env, napi_callback_info info) {
    napi_value self = NULL;
    if (!usearch_js_sealed(env, info, &self)) {
        usearch_js_throw(env, usearch_status_invalid_argument_k, "A deferred call is made by a deferred receiver");
        return NULL;
    }
    return self;
}

/** @c status() → the canonical name of the call's status, @c deferred until it is final. */
static napi_value usearch_js_deferred_status(napi_env env, napi_callback_info info) {
    usearch_js_call_t* const call = (usearch_js_call_t*)usearch_js_self(env, info, NULL, NULL, NULL);
    if (!call) return NULL;
    return usearch_js_static_string(env, usearch_status_name(usearch_outcome_status(&call->outcome)));
}

/** @c wait() - blocks the calling thread until the call is final. */
static napi_value usearch_js_deferred_wait(napi_env env, napi_callback_info info) {
    usearch_js_call_t* const call = (usearch_js_call_t*)usearch_js_self(env, info, NULL, NULL, NULL);
    if (!call) return NULL;
    usearch_outcome_wait(&call->outcome);
    return usearch_js_undefined(env);
}

/** Whether @p arena still holds the outputs of @p call ; throws and answers @c false once it was
 *  closed or freed, or a later call took it. */
static bool usearch_js_call_current(napi_env env, usearch_js_call_t const* call, napi_value arena) {
    if (!call->generation) return true;
    usearch_js_arena_t const* const unwrapped = usearch_js_arena_unwrap(env, arena);
    if (!unwrapped) return false;
    usearch_outcome_t held = {usearch_status_success_k, NULL};
    usearch_arena_hold_outputs(&(usearch_arena_hold_outputs_t) {.arena = unwrapped->handle, .outcome = &held});
    if (held.status == usearch_status_success_k) {
        if (usearch_arena_generation(unwrapped->handle) != call->generation) held.status = usearch_status_contended_k;
        usearch_arena_release_outputs(unwrapped->handle);
    }
    if (held.status == usearch_status_success_k) return true;
    usearch_js_throw(env, held.status,
                     held.status == usearch_status_uninitialized_k
                         ? "the arena is closed"
                         : "a later call took the arena since this one wrote into it");
    return false;
}

/** Overwrites the reading @p sink with the counters one call reported; an absent one takes none. */
static bool usearch_js_stats_report(napi_env env, napi_value sink, usearch_traversal_stats_t const* stats) {
    if (usearch_js_value_absent(env, sink)) return true;
    if (napi_set_named_property(env, sink, "visitedMembers", usearch_js_number(env, stats->visited_members)) !=
            napi_ok ||
        napi_set_named_property(env, sink, "computedDistances", usearch_js_number(env, stats->computed_distances)) !=
            napi_ok ||
        napi_set_named_property(env, sink, "restarts", usearch_js_number(env, stats->restarts)) != napi_ok ||
        napi_set_named_property(env, sink, "missingHints", usearch_js_number(env, stats->missing_hints)) != napi_ok ||
        napi_set_named_property(env, sink, "seedingDistances", usearch_js_number(env, stats->seeding_distances)) !=
            napi_ok)
        return usearch_js_throw(env, usearch_status_internal_k, "Could not publish the telemetry");
    return true;
}

/** Builds a final call's answer after publishing its telemetry, or throws its failure or the reason
 *  its outputs are gone. */
static napi_value usearch_js_call_finish(napi_env env, usearch_js_call_t* call, usearch_js_slots_t const* slots) {
    if (!usearch_js_succeeded(env, &call->outcome) || !usearch_js_stats_report(env, slots->stats, &call->stats) ||
        !usearch_js_call_current(env, call, slots->arena))
        return NULL;
    return call->finish(env, call, slots);
}

/** @c result() → the verb's answer once the call is final, or its failure thrown; answers once. */
static napi_value usearch_js_deferred_result(napi_env env, napi_callback_info info) {
    usearch_js_call_t* const call = (usearch_js_call_t*)usearch_js_self(env, info, NULL, NULL, NULL);
    if (!call) return NULL;
    if (usearch_outcome_status(&call->outcome) == usearch_status_deferred_k) {
        usearch_js_throw(env, usearch_status_internal_k, "The call is not final yet");
        return NULL;
    }
    if (!call->finish) {
        usearch_js_throw(env, usearch_status_internal_k, "The call already answered");
        return NULL;
    }
    usearch_js_held_t const* const held = &call->held;
    usearch_js_slots_t const slots = {
        .receiver = usearch_js_held_value(env, held->receiver),
        .executor = usearch_js_held_value(env, held->executor),
        .arena = usearch_js_held_value(env, held->arena),
        .stats = usearch_js_held_value(env, held->stats),
        .plan = usearch_js_held_value(env, held->plan),
        .rows = usearch_js_held_value(env, held->rows),
        .keys = usearch_js_held_value(env, held->keys),
        .focus = usearch_js_held_value(env, held->focus),
        .sources = usearch_js_held_value(env, held->sources),
        .targets = usearch_js_held_value(env, held->targets),
    };
    napi_value const result = usearch_js_call_finish(env, call, &slots);
    call->finish = NULL;
    usearch_js_call_release(env, call);
    return result;
}

napi_value usearch_js_deferred_define(napi_env env) {
    static napi_property_descriptor const properties[] = {
        {"status", NULL, usearch_js_deferred_status, NULL, NULL, NULL, napi_default_method, NULL},
        {"wait", NULL, usearch_js_deferred_wait, NULL, NULL, NULL, napi_default_method, NULL},
        {"result", NULL, usearch_js_deferred_result, NULL, NULL, NULL, napi_default_method, NULL},
    };
    napi_value deferred_class = NULL;
    if (napi_define_class(env, "CompiledDeferred", NAPI_AUTO_LENGTH, usearch_js_deferred_construct, NULL,
                          usearch_js_table_size_(properties), properties, &deferred_class) != napi_ok) {
        usearch_js_throw(env, usearch_status_internal_k, "Could not define the CompiledDeferred class");
        return NULL;
    }
    return deferred_class;
}

usearch_js_call_t* usearch_js_call_open(napi_env env, usearch_completion_t completion, usearch_js_call_t* local,
                                        size_t bytes) {
    memset(local, 0, bytes);
    if (completion == usearch_completion_blocking_k) return local;
    usearch_js_call_t* const call = (usearch_js_call_t*)calloc(1, bytes);
    if (!call) usearch_js_throw(env, usearch_status_out_of_memory_k, "Could not allocate the deferred call");
    return call;
}

bool usearch_js_call_hold(napi_env env, usearch_js_call_t* call, usearch_js_call_t const* local,
                          usearch_js_slots_t const* slots, napi_value* deferred) {
    if (call == local) return true;
    usearch_js_addon_t* const addon = usearch_js_addon(env);
    napi_value const instance = addon ? usearch_js_instantiate(env, addon->deferred_class) : NULL;
    bool const holds = instance != NULL && usearch_js_held_take(env, slots, &call->held);
    // The call brings its arena to the next generation, so a blocking one needs none
    if (holds && call->held.arena)
        call->generation = usearch_arena_generation(usearch_js_arena_unwrap(env, slots->arena)->handle) + 1;
    if (holds && napi_wrap(env, instance, call, usearch_js_deferred_finalize, NULL, NULL) == napi_ok) {
        *deferred = instance;
        return true;
    }
    usearch_js_call_release(env, call);
    free(call);
    usearch_js_throw(env, usearch_status_internal_k, "Could not hold the deferred call");
    return false;
}

napi_value usearch_js_call_answer(napi_env env, usearch_js_call_t* call, usearch_js_call_t const* local,
                                  usearch_js_slots_t const* slots, napi_value deferred) {
    // A running call may rewind the arena at any moment, past which no view may read it
    usearch_js_arena_t* const arena = slots->arena ? usearch_js_arena_unwrap(env, slots->arena) : NULL;
    if (arena && (usearch_outcome_status(&call->outcome) == usearch_status_deferred_k ||
                  usearch_arena_generation(arena->handle) != arena->generation))
        usearch_js_arena_detach(env, arena);
    if (call != local) return deferred;
    napi_value const result = usearch_js_call_finish(env, call, slots);
    usearch_js_call_release(env, call);
    return result;
}

void usearch_js_call_abandon(usearch_js_call_t* call, usearch_js_call_t const* local) {
    if (!call) return;
    for (size_t block = 0; block != usearch_js_owned_k; ++block) free(call->owned[block]);
    if (call != local) free(call);
}

/** Frees the engine's plan once the call opening it is final; safe to repeat. The library's free
 *  waits out every later call naming the plan, but the opening one names no handle yet. An exiting
 *  process finalizes a plan's indexes, executor and calls in an order no reference decides, so this
 *  runs before it finalizes any. */
static void usearch_js_plan_release(void* data) {
    usearch_js_plan_t* const plan = data;
    if (plan->opener) {
        usearch_outcome_wait(&plan->opener->outcome);
        plan->opener->opens = NULL;
        plan->opener = NULL;
    }
    if (plan->release) plan->release(plan);
    plan->release = NULL;
}

static void usearch_js_plan_finalize(napi_env env, void* data, void* hint) {
    usearch_js_plan_t* const plan = data;
    (void)hint;
    napi_remove_env_cleanup_hook(env, usearch_js_plan_release, plan);
    usearch_js_plan_release(plan);
    usearch_js_held_release(env, &plan->held);
    free(plan);
}

napi_value usearch_js_index_plan(napi_env env, napi_callback_info info) {
    napi_value value = NULL;
    usearch_js_plan_t* const plan = calloc(1, sizeof(usearch_js_plan_t));
    (void)info;
    if (plan && napi_create_external(env, plan, usearch_js_plan_finalize, NULL, &value) == napi_ok) {
        napi_add_env_cleanup_hook(env, usearch_js_plan_release, plan);
        return value;
    }
    free(plan);
    usearch_js_throw(env, usearch_status_out_of_memory_k, "Could not allocate the plan");
    return NULL;
}

bool usearch_js_plan_from_value(napi_env env, napi_value value, void (*release)(usearch_js_plan_t*),
                                usearch_js_plan_t** plan) {
    void* data = NULL;
    *plan = NULL;
    if (usearch_js_value_absent(env, value)) return true;
    if (napi_get_value_external(env, value, &data) != napi_ok || !data)
        return usearch_js_throw_field(env, "plan", "must be a plan");
    usearch_js_plan_t* const named = data;
    if (named->closed) return usearch_js_throw(env, usearch_status_uninitialized_k, "The plan is closed");
    if (named->release && named->release != release)
        return usearch_js_throw_field(env, "plan", "must be a plan of this verb and modality");
    if (named->opener && usearch_outcome_status(&named->opener->outcome) == usearch_status_deferred_k)
        return usearch_js_throw(env, usearch_status_contended_k, "Another call is opening the plan");
    named->release = release;
    *plan = named;
    return true;
}

bool usearch_js_plan_open(napi_env env, usearch_js_plan_t* plan, usearch_js_slots_t const* slots,
                          usearch_js_call_t* call) {
    // What an earlier call that opened nothing held
    usearch_js_held_release(env, &plan->held);
    if (!usearch_js_held_take(env, slots, &plan->held))
        return usearch_js_throw(env, usearch_status_internal_k, "Could not hold the plan's executor and indexes");
    if (plan->opener) plan->opener->opens = NULL;
    plan->opener = call;
    call->opens = plan;
    return true;
}

napi_value usearch_js_index_plan_progress(napi_env env, napi_callback_info info) {
    napi_value argument = NULL;
    void* data = NULL;
    if (!usearch_js_static_arguments(env, info, 1, &argument)) return NULL;
    if (napi_get_value_external(env, argument, &data) != napi_ok || !data) {
        usearch_js_throw_field(env, "plan", "must be a plan");
        return NULL;
    }
    usearch_js_plan_t const* const plan = data;
    static char const* const names[] = {"phase", "ordinal", "completed", "total"};
    napi_value const values[] = {usearch_js_static_string(env, usearch_phase_name(plan->progress.phase)),
                                 usearch_js_number(env, plan->progress.ordinal),
                                 usearch_js_number(env, plan->progress.completed),
                                 usearch_js_number(env, plan->progress.total)};
    return usearch_js_object(env, usearch_js_table_size_(names), names, values);
}

napi_value usearch_js_index_plan_close(napi_env env, napi_callback_info info) {
    napi_value argument = NULL;
    void* data = NULL;
    if (!usearch_js_static_arguments(env, info, 1, &argument)) return NULL;
    if (napi_get_value_external(env, argument, &data) != napi_ok || !data) {
        usearch_js_throw_field(env, "plan", "must be a plan");
        return NULL;
    }
    usearch_js_plan_t* const plan = data;
    plan->closed = true;
    usearch_js_plan_release(plan);
    usearch_js_held_release(env, &plan->held);
    return usearch_js_undefined(env);
}

#pragma endregion Deferred Calls

#pragma region Library Probes

napi_value usearch_js_version(napi_env env, napi_callback_info info) {
    (void)info;
    return usearch_js_static_string(env, usearch_version_name());
}

/** The list @p read writes, as a string, in a buffer grown until it fits; @c NULL with an exception
 *  pending. */
static napi_value usearch_js_names(napi_env env, size_t (*read)(char*, size_t)) {
    for (size_t capacity = 64;; capacity *= 2) {
        char* const names = (char*)malloc(capacity);
        if (!names) {
            usearch_js_throw(env, usearch_status_out_of_memory_k, "Could not allocate the capability names");
            return NULL;
        }
        size_t const length = read(names, capacity);
        bool const fits = length + 1 < capacity;
        napi_value listed = NULL;
        if (fits) napi_create_string_utf8(env, names, length, &listed);
        free(names);
        if (fits) return listed;
    }
}

napi_value usearch_js_capabilities_compiled(napi_env env, napi_callback_info info) {
    (void)info;
    return usearch_js_names(env, usearch_capabilities_compiled);
}

napi_value usearch_js_capabilities_available(napi_env env, napi_callback_info info) {
    (void)info;
    return usearch_js_names(env, usearch_capabilities_available);
}

/** Answers @p mask as a bigint, since JavaScript's bitwise operators on numbers see 32 bits. */
static napi_value usearch_js_mask(napi_env env, uint64_t mask) {
    napi_value value = NULL;
    napi_create_bigint_uint64(env, mask, &value);
    return value;
}

napi_value usearch_js_dense_dtypes_compiled(napi_env env, napi_callback_info info) {
    (void)info;
    return usearch_js_mask(env, usearch_dense_dtypes_compiled());
}

napi_value usearch_js_shapes_metrics_compiled(napi_env env, napi_callback_info info) {
    (void)info;
    return usearch_js_mask(env, usearch_shapes_metrics_compiled());
}

napi_value usearch_js_shapes_dtypes_compiled(napi_env env, napi_callback_info info) {
    (void)info;
    return usearch_js_mask(env, usearch_shapes_dtypes_compiled());
}

napi_value usearch_js_sequence_metrics_compiled(napi_env env, napi_callback_info info) {
    (void)info;
    return usearch_js_mask(env, usearch_sequence_metrics_compiled());
}

napi_value usearch_js_geospatial_relations_compiled(napi_env env, napi_callback_info info) {
    (void)info;
    return usearch_js_mask(env, usearch_geospatial_relations_compiled());
}

#pragma endregion Library Probes
