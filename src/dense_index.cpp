/**
 *  @file src/dense_index.cpp
 *  @author Ash Vardanian
 *  @date August 14, 2026
 *  @brief The dense modality's C surface: every exported entry point as one forward apiece.
 */
#include "dense_index.cuh" // `serve_dense_init_ram` - the bodies of the verbs

extern "C" {

USEARCH_EXPORT char const* usearch_dense_metric_name(usearch_dense_metric_t metric) {
    return dense_metric_name(metric);
}

USEARCH_EXPORT usearch_status_t usearch_dense_metric_from_name(usearch_bytes_view_t name,
                                                               usearch_dense_metric_t* metric) {
    return dense_metric_from_name(name, metric);
}

USEARCH_EXPORT void usearch_dense_init_ram(usearch_dense_init_ram_t* arguments) {
    run_alone<&serve_dense_init_ram>(arguments);
}

USEARCH_EXPORT void usearch_dense_init_vram(usearch_dense_init_vram_t* arguments) {
    run_alone<&serve_dense_init_vram>(arguments);
}

USEARCH_EXPORT void usearch_dense_load_ram(usearch_dense_load_ram_t* arguments) {
    route<&serve_dense_load_ram>(arguments);
}

USEARCH_EXPORT void usearch_dense_load_vram(usearch_dense_load_vram_t* arguments) {
    route<&serve_dense_load_vram>(arguments);
}

USEARCH_EXPORT void usearch_dense_load_ram_buffer(usearch_dense_load_ram_buffer_t* arguments) {
    route<&serve_dense_load_ram_buffer>(arguments);
}

USEARCH_EXPORT void usearch_dense_load_vram_buffer(usearch_dense_load_vram_buffer_t* arguments) {
    route<&serve_dense_load_vram_buffer>(arguments);
}

USEARCH_EXPORT void usearch_dense_view_ram(usearch_dense_view_ram_t* arguments) {
    run_alone<&serve_dense_view_ram>(arguments);
}

USEARCH_EXPORT void usearch_dense_view_nvme(usearch_dense_view_nvme_t* arguments) {
    route<&serve_dense_view_nvme>(arguments);
}

USEARCH_EXPORT void usearch_dense_load_nvme(usearch_dense_load_nvme_t* arguments) {
    route<&serve_dense_load_nvme>(arguments);
}

USEARCH_EXPORT void usearch_dense_close(usearch_dense_close_t* arguments) {
    propagate_error(close_index(arguments->index), arguments->outcome);
}

USEARCH_EXPORT void usearch_dense_free(usearch_dense_index_t index) { free_index(index); }

USEARCH_EXPORT void usearch_dense_reserve(usearch_dense_reserve_t* arguments) {
    route<&serve_dense_reserve>(arguments);
}

USEARCH_EXPORT void usearch_dense_clear(usearch_dense_clear_t* arguments) { route<&serve_dense_clear>(arguments); }

USEARCH_EXPORT void usearch_dense_insert(usearch_dense_insert_t* arguments) { route<&serve_dense_insert>(arguments); }

USEARCH_EXPORT void usearch_dense_refine(usearch_dense_refine_t* arguments) { route<&serve_dense_refine>(arguments); }

USEARCH_EXPORT void usearch_dense_refine_plan_finish(usearch_dense_refine_plan_finish_t* arguments) {
    route<&serve_finish_planned<plan_operation_t::refine_k, usearch_dense_refine_plan_handle_t,
                                usearch_dense_refine_plan_finish_t>>(arguments);
}

USEARCH_EXPORT void usearch_dense_refine_plan_free(usearch_dense_refine_plan_t plan) { free_plan(plan); }

USEARCH_EXPORT void usearch_dense_health(usearch_dense_health_t* arguments) { route<&serve_dense_health>(arguments); }

USEARCH_EXPORT void usearch_dense_search(usearch_dense_search_t* arguments) { route<&serve_dense_search>(arguments); }

USEARCH_EXPORT void usearch_dense_count(usearch_dense_count_t* arguments) { route<&serve_dense_count>(arguments); }

USEARCH_EXPORT void usearch_dense_get(usearch_dense_get_t* arguments) { route<&serve_dense_get>(arguments); }

USEARCH_EXPORT void usearch_dense_reshard(usearch_dense_reshard_t* arguments) {
    route<&serve_dense_reshard>(arguments);
}

USEARCH_EXPORT void usearch_dense_reshard_plan_finish(usearch_dense_reshard_plan_finish_t* arguments) {
    route<&serve_finish_planned<plan_operation_t::reshard_k, usearch_dense_reshard_plan_handle_t,
                                usearch_dense_reshard_plan_finish_t>>(arguments);
}

USEARCH_EXPORT void usearch_dense_reshard_plan_free(usearch_dense_reshard_plan_t plan) { free_plan(plan); }

USEARCH_EXPORT void usearch_dense_cursor_init(usearch_dense_cursor_init_t* arguments) {
    run_alone<&serve_dense_cursor_init>(arguments);
}

USEARCH_EXPORT void usearch_dense_cursor_next(usearch_dense_cursor_next_t* arguments) {
    route<&serve_dense_cursor_next>(arguments);
}

USEARCH_EXPORT void usearch_dense_cursor_free(usearch_dense_cursor_t cursor) { free_after_calls(cursor); }

USEARCH_EXPORT void usearch_dense_sample(usearch_dense_sample_t* arguments) { route<&serve_dense_sample>(arguments); }

USEARCH_EXPORT void usearch_dense_search_stream_init(usearch_dense_search_stream_init_t* arguments) {
    run_alone<&serve_dense_search_stream_init>(arguments);
}

USEARCH_EXPORT void usearch_dense_search_stream_next(usearch_dense_search_stream_next_t* arguments) {
    route<&serve_dense_search_stream_next>(arguments);
}

USEARCH_EXPORT void usearch_dense_search_stream_free(usearch_dense_search_stream_t) {}

USEARCH_EXPORT void usearch_dense_save(usearch_dense_save_t* arguments) { route<&serve_dense_save>(arguments); }

USEARCH_EXPORT void usearch_dense_save_buffer(usearch_dense_save_buffer_t* arguments) {
    route<&serve_dense_save_buffer>(arguments);
}

USEARCH_EXPORT void usearch_dense_metadata_read(usearch_dense_metadata_read_t* arguments) {
    route<&serve_dense_metadata_read>(arguments);
}

USEARCH_EXPORT void usearch_dense_metadata_read_buffer(usearch_dense_metadata_read_buffer_t* arguments) {
    route<&serve_dense_metadata_read_buffer>(arguments);
}

USEARCH_EXPORT void usearch_dense_describe(usearch_dense_describe_t* arguments) {
    route<&serve_dense_describe>(arguments);
}

USEARCH_EXPORT void usearch_dense_multiply(usearch_dense_multiply_t* arguments) {
    route<&serve_dense_multiply>(arguments);
}

USEARCH_EXPORT void usearch_dense_maxsim(usearch_dense_maxsim_t* arguments) { route<&serve_dense_maxsim>(arguments); }

} // extern "C"
