/**
 *  @file src/sequence_index.cpp
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief The sequence modality's C surface: every exported entry point as one forward apiece.
 */
#include "sequence_index.cuh" // `serve_basic_init_ram` - the bodies of the verbs

extern "C" {

USEARCH_EXPORT char const* usearch_sequence_metric_name(usearch_sequence_metric_t metric) {
    return sequence_metric_name(metric);
}
USEARCH_EXPORT usearch_status_t usearch_sequence_metric_from_name(usearch_bytes_view_t name,
                                                                  usearch_sequence_metric_t* metric) {
    return sequence_metric_from_name(name, metric);
}
USEARCH_EXPORT void usearch_sequence_init_ram(usearch_sequence_init_ram_t* arguments) {
    run_alone<&serve_basic_init_ram<usearch_sequence_init_ram_t>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_init_vram(usearch_sequence_init_vram_t* arguments) {
    run_alone<&serve_basic_init_vram<usearch_sequence_init_vram_t>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_load_ram(usearch_sequence_load_ram_t* arguments) {
    route<&serve_basic_load_ram<usearch_sequence_load_ram_t, std::string_view>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_load_ram_buffer(usearch_sequence_load_ram_buffer_t* arguments) {
    route<&serve_basic_load_ram<usearch_sequence_load_ram_buffer_t, util::bytes_view_t>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_load_vram(usearch_sequence_load_vram_t* arguments) {
    route<&serve_basic_load_vram<usearch_sequence_load_vram_t, std::string_view>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_load_vram_buffer(usearch_sequence_load_vram_buffer_t* arguments) {
    route<&serve_basic_load_vram<usearch_sequence_load_vram_buffer_t, util::bytes_view_t>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_view_ram(usearch_sequence_view_ram_t* arguments) {
    run_alone<&serve_basic_view_ram<usearch_sequence_view_ram_t>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_view_nvme(usearch_sequence_view_nvme_t* arguments) {
    route<&serve_basic_view_nvme<usearch_sequence_view_nvme_t>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_close(usearch_sequence_close_t* arguments) {
    propagate_error(close_index(arguments->index), arguments->outcome);
}
USEARCH_EXPORT void usearch_sequence_free(usearch_sequence_index_t index) { free_index(index); }
USEARCH_EXPORT void usearch_sequence_reserve(usearch_sequence_reserve_t* arguments) {
    route<&serve_basic_reserve<usearch_sequence_reserve_t>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_clear(usearch_sequence_clear_t* arguments) {
    route<&serve_basic_clear<usearch_sequence_clear_t>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_insert(usearch_sequence_insert_t* arguments) {
    route<&serve_basic_insert<usearch_sequence_insert_t>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_refine(usearch_sequence_refine_t* arguments) {
    route<&serve_basic_refine<usearch_sequence_refine_t>>(arguments);
}

USEARCH_EXPORT void usearch_sequence_refine_plan_finish(usearch_sequence_refine_plan_finish_t* arguments) {
    route<&serve_finish_planned<plan_operation_t::refine_k, usearch_sequence_refine_plan_handle_t,
                                usearch_sequence_refine_plan_finish_t>>(arguments);
}

USEARCH_EXPORT void usearch_sequence_refine_plan_free(usearch_sequence_refine_plan_t plan) { free_plan(plan); }

USEARCH_EXPORT void usearch_sequence_health(usearch_sequence_health_t* arguments) {
    route<&serve_basic_health<usearch_sequence_health_t>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_search(usearch_sequence_search_t* arguments) {
    route<&serve_basic_search<usearch_sequence_search_t>>(arguments);
}

USEARCH_EXPORT void usearch_sequence_count(usearch_sequence_count_t* arguments) {
    route<&serve_basic_count<usearch_sequence_count_t>>(arguments);
}

USEARCH_EXPORT void usearch_sequence_get(usearch_sequence_get_t* arguments) {
    route<&serve_basic_get<usearch_sequence_get_t>>(arguments);
}

USEARCH_EXPORT void usearch_sequence_reshard(usearch_sequence_reshard_t* arguments) {
    route<&serve_basic_reshard<usearch_sequence_index_handle_t, usearch_sequence_reshard_t>>(arguments);
}

USEARCH_EXPORT void usearch_sequence_reshard_plan_finish(usearch_sequence_reshard_plan_finish_t* arguments) {
    route<&serve_finish_planned<plan_operation_t::reshard_k, usearch_sequence_reshard_plan_handle_t,
                                usearch_sequence_reshard_plan_finish_t>>(arguments);
}

USEARCH_EXPORT void usearch_sequence_reshard_plan_free(usearch_sequence_reshard_plan_t plan) { free_plan(plan); }

USEARCH_EXPORT void usearch_sequence_cursor_init(usearch_sequence_cursor_init_t* arguments) {
    run_alone<&serve_basic_cursor_init<usearch_sequence_cursor_init_t>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_cursor_next(usearch_sequence_cursor_next_t* arguments) {
    route<&serve_basic_cursor_next<usearch_sequence_cursor_next_t>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_cursor_free(usearch_sequence_cursor_t cursor) { free_after_calls(cursor); }
USEARCH_EXPORT void usearch_sequence_sample(usearch_sequence_sample_t* arguments) {
    route<&serve_basic_sample<usearch_sequence_sample_t>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_save(usearch_sequence_save_t* arguments) {
    route<&serve_basic_save<usearch_sequence_save_t>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_save_buffer(usearch_sequence_save_buffer_t* arguments) {
    route<&serve_basic_save_buffer<usearch_sequence_save_buffer_t>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_metadata_read(usearch_sequence_metadata_read_t* arguments) {
    route<&serve_basic_metadata_read<sequence_traits_t, usearch_sequence_metadata_read_t, std::string_view>>(arguments);
}
USEARCH_EXPORT void usearch_sequence_metadata_read_buffer(usearch_sequence_metadata_read_buffer_t* arguments) {
    route<&serve_basic_metadata_read<sequence_traits_t, usearch_sequence_metadata_read_buffer_t, util::bytes_view_t>>(
        arguments);
}

USEARCH_EXPORT void usearch_sequence_describe(usearch_sequence_describe_t* arguments) {
    route<&serve_basic_describe<usearch_sequence_describe_t>>(arguments);
}

} // extern "C"
