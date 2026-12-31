/**
 *  @file src/geospatial_index.cpp
 *  @author Ash Vardanian
 *  @date October 14, 2026
 *  @brief The geospatial modality's C surface: every exported entry point as one forward apiece.
 */
#include "geospatial_index.cuh" // `serve_basic_init_ram` - the bodies of the verbs

extern "C" {

USEARCH_EXPORT char const* usearch_geospatial_relation_name(usearch_geospatial_relation_t relation) {
    return geospatial_relation_name(relation);
}

USEARCH_EXPORT void usearch_geospatial_init_ram(usearch_geospatial_init_ram_t* arguments) {
    run_alone<&serve_basic_init_ram<usearch_geospatial_init_ram_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_init_vram(usearch_geospatial_init_vram_t* arguments) {
    run_alone<&serve_basic_init_vram<usearch_geospatial_init_vram_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_load_ram(usearch_geospatial_load_ram_t* arguments) {
    route<&serve_basic_load_ram<usearch_geospatial_load_ram_t, std::string_view>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_load_ram_buffer(usearch_geospatial_load_ram_buffer_t* arguments) {
    route<&serve_basic_load_ram<usearch_geospatial_load_ram_buffer_t, util::bytes_view_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_load_vram(usearch_geospatial_load_vram_t* arguments) {
    route<&serve_basic_load_vram<usearch_geospatial_load_vram_t, std::string_view>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_load_vram_buffer(usearch_geospatial_load_vram_buffer_t* arguments) {
    route<&serve_basic_load_vram<usearch_geospatial_load_vram_buffer_t, util::bytes_view_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_view_ram(usearch_geospatial_view_ram_t* arguments) {
    run_alone<&serve_basic_view_ram<usearch_geospatial_view_ram_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_view_nvme(usearch_geospatial_view_nvme_t* arguments) {
    route<&serve_basic_view_nvme<usearch_geospatial_view_nvme_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_close(usearch_geospatial_close_t* arguments) {
    propagate_error(close_index(arguments->index), arguments->outcome);
}
USEARCH_EXPORT void usearch_geospatial_free(usearch_geospatial_index_t index) { free_index(index); }
USEARCH_EXPORT void usearch_geospatial_reserve(usearch_geospatial_reserve_t* arguments) {
    route<&serve_basic_reserve<usearch_geospatial_reserve_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_clear(usearch_geospatial_clear_t* arguments) {
    route<&serve_basic_clear<usearch_geospatial_clear_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_insert(usearch_geospatial_insert_t* arguments) {
    route<&serve_basic_insert<usearch_geospatial_insert_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_refine(usearch_geospatial_refine_t* arguments) {
    route<&serve_basic_refine<usearch_geospatial_refine_t>>(arguments);
}

USEARCH_EXPORT void usearch_geospatial_refine_plan_finish(usearch_geospatial_refine_plan_finish_t* arguments) {
    route<&serve_finish_planned<plan_operation_t::refine_k, usearch_geospatial_refine_plan_handle_t,
                                usearch_geospatial_refine_plan_finish_t>>(arguments);
}

USEARCH_EXPORT void usearch_geospatial_refine_plan_free(usearch_geospatial_refine_plan_t plan) { free_plan(plan); }

USEARCH_EXPORT void usearch_geospatial_health(usearch_geospatial_health_t* arguments) {
    route<&serve_basic_health<usearch_geospatial_health_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_search(usearch_geospatial_search_t* arguments) {
    route<&serve_basic_search<usearch_geospatial_search_t>>(arguments);
}

USEARCH_EXPORT void usearch_geospatial_within(usearch_geospatial_within_t* arguments) {
    route<&serve_basic_within<usearch_geospatial_within_t>>(arguments);
}

USEARCH_EXPORT void usearch_geospatial_count(usearch_geospatial_count_t* arguments) {
    route<&serve_basic_count<usearch_geospatial_count_t>>(arguments);
}

USEARCH_EXPORT void usearch_geospatial_get(usearch_geospatial_get_t* arguments) {
    route<&serve_basic_get<usearch_geospatial_get_t>>(arguments);
}

USEARCH_EXPORT void usearch_geospatial_reshard(usearch_geospatial_reshard_t* arguments) {
    route<&serve_basic_reshard<usearch_geospatial_index_handle_t, usearch_geospatial_reshard_t>>(arguments);
}

USEARCH_EXPORT void usearch_geospatial_reshard_plan_finish(usearch_geospatial_reshard_plan_finish_t* arguments) {
    route<&serve_finish_planned<plan_operation_t::reshard_k, usearch_geospatial_reshard_plan_handle_t,
                                usearch_geospatial_reshard_plan_finish_t>>(arguments);
}

USEARCH_EXPORT void usearch_geospatial_reshard_plan_free(usearch_geospatial_reshard_plan_t plan) { free_plan(plan); }

USEARCH_EXPORT void usearch_geospatial_cursor_init(usearch_geospatial_cursor_init_t* arguments) {
    run_alone<&serve_basic_cursor_init<usearch_geospatial_cursor_init_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_cursor_next(usearch_geospatial_cursor_next_t* arguments) {
    route<&serve_basic_cursor_next<usearch_geospatial_cursor_next_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_cursor_free(usearch_geospatial_cursor_t cursor) { free_after_calls(cursor); }
USEARCH_EXPORT void usearch_geospatial_sample(usearch_geospatial_sample_t* arguments) {
    route<&serve_basic_sample<usearch_geospatial_sample_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_save(usearch_geospatial_save_t* arguments) {
    route<&serve_basic_save<usearch_geospatial_save_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_save_buffer(usearch_geospatial_save_buffer_t* arguments) {
    route<&serve_basic_save_buffer<usearch_geospatial_save_buffer_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_metadata_read(usearch_geospatial_metadata_read_t* arguments) {
    route<&serve_basic_metadata_read<geospatial_traits_t, usearch_geospatial_metadata_read_t, std::string_view>>(
        arguments);
}
USEARCH_EXPORT void usearch_geospatial_metadata_read_buffer(usearch_geospatial_metadata_read_buffer_t* arguments) {
    route<
        &serve_basic_metadata_read<geospatial_traits_t, usearch_geospatial_metadata_read_buffer_t, util::bytes_view_t>>(
        arguments);
}

USEARCH_EXPORT void usearch_geospatial_describe(usearch_geospatial_describe_t* arguments) {
    route<&serve_basic_describe<usearch_geospatial_describe_t>>(arguments);
}

} // extern "C"
