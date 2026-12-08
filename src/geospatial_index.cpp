/**
 *  @file src/geospatial_index.cpp
 *  @author Ash Vardanian
 *  @date October 14, 2026
 *  @brief The geospatial modality's C surface: the handle over the picked geospatial variant, every
 *      exported entry point as one forward apiece, and the containment walk only this modality
 *      takes.
 *
 *  The variants' bodies compile in the geospatial class units, never here: a handle reaches its
 *  variant only through the residency table the ladder picked.
 */
#include <iterator> // `std::size` - the relation spellings

#include "basic_index.cuh"

struct usearch_geospatial_index_handle_t {
    using traits_t = geospatial_traits_t;
    using cursor_handle_t = struct usearch_geospatial_cursor_handle_t;
    basic_handle<traits_t> basic;

    /** The calls naming the handle, its plans as children, and its close. */
    fu::lifetime_t lifetime;

    /** Destroys the variant, keeping the shell that refuses later calls; the close does it once. */
    void release() noexcept { basic.release(); }
};

struct usearch_geospatial_cursor_handle_t {
    basic_cursor<usearch_geospatial_index_handle_t> basic;

    /** The executor calls naming the cursor, which its free waits out. */
    fu::lifetime_t lifetime;
};

struct usearch_geospatial_refine_plan_handle_t {
    basic_held_plan<plan_operation_t::refine_k, usearch_geospatial_index_handle_t> held;
};

struct usearch_geospatial_reshard_plan_handle_t {
    basic_held_plan<plan_operation_t::reshard_k, usearch_geospatial_index_handle_t> held;
};

extern "C" {

/** The spelling of each relation, indexed by its value, from the unknown one on. */
static char const* const relation_names_k[] = {"unknown", "near", "visible", "sees", "seen"};

USEARCH_EXPORT char const* usearch_geospatial_relation_name(usearch_geospatial_relation_t relation) {
    std::size_t const value = static_cast<std::size_t>(relation);
    return value < std::size(relation_names_k) ? relation_names_k[value] : "unrecognized";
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
USEARCH_EXPORT void usearch_geospatial_close(usearch_geospatial_index_t index) { close_index(index); }
USEARCH_EXPORT void usearch_geospatial_free(usearch_geospatial_index_t index) { free_index(index); }
USEARCH_EXPORT void usearch_geospatial_reserve(usearch_geospatial_reserve_t* arguments) {
    route<&serve_basic_reserve<usearch_geospatial_reserve_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_clear(usearch_geospatial_clear_t* arguments) {
    route<&serve_basic_clear<usearch_geospatial_clear_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_describe(usearch_geospatial_describe_t* arguments) {
    route<&serve_basic_describe<usearch_geospatial_describe_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_count(usearch_geospatial_count_t* arguments) {
    route<&serve_basic_count<usearch_geospatial_count_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_insert(usearch_geospatial_insert_t* arguments) {
    route<&serve_basic_insert<usearch_geospatial_insert_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_refine(usearch_geospatial_refine_t* arguments) {
    route<&serve_basic_refine<usearch_geospatial_refine_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_health(usearch_geospatial_health_t* arguments) {
    route<&serve_basic_health<usearch_geospatial_health_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_search(usearch_geospatial_search_t* arguments) {
    route<&serve_basic_search<usearch_geospatial_search_t>>(arguments);
}

USEARCH_EXPORT void usearch_geospatial_within(usearch_geospatial_within_t* arguments) {
    route<&serve_basic_within<usearch_geospatial_within_t>>(arguments);
}

USEARCH_EXPORT void usearch_geospatial_get(usearch_geospatial_get_t* arguments) {
    route<&serve_basic_get<usearch_geospatial_get_t>>(arguments);
}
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
USEARCH_EXPORT void usearch_geospatial_reshard(usearch_geospatial_reshard_t* arguments) {
    route<&serve_basic_reshard<usearch_geospatial_index_handle_t, usearch_geospatial_reshard_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_refine_plan_finish(usearch_geospatial_refine_plan_finish_t* arguments) {
    route<&serve_finish_planned<plan_operation_t::refine_k, usearch_geospatial_refine_plan_handle_t,
                                usearch_geospatial_refine_plan_finish_t>>(arguments);
}
USEARCH_EXPORT void usearch_geospatial_reshard_plan_finish(usearch_geospatial_reshard_plan_finish_t* arguments) {
    route<&serve_finish_planned<plan_operation_t::reshard_k, usearch_geospatial_reshard_plan_handle_t,
                                usearch_geospatial_reshard_plan_finish_t>>(arguments);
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

} // extern "C"
