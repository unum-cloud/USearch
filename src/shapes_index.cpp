/**
 *  @file src/shapes_index.cpp
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief The shapes modality's C surface: the handle over the picked shapes variant, and every
 *      exported entry point as one forward apiece.
 *
 *  The variants' bodies compile in the shapes class units, never here: a handle reaches its variant
 *  only through the residency table the ladder picked.
 */
#include "basic_index.cuh"

struct usearch_shapes_index_handle_t {
    using traits_t = shapes_traits_t;
    using cursor_handle_t = struct usearch_shapes_cursor_handle_t;
    basic_handle<traits_t> basic;

    /** The calls naming the handle, its plans as children, and its close. */
    fu::lifetime_t lifetime;

    /** Destroys the variant, keeping the shell that refuses later calls; the close does it once. */
    void release() noexcept { basic.release(); }
};

struct usearch_shapes_cursor_handle_t {
    basic_cursor<usearch_shapes_index_handle_t> basic;

    /** The executor calls naming the cursor, which its free waits out. */
    fu::lifetime_t lifetime;
};

struct usearch_shapes_refine_plan_handle_t {
    basic_held_plan<plan_operation_t::refine_k, usearch_shapes_index_handle_t> held;
};

struct usearch_shapes_reshard_plan_handle_t {
    basic_held_plan<plan_operation_t::reshard_k, usearch_shapes_index_handle_t> held;
};

extern "C" {

USEARCH_EXPORT char const* usearch_shapes_metric_name(usearch_shapes_metric_t metric) {
    if (metric == usearch_shapes_metric_unknown_k) return "unknown";
    std::string_view const token = token_of(metric);
    // Every token is a string literal, so its data ends in a terminator.
    return token.empty() ? "unrecognized" : token.data();
}
USEARCH_EXPORT usearch_status_t usearch_shapes_metric_from_name(usearch_bytes_view_t name,
                                                                usearch_shapes_metric_t* metric) {
    if (as_text(name) == "unknown") return *metric = usearch_shapes_metric_unknown_k, usearch_status_success_k;
    usearch_shapes_metric_t const parsed = shapes_metric_of(as_text(name));
    if (parsed == usearch_shapes_metric_unknown_k) return usearch_status_invalid_argument_k;
    return *metric = parsed, usearch_status_success_k;
}
USEARCH_EXPORT void usearch_shapes_init_ram(usearch_shapes_init_ram_t* arguments) {
    run_alone<&serve_basic_init_ram<usearch_shapes_init_ram_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_init_vram(usearch_shapes_init_vram_t* arguments) {
    run_alone<&serve_basic_init_vram<usearch_shapes_init_vram_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_load_ram(usearch_shapes_load_ram_t* arguments) {
    route<&serve_basic_load_ram<usearch_shapes_load_ram_t, std::string_view>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_load_ram_buffer(usearch_shapes_load_ram_buffer_t* arguments) {
    route<&serve_basic_load_ram<usearch_shapes_load_ram_buffer_t, util::bytes_view_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_load_vram(usearch_shapes_load_vram_t* arguments) {
    route<&serve_basic_load_vram<usearch_shapes_load_vram_t, std::string_view>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_load_vram_buffer(usearch_shapes_load_vram_buffer_t* arguments) {
    route<&serve_basic_load_vram<usearch_shapes_load_vram_buffer_t, util::bytes_view_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_view_ram(usearch_shapes_view_ram_t* arguments) {
    run_alone<&serve_basic_view_ram<usearch_shapes_view_ram_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_view_nvme(usearch_shapes_view_nvme_t* arguments) {
    route<&serve_basic_view_nvme<usearch_shapes_view_nvme_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_close(usearch_shapes_index_t index) { close_index(index); }
USEARCH_EXPORT void usearch_shapes_free(usearch_shapes_index_t index) { free_index(index); }
USEARCH_EXPORT void usearch_shapes_reserve(usearch_shapes_reserve_t* arguments) {
    route<&serve_basic_reserve<usearch_shapes_reserve_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_clear(usearch_shapes_clear_t* arguments) {
    route<&serve_basic_clear<usearch_shapes_clear_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_describe(usearch_shapes_describe_t* arguments) {
    route<&serve_basic_describe<usearch_shapes_describe_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_count(usearch_shapes_count_t* arguments) {
    route<&serve_basic_count<usearch_shapes_count_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_insert(usearch_shapes_insert_t* arguments) {
    route<&serve_basic_insert<usearch_shapes_insert_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_refine(usearch_shapes_refine_t* arguments) {
    route<&serve_basic_refine<usearch_shapes_refine_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_health(usearch_shapes_health_t* arguments) {
    route<&serve_basic_health<usearch_shapes_health_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_search(usearch_shapes_search_t* arguments) {
    route<&serve_basic_search<usearch_shapes_search_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_get(usearch_shapes_get_t* arguments) {
    route<&serve_basic_get<usearch_shapes_get_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_cursor_init(usearch_shapes_cursor_init_t* arguments) {
    run_alone<&serve_basic_cursor_init<usearch_shapes_cursor_init_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_cursor_next(usearch_shapes_cursor_next_t* arguments) {
    route<&serve_basic_cursor_next<usearch_shapes_cursor_next_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_cursor_free(usearch_shapes_cursor_t cursor) { free_after_calls(cursor); }
USEARCH_EXPORT void usearch_shapes_sample(usearch_shapes_sample_t* arguments) {
    route<&serve_basic_sample<usearch_shapes_sample_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_reshard(usearch_shapes_reshard_t* arguments) {
    route<&serve_basic_reshard<usearch_shapes_index_handle_t, usearch_shapes_reshard_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_refine_plan_finish(usearch_shapes_refine_plan_finish_t* arguments) {
    route<&serve_finish_planned<plan_operation_t::refine_k, usearch_shapes_refine_plan_handle_t,
                                usearch_shapes_refine_plan_finish_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_reshard_plan_finish(usearch_shapes_reshard_plan_finish_t* arguments) {
    route<&serve_finish_planned<plan_operation_t::reshard_k, usearch_shapes_reshard_plan_handle_t,
                                usearch_shapes_reshard_plan_finish_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_save(usearch_shapes_save_t* arguments) {
    route<&serve_basic_save<usearch_shapes_save_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_save_buffer(usearch_shapes_save_buffer_t* arguments) {
    route<&serve_basic_save_buffer<usearch_shapes_save_buffer_t>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_metadata_read(usearch_shapes_metadata_read_t* arguments) {
    route<&serve_basic_metadata_read<shapes_traits_t, usearch_shapes_metadata_read_t, std::string_view>>(arguments);
}
USEARCH_EXPORT void usearch_shapes_metadata_read_buffer(usearch_shapes_metadata_read_buffer_t* arguments) {
    route<&serve_basic_metadata_read<shapes_traits_t, usearch_shapes_metadata_read_buffer_t, util::bytes_view_t>>(
        arguments);
}

} // extern "C"
