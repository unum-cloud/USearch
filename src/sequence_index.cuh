/**
 *  @file src/sequence_index.cuh
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief The sequence modality's handle over the picked sequence variant, its cursor and plans,
 *      and the metric spellings both ways.
 *
 *  The variants' bodies compile in the sequence class units, never here: a handle reaches its
 *  variant only through the residency table the ladder picked.
 */
#pragma once

#include "basic_index.cuh"

struct usearch_sequence_index_handle_t {
    using traits_t = sequence_traits_t;
    using cursor_handle_t = struct usearch_sequence_cursor_handle_t;
    basic_handle<traits_t> basic;

    /** The calls naming the handle, its plans as children, and its close. */
    fu::lifetime_t lifetime;

    usearch_sequence_index_handle_t(basic_variant_tables<traits_t> picked, void* created) noexcept
        : basic(picked, created) {}

    /** Destroys the variant, keeping the shell that refuses later calls, and answers whether its
     *  devices finished; the close does it once. */
    util::status_t release() noexcept { return basic.release(); }
};

struct usearch_sequence_cursor_handle_t {
    basic_cursor<usearch_sequence_index_handle_t> basic;

    /** The executor calls naming the cursor, which its free waits out. */
    fu::lifetime_t lifetime;
};

struct usearch_sequence_refine_plan_handle_t {
    basic_held_plan<plan_operation_t::refine_k, usearch_sequence_index_handle_t> held;
};

struct usearch_sequence_reshard_plan_handle_t {
    basic_held_plan<plan_operation_t::reshard_k, usearch_sequence_index_handle_t> held;
};

inline static char const* sequence_metric_name(usearch_sequence_metric_t metric) noexcept {
    if (metric == usearch_sequence_metric_unknown_k) return "unknown";
    std::string_view const token = token_of(metric);
    // Every token is a string literal, so its data ends in a terminator.
    return token.empty() ? "unrecognized" : token.data();
}

inline static usearch_status_t sequence_metric_from_name(usearch_bytes_view_t name,
                                                         usearch_sequence_metric_t* metric) noexcept {
    if (as_text(name) == "unknown") return *metric = usearch_sequence_metric_unknown_k, usearch_status_success_k;
    usearch_sequence_metric_t const parsed = sequence_metric_of(as_text(name));
    if (parsed == usearch_sequence_metric_unknown_k) return usearch_status_invalid_argument_k;
    return *metric = parsed, usearch_status_success_k;
}
