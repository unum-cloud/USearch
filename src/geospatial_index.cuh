/**
 *  @file src/geospatial_index.cuh
 *  @author Ash Vardanian
 *  @date October 14, 2026
 *  @brief The geospatial modality's handle over the picked geospatial variant, its cursor and
 *      plans, and the relation spellings.
 *
 *  The variants' bodies compile in the geospatial class units, never here: a handle reaches its
 *  variant only through the residency table the ladder picked.
 */
#pragma once

#include <iterator> // `std::size` - the relation spellings

#include "basic_index.cuh"

struct usearch_geospatial_index_handle_t {
    using traits_t = geospatial_traits_t;
    using cursor_handle_t = struct usearch_geospatial_cursor_handle_t;
    basic_handle<traits_t> basic;

    /** The calls naming the handle, its plans as children, and its close. */
    fu::lifetime_t lifetime;

    usearch_geospatial_index_handle_t(basic_variant_tables<traits_t> picked, void* created) noexcept
        : basic(picked, created) {}

    /** Destroys the variant, keeping the shell that refuses later calls, and answers whether its
     *  devices finished; the close does it once. */
    util::status_t release() noexcept { return basic.release(); }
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

/** The spelling of each relation, indexed by its value, from the unknown one on. */
inline constexpr char const* relation_names_k[] = {"unknown", "near", "visible", "sees", "seen"};

inline static char const* geospatial_relation_name(usearch_geospatial_relation_t relation) noexcept {
    std::size_t const value = static_cast<std::size_t>(relation);
    return value < std::size(relation_names_k) ? relation_names_k[value] : "unrecognized";
}
