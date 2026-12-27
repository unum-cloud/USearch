/**
 *  @file src/outputs.hpp
 *  @author Ash Vardanian
 *  @date December 27, 2026
 *  @brief The outputs of every call an executor can run, cleared before anything may refuse it; the
 *      engine's router and the stand-in's share these.
 */
#pragma once

#include "usearch/usearch.h" // `usearch_dense_search_t` & kin - every modality's argument structures

namespace unum {
namespace usearch {

/** Leaves what @p output points to null or zero, when the caller asked for it. */
template <typename output_type_>
void clear(output_type_* output) noexcept {
    if (output) *output = {};
}

/* One overload per call with outputs. The `plan` of a long one is an input too, so it stays. */

#pragma region Dense

inline void clear_outputs(usearch_dense_load_ram_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_dense_load_ram_buffer_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_dense_load_vram_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_dense_load_vram_buffer_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_dense_load_nvme_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_dense_view_nvme_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_dense_describe_t const& call) noexcept { clear(call.description); }
inline void clear_outputs(usearch_dense_count_t const& call) noexcept { clear(call.entries); }
inline void clear_outputs(usearch_dense_health_t const& call) noexcept { clear(call.reachability); }
inline void clear_outputs(usearch_dense_insert_t const& call) noexcept { clear(call.stats); }
inline void clear_outputs(usearch_dense_search_t const& call) noexcept { clear(call.matches), clear(call.stats); }
inline void clear_outputs(usearch_dense_search_stream_next_t const& call) noexcept { clear(call.matches); }
inline void clear_outputs(usearch_dense_multiply_t const& call) noexcept {
    clear(call.products), clear(call.written), clear(call.required), clear(call.stats);
}
inline void clear_outputs(usearch_dense_maxsim_t const& call) noexcept {
    clear(call.matches), clear(call.written), clear(call.required), clear(call.stats);
}
inline void clear_outputs(usearch_dense_get_t const& call) noexcept { clear(call.vectors), clear(call.written); }
inline void clear_outputs(usearch_dense_cursor_next_t const& call) noexcept {
    clear(call.keys), clear(call.links), clear(call.written);
}
inline void clear_outputs(usearch_dense_sample_t const& call) noexcept {
    clear(call.keys), clear(call.entry_ordinals), clear(call.parents), clear(call.coordinates), clear(call.written),
        clear(call.stats);
}
inline void clear_outputs(usearch_dense_refine_t const& call) noexcept {
    clear(call.report), clear(call.stats), clear(call.phase);
}
inline void clear_outputs(usearch_dense_refine_plan_finish_t const& call) noexcept { clear(call.report); }
inline void clear_outputs(usearch_dense_reshard_t const& call) noexcept {
    clear(call.report), clear(call.stats), clear(call.phase);
}
inline void clear_outputs(usearch_dense_reshard_plan_finish_t const& call) noexcept { clear(call.report); }
inline void clear_outputs(usearch_dense_save_buffer_t const& call) noexcept { clear(call.monolith); }
inline void clear_outputs(usearch_dense_metadata_read_t const& call) noexcept { clear(call.metadata); }
inline void clear_outputs(usearch_dense_metadata_read_buffer_t const& call) noexcept { clear(call.metadata); }

#pragma endregion Dense

#pragma region Sequence

inline void clear_outputs(usearch_sequence_load_ram_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_sequence_load_ram_buffer_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_sequence_load_vram_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_sequence_load_vram_buffer_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_sequence_view_nvme_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_sequence_describe_t const& call) noexcept { clear(call.description); }
inline void clear_outputs(usearch_sequence_count_t const& call) noexcept { clear(call.key_stats); }
inline void clear_outputs(usearch_sequence_health_t const& call) noexcept { clear(call.reachability); }
inline void clear_outputs(usearch_sequence_insert_t const& call) noexcept { clear(call.stats); }
inline void clear_outputs(usearch_sequence_search_t const& call) noexcept { clear(call.matches), clear(call.stats); }
inline void clear_outputs(usearch_sequence_get_t const& call) noexcept { clear(call.sequences), clear(call.written); }
inline void clear_outputs(usearch_sequence_cursor_next_t const& call) noexcept {
    clear(call.keys), clear(call.links), clear(call.written);
}
inline void clear_outputs(usearch_sequence_sample_t const& call) noexcept {
    clear(call.keys), clear(call.entry_ordinals), clear(call.parents), clear(call.coordinates), clear(call.written),
        clear(call.stats);
}
inline void clear_outputs(usearch_sequence_refine_t const& call) noexcept {
    clear(call.report), clear(call.stats), clear(call.phase);
}
inline void clear_outputs(usearch_sequence_refine_plan_finish_t const& call) noexcept { clear(call.report); }
inline void clear_outputs(usearch_sequence_reshard_t const& call) noexcept {
    clear(call.report), clear(call.stats), clear(call.phase);
}
inline void clear_outputs(usearch_sequence_reshard_plan_finish_t const& call) noexcept { clear(call.report); }
inline void clear_outputs(usearch_sequence_save_buffer_t const& call) noexcept { clear(call.monolith); }
inline void clear_outputs(usearch_sequence_metadata_read_t const& call) noexcept { clear(call.metadata); }
inline void clear_outputs(usearch_sequence_metadata_read_buffer_t const& call) noexcept { clear(call.metadata); }

#pragma endregion Sequence

#pragma region Shapes

inline void clear_outputs(usearch_shapes_load_ram_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_shapes_load_ram_buffer_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_shapes_load_vram_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_shapes_load_vram_buffer_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_shapes_view_nvme_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_shapes_describe_t const& call) noexcept { clear(call.description); }
inline void clear_outputs(usearch_shapes_count_t const& call) noexcept { clear(call.key_stats); }
inline void clear_outputs(usearch_shapes_health_t const& call) noexcept { clear(call.reachability); }
inline void clear_outputs(usearch_shapes_insert_t const& call) noexcept { clear(call.stats); }
inline void clear_outputs(usearch_shapes_search_t const& call) noexcept { clear(call.matches), clear(call.stats); }
inline void clear_outputs(usearch_shapes_get_t const& call) noexcept { clear(call.shapes), clear(call.written); }
inline void clear_outputs(usearch_shapes_cursor_next_t const& call) noexcept {
    clear(call.keys), clear(call.links), clear(call.written);
}
inline void clear_outputs(usearch_shapes_sample_t const& call) noexcept {
    clear(call.keys), clear(call.entry_ordinals), clear(call.parents), clear(call.coordinates), clear(call.written),
        clear(call.stats);
}
inline void clear_outputs(usearch_shapes_refine_t const& call) noexcept {
    clear(call.report), clear(call.stats), clear(call.phase);
}
inline void clear_outputs(usearch_shapes_refine_plan_finish_t const& call) noexcept { clear(call.report); }
inline void clear_outputs(usearch_shapes_reshard_t const& call) noexcept {
    clear(call.report), clear(call.stats), clear(call.phase);
}
inline void clear_outputs(usearch_shapes_reshard_plan_finish_t const& call) noexcept { clear(call.report); }
inline void clear_outputs(usearch_shapes_save_buffer_t const& call) noexcept { clear(call.monolith); }
inline void clear_outputs(usearch_shapes_metadata_read_t const& call) noexcept { clear(call.metadata); }
inline void clear_outputs(usearch_shapes_metadata_read_buffer_t const& call) noexcept { clear(call.metadata); }

#pragma endregion Shapes

#pragma region Geospatial

inline void clear_outputs(usearch_geospatial_load_ram_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_geospatial_load_ram_buffer_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_geospatial_load_vram_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_geospatial_load_vram_buffer_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_geospatial_view_nvme_t const& call) noexcept { clear(call.index); }
inline void clear_outputs(usearch_geospatial_describe_t const& call) noexcept { clear(call.description); }
inline void clear_outputs(usearch_geospatial_count_t const& call) noexcept { clear(call.key_stats); }
inline void clear_outputs(usearch_geospatial_health_t const& call) noexcept { clear(call.reachability); }
inline void clear_outputs(usearch_geospatial_insert_t const& call) noexcept { clear(call.stats); }
inline void clear_outputs(usearch_geospatial_search_t const& call) noexcept { clear(call.matches), clear(call.stats); }
inline void clear_outputs(usearch_geospatial_within_t const& call) noexcept {
    clear(call.matches), clear(call.written), clear(call.stats);
}
inline void clear_outputs(usearch_geospatial_get_t const& call) noexcept {
    clear(call.observations), clear(call.written);
}
inline void clear_outputs(usearch_geospatial_cursor_next_t const& call) noexcept {
    clear(call.keys), clear(call.links), clear(call.written);
}
inline void clear_outputs(usearch_geospatial_sample_t const& call) noexcept {
    clear(call.keys), clear(call.entry_ordinals), clear(call.parents), clear(call.coordinates), clear(call.written),
        clear(call.stats);
}
inline void clear_outputs(usearch_geospatial_refine_t const& call) noexcept {
    clear(call.report), clear(call.stats), clear(call.phase);
}
inline void clear_outputs(usearch_geospatial_refine_plan_finish_t const& call) noexcept { clear(call.report); }
inline void clear_outputs(usearch_geospatial_reshard_t const& call) noexcept {
    clear(call.report), clear(call.stats), clear(call.phase);
}
inline void clear_outputs(usearch_geospatial_reshard_plan_finish_t const& call) noexcept { clear(call.report); }
inline void clear_outputs(usearch_geospatial_save_buffer_t const& call) noexcept { clear(call.monolith); }
inline void clear_outputs(usearch_geospatial_metadata_read_t const& call) noexcept { clear(call.metadata); }
inline void clear_outputs(usearch_geospatial_metadata_read_buffer_t const& call) noexcept { clear(call.metadata); }

#pragma endregion Geospatial

/** A call with outputs, which is every one but a reserve, a clear and a save. */
template <typename call_type_>
concept a_call_clearing_outputs = requires(call_type_ const& call) { clear_outputs(call); };

} // namespace usearch
} // namespace unum
