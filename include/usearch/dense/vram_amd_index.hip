/**
 *  @file include/usearch/dense/vram_amd_index.hip
 *  @author Ash Vardanian
 *  @date October 11, 2026
 *  @brief The AMD index's kernels: @c amd_kernel for the walks basic graphs share and
 *      @c amd_dense_kernel for the rest, both over the kernel, the capability ceiling, the dtype,
 *      the rung and the attend sink.
 *
 *  Included by the per-dtype kernel units, which HIP-Clang compiles device-only once per class,
 *  and by the class units host-only. Each instantiation turns the plain records of
 *  @c vram_index.hpp into the shared views of @c vram_index.cuh and runs the shared bodies there
 *  through its schedule's @ref hip_warp, and the host finds it by the symbol @c vram_kernel_symbol
 *  spells.
 */
#pragma once

#include <cstddef> // `std::size_t`
#include <utility> // `std::index_sequence` - every rung of one dtype

#include <numkong/types.h>       // the vendor detection the two below test before including it
#include <numkong/cast/simt.cuh> // `nk_cast_unit_simt_` - the import casts' device body
#include <numkong/each/rocm.cuh> // `nk_each_rmscast_e4m3_rocm_vectors_` & kin - the unit-RMS import's device bodies

#include "usearch/utilities/vram_queue.cuh"
#include "usearch/dense/vram_index.cuh"
#include "usearch/dense/vram_amd_metric.hip"
#include "usearch/dense/vram_amd_index.hpp"

namespace unum::usearch::dense {

template <nk_dtype_t vector_dtype_, typename kernels_type_, typename wait_type_, typename cache_hints_type_,
          typename vectors_allocator_type_, typename neighbors_allocator_type_, typename traversals_allocator_type_,
          typename key_type_, typename key_hash_type_>
u32_t vram_amd_kernels<vector_dtype_, kernels_type_, wait_type_, cache_hints_type_, vectors_allocator_type_,
                       neighbors_allocator_type_, traversals_allocator_type_, key_type_,
                       key_hash_type_>::query_span_bytes(core_t const& core) const noexcept {
    using kit_t = typename quads_ladder<scalar_t, capability_k>::kit_t;
    return query_span_bytes_of(core.code_fragments_per_row(), sizeof(typename vram_steps<kit_t>::query_step_vec_t),
                               core_t::fragment_bytes_k);
}

template <nk_dtype_t vector_dtype_, typename kernels_type_, typename wait_type_, typename cache_hints_type_,
          typename vectors_allocator_type_, typename neighbors_allocator_type_, typename traversals_allocator_type_,
          typename key_type_, typename key_hash_type_>
bool vram_amd_kernels<vector_dtype_, kernels_type_, wait_type_, cache_hints_type_, vectors_allocator_type_,
                      neighbors_allocator_type_, traversals_allocator_type_, key_type_,
                      key_hash_type_>::walk_scratch_fits(core_t const& core, u32_t resident_blocks,
                                                         std::size_t attend_scratch_bytes) const noexcept {
    using kit_t = typename quads_ladder<scalar_t, capability_k>::kit_t;
    using warp_t = typename schedule_ladder<capability_k>::schedule_t::warp_t;
    static_assert(std::is_same_v<typename kit_t::norms_t, norms_t> &&
                      sizeof(typename kit_t::fragment_t) == core_t::fragment_bytes_k,
                  "The host sizes walk scratch by the core's norms and fragments, so the kit must use the same");
    static_assert(warp_t::width_k == wave_lanes(),
                  "Walk scratch is sized per wavefront, so the schedule's warp must span the device's wave");
    std::size_t const block_bytes = std::size_t {vram_warps_per_block_k} *
                                    (query_span_bytes(core) + attend_scratch_bytes +
                                     sizeof(vram_gathered<kit_t, warp_t>));
    // Every resident block takes its own scratch, as a builder's does.
    return block_bytes <= core.device_.shared_memory_per_block_bytes &&
           resident_blocks * block_bytes <= core.device_.shared_memory_per_multiprocessor_bytes;
}

template <nk_dtype_t vector_dtype_, typename kernels_type_, typename wait_type_, typename cache_hints_type_,
          typename vectors_allocator_type_, typename neighbors_allocator_type_, typename traversals_allocator_type_,
          typename key_type_, typename key_hash_type_>
bool vram_amd_kernels<vector_dtype_, kernels_type_, wait_type_, cache_hints_type_, vectors_allocator_type_,
                      neighbors_allocator_type_, traversals_allocator_type_, key_type_,
                      key_hash_type_>::build_scratch_fits(core_t const& core,
                                                          u32_t scratch_bytes_per_warp) const noexcept {
    using kit_t = typename quads_ladder<scalar_t, capability_k>::kit_t;
    using schedule_t = typename schedule_ladder<capability_k>::schedule_t;
    std::size_t const statics = std::size_t {vram_warps_per_block_k} *
                                (sizeof(vram_gathered<kit_t, typename schedule_t::warp_t>) +
                                 sizeof(typename schedule_t::shared_t));
    std::size_t const block_bytes = statics + std::size_t {vram_warps_per_block_k} * scratch_bytes_per_warp;
    // Every resident block of a builder takes its own scratch, so the most any builder keeps
    // resident must fit on one compute unit, or the launch keeps fewer blocks resident than its grid
    // and arena were sized for.
    std::size_t const resident_blocks = max_of(resident_blocks_(vram_kernel_t::insert_k, 0),
                                               resident_blocks_(vram_kernel_t::refine_k, 0));
    return block_bytes <= core.device_.shared_memory_per_block_bytes &&
           resident_blocks * block_bytes <= core.device_.shared_memory_per_multiprocessor_bytes;
}

template <nk_dtype_t vector_dtype_, typename kernels_type_, typename wait_type_, typename cache_hints_type_,
          typename vectors_allocator_type_, typename neighbors_allocator_type_, typename traversals_allocator_type_,
          typename key_type_, typename key_hash_type_>
bool vram_amd_kernels<vector_dtype_, kernels_type_, wait_type_, cache_hints_type_, vectors_allocator_type_,
                      neighbors_allocator_type_, traversals_allocator_type_, key_type_,
                      key_hash_type_>::round_scratch_fits(core_t const& core,
                                                          std::size_t dynamic_bytes) const noexcept {
    using kit_t = typename quads_ladder<scalar_t, capability_k>::kit_t;
    using schedule_t = typename schedule_ladder<capability_k>::schedule_t;
    std::size_t const statics = std::size_t {vram_warps_per_block_k} *
                                    (sizeof(vram_gathered<kit_t, typename schedule_t::warp_t>) +
                                     sizeof(typename schedule_t::shared_t)) +
                                sizeof(u32_t);
    return statics + dynamic_bytes <= core.device_.shared_memory_per_block_bytes;
}

#pragma region Scans

/**
 *  @brief A scan's products of one warp's 32 queries by 32 rows on @p kit_, over wavefronts of
 *      @p width_ lanes: two by two blocks of 16 by 16, laid out as NumKong's MFMA and WMMA outputs.
 *
 *  A lane holds, of each block, the queries @c per_lane_k * (lane >> 4) + i of its 16 against the
 *  row @c lane & 15, which on 64 lanes is the MFMA's and on 32 the WMMA's output map. With a tile
 *  step, per span of depth, each of the @c groups_k lanes sharing a column loads its slice of that
 *  column's queries and rows, zeroed past the row: one fragment for a step of 8 or 16 bytes, two
 *  consecutive ones for a step of 32, taken as they are, since queries and rows share each lane's
 *  depth mapping. Without one, each lane loads and dots every operand of the queries and rows it
 *  holds, so no lane keeps another's fragments live.
 */
template <a_vram_quads_kit kit_, u32_t width_>
struct hip_scan_tile {
    using fragment_t = typename kit_::fragment_t;
    using dot_t = typename kit_::dot_t;

    /** Lanes sharing one column of a block, each holding its own slice of the depth. */
    inline static constexpr u32_t groups_k = width_ / 16;

    /** Outputs a lane holds of each block: its slice of the block's 16 queries. */
    inline static constexpr u32_t per_lane_k = 16 / groups_k;

    /** A lane's outputs, by query block, row block, then query within the lane's slice. */
    using sums_t = std::array<dot_t, per_lane_k>[2][2];

    /** Adds the products of the queries @p query_at and rows @p row_at name, warp-local, into
     *  @p sums through the kit's tile step. */
    template <typename queries_type_, typename rows_type_>
        requires requires { kit_::tile_step_words_k; }
    static __device__ __forceinline__ void multiply(queries_type_ const& query_at, rows_type_ const& row_at,
                                                    vram_row_geometry_t const& geometry, u32_t lane,
                                                    sums_t& sums) noexcept {
        constexpr u32_t step_fragments_k = divide_round_up(kit_::tile_step_words_k, 4u);
        u32_t const holder = lane >> 4, column = lane & 15;
        fragment_t const* const queries[2] = {query_at(column), query_at(16 + column)};
        fragment_t const* const rows[2] = {row_at(column), row_at(16 + column)};
        constexpr u32_t span_fragments_k = groups_k * step_fragments_k;
        // Full spans load unconditionally; only the one partial span tests its lanes' fragments.
        auto const span_step = [&]<vram_span_t span_>(u32_t span) noexcept {
            constexpr u32_t parts_k = step_fragments_k;
            fragment_t query_pieces[2][parts_k], row_pieces[2][parts_k];
#pragma unroll parts_k
            for (u32_t part = 0; part != parts_k; ++part) {
                u32_t const fragment = (span * groups_k + holder) * step_fragments_k + part;
                bool const in_row = span_ == vram_span_t::full_k || fragment < geometry.fragments_per_row;
#pragma unroll 2
                for (u32_t block = 0; block != 2; ++block) {
                    query_pieces[block][part] = in_row ? queries[block][fragment] : fragment_t {};
                    row_pieces[block][part] = in_row ? rows[block][fragment] : fragment_t {};
                }
            }
#pragma unroll 2
            for (u32_t query_block = 0; query_block != 2; ++query_block)
#pragma unroll 2
                for (u32_t row_block = 0; row_block != 2; ++row_block)
                    sums[query_block][row_block] = kit_::accumulate_tile(
                        query_pieces[query_block], row_pieces[row_block], sums[query_block][row_block]);
        };
        u32_t const full_spans = geometry.fragments_per_row / span_fragments_k;
        for (u32_t span = 0; span != full_spans; ++span) span_step.template operator()<vram_span_t::full_k>(span);
        if (geometry.fragments_per_row % span_fragments_k)
            span_step.template operator()<vram_span_t::partial_k>(full_spans);
    }

    /** Adds the same products for a kit without a tile step: per operand, each lane widens its
     *  two rows' once and dots each of its queries' against both, as a walk dots a batch. */
    template <typename queries_type_, typename rows_type_>
    static __device__ __forceinline__ void multiply(queries_type_ const& query_at, rows_type_ const& row_at,
                                                    vram_row_geometry_t const& geometry, u32_t lane,
                                                    sums_t& sums) noexcept {
        using steps_t = vram_steps<kit_>;
        u32_t const holder = lane >> 4, column = lane & 15;
        fragment_t const* const rows[2] = {row_at(column), row_at(16 + column)};
        for (u32_t index = 0; index < geometry.code_fragments_per_row; ++index) {
            typename steps_t::query_step_vec_t const widened[2] = {
                steps_t::widen_query_step(steps_t::load_step(rows[0], geometry.scales_offset, index)),
                steps_t::widen_query_step(steps_t::load_step(rows[1], geometry.scales_offset, index))};
#pragma unroll 2
            for (u32_t query_block = 0; query_block != 2; ++query_block)
#pragma unroll per_lane_k
                for (u32_t query = 0; query != per_lane_k; ++query) {
                    typename steps_t::step_vec_t const operand = steps_t::load_step(
                        query_at(query_block * 16 + holder * per_lane_k + query), geometry.scales_offset, index);
                    dot_t& first = sums[query_block][0][query];
                    dot_t& second = sums[query_block][1][query];
                    first = kit_::accumulate_dot(operand, widened[0], first);
                    second = kit_::accumulate_dot(operand, widened[1], second);
                }
        }
    }

    /** Visits every product of @p sums this lane holds among the first @p rows rows of the warp's
     *  tile, as @p visit (query, row, dot), both warp-local. */
    template <typename visit_type_>
    static __device__ __forceinline__ void for_each_sum(sums_t const& sums, u32_t lane, u32_t rows,
                                                        visit_type_ const& visit) noexcept {
        u32_t const holder = lane >> 4, column = lane & 15;
#pragma unroll 2
        for (u32_t row_block = 0; row_block != 2; ++row_block) {
            u32_t const row = row_block * 16 + column;
            if (row >= rows) continue;
#pragma unroll 2
            for (u32_t query_block = 0; query_block != 2; ++query_block)
#pragma unroll per_lane_k
                for (u32_t query = 0; query != per_lane_k; ++query)
                    visit(query_block * 16 + holder * per_lane_k + query, row, sums[query_block][row_block][query]);
        }
    }
};

#pragma endregion Scans

#pragma region Kernels

/** Every AMD kernel of a walk basic graphs share: @p kernel_ picks the body, @p capability_ and
 *  @p dtype_ the kit, @p capability_ alone the schedule and its warp, @p slots_ the rung, and
 *  @p lookup_type_ is @c void, as @c amd_dense_kernel takes it. The blocks
 *  @ref hip_resident_blocks keeps per compute unit bound its registers and reach the body, which
 *  sizes its load window by them. */
template <vram_kernel_t kernel_, nk_capability_t capability_, nk_dtype_t dtype_, u32_t slots_, typename lookup_type_>
__global__ void __launch_bounds__(vram_warps_per_block_k* schedule_ladder<capability_>::schedule_t::warp_t::width_k,
                                  hip_waves_per_simd(hip_resident_blocks<capability_, dtype_>(kernel_, slots_)))
    amd_kernel(vram_arguments_t arguments) {
    using kit_t = typename quads_ladder<typename nk::type_for<dtype_>::type, capability_>::kit_t;
    using schedule_t = typename schedule_ladder<capability_>::schedule_t;
    using warp_t = typename schedule_t::warp_t;
    using scan_t = typename schedule_t::scan_t;
    constexpr u32_t resident_blocks = hip_resident_blocks<capability_, dtype_>(kernel_, slots_);
    vram_graph_t const& graph = arguments.graph;
    if constexpr (kernel_ == vram_kernel_t::insert_k)
        vram_insert<kit_t, schedule_t, slots_, resident_blocks>(vram_view<kit_t>(arguments.build));
    else if constexpr (kernel_ == vram_kernel_t::back_link_k)
        vram_back_link<kit_t, schedule_t, resident_blocks>(vram_view<kit_t>(arguments.build));
    else if constexpr (kernel_ == vram_kernel_t::search_k)
        vram_walk_rung<kit_t, schedule_t, slots_, resident_blocks>(
            vram_view<kit_t>(arguments.search), vram_view<kit_t>(arguments.search_sink), vram_no_rescoring_t {});
    else if constexpr (kernel_ == vram_kernel_t::rebase_links_k)
        vram_rebase_links<warp_t>(graph.storage.neighbors, graph.first_id, graph.rows_count, graph.storage.connectivity,
                                  graph.source_first, graph.source_bound, graph.shift);
    else if constexpr (kernel_ == vram_kernel_t::gather_neighborhoods_k)
        vram_gather_neighborhoods<kit_t, warp_t>(vram_view<kit_t>(arguments.gather_neighborhoods));
    else if constexpr (kernel_ == vram_kernel_t::restitch_k)
        vram_restitch<kit_t, schedule_t, resident_blocks, vram_simt_mates_t>(vram_view<kit_t>(arguments.restitch));
    else if constexpr (vram_health_kernel(kernel_)) vram_health_pass<kernel_, warp_t, scan_t>(arguments.health);
    else if constexpr (vram_split_kernel(kernel_)) vram_split_pass<kernel_, warp_t>(graph);
    else if constexpr (kernel_ == vram_kernel_t::sum_counts_k)
        vram_sum_counts<warp_t>(arguments.counts.counts, arguments.counts.queries_count, arguments.counts.total);
    else if constexpr (kernel_ == vram_kernel_t::compact_products_k) {
        vram_multiply_t const& multiply = arguments.products;
        vram_compact_products<warp_t, scan_t>(vram_view(multiply.ranking), multiply.block_bytes, multiply.shards_count,
                                              multiply.queries_count, multiply.tape, multiply.totals);
    }
}

/** Every AMD kernel only dense indexes launch, alike in its arguments to @c amd_kernel, with
 *  @p sink_type_ an attend's sink and @c void for every other kernel. */
template <vram_dense_kernel_t kernel_, nk_capability_t capability_, nk_dtype_t dtype_, u32_t slots_,
          typename sink_type_>
__global__ void __launch_bounds__(vram_warps_per_block_k* schedule_ladder<capability_>::schedule_t::warp_t::width_k,
                                  hip_waves_per_simd(hip_resident_blocks<capability_, dtype_>(kernel_, slots_)))
    amd_dense_kernel(vram_arguments_t arguments) {
    using kit_t = typename quads_ladder<typename nk::type_for<dtype_>::type, capability_>::kit_t;
    using schedule_t = typename schedule_ladder<capability_>::schedule_t;
    using warp_t = typename schedule_t::warp_t;
    using scan_t = typename schedule_t::scan_t;
    constexpr u32_t resident_blocks = hip_resident_blocks<capability_, dtype_>(kernel_, slots_);
    vram_graph_t const& graph = arguments.graph;
    // Only the floating dtypes take indexer heads; others export a plain walk never launched.
    if constexpr (kernel_ == vram_dense_kernel_t::search_indexer_k && a_floating_scalar<typename kit_t::scalar_t>)
        vram_walk_rung<kit_t, schedule_t, slots_, resident_blocks>(
            vram_view<kit_t>(arguments.search), vram_view<kit_t>(arguments.search_sink),
            vram_view<kit_t, schedule_t>(arguments.rescoring, arguments.search.storage));
    else if constexpr (kernel_ == vram_dense_kernel_t::search_indexer_k)
        vram_walk_rung<kit_t, schedule_t, slots_, resident_blocks>(
            vram_view<kit_t>(arguments.search), vram_view<kit_t>(arguments.search_sink), vram_no_rescoring_t {});
    else if constexpr (kernel_ == vram_dense_kernel_t::scan_k)
        vram_scan<kit_t, schedule_t, hip_scan_tile<kit_t, warp_t::width_k>>(vram_view<kit_t>(arguments.search),
                                                                            vram_view<kit_t>(arguments.search_sink));
    else if constexpr (kernel_ == vram_dense_kernel_t::merge_ranges_k)
        vram_merge_ranges<kit_t, warp_t>(vram_view<kit_t>(arguments.search), vram_view<kit_t>(arguments.search_sink));
    else if constexpr (kernel_ == vram_dense_kernel_t::multiply_k)
        vram_walk_rung<kit_t, schedule_t, slots_, resident_blocks>(vram_view<kit_t>(arguments.search),
                                                                   vram_view<kit_t, warp_t>(arguments.multiply_sink),
                                                                   vram_no_rescoring_t {});
    else if constexpr (kernel_ == vram_dense_kernel_t::attend_k) {
        vram_rescoring_t const& rescoring = arguments.rescoring;
        sink_type_ sink;
        warp_t::copy_bytes(&sink, arguments.attend.sink_bytes, sizeof(sink_type_));
        vram_search_view<kit_t> const view = vram_view<kit_t>(arguments.search);
        vram_walk_rung<kit_t, schedule_t, slots_, resident_blocks>(
            view, vram_attend_sink<kit_t, warp_t, sink_type_> {sink, view.storage, rescoring.heads_count},
            vram_attend_heads_rescoring<kit_t, warp_t> {
                reinterpret_cast<typename kit_t::fragment_t const*>(rescoring.heads), nullptr, rescoring.heads_count,
                view.storage.geometry.fragments_per_row});
    }
    else if constexpr (kernel_ == vram_dense_kernel_t::fold_k)
        vram_fold<kit_t, schedule_t, resident_blocks>(vram_view<kit_t>(arguments.fold));
    else if constexpr (kernel_ == vram_dense_kernel_t::derive_norms_k)
        vram_derive_norms<kit_t, warp_t, scan_t>(vram_view<kit_t>(graph.storage), graph.first_id, graph.rows_count);
    else if constexpr (kernel_ == vram_dense_kernel_t::rmscast_k && an_absmax_integer_dtype<dtype_>)
        vram_absmax_cast<warp_t, dtype_>(arguments.rmscast);
    // Narrow floats and block-scaled formats import at unit RMS; other dtypes never launch theirs.
    else if constexpr (kernel_ == vram_dense_kernel_t::rmscast_k && dtype_ == nk_f16_k)
        nk_each_rmscast_f16_rocm_vectors_(arguments.rmscast);
    else if constexpr (kernel_ == vram_dense_kernel_t::rmscast_k && dtype_ == nk_e4m3_k)
        nk_each_rmscast_e4m3_rocm_vectors_(arguments.rmscast);
    else if constexpr (kernel_ == vram_dense_kernel_t::rmscast_k && dtype_ == nk_e5m2_k)
        nk_each_rmscast_e5m2_rocm_vectors_(arguments.rmscast);
    else if constexpr (kernel_ == vram_dense_kernel_t::rmscast_k && dtype_ == nk_e2m3_k)
        nk_each_rmscast_e2m3_rocm_vectors_(arguments.rmscast);
    else if constexpr (kernel_ == vram_dense_kernel_t::rmscast_k && dtype_ == nk_e3m2_k)
        nk_each_rmscast_e3m2_rocm_vectors_(arguments.rmscast);
    else if constexpr (kernel_ == vram_dense_kernel_t::rmscast_k && dtype_ == nk_nvfp4_k)
        nk_each_rmscast_nvfp4_rocm_vectors_(arguments.rmscast);
    else if constexpr (kernel_ == vram_dense_kernel_t::resolve_matches_k)
        vram_resolve_matches<warp_t>(arguments.matches.ids, arguments.matches.distances, arguments.matches.walked,
                                     arguments.matches.keys, arguments.matches.queries_count,
                                     vram_view(arguments.matches.ranking));
    else if constexpr (kernel_ == vram_dense_kernel_t::merge_matches_k)
        vram_merge_matches<warp_t>(vram_view(arguments.matches.gathered), arguments.matches.block_bytes,
                                   arguments.matches.shards, arguments.matches.queries_count,
                                   vram_view(arguments.matches.ranking));
    else if constexpr (kernel_ == vram_dense_kernel_t::split_nodes_k) vram_split_nodes_pass<warp_t>(graph);
    else if constexpr (kernel_ == vram_dense_kernel_t::gather_vectors_k) vram_gather_vectors<warp_t>(arguments.gather);
    else if constexpr (kernel_ == vram_dense_kernel_t::resolve_products_k) {
        vram_multiply_t const& multiply = arguments.products;
        vram_resolve_products<warp_t>(multiply.ids, reinterpret_cast<typename kit_t::dot_t const*>(multiply.products),
                                      multiply.scored, multiply.keys, multiply.ids_stride, multiply.queries_count,
                                      vram_view(multiply.ranking));
    }
    else if constexpr (kernel_ == vram_dense_kernel_t::nominate_keys_k) {
        vram_maxsim_t const& maxsim = arguments.maxsim;
        vram_nominate_keys<warp_t>(vram_view(maxsim.gathered), maxsim.block_bytes, maxsim.shards_count,
                                   maxsim.query_offsets, maxsim.queries_count, vram_view(maxsim.nominees));
    }
    else if constexpr (kernel_ == vram_dense_kernel_t::maxsim_rescore_k) {
        vram_maxsim_t const& maxsim = arguments.maxsim;
        vram_maxsim_rescore<kit_t, warp_t>(
            vram_view<kit_t>(maxsim.storage), reinterpret_cast<typename kit_t::fragment_t const*>(maxsim.queries),
            maxsim.query_offsets, maxsim.queries_count, maxsim.nominee_offsets, maxsim.nominees_count, maxsim.entries,
            maxsim.entries_count, reinterpret_cast<typename kit_t::dot_t*>(maxsim.partials), maxsim.rows_stride);
    }
    else if constexpr (kernel_ == vram_dense_kernel_t::maxsim_fold_k) {
        vram_maxsim_t const& maxsim = arguments.maxsim;
        vram_maxsim_fold<kit_t, warp_t>(reinterpret_cast<typename kit_t::dot_t const*>(maxsim.partials),
                                        maxsim.block_bytes, maxsim.shards_count, maxsim.rows_stride,
                                        maxsim.query_offsets, maxsim.queries_count, maxsim.nominee_offsets,
                                        maxsim.nominees_count, maxsim.totals);
    }
    else if constexpr (kernel_ == vram_dense_kernel_t::top_k_k) {
        vram_maxsim_t const& maxsim = arguments.maxsim;
        vram_top_k<warp_t>(maxsim.totals, maxsim.nominated, maxsim.queries_count, maxsim.wanted, maxsim.key_bytes,
                           maxsim.tape, maxsim.scored);
    }
}

template <nk_capability_t capability_, nk_dtype_t dtype_, std::size_t... rungs_>
void amd_instantiate_rungs(std::index_sequence<rungs_...>) {
    (static_cast<void>(&amd_kernel<vram_rungs[rungs_].kernel, capability_, dtype_, vram_rungs[rungs_].slots, void>),
     ...);
}

template <nk_capability_t capability_, nk_dtype_t dtype_, std::size_t... rungs_>
void amd_instantiate_dense_rungs(std::index_sequence<rungs_...>) {
    (static_cast<void>(
         &amd_dense_kernel<amd_dense_rungs[rungs_].kernel, capability_, dtype_, amd_dense_rungs[rungs_].slots, void>),
     ...);
}

template <nk_capability_t capability_, nk_dtype_t dtype_, typename sink_type_, std::size_t... rungs_>
void amd_instantiate_attends(std::index_sequence<rungs_...>) {
    (static_cast<void>(
         &amd_dense_kernel<vram_dense_kernel_t::attend_k, capability_, dtype_, amd_walk_rungs[rungs_], sink_type_>),
     ...);
}

/** Instantiates every kernel one dtype exports under one ceiling, and its attends over each of
 *  @p sink_types_; a unit compiling a code object names it once per compiled dtype. Host-side,
 *  since HIP-Clang refuses a kernel's address in device code, while a host reference still makes
 *  the device pass emit it. Only a device-only entry names it: on a host pass the addresses would
 *  emit launch stubs and a fat-binary registration the library never links, since it loads each
 *  code object itself. */
template <nk_capability_t capability_, nk_dtype_t dtype_, typename... sink_types_>
void amd_instantiate() {
    amd_instantiate_rungs<capability_, dtype_>(std::make_index_sequence<sizeof(vram_rungs) / sizeof(vram_rungs[0])> {});
    amd_instantiate_dense_rungs<capability_, dtype_>(
        std::make_index_sequence<sizeof(amd_dense_rungs) / sizeof(amd_dense_rungs[0])> {});
    (amd_instantiate_attends<capability_, dtype_, sink_types_>(
         std::make_index_sequence<sizeof(amd_walk_rungs) / sizeof(amd_walk_rungs[0])> {}),
     ...);
}

#pragma endregion Kernels

} // namespace unum::usearch::dense
