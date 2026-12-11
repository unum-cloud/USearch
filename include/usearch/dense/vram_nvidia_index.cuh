/**
 *  @file include/usearch/dense/vram_nvidia_index.cuh
 *  @author Ash Vardanian
 *  @date July 18, 2026
 *  @brief Vector Search index for a single uniform latency memory space on NVIDIA GPUs.
 *
 *  The kernel side of the index: the exact scan, a round's gather and mates on the scan's step, and
 *  the two kernel templates, @c cuda_kernel for the walks basic graphs share and
 *  @c cuda_dense_kernel for the rest, over five arguments - the kernel, the capability ceiling, the
 *  dtype, the register rung and the attend sink - whose instantiations a fatbin contains.
 *  NVCC's device-only passes include it, one per dtype under one ceiling; each kernel turns the
 *  plain records of @c vram_index.hpp into the shared views of @c vram_index.cuh, runs the shared
 *  bodies there through @ref unum::usearch::utilities::cuda_warp_t, and the host finds it by the
 *  symbol @c vram_kernel_symbol spells.
 */
#pragma once

#include <cstddef> // `std::size_t`
#include <cstring> // `std::memcpy`

#include <type_traits> // `std::is_same_v` - the bit kits' metrics
#include <utility>     // `std::index_sequence` - every rung of one dtype

#include <forkunion/atomics.hpp> // `fu::standard_atomic_ref` - the rows map's state

#include <numkong/types.h>       // the vendor detection the two below test before including it
#include <numkong/cast/simt.cuh> // `nk_cast_unit_simt_` - the import and export casts' device body
#include <numkong/each/cuda.cuh> // `nk_each_rmscast_e4m3_cuda_vectors_` & kin - the unit-RMS import's device bodies

#include "usearch/utilities/types.hpp"
#include "usearch/utilities/vram_nvidia_device.hpp"
#include "usearch/dense/types.hpp"
#include "usearch/utilities/vram_queue.cuh"
#include "usearch/dense/vram_index.cuh"
#include "usearch/dense/vram_nvidia_index.hpp"
#include "usearch/dense/vram_nvidia_metric.cuh"

namespace unum::usearch::dense {

// Every dispensable ID fits a scored node's ID field, the sentinel the claim word closes on aside.
static_assert(vram_nvidia_index<nk_i8_k, void, dummy_waiter_t>::max_node_count_k <=
                  vram_scored_node<node_id_t>::id_capacity_k,
              "Every dispensable ID must fit a scored node's ID field, the claim word's sentinel aside");

/** Shared memory a walking warp keeps for the rows @p schedule_ gathers; none where it gathers
 *  none. */
template <typename schedule_>
constexpr std::size_t cuda_gather_bytes_per_warp() noexcept {
    return 0;
}

template <typename schedule_>
    requires requires { schedule_::gather_window_bytes_k; }
constexpr std::size_t cuda_gather_bytes_per_warp() noexcept {
    return sizeof(typename schedule_::gather_stages_t);
}

/** Bytes of a row one gather under @p schedule_ copies, so one tensor map serves every walk; zero
 *  where the schedule gathers no rows. */
template <typename schedule_>
constexpr u32_t cuda_gather_window_bytes() noexcept {
    return 0;
}

template <typename schedule_>
    requires requires { schedule_::gather_window_bytes_k; }
constexpr u32_t cuda_gather_window_bytes() noexcept {
    return schedule_::gather_window_bytes_k;
}

template <nk_dtype_t vector_dtype_, typename kernels_type_, typename wait_type_, typename cache_hints_type_,
          typename vectors_allocator_type_, typename neighbors_allocator_type_, typename traversals_allocator_type_,
          typename key_type_, typename key_hash_type_>
u32_t vram_nvidia_kernels<vector_dtype_, kernels_type_, wait_type_, cache_hints_type_, vectors_allocator_type_,
                          neighbors_allocator_type_, traversals_allocator_type_, key_type_,
                          key_hash_type_>::query_span_bytes(core_t const& core) const noexcept {
    using kit_t = typename quads_ladder<scalar_t, capability_k>::kit_t;
    return query_span_bytes_of(core.code_fragments_per_row(), sizeof(typename vram_steps<kit_t>::query_step_vec_t),
                               core_t::fragment_bytes_k);
}

template <nk_dtype_t vector_dtype_, typename kernels_type_, typename wait_type_, typename cache_hints_type_,
          typename vectors_allocator_type_, typename neighbors_allocator_type_, typename traversals_allocator_type_,
          typename key_type_, typename key_hash_type_>
bool vram_nvidia_kernels<vector_dtype_, kernels_type_, wait_type_, cache_hints_type_, vectors_allocator_type_,
                         neighbors_allocator_type_, traversals_allocator_type_, key_type_,
                         key_hash_type_>::walk_scratch_fits(core_t const& core,
                                                            std::size_t attend_scratch_bytes) const noexcept {
    using kit_t = typename quads_ladder<scalar_t, capability_k>::kit_t;
    using schedule_t = typename schedule_ladder<capability_k>::schedule_t;
    using warp_t = typename schedule_t::warp_t;
    static_assert(std::is_same_v<typename kit_t::norms_t, norms_t> &&
                      sizeof(typename kit_t::fragment_t) == sizeof(fragment_t) &&
                      sizeof(fragment_t) == core_t::fragment_bytes_k,
                  "The host sizes walk scratch by the core's norms and fragments, so the kit must use the same");
    return std::size_t {vram_warps_per_block_k} *
               (query_span_bytes(core) + attend_scratch_bytes + sizeof(vram_gathered<kit_t, warp_t>) +
                cuda_gather_bytes_per_warp<schedule_t>()) <=
           core.device_.shared_memory_per_block_bytes;
}

template <nk_dtype_t vector_dtype_, typename kernels_type_, typename wait_type_, typename cache_hints_type_,
          typename vectors_allocator_type_, typename neighbors_allocator_type_, typename traversals_allocator_type_,
          typename key_type_, typename key_hash_type_>
cuda_rows_map_t vram_nvidia_kernels<vector_dtype_, kernels_type_, wait_type_, cache_hints_type_,
                                    vectors_allocator_type_, neighbors_allocator_type_, traversals_allocator_type_,
                                    key_type_, key_hash_type_>::rows_map_(core_t& core) noexcept {
    using schedule_t = typename schedule_ladder<capability_k>::schedule_t;
    constexpr u32_t window_bytes = cuda_gather_window_bytes<schedule_t>();
    if constexpr (window_bytes == 0) return {};
    else {
        fu::standard_atomic_ref<u32_t> state {rows_map_state_};
        if (state.load(std::memory_order_acquire) == 2) return rows_map_kept_;
        // The signed tensor coordinates reach 2^31 - 1 rows at most.
        std::size_t const ceiling_rows = core.vectors_matrix_.reserved_bytes() / core.row_bytes() - 1;
        u32_t const rows = static_cast<u32_t>(min_of<std::size_t>(ceiling_rows, 0x7FFFFFFFu));
        u32_t const vector_row_bytes = static_cast<u32_t>(core.row_bytes());
        cuda_rows_map_t const map = cuda_set_device(core.api(), core.device_.ordinal) == cuda_success_k
                                        ? cuda_encode_rows_map(core.extensions(), core.storage().vectors,
                                                               vector_row_bytes, rows,
                                                               min_of(vector_row_bytes, window_bytes))
                                        : cuda_rows_map_t {};
        u32_t idle = 0;
        if (state.compare_exchange_strong(idle, 1, std::memory_order_acquire)) {
            rows_map_kept_ = map;
            state.store(2, std::memory_order_release);
        }
        return map;
    }
}

template <nk_dtype_t vector_dtype_, typename kernels_type_, typename wait_type_, typename cache_hints_type_,
          typename vectors_allocator_type_, typename neighbors_allocator_type_, typename traversals_allocator_type_,
          typename key_type_, typename key_hash_type_>
bool vram_nvidia_kernels<vector_dtype_, kernels_type_, wait_type_, cache_hints_type_, vectors_allocator_type_,
                         neighbors_allocator_type_, traversals_allocator_type_, key_type_,
                         key_hash_type_>::build_scratch_fits(core_t const& core,
                                                             u32_t scratch_bytes_per_warp) const noexcept {
    using kit_t = typename quads_ladder<scalar_t, capability_k>::kit_t;
    using schedule_t = typename schedule_ladder<capability_k>::schedule_t;
    std::size_t const statics = std::size_t {vram_warps_per_block_k} *
                                (sizeof(vram_gathered<kit_t, typename schedule_t::warp_t>) +
                                 sizeof(typename schedule_t::shared_t) + cuda_gather_bytes_per_warp<schedule_t>());
    std::size_t const block_bytes = statics + std::size_t {vram_warps_per_block_k} * scratch_bytes_per_warp;
    // Every resident block of a builder takes its own scratch, so the most any builder keeps
    // resident must fit on one multiprocessor, or the launch keeps fewer blocks resident than its
    // grid and arena were sized for.
    std::size_t const resident_blocks = max_of(resident_blocks_(vram_kernel_t::insert_k, 0),
                                               resident_blocks_(vram_kernel_t::refine_k, 0));
    return block_bytes <= core.device_.shared_memory_per_block_bytes &&
           resident_blocks * (block_bytes + core.device_.reserved_shared_memory_per_block_bytes) <=
               core.device_.shared_memory_per_multiprocessor_bytes;
}

template <nk_dtype_t vector_dtype_, typename kernels_type_, typename wait_type_, typename cache_hints_type_,
          typename vectors_allocator_type_, typename neighbors_allocator_type_, typename traversals_allocator_type_,
          typename key_type_, typename key_hash_type_>
bool vram_nvidia_kernels<vector_dtype_, kernels_type_, wait_type_, cache_hints_type_, vectors_allocator_type_,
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

/** Post-drain structural audit of the neighbors matrix: every entry published, every ID in range,
 *  self-loop rows childless, no duplicate neighbors within a row. One warp scans one row, a
 *  warp-width of slots at a time; each bad row bumps @p violations once. */
[[maybe_unused]] static __global__ void cuda_invariant_kernel(u32_t const* neighbors, u32_t rows_count,
                                                              u32_t connectivity, u64_t* violations) {
    constexpr u32_t width_k = cuda_warp_t::width_k;
    vram_grid_warp_t const warp = vram_grid_warp<cuda_warp_t>();
    for (u32_t row = warp.index; row < rows_count; row += warp.count) {
        u32_t const* const slots = vram_row(neighbors, row, connectivity);
        u32_t const first = slots[0];
        bool bad = first == node_id_unknown_k;
        for (u32_t base = 0; base < connectivity; base += width_k) { // Warp-uniform trip count.
            u32_t const slot = base + warp.lane;
            u32_t const value = slot < connectivity ? slots[slot] : node_id_unknown_k;
            bad |= value != node_id_unknown_k && value >= rows_count;
            bad |= first == row && slot > 0 && value != node_id_unknown_k;
            // Duplicate-neighbor scan: rotate every not-earlier batch past this lane's value.
            for (u32_t other_base = base; other_base < connectivity; other_base += width_k) {
                u32_t const other_own = other_base + warp.lane;
                u32_t const other_value = other_base == base         ? value
                                          : other_own < connectivity ? slots[other_own]
                                                                     : node_id_unknown_k;
                for (u32_t shift = 0; shift < width_k; ++shift) {
                    u32_t const source = (warp.lane + shift) % width_k;
                    u32_t const other = cuda_warp_t::shuffle(other_value, source);
                    u32_t const other_slot = other_base + source;
                    bad |= value != node_id_unknown_k && other == value && other_slot > slot &&
                           other_slot < connectivity;
                }
            }
        }
        if (cuda_warp_t::ballot(bad) && warp.lane == 0) cuda_warp_t::fetch_add_relaxed(*violations, u64_t {1});
    }
}

/** The products of one scanning step added into @p tiles: a lane's two query tiles, the queries at
 *  @c group and eight past it of each, against its four row tiles, the rows at twice @c quarter and
 *  one past it of each. Per 64 bytes of depth a lane loads one fragment of each of its queries and
 *  rows, its first two words feeding one kit tile step and its last two the next; a kit without a
 *  tile step dots whole fragments instead, gathered from the four lanes holding them. */
template <a_vram_fragment_kit kit_>
__device__ __forceinline__ void cuda_scan_products(typename kit_::fragment_t const* (&query_rows)[2][2],
                                                   typename kit_::fragment_t const* (&rows)[4],
                                                   vram_row_geometry_t const& geometry, u32_t group, u32_t quarter,
                                                   std::array<typename kit_::dot_t, 4> (&tiles)[2][4]) noexcept {
    using fragment_t = typename kit_::fragment_t;
    using dot_t = typename kit_::dot_t;
    u32_t const fragments_per_row = geometry.fragments_per_row;
    using tile_t = std::array<dot_t, 4>;
    u32_t const spans = divide_round_up(fragments_per_row, 4u);
    for (u32_t span = 0; span != spans; ++span) {
        u32_t const fragment = span * 4 + quarter;
        bool const in_row = fragment < fragments_per_row;
        fragment_t query_pieces[2][2], pieces[4];
#pragma unroll 2
        for (u32_t tile = 0; tile != 2; ++tile)
#pragma unroll 2
            for (u32_t half = 0; half != 2; ++half)
                query_pieces[tile][half] = in_row ? query_rows[tile][half][fragment] : fragment_t {};
#pragma unroll 4
        for (u32_t tile = 0; tile != 4; ++tile) pieces[tile] = in_row ? rows[tile][fragment] : fragment_t {};
        if constexpr (requires(tile_t tile) { kit_::accumulate_tile(fragment_t {}, uint2 {}, tile); }) {
#pragma unroll 2
            for (u32_t query_tile = 0; query_tile != 2; ++query_tile) {
                fragment_t const top = query_pieces[query_tile][0], bottom = query_pieces[query_tile][1];
                fragment_t const first {top.x, bottom.x, top.y, bottom.y}, second {top.z, bottom.z, top.w, bottom.w};
#pragma unroll 4
                for (u32_t row_tile = 0; row_tile != 4; ++row_tile) {
                    fragment_t const row = pieces[row_tile];
                    tile_t& tile = tiles[query_tile][row_tile];
                    tile = kit_::accumulate_tile(first, uint2 {row.x, row.y}, tile);
                    tile = kit_::accumulate_tile(second, uint2 {row.z, row.w}, tile);
                }
            }
        }
        else {
#pragma unroll 4
            for (u32_t holder = 0; holder != 4; ++holder) {
                fragment_t queries[2][2];
#pragma unroll 2
                for (u32_t query_tile = 0; query_tile != 2; ++query_tile)
#pragma unroll 2
                    for (u32_t half = 0; half != 2; ++half) {
                        fragment_t const piece = query_pieces[query_tile][half];
                        u32_t const source = group * 4 + holder;
                        queries[query_tile][half] = {
                            cuda_warp_t::shuffle(piece.x, source), cuda_warp_t::shuffle(piece.y, source),
                            cuda_warp_t::shuffle(piece.z, source), cuda_warp_t::shuffle(piece.w, source)};
                    }
#pragma unroll 4
                for (u32_t row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 2
                    for (u32_t column = 0; column != 2; ++column) {
                        fragment_t const piece = pieces[row_tile];
                        u32_t const source = (quarter * 2 + column) * 4 + holder;
                        fragment_t const row {
                            cuda_warp_t::shuffle(piece.x, source), cuda_warp_t::shuffle(piece.y, source),
                            cuda_warp_t::shuffle(piece.z, source), cuda_warp_t::shuffle(piece.w, source)};
#pragma unroll 2
                        for (u32_t query_tile = 0; query_tile != 2; ++query_tile)
#pragma unroll 2
                            for (u32_t half = 0; half != 2; ++half) {
                                dot_t& dot = tiles[query_tile][row_tile][half * 2 + column];
                                dot = kit_::accumulate_dot(queries[query_tile][half], row, dot);
                            }
                    }
            }
        }
    }
}

/** Adds operand @p index of @p row, widened once, against the four queries of @p query_rows into
 *  their @p row_tile and @p column entries of @p tiles. */
template <a_vram_quads_kit kit_>
__device__ __forceinline__ void cuda_scan_operand_step(typename kit_::fragment_t const* (&query_rows)[2][2],
                                                       typename kit_::fragment_t const* row, u32_t scales_offset,
                                                       u32_t index, u32_t row_tile, u32_t column,
                                                       std::array<typename kit_::dot_t, 4> (&tiles)[2][4]) noexcept {
    typename vram_steps<kit_>::query_step_vec_t const widened = vram_steps<kit_>::widen_query_step(
        vram_steps<kit_>::load_step(row, scales_offset, index));
#pragma unroll 2
    for (u32_t query_tile = 0; query_tile != 2; ++query_tile)
#pragma unroll 2
        for (u32_t half = 0; half != 2; ++half) {
            typename kit_::dot_t& dot = tiles[query_tile][row_tile][half * 2 + column];
            dot = kit_::accumulate_dot(vram_steps<kit_>::load_step(query_rows[query_tile][half], scales_offset, index),
                                       widened, dot);
        }
}

/** The products of one scanning step for a kit with its own operands, which a fragment's words
 *  alone cannot carry across lanes: each lane takes the row pointers its four holders read from
 *  the lanes of their rows and dots their operands itself, in the same order as the plain kits. */
template <a_vram_quads_kit kit_>
    requires nk::a_block_scaled_dtype<typename kit_::scalar_t>
__device__ __forceinline__ void cuda_scan_products(typename kit_::fragment_t const* (&query_rows)[2][2],
                                                   typename kit_::fragment_t const* (&rows)[4],
                                                   vram_row_geometry_t const& geometry, u32_t, u32_t quarter,
                                                   std::array<typename kit_::dot_t, 4> (&tiles)[2][4]) noexcept {
    using fragment_t = typename kit_::fragment_t;
    // Rows `2 * quarter` and one past it of each row tile sit with the lanes of those groups, and
    // each widens once per operand for the four queries it meets.
#pragma unroll 4
    for (u32_t row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 2
        for (u32_t column = 0; column != 2; ++column) {
            fragment_t const* const row = reinterpret_cast<fragment_t const*>(
                cuda_warp_t::shuffle(reinterpret_cast<u64_t>(rows[row_tile]), (quarter * 2 + column) * 4));
            for (u32_t index = 0; index < geometry.code_fragments_per_row; ++index)
                cuda_scan_operand_step<kit_>(query_rows, row, geometry.scales_offset, index, row_tile, column, tiles);
        }
}

/**
 *  @brief Scans every query against every visible row on the kit's tile step, a persistent grid of
 *      blocks claiming work items of one block of queries against one range of rows.
 *
 *  An item keeps each query's nearest @c count matches of its range in the scratch, and the last
 *  range of a block of queries to finish merges every range's matches into the sink. Each step
 *  multiplies a square tile of rows by the block's queries, four warps of 32 by 32, every warp two
 *  query tiles by four row tiles. Per 64 bytes of depth a lane loads one fragment of each of its
 *  queries and rows, its first two words feeding one tile step and its last two the next, so
 *  queries and rows take one permutation of the dimensions; a kit without a tensor-core step dots
 *  whole fragments instead, gathered from the four lanes holding them. The kit finalizes every dot
 *  as the walk does, and a candidate beating its query's worst match stages in shared memory; once
 *  a step could overflow some query's staging, and at the end, every query keeps its staged
 *  candidates among its matches, a warp per query.
 *
 *  Items are claimed through @c assigned_queries range by range, so the blocks in flight read the
 *  same rows. The scratch holds every block of queries' count of finished ranges, then each query's
 *  matches in every range, a short range's ending in the sentinel. Candidates order as
 *  @c vram_scored_node, so a tie in distance keeps the lower row. @p kernel_ fixes the ranking
 *  metric, so the epilogue branches on none, while the matches convert out by the sink's own
 *  metric, as a walk's do. @p resident_blocks_ is the grid's share of every multiprocessor, which
 *  the host split the ranges by.
 */
template <a_vram_quads_kit kit_, nk_kernel_kind_t kernel_, u32_t resident_blocks_>
__device__ __forceinline__ void cuda_scan(vram_search_view<kit_> const& view, vram_search_sink<kit_> const& sink) {
    using fragment_t = typename kit_::fragment_t;
    using dot_t = typename kit_::dot_t;
    using norms_t = typename kit_::norms_t;
    using tile_t = std::array<dot_t, 4>;
    static_assert(vram_warps_per_block_k == 4, "Four warps split a scanning step two by two");
    constexpr u32_t tile_k = cuda_scan_tile_k, staging_k = 2 * tile_k, rounds_k = staging_k / cuda_warp_t::width_k;
    constexpr u32_t width_k = cuda_warp_t::width_k;
    extern __shared__ vram_scored_node<node_id_t> staged[];
    __shared__ vram_scored_node<node_id_t> worst[tile_k];
    __shared__ u32_t staged_counts[tile_k], kept_counts[tile_k];
    __shared__ norms_t query_norms[tile_k];
    __shared__ u32_t staging_full[3];
    __shared__ u32_t claimed;
    __shared__ bool merging;

    vram_flat_view<kit_> const& storage = view.storage;
    u32_t const warp = threadIdx.x / width_k, lane = threadIdx.x % width_k;
    u32_t const group = lane / 4, quarter = lane % 4;
    u32_t const warp_queries = (warp >> 1) * 32, warp_rows = (warp & 1) * 32;
    u32_t const blocks = divide_round_up(view.queries_count, tile_k);
    u32_t const visible = view.sampling_bound, count = sink.count;
    u32_t const ranges = cuda_scan_ranges(gridDim.x, resident_blocks_, blocks, visible);
    u32_t const range_rows = round_up_to_multiple(divide_round_up(visible, ranges), tile_k);
    u32_t* const finished_ranges = reinterpret_cast<u32_t*>(view.arena);
    vram_scored_node<node_id_t>* const matches = reinterpret_cast<vram_scored_node<node_id_t>*>(
        finished_ranges + round_up_to_multiple(blocks, 4u));

    for (;;) {
        // The barrier also parts the last item's merge from this item's staging.
        if (threadIdx.x == 0) claimed = cuda_warp_t::fetch_add_relaxed(*view.assigned_queries, 1u);
        __syncthreads();
        u32_t const item = claimed;
        if (item >= blocks * ranges) return;
        u32_t const range = item / blocks, block = item % blocks;
        u32_t const first_query = block * tile_k, block_queries = min_of(tile_k, view.queries_count - first_query);
        u32_t const first_row = static_cast<u32_t>(min_of<u64_t>(u64_t {range} * range_rows, visible));
        u32_t const end_row = static_cast<u32_t>(min_of<u64_t>(u64_t {first_row} + range_rows, visible));

        // Queries past the block or keeping none rank nothing: no entry orders below the zero word.
        for (u32_t local = threadIdx.x; local < tile_k; local += blockDim.x) {
            worst[local] = local < block_queries && count ? vram_scored_node<node_id_t>::sentinel()
                                                          : vram_scored_node<node_id_t> {0};
            staged_counts[local] = 0, kept_counts[local] = 0;
        }
        if (threadIdx.x < 3) staging_full[threadIdx.x] = 0;
        for (u32_t local = warp; local < tile_k; local += vram_warps_per_block_k) {
            fragment_t const* const query_row = vram_row(view.queries, first_query + min_of(local, block_queries - 1),
                                                         storage.geometry.fragments_per_row);
            typename kit_::norms_accumulator_t accumulator {};
            for (u32_t operand = lane; operand < storage.geometry.code_fragments_per_row; operand += width_k)
                accumulator = kit_::accumulate_norms(
                    vram_steps<kit_>::load_step(query_row, storage.geometry.scales_offset, operand), accumulator);
            accumulator = vram_reduce_norms<cuda_warp_t, ampere_scan_t>(accumulator);
            if (lane == 0) query_norms[local] = kit_::partials_to_norms(accumulator);
        }
        __syncthreads();

        // A lane holds queries `group` and `group + 8` against rows `2 * quarter` and one past it.
        fragment_t const* query_rows[2][2];
        norms_t lane_norms[2][2];
        f32_t radii[2][2];
#pragma unroll 2
        for (u32_t tile = 0; tile != 2; ++tile)
#pragma unroll 2
            for (u32_t half = 0; half != 2; ++half) {
                u32_t const local = warp_queries + tile * 16 + half * 8 + group;
                query_rows[tile][half] = vram_row(view.queries, first_query + min_of(local, block_queries - 1),
                                                  storage.geometry.fragments_per_row);
                lane_norms[tile][half] = query_norms[local];
            }

        for (u32_t base = first_row, step = 0;; base += tile_k, ++step) {
            bool const finished = base >= end_row;
            if (step == 0 || finished || staging_full[(step + 2) % 3]) {
                // Kept matches only move up, so moving them top down overwrites none unread.
                for (u32_t local = warp; local < block_queries; local += vram_warps_per_block_k) {
                    u32_t const pending = staged_counts[local], held = kept_counts[local];
                    if (!pending) continue;
                    vram_scored_node<node_id_t>* const kept =
                        matches + (std::size_t {first_query + local} * ranges + range) * count;
                    vram_scored_node<node_id_t> const* const candidates = staged + local * staging_k;
                    u32_t places[rounds_k];
#pragma unroll rounds_k
                    for (u32_t round = 0; round != rounds_k; ++round) {
                        u32_t const index = round * width_k + lane;
                        places[round] = 0;
                        if (index >= pending) continue;
                        vram_scored_node<node_id_t> const candidate = candidates[index];
                        for (u32_t other = 0; other != pending; ++other) places[round] += candidates[other] < candidate;
                        places[round] += vram_rank_below(held, candidate.bits_, vram_ties_t::excluded_k,
                                                         [&](u32_t rank) noexcept { return kept[rank].bits_; });
                    }
                    for (u32_t top = held; top;) {
                        u32_t const first = top > width_k ? top - width_k : 0;
                        u32_t const index = first + lane;
                        vram_scored_node<node_id_t> const value = index < top ? kept[index]
                                                                              : vram_scored_node<node_id_t>::sentinel();
                        cuda_warp_t::sync();
                        u32_t place = index;
                        for (u32_t other = 0; other != pending; ++other) place += candidates[other] < value;
                        if (index < top && place < count) kept[place] = value;
                        cuda_warp_t::sync();
                        top = first;
                    }
#pragma unroll rounds_k
                    for (u32_t round = 0; round != rounds_k; ++round) {
                        u32_t const index = round * width_k + lane;
                        if (index < pending && places[round] < count) kept[places[round]] = candidates[index];
                    }
                    cuda_warp_t::sync();
                    u32_t const now_held = min_of(held + pending, count);
                    if (lane == 0) {
                        kept_counts[local] = now_held, staged_counts[local] = 0;
                        worst[local] = now_held == count ? kept[count - 1] : vram_scored_node<node_id_t>::sentinel();
                    }
                }
                __syncthreads();
                // The widest distance the worst match covers, or NaN until the matches fill.
#pragma unroll 2
                for (u32_t tile = 0; tile != 2; ++tile)
#pragma unroll 2
                    for (u32_t half = 0; half != 2; ++half) {
                        u32_t const widest = worst[warp_queries + tile * 16 + half * 8 + group].distance_bits() << 1 |
                                             1u;
                        radii[tile][half] = __uint_as_float(widest ^
                                                            (widest & 0x80000000u ? 0x80000000u : 0xFFFFFFFFu));
                    }
                if (finished) break;
            }
            // The next step's flag was read two barriers ago, and is raised past this one.
            if (threadIdx.x == 0) staging_full[(step + 1) % 3] = 0;

            fragment_t const* rows[4];
            norms_t row_norms[4][2];
#pragma unroll 4
            for (u32_t tile = 0; tile != 4; ++tile) {
                rows[tile] = storage.vector_span_for(min_of(base + warp_rows + tile * 8 + group, end_row - 1));
                // Requested ahead of the products, which hide their latency from the epilogue.
#pragma unroll 2
                for (u32_t column = 0; column != 2; ++column)
                    row_norms[tile][column] = storage.norm_for(
                        min_of(base + warp_rows + tile * 8 + quarter * 2 + column, end_row - 1));
            }
            tile_t tiles[2][4] = {};
            cuda_scan_products<kit_>(query_rows, rows, storage.geometry, group, quarter, tiles);
#pragma unroll 2
            for (u32_t query_tile = 0; query_tile != 2; ++query_tile)
#pragma unroll 2
                for (u32_t half = 0; half != 2; ++half)
#pragma unroll 4
                    for (u32_t row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 2
                        for (u32_t column = 0; column != 2; ++column) {
                            u32_t const row = base + warp_rows + row_tile * 8 + quarter * 2 + column;
                            dot_t const dot = tiles[query_tile][row_tile][half * 2 + column];
                            distance_t const distance = kit_::distance(kernel_, dot, lane_norms[query_tile][half],
                                                                       row_norms[row_tile][column]);
                            if (row >= end_row || distance > radii[query_tile][half]) continue;
                            vram_scored_node<node_id_t> const candidate = vram_scored_node<node_id_t>::make(distance,
                                                                                                            row);
                            u32_t const local = warp_queries + query_tile * 16 + half * 8 + group;
                            if (!(candidate < worst[local])) continue;
                            u32_t const slot = cuda_warp_t::fetch_add_relaxed(staged_counts[local], 1u);
                            staged[local * staging_k + slot] = candidate;
                            if (slot >= staging_k - tile_k) staging_full[step % 3] = 1;
                        }
            __syncthreads();
        }

        for (u32_t local = threadIdx.x; local < block_queries; local += blockDim.x) {
            vram_scored_node<node_id_t>* const kept = matches +
                                                      (std::size_t {first_query + local} * ranges + range) * count;
            if (kept_counts[local] < count) kept[kept_counts[local]] = vram_scored_node<node_id_t>::sentinel();
        }
        if (threadIdx.x == 0)
            cuda_warp_t::fetch_add_relaxed(view.telemetry->scored, u64_t {end_row - first_row} * block_queries);
        // Every range's matches are written before the finish that lets the last range read them.
        cuda_warp_t::fence_release();
        __syncthreads();
        if (threadIdx.x == 0)
            merging = cuda_atomic_ref<u32_t>(finished_ranges[block]).fetch_add(1u, cuda::memory_order_acq_rel) ==
                      ranges - 1;
        __syncthreads();
        if (!merging) continue;
        cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_device);

        // Each lane keeps its ranges' nearest unmerged matches; the warp's nearest is written next.
        vram_scored_node<node_id_t>* const heads = staged + warp * ranges;
        u32_t* const taken = reinterpret_cast<u32_t*>(staged + vram_warps_per_block_k * ranges) + warp * ranges;
        for (u32_t local = warp; local < block_queries; local += vram_warps_per_block_k) {
            u32_t const query = first_query + local;
            vram_scored_node<node_id_t>* const query_matches = matches + std::size_t {query} * ranges * count;
            node_id_t* const ids_row = vram_row(sink.result_ids, query, count);
            distance_t* const distances_row = sink.result_distances ? vram_row(sink.result_distances, query, count)
                                                                    : nullptr;
            for (u32_t of_range = lane; of_range < ranges; of_range += width_k) {
                heads[of_range] = count ? vram_scored_node<node_id_t> {cuda_warp_t::load_relaxed(
                                              query_matches[std::size_t {of_range} * count].bits_)}
                                        : vram_scored_node<node_id_t>::sentinel();
                taken[of_range] = 0;
            }
            u32_t chosen = ranges, found = 0;
            bool advanced = true;
            for (u32_t rank = 0; rank != count; ++rank) {
                if (advanced) {
                    chosen = lane;
                    for (u32_t of_range = lane + width_k; of_range < ranges; of_range += width_k)
                        if (heads[of_range] < heads[chosen]) chosen = of_range;
                }
                vram_scored_node<node_id_t> const held = chosen < ranges ? heads[chosen]
                                                                         : vram_scored_node<node_id_t>::sentinel();
                vram_scored_node<node_id_t> const least = vram_reduce_least<cuda_warp_t>(held);
                if (lane == 0) {
                    ids_row[rank] = least.id();
                    if (distances_row) distances_row[rank] = kit_::convert_to_distance(sink.kernel, least.distance());
                }
                found += least.id() != node_id_unknown_k;
                // Every row sits in one range, so one lane at most holds the nearest.
                advanced = held == least && !(least == vram_scored_node<node_id_t>::sentinel());
                if (advanced) {
                    u32_t const position = ++taken[chosen];
                    heads[chosen] = position < count
                                        ? vram_scored_node<node_id_t> {cuda_warp_t::load_relaxed(
                                              query_matches[std::size_t {chosen} * count + position].bits_)}
                                        : vram_scored_node<node_id_t>::sentinel();
                }
            }
            if (sink.counts && lane == 0) sink.counts[query] = found;
        }
    }
}

/** Writes to @p nearest_rows, for each of a lane's eight rows, the nearest of the four hubs from
 *  @p first_hub it scored in @p tiles, folded with the seven lanes holding the same rows; only the
 *  lanes of group zero write. */
template <a_vram_quads_kit kit_, nk_kernel_kind_t kernel_>
__device__ __forceinline__ void cuda_fold_nearest_hubs( //
    std::array<typename kit_::dot_t, 4> const (&tiles)[2][4], typename kit_::norms_t const (&row_norms)[4][2],
    typename kit_::norms_t const (&hub_norms)[2][2], u32_t first_hub, u32_t hubs, u32_t group,
    vram_scored_node<node_id_t>* nearest_rows) noexcept {
    using scored_t = vram_scored_node<node_id_t>;
#pragma unroll 8
    for (u32_t row = 0; row != 8; ++row) {
        u32_t const row_tile = row / 2, column = row % 2;
        scored_t kept = scored_t::sentinel();
#pragma unroll 4
        for (u32_t hub_slot = 0; hub_slot != 4; ++hub_slot) {
            u32_t const hub_tile = hub_slot / 2, half = hub_slot % 2, hub = first_hub + hub_slot * 8;
            if (hub >= hubs) continue;
            scored_t const scored = vram_scored_pair<kit_>(kernel_, tiles[hub_tile][row_tile][half * 2 + column],
                                                           row_norms[row_tile][column], hub_norms[hub_tile][half], hub);
            if (scored < kept) kept = scored;
        }
        // The eight lanes holding these rows differ in bits 2 to 4.
        kept = vram_reduce_least<cuda_warp_t, 2>(kept);
        if (group == 0) nearest_rows[row_tile * 8 + column] = kept;
    }
}

/**
 *  @brief Files every entry of a gather's runs under its nearest hub on the scan's step, one item a
 *      block, the hubs as queries and the item's entries as rows, 64 of each at a time.
 *
 *  A lane keeps, for each of its eight rows, the nearest of its four hubs; the eight lanes sharing
 *  those rows fold it by shuffles, and the two warps holding the other half of the hubs fold it
 *  through shared memory, so ties go to the lower hub and no atomic decides one. Every distance
 *  goes through @ref unum::usearch::dense::vram_scored_pair, as the SIMT gather's do. Hubs and
 *  entries are read in place, as a scan reads its queries and rows.
 */
template <a_vram_quads_kit kit_, nk_kernel_kind_t kernel_>
__device__ __forceinline__ void cuda_gather_neighborhoods(vram_gather_neighborhoods_view<kit_> const& view) {
    using fragment_t = typename kit_::fragment_t;
    using norms_t = typename kit_::norms_t;
    using tile_t = std::array<typename kit_::dot_t, 4>;
    using scored_t = vram_scored_node<node_id_t>;
    static_assert(vram_warps_per_block_k == 4, "Four warps split a scanning step two by two");
    constexpr u32_t tile_k = cuda_scan_tile_k, width_k = cuda_warp_t::width_k;
    __shared__ scored_t halves[2][tile_k];
    __shared__ scored_t nearest[tile_k];
    __shared__ u32_t claimed;
    vram_flat_view<kit_> const& storage = view.storage;
    u32_t const warp = threadIdx.x / width_k, lane = threadIdx.x % width_k;
    u32_t const group = lane / 4, quarter = lane % 4;
    u32_t const warp_hubs = (warp >> 1) * 32, warp_rows = (warp & 1) * 32;
    u32_t const items = view.run_items[view.runs_count];
    vram_telemetry_t telemetry;
    for (;;) {
        if (threadIdx.x == 0) claimed = cuda_warp_t::fetch_add_relaxed(*view.assigned_items, 1u);
        __syncthreads();
        u32_t const item = claimed;
        if (item >= items) break;
        vram_gather_item_t const share = vram_gather_item(view, item, vram_warps_per_block_k);
        vram_neighborhood_run_t const run = share.run;
        u32_t const* const hub_nodes = view.hub_nodes + run.first_hub;
        auto node_of = [&](u32_t position) noexcept {
            position = min_of(position, share.bound - 1);
            return view.entries ? view.entries[run.first + position] : run.first + position;
        };
        for (u32_t base = share.first; base < share.bound; base += tile_k) {
            u32_t const rows_count = min_of(tile_k, share.bound - base);
            // A lane loads rows `group` of its row tiles and keeps rows `2 * quarter` and the next.
            fragment_t const* rows[4];
            norms_t row_norms[4][2];
#pragma unroll 4
            for (u32_t tile = 0; tile != 4; ++tile) {
                rows[tile] = storage.vector_span_for(node_of(base + warp_rows + tile * 8 + group));
#pragma unroll 2
                for (u32_t column = 0; column != 2; ++column)
                    row_norms[tile][column] = storage.norm_for(
                        node_of(base + warp_rows + tile * 8 + quarter * 2 + column));
            }
            if (threadIdx.x < tile_k) nearest[threadIdx.x] = scored_t::sentinel();
            for (u32_t hub_base = 0; hub_base < run.hubs; hub_base += tile_k) {
                fragment_t const* hub_rows[2][2];
                norms_t hub_norms[2][2];
#pragma unroll 2
                for (u32_t tile = 0; tile != 2; ++tile)
#pragma unroll 2
                    for (u32_t half = 0; half != 2; ++half) {
                        u32_t const hub = min_of(hub_base + warp_hubs + tile * 16 + half * 8 + group, run.hubs - 1);
                        hub_rows[tile][half] = storage.vector_span_for(hub_nodes[hub]);
                        hub_norms[tile][half] = storage.norm_for(hub_nodes[hub]);
                    }
                tile_t tiles[2][4] = {};
                cuda_scan_products<kit_>(hub_rows, rows, storage.geometry, group, quarter, tiles);
                cuda_fold_nearest_hubs<kit_, kernel_>(tiles, row_norms, hub_norms, hub_base + warp_hubs + group,
                                                      run.hubs, group, halves[warp >> 1] + warp_rows + quarter * 2);
                __syncthreads();
                if (threadIdx.x < tile_k) {
                    scored_t kept = nearest[threadIdx.x];
                    if (halves[0][threadIdx.x] < kept) kept = halves[0][threadIdx.x];
                    if (halves[1][threadIdx.x] < kept) kept = halves[1][threadIdx.x];
                    nearest[threadIdx.x] = kept;
                }
                __syncthreads();
            }
            // An entry no distance reached joins its run's first hub, as the SIMT gather files it.
            if (threadIdx.x < rows_count)
                view.entry_neighborhoods[node_of(base + threadIdx.x)] = static_cast<u16_t>(
                    nearest[threadIdx.x] == scored_t::sentinel() ? 0 : nearest[threadIdx.x].id());
            if (lane == 0) telemetry.scored += rows_count * run.hubs / vram_warps_per_block_k;
            __syncthreads();
        }
    }
    telemetry.template flush<cuda_warp_t, vram_traversal_t::searching_k>(view.telemetry, lane);
}

/** The tile gather under the metric of @p view 's storage, fixed per instantiation, as the scan
 *  picks its own: each kit's last metric is the one its @c distance falls back to. */
template <a_vram_quads_kit kit_>
__device__ __forceinline__ void cuda_gather_by_metric(vram_gather_neighborhoods_view<kit_> const& view) {
    if constexpr (std::is_same_v<typename kit_::scalar_t, nk::u1x8_t>) switch (view.storage.geometry.kernel) {
        case nk_kernel_dot_k: cuda_gather_neighborhoods<kit_, nk_kernel_dot_k>(view); break;
        case nk_kernel_hamming_k: cuda_gather_neighborhoods<kit_, nk_kernel_hamming_k>(view); break;
        default: cuda_gather_neighborhoods<kit_, nk_kernel_jaccard_k>(view); break;
        }
    else switch (view.storage.geometry.kernel) {
        case nk_kernel_dot_k: cuda_gather_neighborhoods<kit_, nk_kernel_dot_k>(view); break;
        case nk_kernel_angular_k: cuda_gather_neighborhoods<kit_, nk_kernel_angular_k>(view); break;
        default: cuda_gather_neighborhoods<kit_, nk_kernel_euclidean_k>(view); break;
        }
}

/**
 *  @brief Scores the @p count entries of one neighborhood all against all on the scan's step and
 *      keeps each entry's nearest @c connectivity mates, by position, ascending, into its slice of
 *      @p mates, the sentinel past the last.
 *
 *  The entries are both the queries and the rows, 64 of each a step, so both directions of every
 *  pair are scored, each into its own query's mates, never an entry against itself, and no atomic
 *  merges a pair. A candidate beating its query's worst mate stages in @p staged, the scan's
 *  staged candidates, and every query merges its staged ones into its mates a warp a query, as the
 *  scan merges its matches. Distances go through @ref unum::usearch::dense::vram_scored_pair, as
 *  the SIMT mates' do.
 */
template <a_vram_quads_kit kit_, nk_kernel_kind_t kernel_>
__device__ __forceinline__ void cuda_score_mates(vram_flat_view<kit_> const& storage, u32_t const* entries, u32_t count,
                                                 vram_scored_node<node_id_t>* staged,
                                                 vram_scored_node<node_id_t>* mates,
                                                 vram_telemetry_t& telemetry) noexcept {
    using fragment_t = typename kit_::fragment_t;
    using norms_t = typename kit_::norms_t;
    using tile_t = std::array<typename kit_::dot_t, 4>;
    using scored_t = vram_scored_node<node_id_t>;
    constexpr u32_t tile_k = cuda_scan_tile_k, staging_k = 2 * tile_k, width_k = cuda_warp_t::width_k;
    constexpr u32_t rounds_k = staging_k / width_k;
    __shared__ scored_t worst[tile_k];
    __shared__ u32_t staged_counts[tile_k], kept_counts[tile_k];
    __shared__ u32_t staging_full[3];
    u32_t const warp = threadIdx.x / width_k, lane = threadIdx.x % width_k;
    u32_t const group = lane / 4, quarter = lane % 4;
    u32_t const warp_queries = (warp >> 1) * 32, warp_rows = (warp & 1) * 32;
    u32_t const connectivity = storage.connectivity;
    auto entry_of = [&](u32_t position) noexcept { return entries[min_of(position, count - 1)]; };
    for (u32_t first_query = 0; first_query < count; first_query += tile_k) {
        u32_t const block_queries = min_of(tile_k, count - first_query);
        // Queries past the neighborhood keep nothing: no entry orders below the zero word.
        for (u32_t local = threadIdx.x; local < tile_k; local += blockDim.x) {
            worst[local] = local < block_queries ? scored_t::sentinel() : scored_t {0};
            staged_counts[local] = 0, kept_counts[local] = 0;
        }
        if (threadIdx.x < 3) staging_full[threadIdx.x] = 0;
        fragment_t const* query_rows[2][2];
        norms_t query_norms[2][2];
#pragma unroll 2
        for (u32_t tile = 0; tile != 2; ++tile)
#pragma unroll 2
            for (u32_t half = 0; half != 2; ++half) {
                u32_t const node = entry_of(first_query + warp_queries + tile * 16 + half * 8 + group);
                query_rows[tile][half] = storage.vector_span_for(node);
                query_norms[tile][half] = storage.norm_for(node);
            }
        __syncthreads();
        for (u32_t base = 0, step = 0;; base += tile_k, ++step) {
            bool const finished = base >= count;
            if (step == 0 || finished || staging_full[(step + 2) % 3]) {
                // Kept mates only move up, so moving them top down overwrites none unread.
                for (u32_t local = warp; local < block_queries; local += vram_warps_per_block_k) {
                    u32_t const pending = staged_counts[local], held = kept_counts[local];
                    if (!pending) continue;
                    scored_t* const kept = mates + std::size_t {first_query + local} * connectivity;
                    scored_t const* const candidates = staged + local * staging_k;
                    u32_t places[rounds_k];
#pragma unroll rounds_k
                    for (u32_t round = 0; round != rounds_k; ++round) {
                        u32_t const index = round * width_k + lane;
                        places[round] = 0;
                        if (index >= pending) continue;
                        scored_t const candidate = candidates[index];
                        for (u32_t other = 0; other != pending; ++other) places[round] += candidates[other] < candidate;
                        places[round] += vram_rank_below(held, candidate.bits_, vram_ties_t::excluded_k,
                                                         [&](u32_t rank) noexcept { return kept[rank].bits_; });
                    }
                    for (u32_t top = held; top;) {
                        u32_t const first = top > width_k ? top - width_k : 0;
                        u32_t const index = first + lane;
                        scored_t const value = index < top ? kept[index] : scored_t::sentinel();
                        cuda_warp_t::sync();
                        u32_t place = index;
                        for (u32_t other = 0; other != pending; ++other) place += candidates[other] < value;
                        if (index < top && place < connectivity) kept[place] = value;
                        cuda_warp_t::sync();
                        top = first;
                    }
#pragma unroll rounds_k
                    for (u32_t round = 0; round != rounds_k; ++round) {
                        u32_t const index = round * width_k + lane;
                        if (index < pending && places[round] < connectivity) kept[places[round]] = candidates[index];
                    }
                    cuda_warp_t::sync();
                    u32_t const now_held = min_of(held + pending, connectivity);
                    if (lane == 0) {
                        kept_counts[local] = now_held, staged_counts[local] = 0;
                        worst[local] = now_held == connectivity ? kept[connectivity - 1] : scored_t::sentinel();
                    }
                }
                __syncthreads();
                if (finished) break;
            }
            // The next step's flag was read two barriers ago, and is raised past this one.
            if (threadIdx.x == 0) staging_full[(step + 1) % 3] = 0;
            fragment_t const* rows[4];
            norms_t row_norms[4][2];
#pragma unroll 4
            for (u32_t tile = 0; tile != 4; ++tile) {
                rows[tile] = storage.vector_span_for(entry_of(base + warp_rows + tile * 8 + group));
#pragma unroll 2
                for (u32_t column = 0; column != 2; ++column)
                    row_norms[tile][column] = storage.norm_for(
                        entry_of(base + warp_rows + tile * 8 + quarter * 2 + column));
            }
            tile_t tiles[2][4] = {};
            cuda_scan_products<kit_>(query_rows, rows, storage.geometry, group, quarter, tiles);
#pragma unroll 2
            for (u32_t query_tile = 0; query_tile != 2; ++query_tile)
#pragma unroll 2
                for (u32_t half = 0; half != 2; ++half)
#pragma unroll 4
                    for (u32_t row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 2
                        for (u32_t column = 0; column != 2; ++column) {
                            u32_t const row = base + warp_rows + row_tile * 8 + quarter * 2 + column;
                            u32_t const local = warp_queries + query_tile * 16 + half * 8 + group;
                            if (row >= count || row == first_query + local) continue;
                            scored_t const candidate = vram_scored_pair<kit_>(
                                kernel_, tiles[query_tile][row_tile][half * 2 + column], query_norms[query_tile][half],
                                row_norms[row_tile][column], row);
                            if (!(candidate < worst[local])) continue;
                            u32_t const slot = cuda_warp_t::fetch_add_relaxed(staged_counts[local], 1u);
                            staged[local * staging_k + slot] = candidate;
                            if (slot >= staging_k - tile_k) staging_full[step % 3] = 1;
                        }
            if (lane == 0) telemetry.scored += min_of(tile_k, count - base) * block_queries / vram_warps_per_block_k;
            __syncthreads();
        }
        for (u32_t local = threadIdx.x; local < block_queries; local += blockDim.x)
            if (kept_counts[local] < connectivity)
                mates[std::size_t {first_query + local} * connectivity + kept_counts[local]] = scored_t::sentinel();
        __syncthreads();
    }
}

/** The tile mate scoring of metric @p kernel_: @ref cuda_score_mates over the scan's staged
 *  candidates in the block's shared memory when the launch granted them, or else the SIMT scoring
 *  with every row read in place. */
template <nk_kernel_kind_t kernel_>
struct cuda_tile_mates {
    template <a_vram_quads_kit kit_, typename warp_type_>
    static __device__ __forceinline__ void score(vram_restitch_view<kit_> const& view, u32_t const* entries,
                                                 u32_t count, byte_t* shared, vram_scored_node<node_id_t>* mates,
                                                 u32_t warp, u32_t lane, vram_telemetry_t& telemetry) noexcept {
        if (!view.staged_bytes)
            return vram_simt_mates_t::score<kit_, warp_type_>(view, entries, count, shared, mates, warp, lane,
                                                              telemetry);
        cuda_score_mates<kit_, kernel_>(view.storage, entries, count,
                                        reinterpret_cast<vram_scored_node<node_id_t>*>(shared), mates, telemetry);
    }
};

/** The restitch with tile mates under the metric of @p view 's storage, picked as
 *  @ref cuda_gather_by_metric picks it. */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_>
__device__ __forceinline__ void cuda_restitch(vram_restitch_view<kit_> const& view) {
    if constexpr (std::is_same_v<typename kit_::scalar_t, nk::u1x8_t>) switch (view.storage.geometry.kernel) {
        case nk_kernel_dot_k:
            vram_restitch<kit_, schedule_, resident_blocks_, cuda_tile_mates<nk_kernel_dot_k>>(view);
            break;
        case nk_kernel_hamming_k:
            vram_restitch<kit_, schedule_, resident_blocks_, cuda_tile_mates<nk_kernel_hamming_k>>(view);
            break;
        default: vram_restitch<kit_, schedule_, resident_blocks_, cuda_tile_mates<nk_kernel_jaccard_k>>(view); break;
        }
    else switch (view.storage.geometry.kernel) {
        case nk_kernel_dot_k:
            vram_restitch<kit_, schedule_, resident_blocks_, cuda_tile_mates<nk_kernel_dot_k>>(view);
            break;
        case nk_kernel_angular_k:
            vram_restitch<kit_, schedule_, resident_blocks_, cuda_tile_mates<nk_kernel_angular_k>>(view);
            break;
        default: vram_restitch<kit_, schedule_, resident_blocks_, cuda_tile_mates<nk_kernel_euclidean_k>>(view); break;
        }
}

#pragma region Kernels

/** What every NVIDIA dense kernel @p kernel_ does first under @p capability_: waits on its stream
 *  predecessor where launches overlap, and, where it gathers rows, binds the tensor map its
 *  schedule gathers them through. */
template <typename kernel_enum_type_, kernel_enum_type_ kernel_, nk_capability_t capability_>
__device__ __forceinline__ void cuda_kernel_prologue(cuda_arguments_t const& launch) noexcept {
    using schedule_t = typename schedule_ladder<capability_>::schedule_t;
    using warp_t = typename schedule_t::warp_t;
    // Launched overlapping its predecessor's drain, so nothing is read before that predecessor
    // finishes; the successor's blocks may then start as this grid's blocks retire.
    if constexpr (cuda_overlaps_launches(capability_))
        asm volatile("griddepcontrol.wait;\n\tgriddepcontrol.launch_dependents;" ::: "memory");
    if constexpr (cuda_gathers_rows(kernel_) && cuda_gather_window_bytes<schedule_t>() != 0)
        schedule_t::bind(launch.rows_map, threadIdx.x % warp_t::width_k);
}

/** Every NVIDIA kernel of a walk basic graphs share: @p kernel_ picks the body, @p capability_ and
 *  @p dtype_ the kit, @p capability_ alone the schedule and its warp, @p slots_ the rung, and
 *  @p lookup_type_ is @c void, as @c cuda_dense_kernel takes it. The blocks
 *  @ref unum::usearch::dense::cuda_resident_blocks keeps per multiprocessor bound its registers and
 *  reach the body, which sizes its load window by them. The arguments stay in the parameter space,
 *  where a walk's schedule may read the tensor map. */
template <vram_kernel_t kernel_, nk_capability_t capability_, nk_dtype_t dtype_, u32_t slots_, typename lookup_type_>
__global__ void __launch_bounds__(vram_warps_per_block_k * 32,
                                  cuda_resident_blocks<capability_, dtype_>(kernel_, slots_))
    cuda_kernel(const __grid_constant__ cuda_arguments_t launch) {
    using kit_t = typename quads_ladder<typename nk::type_for<dtype_>::type, capability_>::kit_t;
    using schedule_t = typename schedule_ladder<capability_>::schedule_t;
    constexpr u32_t resident_blocks = cuda_resident_blocks<capability_, dtype_>(kernel_, slots_);
    vram_arguments_t const& arguments = launch.records;
    vram_graph_t const& graph = arguments.graph;
    cuda_kernel_prologue<vram_kernel_t, kernel_, capability_>(launch);
    if constexpr (kernel_ == vram_kernel_t::insert_k)
        vram_insert<kit_t, schedule_t, slots_, resident_blocks>(vram_view<kit_t>(arguments.build));
    else if constexpr (kernel_ == vram_kernel_t::back_link_k)
        vram_back_link<kit_t, schedule_t, resident_blocks>(vram_view<kit_t>(arguments.build));
    else if constexpr (kernel_ == vram_kernel_t::search_k)
        vram_walk_rung<kit_t, schedule_t, slots_, resident_blocks>(
            vram_view<kit_t>(arguments.search), vram_view<kit_t>(arguments.search_sink), vram_no_rescoring_t {});
    else if constexpr (kernel_ == vram_kernel_t::rebase_links_k)
        vram_rebase_links<cuda_warp_t>(graph.neighbors, graph.first_id, graph.rows_count, graph.connectivity,
                                       graph.source_first, graph.source_bound, graph.shift);
    else if constexpr (kernel_ == vram_kernel_t::gather_neighborhoods_k)
        cuda_gather_by_metric<kit_t>(vram_view<kit_t>(arguments.gather_neighborhoods));
    else if constexpr (kernel_ == vram_kernel_t::restitch_k)
        cuda_restitch<kit_t, schedule_t, resident_blocks>(vram_view<kit_t>(arguments.restitch));
    else if constexpr (vram_health_kernel(kernel_))
        vram_health_pass<kernel_, cuda_warp_t, ampere_scan_t>(arguments.health);
    else if constexpr (vram_split_kernel(kernel_)) vram_split_pass<kernel_, cuda_warp_t>(graph);
    else if constexpr (kernel_ == vram_kernel_t::gather_vectors_k) vram_gather_vectors<cuda_warp_t>(arguments.gather);
    else if constexpr (kernel_ == vram_kernel_t::sum_counts_k)
        vram_sum_counts<cuda_warp_t>(arguments.counts.counts, arguments.counts.queries_count, arguments.counts.total);
    else if constexpr (kernel_ == vram_kernel_t::resolve_products_k) {
        vram_multiply_t const& products = arguments.products;
        vram_resolve_products<cuda_warp_t>(
            products.ids, reinterpret_cast<typename kit_t::dot_t const*>(products.products), products.scored,
            products.keys, products.ids_stride, products.queries_count, vram_view(products.ranking));
    }
    else if constexpr (kernel_ == vram_kernel_t::compact_products_k) {
        vram_multiply_t const& products = arguments.products;
        vram_compact_products<cuda_warp_t, ampere_scan_t>(vram_view(products.ranking), products.block_bytes,
                                                          products.shards_count, products.queries_count, products.tape,
                                                          products.totals);
    }
    else if constexpr (kernel_ == vram_kernel_t::nominate_keys_k) {
        vram_maxsim_t const& maxsim = arguments.maxsim;
        vram_nominate_keys<cuda_warp_t>(vram_view(maxsim.gathered), maxsim.block_bytes, maxsim.shards_count,
                                        maxsim.query_offsets, maxsim.queries_count, vram_view(maxsim.nominees));
    }
    else if constexpr (kernel_ == vram_kernel_t::maxsim_rescore_k) {
        vram_maxsim_t const& maxsim = arguments.maxsim;
        vram_maxsim_rescore<kit_t, cuda_warp_t>(
            vram_view<kit_t>(maxsim.storage), reinterpret_cast<typename kit_t::fragment_t const*>(maxsim.queries),
            maxsim.query_offsets, maxsim.queries_count, maxsim.nominee_offsets, maxsim.nominees_count, maxsim.entries,
            maxsim.entries_count, reinterpret_cast<typename kit_t::dot_t*>(maxsim.partials), maxsim.rows_stride);
    }
    else if constexpr (kernel_ == vram_kernel_t::maxsim_fold_k) {
        vram_maxsim_t const& maxsim = arguments.maxsim;
        vram_maxsim_fold<kit_t, cuda_warp_t>(reinterpret_cast<typename kit_t::dot_t const*>(maxsim.partials),
                                             maxsim.block_bytes, maxsim.shards_count, maxsim.rows_stride,
                                             maxsim.query_offsets, maxsim.queries_count, maxsim.nominee_offsets,
                                             maxsim.nominees_count, maxsim.totals);
    }
    else if constexpr (kernel_ == vram_kernel_t::top_k_k) {
        vram_maxsim_t const& maxsim = arguments.maxsim;
        vram_top_k<cuda_warp_t>(maxsim.totals, maxsim.nominated, maxsim.queries_count, maxsim.wanted, maxsim.key_bytes,
                                maxsim.tape, maxsim.scored);
    }
}

/** Every NVIDIA kernel only dense indexes launch, alike in its arguments to @c cuda_kernel, with
 *  @p sink_type_ an attend's sink and @c void for every other kernel. */
template <vram_dense_kernel_t kernel_, nk_capability_t capability_, nk_dtype_t dtype_, u32_t slots_,
          typename sink_type_>
__global__ void __launch_bounds__(vram_warps_per_block_k * 32,
                                  cuda_resident_blocks<capability_, dtype_>(kernel_, slots_))
    cuda_dense_kernel(const __grid_constant__ cuda_arguments_t launch) {
    using kit_t = typename quads_ladder<typename nk::type_for<dtype_>::type, capability_>::kit_t;
    using schedule_t = typename schedule_ladder<capability_>::schedule_t;
    using warp_t = typename schedule_t::warp_t;
    constexpr u32_t resident_blocks = cuda_resident_blocks<capability_, dtype_>(kernel_, slots_);
    vram_arguments_t const& arguments = launch.records;
    vram_graph_t const& graph = arguments.graph;
    cuda_kernel_prologue<vram_dense_kernel_t, kernel_, capability_>(launch);
    // Only the floating dtypes take indexer heads; others export a plain walk never launched.
    if constexpr (kernel_ == vram_dense_kernel_t::search_indexer_k && a_floating_scalar<typename kit_t::scalar_t>)
        vram_walk_rung<kit_t, schedule_t, slots_, resident_blocks>(
            vram_view<kit_t>(arguments.search), vram_view<kit_t>(arguments.search_sink),
            vram_view<kit_t, schedule_t>(arguments.rescoring, arguments.search.storage));
    else if constexpr (kernel_ == vram_dense_kernel_t::search_indexer_k)
        vram_walk_rung<kit_t, schedule_t, slots_, resident_blocks>(
            vram_view<kit_t>(arguments.search), vram_view<kit_t>(arguments.search_sink), vram_no_rescoring_t {});
    else if constexpr (kernel_ == vram_dense_kernel_t::scan_k) {
        vram_search_view<kit_t> const view = vram_view<kit_t>(arguments.search);
        vram_search_sink<kit_t> const sink = vram_view<kit_t>(arguments.search_sink);
        // Each kit's last metric is the one its `distance` falls back to.
        if constexpr (std::is_same_v<typename kit_t::scalar_t, nk::u1x8_t>) switch (sink.kernel) {
            case nk_kernel_dot_k: cuda_scan<kit_t, nk_kernel_dot_k, resident_blocks>(view, sink); break;
            case nk_kernel_hamming_k: cuda_scan<kit_t, nk_kernel_hamming_k, resident_blocks>(view, sink); break;
            default: cuda_scan<kit_t, nk_kernel_jaccard_k, resident_blocks>(view, sink); break;
            }
        else switch (sink.kernel) {
            case nk_kernel_dot_k: cuda_scan<kit_t, nk_kernel_dot_k, resident_blocks>(view, sink); break;
            case nk_kernel_angular_k: cuda_scan<kit_t, nk_kernel_angular_k, resident_blocks>(view, sink); break;
            default: cuda_scan<kit_t, nk_kernel_euclidean_k, resident_blocks>(view, sink); break;
            }
    }
    else if constexpr (kernel_ == vram_dense_kernel_t::multiply_k)
        vram_walk_rung<kit_t, schedule_t, slots_, resident_blocks>(vram_view<kit_t>(arguments.search),
                                                                   vram_view<kit_t, warp_t>(arguments.multiply_sink),
                                                                   vram_no_rescoring_t {});
    else if constexpr (kernel_ == vram_dense_kernel_t::attend_k) {
        vram_rescoring_t const& rescoring = arguments.rescoring;
        sink_type_ sink;
        std::memcpy(&sink, arguments.attend.sink_bytes, sizeof(sink_type_));
        vram_search_view<kit_t> const view = vram_view<kit_t>(arguments.search);
        vram_walk_rung<kit_t, schedule_t, slots_, resident_blocks>(
            view, vram_attend_sink<kit_t, warp_t, sink_type_> {sink, view.storage, arguments.attend.heads_count},
            vram_attend_heads_rescoring<kit_t, warp_t> {
                reinterpret_cast<typename kit_t::fragment_t const*>(rescoring.heads), nullptr, rescoring.heads_count,
                view.storage.geometry.fragments_per_row});
    }
    else if constexpr (kernel_ == vram_dense_kernel_t::fold_k)
        vram_fold<kit_t, schedule_t, resident_blocks>(vram_view<kit_t>(arguments.fold));
    else if constexpr (kernel_ == vram_dense_kernel_t::derive_norms_k)
        vram_derive_norms<kit_t, warp_t, typename schedule_t::scan_t>(vram_view<kit_t>(graph.storage), graph.first_id,
                                                                      graph.rows_count);
    else if constexpr (kernel_ == vram_dense_kernel_t::rmscast_k && an_absmax_integer_dtype<dtype_>)
        vram_absmax_cast<warp_t, dtype_>(arguments.rmscast);
    // Narrow floats and block-scaled formats import at unit RMS; other dtypes never launch theirs.
    else if constexpr (kernel_ == vram_dense_kernel_t::rmscast_k && dtype_ == nk_f16_k)
        nk_each_rmscast_f16_cuda_vectors_(arguments.rmscast);
    else if constexpr (kernel_ == vram_dense_kernel_t::rmscast_k && dtype_ == nk_e4m3_k)
        nk_each_rmscast_e4m3_cuda_vectors_(arguments.rmscast);
    else if constexpr (kernel_ == vram_dense_kernel_t::rmscast_k && dtype_ == nk_e5m2_k)
        nk_each_rmscast_e5m2_cuda_vectors_(arguments.rmscast);
    else if constexpr (kernel_ == vram_dense_kernel_t::rmscast_k && dtype_ == nk_e2m3_k)
        nk_each_rmscast_e2m3_cuda_vectors_(arguments.rmscast);
    else if constexpr (kernel_ == vram_dense_kernel_t::rmscast_k && dtype_ == nk_e3m2_k)
        nk_each_rmscast_e3m2_cuda_vectors_(arguments.rmscast);
    else if constexpr (kernel_ == vram_dense_kernel_t::rmscast_k && dtype_ == nk_nvfp4_k)
        nk_each_rmscast_nvfp4_cuda_vectors_(arguments.rmscast);
    else if constexpr (kernel_ == vram_dense_kernel_t::resolve_matches_k)
        vram_resolve_matches<cuda_warp_t>(arguments.matches.ids, arguments.matches.distances, arguments.matches.walked,
                                          arguments.matches.keys, arguments.matches.queries_count,
                                          vram_view(arguments.matches.ranking));
    else if constexpr (kernel_ == vram_dense_kernel_t::merge_matches_k)
        vram_merge_matches<cuda_warp_t>(vram_view(arguments.matches.gathered), arguments.matches.block_bytes,
                                        arguments.matches.shards, arguments.matches.queries_count,
                                        vram_view(arguments.matches.ranking));
}

template <nk_capability_t capability_, nk_dtype_t dtype_, std::size_t... rungs_>
__device__ void cuda_instantiate_rungs(std::index_sequence<rungs_...>) noexcept {
    (static_cast<void>(&cuda_kernel<cuda_rungs[rungs_].kernel, capability_, dtype_, cuda_rungs[rungs_].slots, void>),
     ...);
}

template <nk_capability_t capability_, nk_dtype_t dtype_, std::size_t... rungs_>
__device__ void cuda_instantiate_dense_rungs(std::index_sequence<rungs_...>) noexcept {
    (static_cast<void>(&cuda_dense_kernel<cuda_dense_rungs[rungs_].kernel, capability_, dtype_,
                                          cuda_dense_rungs[rungs_].slots, void>),
     ...);
}

template <nk_capability_t capability_, nk_dtype_t dtype_, typename sink_type_, std::size_t... rungs_>
__device__ void cuda_instantiate_attends(std::index_sequence<rungs_...>) noexcept {
    (static_cast<void>(
         &cuda_dense_kernel<vram_dense_kernel_t::attend_k, capability_, dtype_, cuda_walk_rungs[rungs_], sink_type_>),
     ...);
}

/** Instantiates every kernel one dtype exports under one ceiling, and its attends over each of
 *  @p sink_types_; a unit compiling a fatbin names it once per compiled dtype. Taking the
 *  kernels' addresses in device code makes NVCC emit them, while a host-only pass emits no launch
 *  stub. */
template <nk_capability_t capability_, nk_dtype_t dtype_, typename... sink_types_>
__device__ void cuda_instantiate() noexcept {
    cuda_instantiate_rungs<capability_, dtype_>(
        std::make_index_sequence<sizeof(cuda_rungs) / sizeof(cuda_rungs[0])> {});
    cuda_instantiate_dense_rungs<capability_, dtype_>(
        std::make_index_sequence<sizeof(cuda_dense_rungs) / sizeof(cuda_dense_rungs[0])> {});
    (cuda_instantiate_attends<capability_, dtype_, sink_types_>(
         std::make_index_sequence<sizeof(cuda_walk_rungs) / sizeof(cuda_walk_rungs[0])> {}),
     ...);
}

#pragma endregion Kernels

} // namespace unum::usearch::dense
