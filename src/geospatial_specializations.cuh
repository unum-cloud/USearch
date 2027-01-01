/**
 *  @file src/geospatial_specializations.cuh
 *  @author Ash Vardanian
 *  @date October 14, 2026
 *  @brief What one geospatial variant is spelled with and compiled through: the crossings of an
 *      observation, the geometry every geospatial variant adopts, the terrain and the judging of
 *      relations, and the variants over the basic indexes.
 *
 *  Every geospatial class unit in @c src/geospatial/ includes this to instantiate its variants.
 *  Their handles live in @c geospatial_index.cuh, whose verbs @c geospatial_index.cpp exports.
 */
#pragma once

#include <cmath> // `std::sqrt`, `std::floor`, `std::ceil`, `std::fmin`, `std::fmax` - rounding & distances

#include <array>       // `std::array` - a quad of stored observations, a sight line's points
#include <bit>         // `std::bit_cast` - the C key struct & `us::util::uuid128_t` share sixteen bytes
#include <span>        // `std::span` - a quad's entries and verdicts
#include <string_view> // `std::string_view` - tokens and paths

#include "usearch/geospatial/ram_metric.hpp" // `chord_metric`, `geospatial_ladder` - the CPU kits
#include "usearch/shapes/ram_metric.hpp"     // `us::shapes::status_of` - NumKong's statuses crossing
#if USEARCH_ARCH_CUDA_
#include "usearch/geospatial/vram_nvidia_metric.cuh" // `geospatial_ladder` - the NVIDIA kits
#endif
#if USEARCH_ARCH_ROCM_
#include "usearch/geospatial/vram_amd_metric.hip" // `geospatial_ladder` - the AMD kits
#endif

#include "geospatial_kits.hpp"       // `geospatial_vram_kit`, `geospatial_nvidia_fatbin_t` - what a build compiles
#include "basic_specializations.cuh" // `basic_sample_inputs_t` - the basic variants, `lib.hpp` under them

#pragma region Geospatial Variants

namespace util = unum::usearch::utilities;

/** One containment match before it is written: the query it answers, the entry's key and its chord
 *  in metres. */
struct geospatial_within_match_t {
    std::size_t query;
    usearch_key_t key;
    usearch_distance_t score;
};

/** Raises the largest deviation of every one of @p targets to the largest among @p sources, so a
 *  radius search reaches the entries a reshard moves there from the first one on. */
template <template <typename> class atomic_ref_template_, typename variant_type_>
void raise_target_deviations(std::span<variant_type_* const> sources,
                             std::span<variant_type_* const> targets) noexcept {
    util::u32_t largest = 0;
    for (variant_type_ const* const source : sources)
        largest = util::max_of(
            largest,
            atomic_ref_template_<util::u32_t const>(source->largest_deviation_metres).load(std::memory_order_relaxed));
    // A split gathers every other source into the first one before it cuts that one.
    if (targets.size() > 1) raise_to<atomic_ref_template_>(sources[0]->largest_deviation_metres, largest);
    for (variant_type_* const target : targets)
        raise_to<atomic_ref_template_>(target->largest_deviation_metres, largest);
}

/** One thread's line-of-sight scratch, kept across quads and calls. */
struct line_of_sight_buffers_t {
    util::growing_buffer<util::f32_t, thread_allocator_t> window_heights;
    util::growing_buffer<util::byte_t, thread_allocator_t> window_pack;

    explicit line_of_sight_buffers_t(thread_allocator_t const& allocator) noexcept
        : window_heights(allocator), window_pack(allocator) {}
};

/**
 *  @brief What every geospatial variant on the host shares, whatever holds its observations: the
 *      metric one class's kit scores with, the terrain its lines of sight run over, and the tests
 *      a quad of stored observations passes.
 *
 *  An in-place terrain is packed once, at @ref adopt_terrain, and read in place by every call; a
 *  terrain filled by a callback is filled and packed per call, over the window the call's positions
 *  span. Its verbs are instantiated in the class's unit beside the variants deriving from it.
 */
template <cpu_class_t cpu_class_>
struct geospatial_terrain {
    using kit_t = typename us::geospatial::geospatial_ladder<numkong_capabilities_of(cpu_class_)>::kit_t;
    using value_t = us::geospatial::earth_observation_t;
    using metric_t = us::geospatial::chord_metric<kit_t, thread_allocator_t>;
    using relation_t = us::geospatial::relation_t;

    /** The grid lines of sight run over, empty for none. */
    us::geospatial::terrain_t grid;

    /** The maxima of an in-place grid, packed once. */
    util::growing_buffer<util::byte_t, util::forkunion_allocator_t> terrain_pack {util::forkunion_allocator_t {}};

    /** Adopts @p grid, packing it when it is read in place whole; refuses a grid with no extent or
     *  steps. */
    util::status_t adopt_terrain(us::geospatial::terrain_t const& adopted) noexcept;

    /** Whether a terrain was adopted, which lines of sight need. */
    bool has_terrain() const noexcept { return !grid.empty(); }

    /** The bytes the packed terrain holds. */
    std::size_t terrain_memory_usage() const noexcept { return terrain_pack.memory_usage(); }

    /** The terrain's height under @p observation when it records no altitude, else zero; the
     *  ellipsoid's own zero off the grid or beside a missing cell. */
    util::f64_t ground_metres(usearch_geospatial_observation_t const& observation,
                              line_of_sight_buffers_t& sight) const noexcept;

    /** A factory of the variant's metric over a thread's arena, sized for a round of candidates. */
    static auto metric_factory() noexcept {
        return [](thread_allocator_t const& allocator, std::size_t staging) noexcept {
            metric_t made {allocator};
            util::status_t const ready = made.init(staging);
            return util::expected<metric_t> {std::move(made), ready};
        };
    }

    /** One line-of-sight scratch per thread of @p executor, each over that thread's arena. */
    static util::status_t prepare_sights(util::growing_buffer<line_of_sight_buffers_t, thread_allocator_t>& sights,
                                         util::ram_executor<fu::pool_t>& executor) noexcept;

    /** Asks the relation about stored @p entries against @p query into @p admissions: the relation
     *  and time, then the terrain. */
    template <std::size_t extent_>
    void ask_relation_values(relation_t relation, usearch_geospatial_tolerance_t tolerance, value_t const& query,
                             std::span<value_t const, extent_> entries,
                             std::span<util::admission_t, extent_> admissions,
                             line_of_sight_buffers_t& sight) const noexcept;

  private:

    /** Keeps the admissions of @p entries whose sight lines over the terrain clear it under
     *  @p relation, rejecting the rest; a pair off the grid counts as clear. */
    template <std::size_t extent_>
    void clear_sight_(relation_t relation, value_t const& query, std::span<value_t const, extent_> entries,
                      std::span<util::admission_t, extent_> admissions, line_of_sight_buffers_t& sight) const noexcept;
};

/** One geospatial variant: the basic shards over observations, scored with one class's kit, with
 *  the terrain its lines of sight run over. */
template <cpu_class_t cpu_class_>
struct geospatial_ram_variant {
    using executor_t = util::ram_executor<fu::pool_t>;
    template <typename word_type_>
    using atomic_ref = typename atomic_ref_for_cpu_class<cpu_class_>::template type<word_type_>;
    using kit_t = typename us::geospatial::geospatial_ladder<numkong_capabilities_of(cpu_class_)>::kit_t;
    using cache_hints_t = typename cache_hints_for_cpu_class<cpu_class_>::type;
    using shard_t = us::geospatial::ram_index<util::uuid128_t, waiter_of<cpu_class_>,
                                              atomic_ref_for_cpu_class<cpu_class_>::template type,
                                              util::forkunion_allocator_t, cache_hints_t>;
    using index_t = basic::ram_indexes<shard_t>;
    using value_t = us::geospatial::earth_observation_t;
    using node_id_t = typename shard_t::node_id_t;
    using scored_node_t = typename shard_t::scored_node_t;
    using metric_t = us::geospatial::chord_metric<kit_t, thread_allocator_t>;
    using relation_t = us::geospatial::relation_t;
    using refine_plan_t = typename index_t::refine_plan_t;
    using reshard_plan_t = typename index_t::reshard_plan_t;
    static constexpr cpu_class_t cpu_class_k = cpu_class_;

    index_t index;
    geospatial_geometry_t geometry;

    /** The metric, the terrain and the relation tests every call of the variant reads. */
    geospatial_terrain<cpu_class_> terrain;

    /** The largest stored deviation in whole metres, raised through @c atomic_ref; it widens every
     *  radius walk. */
    util::u32_t largest_deviation_metres = 0;

    util::status_t adopt_terrain(us::geospatial::terrain_t const& grid) noexcept { return terrain.adopt_terrain(grid); }
    bool has_terrain() const noexcept { return terrain.has_terrain(); }
    std::size_t terrain_memory_usage() const noexcept { return terrain.terrain_memory_usage(); }

    explicit geospatial_ram_variant(util::forkunion_allocator_t const& allocator) noexcept
        : index(allocator, machine_cache_line_bytes()) {}

    /** Reserves the entries @p capacity names. */
    util::status_t reserve(reserve_capacity_t capacity) noexcept { return index.reserve(capacity.entries).status; }

    /** Empties the index; the largest deviation stays, as an insertion may have raised it since. */
    util::status_t clear() noexcept { return index.clear(); }

    /** Long links every insertion draws, appended past the selector's budget. */
    std::size_t long_links() const noexcept {
        constexpr std::size_t cones_k = us::geospatial::surface_keep_octants_t::cones_k;
        return geometry.connectivity > cones_k ? geometry.connectivity - cones_k : 0;
    }

    /** The widest neighbor list a walk copies, which sizes every round's staging. */
    std::size_t widest_list() const noexcept { return geometry.connectivity + long_links(); }

    util::expected<traversal_stats_t> insert(usearch_keys_view_t keys, observations_view_t observations,
                                             insert_config_t config, executor_t& executor,
                                             progress_ticks_t& ticks) noexcept;
    util::expected<traversal_stats_t> search(geospatial_queries_t query_batch, matches_outputs_t& outputs,
                                             search_config_t search, predicate_t const& predicate, executor_t& executor,
                                             progress_ticks_t& ticks) noexcept;

    /** Opens one round of every live shard in place under the config's cache. */
    util::expected<refine_plan_t> plan_refine(refine_config_t config) noexcept {
        typename shard_t::traversal_context_t planning {index.size(), index.get_allocator()};
        return index.plan_refine({config.cache_bytes, config.expansion_factor},
                                 us::geospatial::surface_keep_octants_t {geometry.connectivity},
                                 us::geospatial::earth_observation_codec_t {}, planning);
    }

    /** Opens a reshard of @p sources into @p targets driven by this index, the one target of a
     *  pack or the one source of a split, a split's part roots drawn from @p seed, then one round
     *  per shard that took entries. */
    util::expected<reshard_plan_t> plan_reshard(std::span<index_t* const> sources, std::span<index_t* const> targets,
                                                refine_config_t config, util::u64_t seed) noexcept {
        typename shard_t::traversal_context_t planning {index.size(), index.get_allocator()};
        return index.plan_reshard(sources, targets, {{config.cache_bytes, config.expansion_factor}, 0, seed},
                                  us::geospatial::surface_keep_octants_t {geometry.connectivity},
                                  us::geospatial::earth_observation_codec_t {}, planning);
    }

    /** Drives @p plan, then draws every node's long links again by the insertion's rule and seeds,
     *  since the cone selector keeps only the longest of the drawn and selected links together. */
    template <typename plan_type_>
    util::status_t drive(plan_type_& plan, executor_t& executor, progress_ticks_t& ticks) noexcept;

    /** Readies a reshard's targets for radius searches through @ref raise_target_deviations. */
    static void prepare_reshard(std::span<geospatial_ram_variant* const> sources,
                                std::span<geospatial_ram_variant* const> targets) noexcept {
        raise_target_deviations<atomic_ref>(sources, targets);
    }

    util::expected<traversal_stats_t> within(geospatial_queries_t query_batch, within_outputs_t& outputs,
                                             search_config_t search, predicate_t const& predicate,
                                             util::growing_arena<util::forkunion_allocator_t>& staging,
                                             executor_t& executor, progress_ticks_t& ticks) noexcept;

    /** Writes the checkpoint under a path, or into a buffer of @ref storage_requirements bytes. */
    template <typename checkpoint_type_>
    util::status_t save(checkpoint_type_ checkpoint, executor_t& executor, progress_ticks_t& ticks) noexcept;

    /** Reads the checkpoint at a path or in a buffer, then widens to its largest deviation. */
    template <typename checkpoint_type_>
    util::status_t load(checkpoint_type_ checkpoint, executor_t& executor, progress_ticks_t& ticks) noexcept;

    /** The bytes a save into memory takes, under the provenance the save records. */
    util::expected<std::size_t> storage_requirements() const noexcept;

    /** Serving a checkpoint in place answers @c unsupported_k until the index serves it. */
    util::status_t view(std::string_view) noexcept { return util::status_code_t::unsupported_k; }
    util::expected<util::sample_result_t> sample(basic_sample_inputs_t inputs, basic_sample_outputs_t outputs,
                                                 util::sample_config_t config, executor_t& executor) noexcept;

  private:

    /** Draws the long links of every published node in @p nodes of @p shard, each from a generator
     *  keyed by its ID, so a redraw over a re-selected neighbor list draws exactly what the
     *  insertion's draws drew. */
    util::status_t draw_long_links_(shard_t& shard, util::iota_view<node_id_t> nodes,
                                    thread_scratch<shard_t, metric_t>& scratch, executor_t& executor) noexcept;

    /** One shard's IDs a batch inserted, kept for the long links drawn once it publishes. */
    struct inserted_range_t {
        shard_t* shard = nullptr;
        util::iota_view<node_id_t> nodes {};
    };

    /** The relation, time and terrain against @c query as a predicate over a quad of node IDs of
     *  @c shard, asked before the caller's own. */
    struct relation_predicate_t {
        geospatial_ram_variant const& variant;
        shard_t const& shard;
        relation_t relation;
        usearch_geospatial_tolerance_t tolerance;
        value_t const& query;
        line_of_sight_buffers_t& sight;

        template <std::size_t extent_>
        void operator()(std::span<node_id_t const, extent_> nodes,
                        std::span<util::admission_t, extent_> admissions) const noexcept {
            std::array<value_t, extent_> entries;
            for (std::size_t lane = 0; lane != extent_; ++lane) entries[lane] = shard.published_value_of(nodes[lane]);
            variant.terrain.ask_relation_values(relation, tolerance, query, std::span<value_t const, extent_>(entries),
                                                admissions, sight);
        }
    };

    /** One thread's share of a containment call, kept across the queries it takes: the matches it
     *  found, the ball a scan collects and its line-of-sight scratch. */
    struct within_share_t {
        util::growing_buffer<geospatial_within_match_t, thread_allocator_t> found;
        util::growing_buffer<scored_node_t, thread_allocator_t> ball;
        line_of_sight_buffers_t sight;

        explicit within_share_t(thread_allocator_t const& allocator) noexcept
            : found(allocator), ball(allocator), sight(allocator) {}
    };

    /** Writes @p ball of @p shard, ascending, into the matches of query @p query_index in @p share
     *  below @p watermark, as far as the relation and @p admits let in; an aggregating @p admits
     *  answers at most @p round_capacity candidates a call. */
    template <typename admits_type_>
    util::status_t write_related_matches_(shard_t const& shard, relation_t relation,
                                          usearch_geospatial_tolerance_t tolerance, value_t const& query,
                                          std::size_t query_index, std::span<scored_node_t const> ball,
                                          node_id_t watermark, admits_type_&& admits, std::size_t round_capacity,
                                          within_share_t& share) const noexcept;
};

template <cpu_class_t cpu_class_>
util::status_t geospatial_terrain<cpu_class_>::adopt_terrain(us::geospatial::terrain_t const& adopted) noexcept {
    if (adopted.empty()) return util::status_code_t::success_k;
    if (!(adopted.row_step_degrees > 0) || !(adopted.column_step_degrees > 0))
        return util::status_code_t::config_mismatch_k;
    grid = adopted;
    if (!grid.heights_stride) grid.heights_stride = grid.columns * sizeof(util::f32_t);
    if (!grid.heights) return util::status_code_t::success_k;
    nk_workspace_t pack {};
    if (nk_status_t const sized = kit_t::terrain_pack_size(grid.rows, grid.columns, &pack); sized != nk_success_k)
        return us::shapes::status_of(sized);
    if (util::status_t const reserved = terrain_pack.resize_uninitialized(pack.device.fastest_bytes); failed(reserved))
        return reserved;
    std::array<util::f64_t, 2> const steps = grid.step_metres();
    return us::shapes::status_of(kit_t::terrain_pack(grid.heights, grid.rows, grid.columns, grid.heights_stride,
                                                     steps[0], steps[1], terrain_pack.data(), nullptr));
}

template <cpu_class_t cpu_class_>
util::status_t geospatial_terrain<cpu_class_>::prepare_sights(
    util::growing_buffer<line_of_sight_buffers_t, thread_allocator_t>& sights,
    util::ram_executor<fu::pool_t>& executor) noexcept {
    if (failed(sights.reserve_exactly(executor.size()))) return util::status_code_t::out_of_memory_k;
    for (std::size_t thread = 0; thread != executor.size(); ++thread)
        sights.push_back_reserved(line_of_sight_buffers_t {thread_allocator_t {executor.arena(thread)}});
    return util::status_code_t::success_k;
}

template <cpu_class_t cpu_class_>
util::f64_t geospatial_terrain<cpu_class_>::ground_metres(usearch_geospatial_observation_t const& observation,
                                                          line_of_sight_buffers_t& sight) const noexcept {
    if (grid.empty() || observation.altitude_metres == observation.altitude_metres) return 0;
    std::array<util::f64_t, 2> const cell = grid.grid_point(observation.latitude_degrees,
                                                            observation.longitude_degrees);
    util::f64_t const last_row = static_cast<util::f64_t>(grid.rows - 1),
                      last_column = static_cast<util::f64_t>(grid.columns - 1);
    if (!(cell[0] >= 0 && cell[0] <= last_column && cell[1] >= 0 && cell[1] <= last_row)) return 0;
    util::f32_t height = 0;
    if (grid.heights) {
        std::array<util::f32_t, 2> const point {static_cast<util::f32_t>(cell[0]), static_cast<util::f32_t>(cell[1])};
        if (kit_t::terrain_heights(grid.heights, terrain_pack.data(), point.data(), 1, &height, nullptr) !=
            nk_success_k)
            return 0;
    }
    else {
        // A filled grid answers for the two-by-two window around the point, packed on its own.
        std::size_t const first_column = util::min_of(static_cast<std::size_t>(cell[0]),
                                                      grid.columns > 1 ? grid.columns - 2 : 0);
        std::size_t const first_row = util::min_of(static_cast<std::size_t>(cell[1]),
                                                   grid.rows > 1 ? grid.rows - 2 : 0);
        std::size_t const window_rows = util::min_of<std::size_t>(2, grid.rows),
                          window_columns = util::min_of<std::size_t>(2, grid.columns);
        nk_workspace_t window_shape {};
        if (failed(sight.window_heights.resize_uninitialized(window_rows * window_columns)) ||
            kit_t::terrain_pack_size(window_rows, window_columns, &window_shape) != nk_success_k ||
            failed(sight.window_pack.resize_uninitialized(window_shape.device.fastest_bytes)))
            return 0;
        grid.callback(first_row, first_column, window_rows, window_columns, sight.window_heights.data(),
                      window_columns * sizeof(util::f32_t), grid.state);
        std::array<util::f64_t, 2> const steps = grid.step_metres();
        if (kit_t::terrain_pack(sight.window_heights.data(), window_rows, window_columns,
                                window_columns * sizeof(util::f32_t), steps[0], steps[1], sight.window_pack.data(),
                                nullptr) != nk_success_k)
            return 0;
        std::array<util::f32_t, 2> const point {
            static_cast<util::f32_t>(cell[0] - static_cast<util::f64_t>(first_column)),
            static_cast<util::f32_t>(cell[1] - static_cast<util::f64_t>(first_row))};
        if (kit_t::terrain_heights(sight.window_heights.data(), sight.window_pack.data(), point.data(), 1, &height,
                                   nullptr) != nk_success_k)
            return 0;
    }
    return height == height ? static_cast<util::f64_t>(height) : 0;
}

template <cpu_class_t cpu_class_>
template <std::size_t extent_>
void geospatial_terrain<cpu_class_>::clear_sight_(relation_t relation, value_t const& query,
                                                  std::span<value_t const, extent_> entries,
                                                  std::span<util::admission_t, extent_> admissions,
                                                  line_of_sight_buffers_t& sight) const noexcept {
    // The query looks at the entries, except under `sees`, where every entry looks at the query.
    bool const entries_look = relation == relation_t::sees_k;
    std::array<util::f64_t, 3> const query_cell = grid.grid_point(query.position);
    std::array<std::array<util::f64_t, 3>, extent_> entry_cells;
    for (std::size_t lane = 0; lane != extent_; ++lane) entry_cells[lane] = grid.grid_point(entries[lane].position);

    // A grid the caller owns is read in place; a filled one is fetched over the window the on-grid
    // positions span.
    util::f32_t const* heights = grid.heights;
    util::byte_t const* pack = terrain_pack.data();
    util::f64_t first_row = 0, first_column = 0;
    if (!heights) {
        util::f64_t const last_row = static_cast<util::f64_t>(grid.rows - 1),
                          last_column = static_cast<util::f64_t>(grid.columns - 1);
        util::f64_t low_row = last_row, high_row = 0, low_column = last_column, high_column = 0;
        auto span_cell = [&](std::array<util::f64_t, 3> const& cell) noexcept {
            if (!(cell[0] >= 0 && cell[0] <= last_column && cell[1] >= 0 && cell[1] <= last_row)) return;
            low_column = std::fmin(low_column, cell[0]), high_column = std::fmax(high_column, cell[0]);
            low_row = std::fmin(low_row, cell[1]), high_row = std::fmax(high_row, cell[1]);
        };
        span_cell(query_cell);
        for (std::array<util::f64_t, 3> const& entry_cell : entry_cells) span_cell(entry_cell);
        if (low_row > high_row || low_column > high_column) return;
        first_row = std::floor(low_row), first_column = std::floor(low_column);
        std::size_t const window_rows = util::min_of<std::size_t>(static_cast<std::size_t>(std::ceil(high_row)) + 1,
                                                                  grid.rows) -
                                        static_cast<std::size_t>(first_row);
        std::size_t const window_columns = util::min_of<std::size_t>(
                                               static_cast<std::size_t>(std::ceil(high_column)) + 1, grid.columns) -
                                           static_cast<std::size_t>(first_column);
        nk_workspace_t window_shape {};
        if (failed(sight.window_heights.resize_uninitialized(window_rows * window_columns)) ||
            kit_t::terrain_pack_size(window_rows, window_columns, &window_shape) != nk_success_k ||
            failed(sight.window_pack.resize_uninitialized(window_shape.device.fastest_bytes)))
            return;
        grid.callback(static_cast<std::size_t>(first_row), static_cast<std::size_t>(first_column), window_rows,
                      window_columns, sight.window_heights.data(), window_columns * sizeof(util::f32_t), grid.state);
        std::array<util::f64_t, 2> const steps = grid.step_metres();
        if (kit_t::terrain_pack(sight.window_heights.data(), window_rows, window_columns,
                                window_columns * sizeof(util::f32_t), steps[0], steps[1], sight.window_pack.data(),
                                nullptr) != nk_success_k)
            return;
        heights = sight.window_heights.data(), pack = sight.window_pack.data();
    }
    auto to_point = [&](std::array<util::f64_t, 3> const& cell) noexcept {
        return std::array<util::f32_t, 3> {static_cast<util::f32_t>(cell[0] - first_column),
                                           static_cast<util::f32_t>(cell[1] - first_row),
                                           static_cast<util::f32_t>(cell[2])};
    };
    std::array<util::f32_t, 3> const query_point = to_point(query_cell);
    std::array<util::f32_t, extent_ * 3> entry_points;
    for (std::size_t lane = 0; lane != extent_; ++lane) {
        std::array<util::f32_t, 3> const point = to_point(entry_cells[lane]);
        entry_points[lane * 3 + 0] = point[0], entry_points[lane * 3 + 1] = point[1],
                                entry_points[lane * 3 + 2] = point[2];
    }
    constexpr util::f64_t refraction_k = us::geospatial::terrain_refraction_k;
    std::array<util::f32_t, extent_> clearances;
    nk_status_t const tested =
        entries_look ? kit_t::clearances(heights, pack, entry_points.data(), nullptr, extent_, query_point.data(), 1,
                                         refraction_k, clearances.data(), sizeof(util::f32_t), nullptr)
                     : kit_t::clearances(heights, pack, query_point.data(), nullptr, 1, entry_points.data(), extent_,
                                         refraction_k, clearances.data(), extent_ * sizeof(util::f32_t), nullptr);
    if (tested != nk_success_k) return;
    // A negative clearance is an obstruction; NaN leaves the grid, which no terrain can block.
    for (std::size_t lane = 0; lane != extent_; ++lane)
        if (clearances[lane] < 0) admissions[lane] = util::admission_t::reject_k;
}

template <cpu_class_t cpu_class_>
template <std::size_t extent_>
void geospatial_terrain<cpu_class_>::ask_relation_values(relation_t relation, usearch_geospatial_tolerance_t tolerance,
                                                         value_t const& query,
                                                         std::span<value_t const, extent_> entries,
                                                         std::span<util::admission_t, extent_> admissions,
                                                         line_of_sight_buffers_t& sight) const noexcept {
    for (std::size_t lane = 0; lane != extent_; ++lane)
        admissions[lane] = us::geospatial::admits(relation, tolerance.metres, tolerance.seconds * 1000.0, query,
                                                  entries[lane])
                               ? util::admission_t::admit_k
                               : util::admission_t::reject_k;
    if (relation != relation_t::near_k && !grid.empty()) clear_sight_(relation, query, entries, admissions, sight);
}

/** The engine's form of a C observation, field by field. */
inline us::geospatial::geodetic_observation_t geodetic_of(
    usearch_geospatial_observation_t const& observation) noexcept {
    return {observation.latitude_degrees,
            observation.longitude_degrees,
            observation.altitude_metres,
            observation.accuracy_metres,
            observation.heading_degrees,
            observation.pitch_degrees,
            observation.heading_accuracy_degrees,
            observation.field_of_view_degrees,
            observation.range_metres,
            observation.begin_seconds,
            observation.end_seconds};
}

template <cpu_class_t cpu_class_>
template <typename admits_type_>
util::status_t geospatial_ram_variant<cpu_class_>::write_related_matches_(
    shard_t const& shard, relation_t relation, usearch_geospatial_tolerance_t tolerance, value_t const& query,
    std::size_t query_index, std::span<scored_node_t const> ball, node_id_t watermark, admits_type_&& admits,
    std::size_t round_capacity, within_share_t& share) const noexcept {
    relation_predicate_t const related {*this, shard, relation, tolerance, query, share.sight};
    util::status_t appended = util::status_code_t::success_k;
    auto const write_match = [&](scored_node_t const& match) noexcept {
        if (failed(appended)) return;
        appended = share.found.push_back(
            {query_index, std::bit_cast<usearch_key_t>(shard.key_of(match.node_id).value),
             std::sqrt(static_cast<util::f64_t>(match.distance)) / us::geospatial::centimetres_per_metre_k});
    };
    std::size_t gathered = 0;
    auto const ask_related = [&]<std::size_t extent_>(std::span<scored_node_t const, extent_> scored) noexcept {
        std::array<node_id_t, extent_> ids;
        for (std::size_t lane = 0; lane != extent_; ++lane) ids[lane] = scored[lane].node_id;
        std::array<util::admission_t, extent_> related_admissions;
        related(std::span<node_id_t const, extent_>(ids), std::span<util::admission_t, extent_>(related_admissions));
        std::array<node_id_t, extent_> kept_ids;
        std::array<scored_node_t, extent_> kept_scored;
        std::size_t kept = 0;
        for (std::size_t lane = 0; lane != extent_; ++lane) {
            if (related_admissions[lane] != util::admission_t::admit_k || ids[lane] >= watermark) continue;
            kept_ids[kept] = ids[lane];
            kept_scored[kept] = scored[lane];
            ++kept;
        }
        if (!kept) return;
        // An aggregating predicate answers what it gathered before the quad outgrows its buffers.
        if (gathered + kept > round_capacity) {
            settle_predicate(admits, write_match);
            gathered = 0;
        }
        util::with_static_extent<extent_>(kept, [&]<std::size_t kept_extent_>() noexcept {
            ask_quad(admits, std::span<node_id_t const, kept_extent_>(kept_ids.data(), kept_extent_),
                     std::span<scored_node_t const, kept_extent_>(kept_scored.data(), kept_extent_), write_match);
        });
        gathered += kept;
    };
    std::size_t first = 0;
    for (; ball.size() - first >= util::quad_lanes_k; first += util::quad_lanes_k)
        ask_related(std::span<scored_node_t const, util::quad_lanes_k>(ball.data() + first, util::quad_lanes_k));
    util::with_static_extent<util::quad_lanes_k>(ball.size() - first, [&]<std::size_t extent_>() noexcept {
        ask_related(std::span<scored_node_t const, extent_>(ball.data() + first, extent_));
    });
    settle_predicate(admits, write_match);
    return appended;
}

template <cpu_class_t cpu_class_>
util::expected<traversal_stats_t> geospatial_ram_variant<cpu_class_>::insert(usearch_keys_view_t keys,
                                                                             observations_view_t observations,
                                                                             insert_config_t insert,
                                                                             executor_t& executor,
                                                                             progress_ticks_t& ticks) noexcept {
    using key_t = typename index_t::key_t;
    std::size_t const count = observations.size();
    std::size_t const breadth = insert.expansion_factor ? insert.expansion_factor
                                                        : us::geospatial::surface_keep_octants_t::exact_candidates_k;
    std::size_t const list_width = widest_list();
    thread_scratch<shard_t, metric_t> scratch {executor};
    if (util::status_t const prepared = scratch.prepare(executor, executor.size(), list_width, breadth, index.size(),
                                                        terrain.metric_factory());
        failed(prepared))
        return {{}, prepared};

    thread_allocator_t const caller {executor.arena(0)};
    util::growing_buffer<key_t, thread_allocator_t> identities {caller};
    util::growing_buffer<value_t, thread_allocator_t> values {caller};
    util::growing_buffer<line_of_sight_buffers_t, thread_allocator_t> sights {caller};
    if (failed(identities.reserve_exactly(count)) || failed(values.reserve_exactly(count)))
        return {{}, util::status_code_t::out_of_memory_k};
    if (util::status_t const prepared = terrain.prepare_sights(sights, executor); failed(prepared))
        return {{}, prepared};
    for (std::size_t offset = 0; offset != count; ++offset) {
        identities.push_back_reserved(uuid_of(key_at(keys, offset)));
        values.push_back_reserved(value_t {});
    }
    if (util::status_t const placed = drain_in_order<atomic_ref_for_cpu_class<cpu_class_>::template type>(
            executor, count,
            [&](std::size_t offset, std::size_t thread) noexcept {
                util::f64_t const ground = terrain.ground_metres(observations[offset], sights[thread]);
                values[offset] = us::geospatial::to_earth_observation(geodetic_of(observations[offset]), ground);
            });
        failed(placed))
        return {{}, placed};
    util::u32_t deviation = 0;
    for (value_t const& value : values) deviation = util::max_of<util::u32_t>(deviation, value.deviation_metres);

    auto [plan, plan_status] = index.plan_insert(count);
    if (failed(plan_status)) return {{}, plan_status};
    us::geospatial::surface_keep_octants_t const selector {geometry.connectivity};
    typename index_t::insert_config_t const config {breadth};
    if (util::status_t const inserted = drain_in_order<atomic_ref_for_cpu_class<cpu_class_>::template type>(
            executor, count,
            [&](std::size_t offset, std::size_t thread) noexcept {
                plan.insert(offset, to_writable_span(values).subspan(offset, 1), to_span(identities).subspan(offset, 1),
                            scratch.metrics[thread], scratch.traversals[thread], selector, config);
                [[maybe_unused]] util::continuation_t const heard = ticks(offset);
            });
        failed(inserted))
        return {{}, inserted};
    // Every shard's range is kept before the plan publishes and forgets them; a range the buffer
    // cannot keep goes undrawn, and the batch still publishes, as its entries are already inserted.
    util::growing_buffer<inserted_range_t, thread_allocator_t> ranges {caller};
    util::status_t recorded = util::status_code_t::success_k;
    plan.for_each_range([&](shard_t& shard, util::iota_view<node_id_t> nodes) noexcept {
        keep_first_failure<atomic_ref>(recorded, ranges.push_back({&shard, nodes}));
    });
    raise_to<atomic_ref>(largest_deviation_metres, deviation);
    if (util::status_t const finished = plan.finish(); failed(finished)) return {{}, finished};
    if (failed(recorded)) return {{}, recorded};

    // Long links reach across the published graph, so they are drawn once the whole batch is
    // visible.
    for (inserted_range_t const& range : ranges)
        if (util::status_t const linked = draw_long_links_(*range.shard, range.nodes, scratch, executor);
            failed(linked))
            return {{}, linked};
    return {scratch.telemetry(), util::status_code_t::success_k};
}

template <cpu_class_t cpu_class_>
util::status_t geospatial_ram_variant<cpu_class_>::draw_long_links_(shard_t& shard, util::iota_view<node_id_t> nodes,
                                                                    thread_scratch<shard_t, metric_t>& scratch,
                                                                    executor_t& executor) noexcept {
    std::size_t const draws = long_links();
    util::status_t linked = util::status_code_t::success_k;
    util::status_t const forked = drain_in_order<atomic_ref_for_cpu_class<cpu_class_>::template type>(
        executor, nodes.size(), [&](std::size_t position, std::size_t thread) noexcept {
            node_id_t const node = static_cast<node_id_t>(nodes.first + position);
            util::splitmix64_t generator = util::seeded_stream(static_cast<util::u64_t>(node));
            util::status_t const drawn = us::geospatial::draw_long_links(shard, node, draws, scratch.metrics[thread],
                                                                         scratch.traversals[thread], generator);
            // A clear since the publish retired the node, and nothing is left to link.
            if (drawn != util::status_code_t::malformed_k) keep_first_failure<atomic_ref>(linked, drawn);
        });
    return failed(forked) ? forked : linked;
}

template <cpu_class_t cpu_class_>
template <typename plan_type_>
util::status_t geospatial_ram_variant<cpu_class_>::drive(plan_type_& plan, executor_t& executor,
                                                         progress_ticks_t& ticks) noexcept {
    auto [scratch, prepare_status] = prepare_refinement<shard_t>(plan, widest_list(), terrain.metric_factory(),
                                                                 executor);
    if (failed(prepare_status)) return prepare_status;
    if (util::status_t const refined = drive_refinement(
            plan, scratch, us::geospatial::surface_keep_octants_t {geometry.connectivity}, ticks, executor);
        failed(refined))
        return refined;
    // The round kept the cone winners and the longest of the rest, so the drawn links of every
    // node it rewrote are drawn again by the insertion's rule.
    util::status_t linked = util::status_code_t::success_k;
    plan.for_each_shard_range([&](shard_t& shard, util::iota_view<node_id_t> nodes) noexcept {
        keep_first_failure<atomic_ref>(linked, draw_long_links_(shard, nodes, scratch, executor));
    });
    return linked;
}

template <cpu_class_t cpu_class_>
util::expected<traversal_stats_t> geospatial_ram_variant<cpu_class_>::search(
    geospatial_queries_t query_batch, matches_outputs_t& outputs, search_config_t search, predicate_t const& predicate,
    executor_t& executor, progress_ticks_t& ticks) noexcept {
    usearch_geospatial_observation_t const* const queries = query_batch.observations.data();
    relation_t const relation = static_cast<relation_t>(query_batch.relation);
    usearch_geospatial_tolerance_t const tolerance = query_batch.tolerance;
    std::size_t const wanted = outputs.wanted, expansion = search.expansion_factor;
    using key_t = typename index_t::key_t;
    using distance_t = typename index_t::distance_t;
    static_assert(sizeof(key_t) == sizeof(usearch_key_t), "Keys land in the arena as the merges resolve them");
    // Candidates fewer than the ranking they fill would short every query.
    std::size_t const breadth = util::max_of(expansion ? expansion : util::default_expansion_factor(widest_list()),
                                             wanted);
    thread_scratch<shard_t, metric_t> scratch {executor};
    if (util::status_t const prepared = scratch.prepare(executor, executor.size(), widest_list(), breadth, index.size(),
                                                        terrain.metric_factory());
        failed(prepared))
        return {{}, prepared};
    thread_allocator_t const caller {executor.arena(0)};
    util::growing_buffer<line_of_sight_buffers_t, thread_allocator_t> sights {caller};
    if (util::status_t const prepared = terrain.prepare_sights(sights, executor); failed(prepared))
        return {{}, prepared};
    util::growing_buffer<node_id_t, thread_allocator_t> watermarks {caller};
    util::growing_buffer<distance_t, thread_allocator_t> distances {caller};
    if (failed(distances.resize_uninitialized(executor.size() * wanted)))
        return {{}, util::status_code_t::out_of_memory_k};
    if (util::status_t const taken = snapshot_shards(index, watermarks); failed(taken)) return {{}, taken};
    typename index_t::search_config_t const config {breadth};
    using traversal_context_t = typename thread_scratch<shard_t, metric_t>::traversal_context_t;
    util::status_t searched = util::status_code_t::success_k;
    bool const scanning = search.traversal == util::traversal_t::scan_k;
    util::status_t const asked = with_key_predicates<scored_node_t>(
        predicate, scratch.round_capacity, executor, [&](auto&& admits_of) noexcept {
            util::status_t const forked = drain_in_order<atomic_ref_for_cpu_class<cpu_class_>::template type>(
                executor, query_batch.observations.size(), [&](std::size_t query_index, std::size_t thread) noexcept {
                    if (failed(atomic_ref<util::status_code_t>(searched.code).load(std::memory_order_relaxed))) return;
                    line_of_sight_buffers_t& sight = sights[thread];
                    value_t const query = us::geospatial::to_earth_observation(
                        geodetic_of(queries[query_index]), terrain.ground_metres(queries[query_index], sight));
                    traversal_context_t& context = scratch.traversals[thread];
                    // Landmarks follow the query, not its thread, so walks repeat run to run.
                    context.random_generator = util::seeded_stream(util::u64_t(query_index) + 1);
                    metric_t& metric = scratch.metrics[thread];
                    auto const relate = [&](shard_t const& shard) noexcept {
                        return relation_predicate_t {*this, shard, relation, tolerance, query, sight};
                    };
                    auto&& admits = admits_of(thread);
                    std::span<key_t> const keys {reinterpret_cast<key_t*>(outputs.keys) + query_index * wanted, wanted};
                    std::span<distance_t> const scores {distances.data() + thread * wanted, wanted};
                    auto const [found, status] = scanning ? index.scan(query, to_span(watermarks), keys, scores, relate,
                                                                       admits, metric, context)
                                                          : index.search_if(query, to_span(watermarks), keys, scores,
                                                                            config, relate, admits, metric, context);
                    if (failed(status)) return keep_first_failure<atomic_ref>(searched, status);
                    for (std::size_t match = 0; match != found; ++match)
                        outputs.scores[query_index * wanted + match] =
                            std::sqrt(static_cast<usearch_distance_t>(scores[match])) /
                            us::geospatial::centimetres_per_metre_k;
                    outputs.counts[query_index] = found;
                    if (ticks(query_index) == util::continuation_t::cancel_k)
                        keep_first_failure<atomic_ref>(searched, util::status_code_t::cancelled_k);
                });
            keep_first_failure<atomic_ref>(searched, forked);
        });
    if (failed(asked)) return {{}, asked};
    if (failed(searched)) return {{}, searched};
    return {scratch.telemetry(), util::status_code_t::success_k};
}

/** Places each draw at its Earth-fixed position in Earth radii and reports each parent's chord in
 *  metres, as search does, whichever residency's walk @p sample runs, called as
 *  <tt>sample(coordinates_of) → expected<sample_result_t></tt>. */
template <typename sample_type_>
util::expected<util::sample_result_t> sample_on_earth(basic_sample_outputs_t outputs, sample_type_&& sample) noexcept {
    constexpr util::f64_t radius_centimetres_k = NUMKONG_EARTH_ELLIPSOID_EQUATORIAL_RADIUS *
                                                 us::geospatial::centimetres_per_metre_k;
    auto const coordinates_of = [](us::geospatial::earth_observation_t const& value,
                                   std::span<util::f32_t, 3> xyz) noexcept {
        xyz[0] = static_cast<util::f32_t>(value.position.x_centimetres / radius_centimetres_k);
        xyz[1] = static_cast<util::f32_t>(value.position.y_centimetres / radius_centimetres_k);
        xyz[2] = static_cast<util::f32_t>(value.position.z_centimetres / radius_centimetres_k);
    };
    auto const [sampled, sampled_status] = sample(coordinates_of);
    if (failed(sampled_status)) return {sampled, sampled_status};
    // The metric scores squared centimetres, which search reports as metres.
    for (util::f32_t& distance : outputs.parent_distances.first(sampled.written))
        distance = static_cast<util::f32_t>(std::sqrt(static_cast<util::f64_t>(distance)) /
                                            us::geospatial::centimetres_per_metre_k);
    return {sampled, sampled_status};
}

template <cpu_class_t cpu_class_>
util::expected<util::sample_result_t> geospatial_ram_variant<cpu_class_>::sample(basic_sample_inputs_t inputs,
                                                                                 basic_sample_outputs_t outputs,
                                                                                 util::sample_config_t config,
                                                                                 executor_t& executor) noexcept {
    return sample_on_earth(outputs, [&](auto const& coordinates_of) noexcept {
        return sample_entries(index, widest_list(), terrain.metric_factory(), inputs, outputs, config, executor,
                              coordinates_of);
    });
}

template <cpu_class_t cpu_class_>
util::expected<traversal_stats_t> geospatial_ram_variant<cpu_class_>::within(
    geospatial_queries_t query_batch, within_outputs_t& outputs, search_config_t search, predicate_t const& predicate,
    util::growing_arena<util::forkunion_allocator_t>& staging, executor_t& executor, progress_ticks_t& ticks) noexcept {
    usearch_geospatial_observation_t const* const queries = query_batch.observations.data();
    std::size_t const count = query_batch.observations.size();
    relation_t const relation = static_cast<relation_t>(query_batch.relation);
    usearch_geospatial_tolerance_t const tolerance = query_batch.tolerance;
    using distance_t = typename shard_t::distance_t;
    using traversal_context_t = typename thread_scratch<shard_t, metric_t>::traversal_context_t;
    using ball_t = util::growing_buffer<scored_node_t, thread_allocator_t>;

    // Collects every scanned entry within `reach_squared`, the containment a scan reports.
    struct ball_fold_t {
        ball_t& ball;
        distance_t reach_squared;
        util::status_t status = util::status_code_t::success_k;

        util::walk_demand_t absorb(std::span<node_id_t const> node_ids,
                                   std::span<distance_t const> distances) noexcept {
            for (std::size_t lane = 0; lane != node_ids.size(); ++lane)
                if (!(distances[lane] > reach_squared))
                    if (status = ball.push_back({node_ids[lane], distances[lane]}); failed(status))
                        return util::walk_demand_t::sated_k;
            return util::walk_demand_t::continue_k;
        }
    };
    thread_scratch<shard_t, metric_t> scratch {executor};
    std::size_t breadth = 0;
    for (shard_t const& one : index.live_shards())
        breadth = util::max_of(breadth, one.non_zero_expansion_factor(typename shard_t::search_config_t {}));
    if (util::status_t const prepared = scratch.prepare(executor, executor.size(), widest_list(), breadth, index.size(),
                                                        terrain.metric_factory());
        failed(prepared))
        return {{}, prepared};
    util::growing_buffer<within_share_t, thread_allocator_t> shares {thread_allocator_t {executor.arena(0)}};
    if (failed(shares.reserve_exactly(executor.size()))) return {{}, util::status_code_t::out_of_memory_k};
    for (std::size_t thread = 0; thread != executor.size(); ++thread)
        shares.push_back_reserved(within_share_t {thread_allocator_t {executor.arena(thread)}});
    util::growing_buffer<node_id_t, thread_allocator_t> watermarks {thread_allocator_t {executor.arena(0)}};
    if (util::status_t const taken = snapshot_shards(index, watermarks); failed(taken)) return {{}, taken};
    // Read past the snapshot, so it covers every entry below the watermarks.
    util::f64_t const largest_deviation =
        atomic_ref<util::u32_t>(largest_deviation_metres).load(std::memory_order_relaxed);

    util::status_t walked = util::status_code_t::success_k;
    util::status_t const asked = with_key_predicates<scored_node_t>(
        predicate, scratch.round_capacity, executor,
        [&]<typename admits_of_type_>(admits_of_type_&& admits_of) noexcept {
            using admits_t = std::invoke_result_t<admits_of_type_&, std::size_t>;
            util::status_t const forked = drain_in_order<atomic_ref_for_cpu_class<cpu_class_>::template type>(
                executor, count, [&](std::size_t query_index, std::size_t thread) noexcept {
                    if (failed(atomic_ref<util::status_code_t>(walked.code).load(std::memory_order_relaxed))) return;
                    within_share_t& share = shares[thread];
                    value_t const query = us::geospatial::to_earth_observation(
                        geodetic_of(queries[query_index]), terrain.ground_metres(queries[query_index], share.sight));
                    // The walk reaches as far as the widest pair could match, and `admits` tightens
                    // back to each pair's own.
                    util::f64_t const deviations = std::sqrt(static_cast<util::f64_t>(query.deviation_metres) *
                                                                 query.deviation_metres +
                                                             largest_deviation * largest_deviation);
                    util::i64_t const reach = static_cast<util::i64_t>(
                        std::ceil((tolerance.metres + 3 * deviations) * us::geospatial::centimetres_per_metre_k));
                    traversal_context_t& context = scratch.traversals[thread];
                    // Landmarks follow the query, not its thread, so walks repeat run to run.
                    context.random_generator = util::seeded_stream(util::u64_t(query_index) + 1);
                    admits_t admits = admits_of(thread);
                    // Each shard's ball appends to the query's matches, ascending within the shard.
                    std::size_t const matches_before = share.found.size();
                    auto const append_ball = [&](shard_t& one, node_id_t watermark) noexcept -> util::status_t {
                        // A walk leaves the ball at the front of the candidates; a scan collects it
                        // from every entry.
                        std::span<scored_node_t const> ball;
                        if (search.traversal == util::traversal_t::scan_k) {
                            share.ball.clear();
                            ball_fold_t fold {share.ball, static_cast<distance_t>(reach) * reach};
                            auto const [found_entries, status] = one.scan(query.position, fold, scratch.metrics[thread],
                                                                          context);
                            if (failed(status)) return status;
                            if (failed(fold.status)) return fold.status;
                            util::partial_sort(to_writable_span(share.ball), share.ball.size(),
                                               typename scored_node_t::closer_t {});
                            ball = to_span(share.ball);
                        }
                        else {
                            us::geospatial::radius_result_t const walked_ball = us::geospatial::within(
                                one, query.position, reach, us::geospatial::radius_margin_t::spanner_k, widest_list(),
                                scratch.metrics[thread], context);
                            if (!walked_ball) return walked_ball.status;
                            ball = to_span(context.results).first(walked_ball.count);
                        }
                        auto const key_of = [&one](node_id_t node_id) noexcept { return one.key_of(node_id).value; };
                        return write_related_matches_(one, relation, tolerance, query, query_index, ball, watermark,
                                                      util::node_predicate {admits, key_of}, scratch.round_capacity,
                                                      share);
                    };
                    auto const append_shards = [&]() noexcept -> util::status_t {
                        typename index_t::shards_t::template indexes_range<shard_t> const live = index.live_shards();
                        std::size_t shard = 0;
                        // A shard retired since the snapshot leaves the watermark it had there.
                        for (; shard != util::min_of(live.first, watermarks.size()); ++shard)
                            if (watermarks[shard]) return util::status_code_t::contended_k;
                        for (shard_t& one : live) {
                            if (shard == watermarks.size()) break;
                            node_id_t const watermark = watermarks[shard++];
                            if (watermark > one.size()) return util::status_code_t::contended_k;
                            if (!watermark) continue;
                            if (util::status_t const appended = append_ball(one, watermark); failed(appended))
                                return appended;
                        }
                        return shard == watermarks.size() ? util::status_code_t::success_k
                                                          : util::status_code_t::contended_k;
                    };
                    // A clear or a reshard overlapping the walk makes it start over once.
                    util::status_t appended = util::status_code_t::contended_k;
                    for (std::size_t attempt = 0; attempt != 2; ++attempt) {
                        util::u64_t const epoch = index.read_epoch();
                        share.found.resize_reserved(matches_before);
                        appended = append_shards();
                        if (index.still_valid(epoch)) break;
                        appended = util::status_code_t::contended_k;
                    }
                    keep_first_failure<atomic_ref>(walked, appended);
                    if (ticks(query_index) == util::continuation_t::cancel_k)
                        keep_first_failure<atomic_ref>(walked, util::status_code_t::cancelled_k);
                });
            keep_first_failure<atomic_ref>(walked, forked);
        });
    if (failed(asked)) return {{}, asked};
    if (failed(walked)) return {{}, walked};

    // Each query ranked whole on one thread in ascending order, so counting per query places every
    // match.
    std::size_t* const offsets = carve<std::size_t>(staging, count + 1);
    if (!offsets) return {{}, util::status_code_t::out_of_memory_k};
    for (std::size_t query = 0; query != count + 1; ++query) offsets[query] = 0;
    std::size_t total = 0;
    for (within_share_t const& share : shares)
        for (geospatial_within_match_t const& match : share.found) ++offsets[match.query + 1], ++total;
    for (std::size_t query = 0; query != count; ++query) offsets[query + 1] += offsets[query];
    usearch_key_t* const keys = carve<usearch_key_t>(staging, total);
    usearch_distance_t* const scores = carve<usearch_distance_t>(staging, total);
    util::growing_buffer<std::size_t, thread_allocator_t> cursors {thread_allocator_t {executor.arena(0)}};
    if ((total && (!keys || !scores)) || failed(cursors.resize_uninitialized(count)))
        return {{}, util::status_code_t::out_of_memory_k};
    for (std::size_t query = 0; query != count; ++query) cursors[query] = offsets[query];
    for (within_share_t const& share : shares)
        for (geospatial_within_match_t const& match : share.found) {
            std::size_t const slot = cursors[match.query]++;
            keys[slot] = match.key, scores[slot] = match.score;
        }
    outputs.matches = {keys, scores, offsets};
    outputs.written = total;
    return {scratch.telemetry(), util::status_code_t::success_k};
}

/** Hands @p write, as <tt>write(config) → status_t</tt>, the save configuration recording the
 *  connectivity @p geometry froze, as every residency's checkpoint records it. */
template <typename write_type_>
util::status_t with_geospatial_provenance(geospatial_geometry_t const& geometry, write_type_&& write) noexcept {
    std::array<char, 24> connectivity_text;
    std::array<util::safegraphs_custom_field_t, 1> const fields {
        {{"connectivity", decimal_of(geometry.connectivity, connectivity_text)}}};
    util::save_config_t config;
    config.provenance = fields;
    return write(config);
}

template <cpu_class_t cpu_class_>
template <typename checkpoint_type_>
util::status_t geospatial_ram_variant<cpu_class_>::save(checkpoint_type_ checkpoint, executor_t& executor,
                                                        progress_ticks_t& ticks) noexcept {
    return with_geospatial_provenance(geometry, [&](util::save_config_t const& config) noexcept {
        return basic::save(index, checkpoint, us::geospatial::earth_observation_codec_t {}, executor, config,
                           token_of(geometry), ticks);
    });
}

template <cpu_class_t cpu_class_>
util::expected<std::size_t> geospatial_ram_variant<cpu_class_>::storage_requirements() const noexcept {
    std::size_t required = 0;
    util::status_t const sized = with_geospatial_provenance(geometry, [&](util::save_config_t const& config) noexcept {
        auto const [bytes, bytes_status] = basic::storage_requirements(
            index, us::geospatial::earth_observation_codec_t {}, config, token_of(geometry));
        required = bytes;
        return bytes_status;
    });
    return {required, sized};
}

template <cpu_class_t cpu_class_>
template <typename checkpoint_type_>
util::status_t geospatial_ram_variant<cpu_class_>::load(checkpoint_type_ checkpoint, executor_t& executor,
                                                        progress_ticks_t& ticks) noexcept {
    if (util::status_t const loaded = basic::load(index, checkpoint, us::geospatial::earth_observation_codec_t {},
                                                  executor, util::load_config_t {}, ticks);
        failed(loaded))
        return loaded;
    for (shard_t const& one : index.live_shards())
        for (std::size_t node = 0; node != one.size(); ++node)
            raise_to<atomic_ref>(largest_deviation_metres,
                                 one.published_value_of(static_cast<node_id_t>(node)).deviation_metres);
    return util::status_code_t::success_k;
}

/** One geospatial alternative on block storage: the basic NVMe index over the observations a RAM
 *  variant saved, read-only, scored with the RAM variant's metric and judged by its relations over
 *  the same terrain, each read entry tested before its read buffer recycles. Its verbs are
 *  instantiated in the class's unit, as the RAM variant's are. */
template <cpu_class_t cpu_class_>
struct geospatial_nvme_variant {
    using executor_t = nvme_executor_t;
    template <typename word_type_>
    using atomic_ref = typename atomic_ref_for_cpu_class<cpu_class_>::template type<word_type_>;
    using index_t = basic::nvme_indexes<us::geospatial::earth_observation_codec_t, util::uuid128_t, util::u32_t,
                                        nk_u64_t, default_io_queue_t, fu::pool_t, row_kit_of<cpu_class_>,
                                        atomic_ref_for_cpu_class<cpu_class_>::template type, waiter_of<cpu_class_>>;
    using value_t = us::geospatial::earth_observation_t;
    using relation_t = us::geospatial::relation_t;
    static constexpr cpu_class_t cpu_class_k = cpu_class_;

    index_t index;
    geospatial_geometry_t geometry;

    /** The metric, the terrain and the relation tests every call of the view reads. */
    geospatial_terrain<cpu_class_> terrain;

    explicit geospatial_nvme_variant(util::forkunion_allocator_t const& allocator) noexcept : index(allocator) {}

    util::status_t adopt_terrain(us::geospatial::terrain_t const& grid) noexcept { return terrain.adopt_terrain(grid); }
    bool has_terrain() const noexcept { return terrain.has_terrain(); }
    std::size_t terrain_memory_usage() const noexcept { return terrain.terrain_memory_usage(); }

    /** Serves the checkpoint at @p path in place, its parts from @p paths when any are named. */
    util::status_t view(std::string_view path, std::span<std::string_view const> paths, executor_t& executor) noexcept {
        return index.view(path, paths, token_of(geometry), executor);
    }

    util::expected<traversal_stats_t> search(geospatial_queries_t query_batch, matches_outputs_t& outputs,
                                             search_config_t search, predicate_t const& predicate, executor_t& executor,
                                             progress_ticks_t& ticks) noexcept;

    /** Reports every entry within the tolerance that the relation and @p predicate admit through
     *  one exact scan of every entry, whichever traversal @p search asks: a view holds no radius
     *  walk, and the scan reports the set the complete walk would, ascending per query. */
    util::expected<traversal_stats_t> within(geospatial_queries_t query_batch, within_outputs_t& outputs,
                                             search_config_t search, predicate_t const& predicate,
                                             util::growing_arena<util::forkunion_allocator_t>& staging,
                                             executor_t& executor, progress_ticks_t& ticks) noexcept;

    /** A view already is its checkpoint, so saving answers @c unsupported_k. */
    util::status_t save(std::string_view, executor_t&, progress_ticks_t&) noexcept {
        return util::status_code_t::unsupported_k;
    }
    util::expected<util::sample_result_t> sample(basic_sample_inputs_t inputs, basic_sample_outputs_t outputs,
                                                 util::sample_config_t config, executor_t& executor) noexcept;

  private:

    /** One thread's share of a containment scan: the matches it found and its line-of-sight
     *  scratch. */
    struct within_share_t {
        util::growing_buffer<geospatial_within_match_t, thread_allocator_t> found;
        line_of_sight_buffers_t sight;

        explicit within_share_t(thread_allocator_t const& allocator) noexcept : found(allocator), sight(allocator) {}
    };

    /** The relation, time and terrain one executor thread asks about stored observations, over its
     *  own line-of-sight scratch. */
    struct thread_relation_t {
        geospatial_nvme_variant const& variant;
        relation_t relation;
        usearch_geospatial_tolerance_t tolerance;
        line_of_sight_buffers_t sight;

        template <std::size_t extent_>
        void operator()(value_t const& query, std::span<value_t const, extent_> entries,
                        std::span<util::admission_t, extent_> admissions) noexcept {
            variant.terrain.ask_relation_values(relation, tolerance, query, entries, admissions, sight);
        }
    };

    /** One relation per executor thread, rebuilt for every call of the view, since each call
     *  rewinds the arenas their sights grow in. */
    struct geospatial_relations_t {
        using thread_predicate_t = thread_relation_t;

        geospatial_nvme_variant const& variant;
        relation_t relation;
        usearch_geospatial_tolerance_t tolerance;
        util::growing_buffer<thread_relation_t, util::forkunion_allocator_t> threads {util::forkunion_allocator_t {}};

        /** Builds one relation per thread of @p executor, each over that thread's arena. */
        util::status_t prepare(executor_t& executor) noexcept {
            threads.clear();
            if (failed(threads.reserve_exactly(executor.size()))) return util::status_code_t::out_of_memory_k;
            for (std::size_t thread = 0; thread != executor.size(); ++thread)
                threads.push_back_reserved(
                    thread_relation_t {variant, relation, tolerance,
                                       line_of_sight_buffers_t {thread_allocator_t {executor.arena(thread)}}});
            return util::status_code_t::success_k;
        }

        thread_relation_t& of_thread(std::size_t thread) noexcept { return threads[thread]; }
    };
};

template <cpu_class_t cpu_class_>
util::expected<traversal_stats_t> geospatial_nvme_variant<cpu_class_>::within(
    geospatial_queries_t query_batch, within_outputs_t& outputs, search_config_t, predicate_t const& predicate,
    util::growing_arena<util::forkunion_allocator_t>& staging, executor_t& executor, progress_ticks_t& ticks) noexcept {
    usearch_geospatial_observation_t const* const queries = query_batch.observations.data();
    std::size_t const count = query_batch.observations.size();
    relation_t const relation = static_cast<relation_t>(query_batch.relation);
    usearch_geospatial_tolerance_t const tolerance = query_batch.tolerance;
    using key_t = typename index_t::key_t;
    using distance_t = typename index_t::distance_t;
    // No stored deviation bounds the view's entries, so every entry reaches every query and the
    // relation tightens each pair to its own reach.
    distance_t* const reaches = carve<distance_t>(staging, count);
    value_t* const observations = carve<value_t>(staging, count);
    if (!reaches || !observations) return {{}, util::status_code_t::out_of_memory_k};
    for (std::size_t query = 0; query != count; ++query) reaches[query] = basic::unbounded_radius<distance_t>();
    // The scan rewinds every thread's arena before it writes anything, so the shares stay empty
    // until then.
    util::growing_buffer<within_share_t, util::forkunion_allocator_t> shares {util::forkunion_allocator_t {}};
    if (failed(shares.reserve_exactly(executor.size()))) return {{}, util::status_code_t::out_of_memory_k};
    for (std::size_t thread = 0; thread != executor.size(); ++thread)
        shares.push_back_reserved(within_share_t {thread_allocator_t {executor.arena(thread)}});

    auto query_of = [&](std::size_t query_index, thread_allocator_t const& scratch) noexcept {
        line_of_sight_buffers_t sight {scratch};
        observations[query_index] = us::geospatial::to_earth_observation(
            geodetic_of(queries[query_index]), terrain.ground_metres(queries[query_index], sight));
        return util::expected<value_t> {observations[query_index], util::status_code_t::success_k};
    };
    util::status_t appended = util::status_code_t::success_k;
    auto scan_with = [&]<typename predicate_type_>(predicate_type_& admits) noexcept {
        return index.scan_within(
            std::span<distance_t const>(reaches, count), terrain.metric_factory(), query_of,
            [&]<std::size_t extent_>(std::size_t thread, std::size_t query, std::span<key_t const, extent_> keys,
                                     std::span<value_t const, extent_> values,
                                     std::span<distance_t const, extent_> distances) noexcept {
                within_share_t& share = shares[thread];
                std::array<util::admission_t, extent_> related;
                terrain.ask_relation_values(relation, tolerance, observations[query], values,
                                            std::span<util::admission_t, extent_>(related), share.sight);
                std::array<key_t, extent_> kept_keys;
                std::array<geospatial_within_match_t, extent_> kept_matches;
                std::size_t kept = 0;
                for (std::size_t lane = 0; lane != extent_; ++lane) {
                    if (related[lane] != util::admission_t::admit_k) continue;
                    kept_keys[kept] = keys[lane];
                    kept_matches[kept] = {
                        query, std::bit_cast<usearch_key_t>(keys[lane]),
                        std::sqrt(static_cast<util::f64_t>(distances[lane])) / us::geospatial::centimetres_per_metre_k};
                    ++kept;
                }
                util::with_static_extent<extent_>(kept, [&]<std::size_t kept_extent_>() noexcept {
                    ask_quad(
                        admits, std::span<key_t const, kept_extent_>(kept_keys.data(), kept_extent_),
                        std::span<geospatial_within_match_t const, kept_extent_>(kept_matches.data(), kept_extent_),
                        [&](geospatial_within_match_t const& match) noexcept {
                            keep_first_failure<atomic_ref>(appended, share.found.push_back(match));
                        });
                });
            },
            executor);
    };
    // Every quad answers before its entries' buffers recycle, so a predicate of either cost is
    // asked a quad at a time.
    util::dummy_predicate_t no_predicate;
    cheap_predicate_t cheap {};
    if (cheap_predicate_t const* const named = std::get_if<cheap_predicate_t>(&predicate)) cheap = *named;
    if (expensive_predicate_t const* const named = std::get_if<expensive_predicate_t>(&predicate))
        cheap = {named->predicate};
    auto const [scanned, scan_status] = cheap.predicate.callback ? scan_with(cheap) : scan_with(no_predicate);
    if (failed(scan_status)) return {{}, scan_status};
    if (failed(appended)) return {{}, appended};
    [[maybe_unused]] util::continuation_t const heard = ticks(count, count);

    // Threads land a query's matches in any order, so counting per query places every match, and
    // each query's matches then sort ascending, as the RAM variant writes them.
    std::size_t* const offsets = carve<std::size_t>(staging, count + 1);
    if (!offsets) return {{}, util::status_code_t::out_of_memory_k};
    for (std::size_t query = 0; query != count + 1; ++query) offsets[query] = 0;
    std::size_t total = 0;
    for (within_share_t const& share : shares)
        for (geospatial_within_match_t const& match : share.found) ++offsets[match.query + 1], ++total;
    for (std::size_t query = 0; query != count; ++query) offsets[query + 1] += offsets[query];
    usearch_key_t* const keys = carve<usearch_key_t>(staging, total);
    usearch_distance_t* const scores = carve<usearch_distance_t>(staging, total);
    util::growing_buffer<std::size_t, thread_allocator_t> cursors {thread_allocator_t {executor.arena(0)}};
    util::growing_buffer<geospatial_within_match_t, thread_allocator_t> ordered {
        thread_allocator_t {executor.arena(0)}};
    if ((total && (!keys || !scores)) || failed(cursors.resize_uninitialized(count)) ||
        failed(ordered.resize_uninitialized(total)))
        return {{}, util::status_code_t::out_of_memory_k};
    for (std::size_t query = 0; query != count; ++query) cursors[query] = offsets[query];
    for (within_share_t const& share : shares)
        for (geospatial_within_match_t const& match : share.found) ordered[cursors[match.query]++] = match;
    auto closer = [](geospatial_within_match_t const& first, geospatial_within_match_t const& second) noexcept {
        return first.score < second.score;
    };
    for (std::size_t query = 0; query != count; ++query) {
        std::span<geospatial_within_match_t> const query_matches = to_writable_span(ordered).subspan(
            offsets[query], offsets[query + 1] - offsets[query]);
        util::partial_sort(query_matches, query_matches.size(), closer);
    }
    for (std::size_t slot = 0; slot != total; ++slot)
        keys[slot] = ordered[slot].key, scores[slot] = ordered[slot].score;
    outputs.matches = {keys, scores, offsets};
    outputs.written = total;
    traversal_stats_t telemetry;
    telemetry.computed_distances = scanned.computed_distances;
    return {telemetry, util::status_code_t::success_k};
}

template <cpu_class_t cpu_class_>
util::expected<traversal_stats_t> geospatial_nvme_variant<cpu_class_>::search(
    geospatial_queries_t query_batch, matches_outputs_t& outputs, search_config_t search, predicate_t const& predicate,
    executor_t& executor, progress_ticks_t& ticks) noexcept {
    usearch_geospatial_observation_t const* const queries = query_batch.observations.data();
    relation_t const relation = static_cast<relation_t>(query_batch.relation);
    usearch_geospatial_tolerance_t const tolerance = query_batch.tolerance;
    std::size_t const count = query_batch.observations.size(), wanted = outputs.wanted;
    auto make_metric = terrain.metric_factory();
    // Each query is built once on the arena it hears, without a thread, so it builds a sight
    // there.
    auto query_of = [&](std::size_t query_index, thread_allocator_t const& scratch) noexcept {
        line_of_sight_buffers_t sight {scratch};
        value_t const query = us::geospatial::to_earth_observation(geodetic_of(queries[query_index]),
                                                                   terrain.ground_metres(queries[query_index], sight));
        return util::expected<value_t> {query, util::status_code_t::success_k};
    };
    geospatial_relations_t relations {*this, relation, tolerance};
    auto const [ranked, ranked_status] = rank_nvme_queries(index, count, make_metric, query_of, relations, outputs,
                                                           search, predicate, executor, ticks);
    if (failed(ranked_status)) return {ranked, ranked_status};
    for (std::size_t query = 0; query != count; ++query)
        for (std::size_t match = 0; match != outputs.counts[query]; ++match)
            outputs.scores[query * wanted + match] = std::sqrt(outputs.scores[query * wanted + match]) /
                                                     us::geospatial::centimetres_per_metre_k;
    return {ranked, ranked_status};
}

template <cpu_class_t cpu_class_>
util::expected<util::sample_result_t> geospatial_nvme_variant<cpu_class_>::sample(basic_sample_inputs_t inputs,
                                                                                  basic_sample_outputs_t outputs,
                                                                                  util::sample_config_t config,
                                                                                  executor_t& executor) noexcept {
    auto query_of = [](value_t const& stored, thread_allocator_t const&) noexcept {
        return util::expected<value_t> {stored, util::status_code_t::success_k};
    };
    return sample_on_earth(outputs, [&](auto const& coordinates_of) noexcept {
        return sample_entries(*this, terrain.metric_factory(), query_of, inputs, outputs, config, executor,
                              coordinates_of);
    });
}

#if USEARCH_ARCH_CUDA_

/* The face's members reading the kit, defined in @c src/geospatial/vram_variants_nvidia.cu. */
extern template struct us::geospatial::vram_nvidia_index<geospatial_vram_kit<cuda_class_k>, util::u32_t,
                                                         geospatial_nvidia_fatbin_t>;

/** Builds one shard of the geospatial face on a CUDA device. */
struct geospatial_vram_nvidia_build_t {
    using face_t =
        us::geospatial::vram_nvidia_index<geospatial_vram_kit<cuda_class_k>, util::u32_t, geospatial_nvidia_fatbin_t>;

    static util::allocated_pointer<face_t, util::forkunion_allocator_t> operator()(int device) noexcept {
        return util::allocate_unique<face_t>(util::forkunion_allocator_t {},
                                             util::cuda_virtual_memory_allocator<util::byte_t> {
                                                 gpu_drivers().cuda, gpu_drivers().extensions.cuda, device});
    }
};

/** The geospatial alternative on one NVIDIA GPU of @p gpu_class_ : the basic VRAM shards over
 *  observations under the squared chord with 32-bit node IDs, and the kernel judging each walk's
 *  candidates under a search's relation, lines of sight over an in-place terrain included. A batch
 *  encodes its observations on the host, as the RAM variants do, standing those without an altitude
 *  on the terrain. The judging kernel and the terrain sit on one device, so a search judges the
 *  shards placed there. */
template <gpu_class_t gpu_class_>
struct geospatial_vram_nvidia_variant {
    using executor_t = util::cuda_executor_t;
    using face_t = geospatial_vram_nvidia_build_t::face_t;
    using distance_t = typename face_t::distance_t;
    using index_t = basic::vram_nvidia_indexes<face_t, util::uuid128_t, geospatial_vram_nvidia_build_t, util::f64_t>;
    using refine_plan_t = index_t::refine_plan_t;
    using value_t = us::geospatial::earth_observation_t;
    using node_id_t = face_t::node_id_t;
    static constexpr gpu_class_t gpu_class_k = gpu_class_;

    index_t index;

    /** Holds no shard until the handle places it on CUDA device @p device, where the judging
     *  kernel and the terrain load. */
    geospatial_vram_nvidia_variant(int device, geospatial_geometry_t const&) noexcept
        : index(util::forkunion_allocator_t {util::no_memory_domain_k}, geospatial_vram_nvidia_build_t {}),
          device(device) {}

    /** Selects the device the terrain is freed on, as no call leaves it current. */
    ~geospatial_vram_nvidia_variant() noexcept { cuda_set_device(gpu_drivers().cuda, device); }

    geospatial_geometry_t geometry;

    /** The CUDA device the judging kernel and the terrain load on, the one the shard sits on. */
    int device = 0;

    /** The terrain lines of sight run over, packed on the host, where it stands the observations
     *  recording no altitude on the ground. */
    geospatial_terrain<cpu_ladder_floor_k> host_terrain;

    /** The terrain's heights and its pack on the index's device, where the judging kernel reads
     *  them; empty for none. */
    util::cuda_unique_ptr<util::f32_t> device_heights;
    util::cuda_unique_ptr<util::byte_t> device_terrain_pack;

    /** The largest stored deviation in whole metres, raised through a reference; it widens every
     *  radius walk. */
    util::u32_t largest_deviation_metres = 0;

    /** The index's fatbin, loaded once more for the kernel judging the walks' candidates, and that
     *  kernel. */
    util::cuda_module_t admit_module;
    util::cuda_function_handle_t admit = nullptr;

    /** Loads the judging kernel onto the index's device. */
    util::status_t load_admit() noexcept {
        auto [module, status] = util::cuda_module_t::load(gpu_drivers().cuda, device,
                                                          geospatial_nvidia_fatbin_t::bytes());
        if (failed(status)) return status;
        admit_module = std::move(module);
        util::vram_kernel_symbol_t symbol;
        vram_kernel_symbol(symbol, "geospatial", "cuda_admit", {"cuda_admit_arguments", 1},
                           util::itanium_type<geospatial_vram_kit<cuda_class_k>> {}, util::itanium_type<node_id_t> {});
        admit = admit_module.function(symbol.text);
        return admit ? util::status_code_t::success_k : util::status_code_t::device_k;
    }

    util::status_t reserve(reserve_capacity_t capacity) noexcept {
        return vram_nvidia_reserve(index, capacity.entries, geometry.connectivity, capacity.entries * sizeof(value_t));
    }

    /** Adopts @p grid on the host and copies its heights and pack to the index's device, whose
     *  kernels must be loaded; refuses a grid filled by a callback, which no device can call. */
    util::status_t adopt_terrain(us::geospatial::terrain_t const& grid) noexcept {
        if (grid.callback) return util::status_code_t::unsupported_k;
        if (util::status_t const adopted = host_terrain.adopt_terrain(grid); failed(adopted)) return adopted;
        if (!host_terrain.has_terrain()) return util::status_code_t::success_k;
        us::geospatial::terrain_t const& host_grid = host_terrain.grid;
        std::size_t const heights_bytes = (host_grid.rows - 1) * host_grid.heights_stride +
                                          host_grid.columns * sizeof(util::f32_t);
        std::size_t const pack_bytes = host_terrain.terrain_pack.size();
        util::cuda_api_t const& api = gpu_drivers().cuda;
        if (cuda_set_device(api, device) != util::cuda_success_k) return util::status_code_t::device_k;
        device_heights = cuda_make_unique(util::cuda_device_allocator<util::f32_t> {api},
                                          util::divide_round_up(heights_bytes, sizeof(util::f32_t)));
        device_terrain_pack = cuda_make_unique(util::cuda_device_allocator_t {api}, pack_bytes);
        if (!device_heights || !device_terrain_pack) return util::status_code_t::out_of_memory_k;
        if (cuda_copy(api, device_heights.get(), host_grid.heights, heights_bytes) != util::cuda_success_k ||
            cuda_copy(api, device_terrain_pack.get(), host_terrain.terrain_pack.data(), pack_bytes) !=
                util::cuda_success_k)
            return util::status_code_t::device_k;
        return util::status_code_t::success_k;
    }

    /** Whether a terrain was adopted, which lines of sight need. */
    bool has_terrain() const noexcept { return host_terrain.has_terrain(); }

    /** Bytes the terrain holds: its pack on the host, and its heights and pack on the device. */
    std::size_t terrain_memory_usage() const noexcept {
        return host_terrain.terrain_memory_usage() + device_heights.get_deleter().count * sizeof(util::f32_t) +
               device_terrain_pack.get_deleter().count;
    }

    util::expected<traversal_stats_t> insert(usearch_keys_view_t keys, observations_view_t observations,
                                             insert_config_t config, executor_t& executor,
                                             progress_ticks_t& ticks) noexcept;

    /** Walks every query to candidates of the call's breadth, then keeps the first wanted entries
     *  of all of them that the relation and tolerance admit, on the device too. The queries encode
     *  into @p pages, the call arena's host pages, and the matches land in @p outputs there. A
     *  device walk takes no host predicate. */
    util::expected<traversal_stats_t> search(geospatial_queries_t query_batch, matches_outputs_t& outputs,
                                             search_config_t search,
                                             util::growing_arena<util::forkunion_allocator_t>& pages,
                                             executor_t& executor, progress_ticks_t& ticks) noexcept;

    /** Reports every observation the relation and tolerance admit, doubling the walks' breadth from
     *  the call's until each query's farthest candidate passes the radius the cone graph's spanner
     *  bound widens, every shard counting then writing its admitted candidates on the device,
     *  appended shard by shard into @p outputs on @p pages; an exact scan answers
     *  @c unsupported_k, and a device walk takes no host predicate. */
    util::expected<traversal_stats_t> within(geospatial_queries_t query_batch, within_outputs_t& outputs,
                                             search_config_t search, predicate_t const& predicate,
                                             util::growing_arena<util::forkunion_allocator_t>& pages,
                                             executor_t& executor, progress_ticks_t& ticks) noexcept;

    /** Writes the observations as the RAM variants write them: a lone live shard's monolith, or one
     *  per live shard beside the manifest the path names. */
    util::status_t save(std::string_view path, executor_t& executor, progress_ticks_t& ticks) noexcept {
        std::array<char, 24> connectivity_text;
        std::array<util::safegraphs_custom_field_t, 1> const fields {
            {{"connectivity", decimal_of(geometry.connectivity, connectivity_text)}}};
        util::save_config_t config;
        config.provenance = fields;
        return vram_nvidia_save(index, path, us::geospatial::earth_observation_codec_t {}, config, token_of(geometry),
                                executor, ticks);
    }

    /** Reads a checkpoint any residency wrote, at a path or in host memory, into the placed shards,
     *  one part per shard. */
    template <typename checkpoint_type_>
    util::status_t load(checkpoint_type_ checkpoint, executor_t& executor, progress_ticks_t& ticks) noexcept {
        if (util::status_t const loaded = index.load(checkpoint, us::geospatial::earth_observation_codec_t {}, executor,
                                                     util::load_config_t {},
                                                     static_cast<util::connectivity_t>(geometry.connectivity), ticks);
            failed(loaded))
            return loaded;
        // The observations went straight to the device, so their deviations come back once.
        util::growing_buffer<value_t, util::forkunion_allocator_t> stored {
            util::forkunion_allocator_t {util::no_memory_domain_k}};
        for (face_t const& shard : index.live_shards()) {
            if (failed(stored.resize_uninitialized(shard.size()))) return util::status_code_t::out_of_memory_k;
            if (stored.empty()) continue;
            if (cuda_set_device(shard.api(), shard.device_specs().ordinal) != util::cuda_success_k ||
                cuda_copy(shard.api(), stored.data(), shard.storage().values, stored.size() * sizeof(value_t)) !=
                    util::cuda_success_k)
                return util::status_code_t::device_k;
            for (value_t const& value : stored)
                raise_to<fu::standard_atomic_ref>(largest_deviation_metres, util::u32_t {value.deviation_metres});
        }
        return util::status_code_t::success_k;
    }

    /** Empties the index, retiring every shard behind a fresh shard generation on the same devices;
     *  the largest deviation stays, as an insertion may have raised it since. */
    util::status_t clear() noexcept { return index.clear(); }

    /** Readies a reshard's targets for radius searches through @ref raise_target_deviations. */
    static void prepare_reshard(std::span<geospatial_vram_nvidia_variant* const> sources,
                                std::span<geospatial_vram_nvidia_variant* const> targets) noexcept {
        raise_target_deviations<fu::standard_atomic_ref>(sources, targets);
    }

    /** Sampling answers @c unsupported_k until the shards sample on their devices. */
    util::expected<util::sample_result_t> sample(basic_sample_inputs_t, basic_sample_outputs_t, util::sample_config_t,
                                                 executor_t&) noexcept {
        return {{}, util::status_code_t::unsupported_k};
    }

  private:

    /** The judging arguments every walk of @p query_batch shares on @p face: its storage, the
     *  relation and its tolerance, and the terrain lines of sight clear, if any. */
    us::geospatial::cuda_admit_arguments<node_id_t> admitting_(face_t const& face,
                                                               geospatial_queries_t const& query_batch) const noexcept {
        us::geospatial::cuda_admit_arguments<node_id_t> admitting;
        admitting.storage = face.storage();
        admitting.relation = static_cast<us::geospatial::relation_t>(query_batch.relation);
        admitting.radius_metres = query_batch.tolerance.metres;
        admitting.slack_milliseconds = query_batch.tolerance.seconds * 1000.0;
        if (device_heights) {
            us::geospatial::terrain_t const& host_grid = host_terrain.grid;
            admitting.terrain_heights = device_heights.get();
            admitting.terrain_pack = device_terrain_pack.get();
            admitting.north_latitude_degrees = host_grid.north_latitude_degrees;
            admitting.west_longitude_degrees = host_grid.west_longitude_degrees;
            admitting.row_step_degrees = host_grid.row_step_degrees;
            admitting.column_step_degrees = host_grid.column_step_degrees;
            admitting.drop_scale = (1.0 - us::geospatial::terrain_refraction_k) / (2.0 * NUMKONG_EARTH_MEAN_RADIUS);
        }
        return admitting;
    }

    /** The @p count observations encoded on @p pages as staged entries, standing those without an
     *  altitude on the terrain. */
    util::expected<util::tape_view<util::byte_t const>> encode_(
        usearch_geospatial_observation_t const* observations, std::size_t count,
        util::growing_arena<util::forkunion_allocator_t>& pages) const noexcept {
        value_t* const values = carve<value_t>(pages, count);
        std::size_t* const offsets = carve<std::size_t>(pages, count + 1);
        if (!values || !offsets) return {{}, util::status_code_t::out_of_memory_k};
        // An in-place grid never grows the sight's buffers, which serve filled grids alone.
        line_of_sight_buffers_t sight {thread_allocator_t {}};
        for (std::size_t offset = 0; offset != count; ++offset) {
            values[offset] = us::geospatial::to_earth_observation(
                geodetic_of(observations[offset]), host_terrain.ground_metres(observations[offset], sight));
            offsets[offset] = offset * sizeof(value_t);
        }
        offsets[count] = count * sizeof(value_t);
        return {{reinterpret_cast<util::byte_t const*>(values), {offsets, count + 1}}, util::status_code_t::success_k};
    }
};

template <gpu_class_t gpu_class_>
util::expected<traversal_stats_t> geospatial_vram_nvidia_variant<gpu_class_>::insert(usearch_keys_view_t keys,
                                                                                     observations_view_t observations,
                                                                                     insert_config_t config,
                                                                                     executor_t& executor,
                                                                                     progress_ticks_t& ticks) noexcept {
    std::size_t const count = observations.size();
    // The batch's own pages, since batches routed to disjoint shards may land at once.
    util::growing_arena<util::forkunion_allocator_t> staging {util::forkunion_allocator_t {util::no_memory_domain_k}};
    auto const [entries, encode_status] = encode_(observations.data(), count, staging);
    if (failed(encode_status)) return {{}, encode_status};
    value_t const* const values = reinterpret_cast<value_t const*>(entries.elements);
    for (std::size_t entry = 0; entry != count; ++entry)
        raise_to<fu::standard_atomic_ref>(largest_deviation_metres, util::u32_t {values[entry].deviation_metres});
    auto const [inserted, insert_status] = vram_nvidia_insert(index, keys, entries, geometry.connectivity,
                                                              config.expansion_factor, executor);
    if (failed(insert_status)) return {inserted, insert_status};
    [[maybe_unused]] util::continuation_t const heard = ticks(count, count);
    return {inserted, insert_status};
}

template <gpu_class_t gpu_class_>
util::expected<traversal_stats_t> geospatial_vram_nvidia_variant<gpu_class_>::search(
    geospatial_queries_t query_batch, matches_outputs_t& outputs, search_config_t search,
    util::growing_arena<util::forkunion_allocator_t>& pages, executor_t& executor, progress_ticks_t& ticks) noexcept {
    std::size_t const count = query_batch.observations.size(), wanted = outputs.wanted,
                      expansion = search.expansion_factor;
    if (!wanted) {
        for (std::size_t query = 0; query != count; ++query) outputs.counts[query] = 0;
        return {{}, util::status_code_t::success_k};
    }
    auto const [queries, encode_status] = encode_(query_batch.observations.data(), count, pages);
    if (failed(encode_status)) return {{}, encode_status};
    // Candidates fewer than the ranking they fill would short every query.
    std::size_t candidates_count = 0;
    face_t::search_config_t config {};

    // Past the walk's own scratch: the queries, the judged metres and counts, the candidates and
    // the judged IDs, each column its own aligned carve.
    std::size_t const judged = count * wanted;
    std::size_t listed_count = 0, judging_bytes = 0;
    auto const aligned = [](std::size_t bytes) noexcept {
        return util::round_up_to_multiple(bytes, util::default_alignment_k);
    };
    auto const take_candidates = [&](std::size_t candidates) noexcept {
        candidates_count = candidates, listed_count = count * candidates;
        config = {static_cast<util::u32_t>(candidates), static_cast<util::u32_t>(candidates), search.traversal};
        judging_bytes = aligned(count * sizeof(value_t)) + aligned(judged * sizeof(util::f64_t)) +
                        aligned(count * sizeof(util::u64_t)) + aligned(listed_count * sizeof(node_id_t)) +
                        aligned(listed_count * sizeof(distance_t)) + aligned(judged * sizeof(node_id_t));
    };
    take_candidates(
        util::max_of(expansion ? expansion : util::default_expansion_factor(geometry.connectivity), wanted));
    // Each shard judges its own candidates on its stream into the sharded index's outputs, which
    // merges them by distance.
    auto judge = [&](face_t& face, nk::matrix_span<node_id_t> host_ids, nk::matrix_span<util::f64_t> host_metres,
                     std::span<std::size_t> host_counts, face_t::traversal_context_t& context,
                     std::size_t) noexcept -> util::status_t {
        // The judging kernel and the terrain load on one device, which every shard it judges
        // shares.
        if (face.device_specs().ordinal != device) return util::status_code_t::unsupported_k;
        face_t::traversal_context_t::allocator_t const allocator = context.allocator();
        value_t* const device_queries = util::cuda_arena_allocator<value_t>(allocator).allocate(count);
        util::f64_t* const matched_metres = util::cuda_arena_allocator<util::f64_t>(allocator).allocate(judged);
        util::u64_t* const matched_counts = util::cuda_arena_allocator<util::u64_t>(allocator).allocate(count);
        node_id_t* const candidate_ids = util::cuda_arena_allocator<node_id_t>(allocator).allocate(listed_count);
        distance_t* const candidate_distances = util::cuda_arena_allocator<distance_t>(allocator).allocate(
            listed_count);
        node_id_t* const matched_ids = util::cuda_arena_allocator<node_id_t>(allocator).allocate(judged);
        if (!device_queries || !matched_metres || !matched_counts || !candidate_ids || !candidate_distances ||
            !matched_ids)
            return util::status_code_t::out_of_memory_k;
        us::geospatial::cuda_admit_arguments<node_id_t> admitting = admitting_(face, query_batch);
        admitting.queries = device_queries;
        admitting.candidate_ids = candidate_ids;
        admitting.matched_ids = matched_ids;
        admitting.matched_metres = matched_metres;
        admitting.matched_counts = matched_counts;
        admitting.queries_count = static_cast<util::u32_t>(count);
        admitting.candidates_count = static_cast<util::u32_t>(candidates_count);
        admitting.wanted = static_cast<util::u32_t>(wanted);
        util::cuda_api_t const& api = admit_module.api();
        if (cuda_copy_async(api, device_queries, queries.elements, count * sizeof(value_t), context.stream()) !=
            util::cuda_success_k)
            return util::status_code_t::device_k;
        if (util::status_t const searched = face.search(queries, {candidate_ids, {count, candidates_count}},
                                                        {candidate_distances, {count, candidates_count}}, config,
                                                        context)
                                                .status;
            failed(searched))
            return searched;
        util::u32_t const blocks = static_cast<util::u32_t>(
            util::min_of<std::size_t>(util::divide_round_up<std::size_t>(count, util::vram_warps_per_block_k),
                                      std::size_t {face.device_specs().multiprocessor_count} * 8));
        if (failed(cuda_launch(api, admit, blocks, util::vram_warps_per_block_k * 32, 0, context.stream(),
                               util::cuda_overlap_t::serialized_k, admitting)) ||
            cuda_copy_async(api, host_ids.data(), matched_ids, judged * sizeof(node_id_t), context.stream()) !=
                util::cuda_success_k ||
            cuda_copy_async(api, host_metres.data(), matched_metres, judged * sizeof(util::f64_t), context.stream()) !=
                util::cuda_success_k ||
            cuda_copy_async(api, host_counts.data(), matched_counts, count * sizeof(util::u64_t), context.stream()) !=
                util::cuda_success_k)
            return util::status_code_t::device_k;
        return context.wait();
    };
    // A scan judges the exact nearest candidates, so while the relation leaves a query short of its
    // matches and some node went unjudged, it judges twice as many.
    std::size_t const published = index.size();
    traversal_stats_t stats;
    while (true) {
        auto const [found, status] = index.search_every_shard(
            count, executor, judge,
            nk::matrix_span<util::uuid128_t> {reinterpret_cast<util::uuid128_t*>(outputs.keys), count, wanted},
            nk::matrix_span<util::f64_t> {outputs.scores, count, wanted},
            std::span<std::size_t> {outputs.counts, count}, queries, config, judging_bytes);
        if (failed(status)) return {{}, status};
        stats.computed_distances += found.computed_distances;
        stats.visited_members += found.visited_members;
        stats.restarts += found.restarts;
        std::size_t filled = 0;
        for (std::size_t query = 0; query != count; ++query) filled += outputs.counts[query] == wanted;
        if (search.traversal != util::traversal_t::scan_k || filled == count || candidates_count >= published) break;
        take_candidates(util::min_of(candidates_count * 2, published));
    }
    if (ticks(count, count) == util::continuation_t::cancel_k) return {stats, util::status_code_t::cancelled_k};
    return {stats, util::status_code_t::success_k};
}

template <gpu_class_t gpu_class_>
util::expected<traversal_stats_t> geospatial_vram_nvidia_variant<gpu_class_>::within(
    geospatial_queries_t query_batch, within_outputs_t& outputs, search_config_t search, predicate_t const&,
    util::growing_arena<util::forkunion_allocator_t>& pages, executor_t& executor, progress_ticks_t& ticks) noexcept {
    std::size_t const count = query_batch.observations.size(), shards = index.live_shards_count();
    if (search.traversal == util::traversal_t::scan_k) return {{}, util::status_code_t::unsupported_k};
    std::size_t* const offsets = carve<std::size_t>(pages, count + 1);
    if (!offsets) return {{}, util::status_code_t::out_of_memory_k};
    for (std::size_t query = 0; query != count + 1; ++query) offsets[query] = 0;
    outputs = {{nullptr, nullptr, offsets}, 0};
    if (!count || !shards) return {{}, util::status_code_t::success_k};
    auto const [queries, encode_status] = encode_(query_batch.observations.data(), count, pages);
    if (failed(encode_status)) return {{}, encode_status};
    // The squared chord each query's candidates must pass, the walk's reach as the RAM variants
    // take it, widened by the cone graph's spanner bound.
    util::f64_t* const covering_chords = carve<util::f64_t>(pages, count);
    if (!covering_chords) return {{}, util::status_code_t::out_of_memory_k};
    value_t const* const encoded = reinterpret_cast<value_t const*>(queries.elements);
    // The fan-out's own rankings stay one entry wide and empty, since every shard keeps its run.
    util::uuid128_t* const unused_keys = carve<util::uuid128_t>(pages, count);
    util::f64_t* const unused_scores = carve<util::f64_t>(pages, count);
    std::size_t* const unused_counts = carve<std::size_t>(pages, count);
    if (!unused_keys || !unused_scores || !unused_counts) return {{}, util::status_code_t::out_of_memory_k};
    auto const aligned = [](std::size_t bytes) noexcept {
        return util::round_up_to_multiple(bytes, util::default_alignment_k);
    };
    std::size_t published = index.size();
    std::size_t breadth = search.expansion_factor ? search.expansion_factor
                                                  : util::default_expansion_factor(geometry.connectivity);
    std::size_t listed_count = 0, walked = 0;
    util::u64_t* runs_offsets = nullptr;
    node_id_t* runs_ids = nullptr;
    util::f64_t* runs_metres = nullptr;
    face_t const** runs_faces = nullptr;
    traversal_stats_t stats;
    for (;; breadth = util::min_of(breadth * 2, published)) {
        face_t::search_config_t const config {static_cast<util::u32_t>(breadth), static_cast<util::u32_t>(breadth)};
        // Each shard's run comes back whole: its offsets from zero, then the IDs and metres they
        // span, at most a breadth per query; the shard is remembered to resolve its IDs into keys.
        listed_count = count * breadth;
        walked = 0;
        runs_offsets = carve<util::u64_t>(pages, shards * (count + 1));
        runs_ids = carve<node_id_t>(pages, shards * listed_count);
        runs_metres = carve<util::f64_t>(pages, shards * listed_count);
        runs_faces = carve<face_t const*>(pages, shards);
        distance_t* const runs_distances = carve<distance_t>(pages, shards * listed_count);
        if (!runs_offsets || !runs_ids || !runs_metres || !runs_faces || !runs_distances)
            return {{}, util::status_code_t::out_of_memory_k};
        std::size_t const judging_bytes = aligned(count * sizeof(value_t)) + aligned(count * sizeof(util::u64_t)) +
                                          aligned((count + 1) * sizeof(util::u64_t)) +
                                          aligned(listed_count * sizeof(node_id_t)) +
                                          aligned(listed_count * sizeof(distance_t)) +
                                          aligned(listed_count * sizeof(node_id_t)) +
                                          aligned(listed_count * sizeof(util::f64_t));
        auto judge = [&](face_t& face, nk::matrix_span<node_id_t>, nk::matrix_span<util::f64_t>,
                         std::span<std::size_t> host_counts, face_t::traversal_context_t& context,
                         std::size_t) noexcept -> util::status_t {
            for (std::size_t& counted : host_counts) counted = 0;
            if (face.device_specs().ordinal != device) return util::status_code_t::unsupported_k;
            // A shard opened since the runs were sized has no run to fill.
            if (walked == shards) return util::status_code_t::contended_k;
            std::size_t const run = walked++;
            runs_faces[run] = &face;
            util::u64_t* const run_offsets = runs_offsets + run * (count + 1);
            face_t::traversal_context_t::allocator_t const allocator = context.allocator();
            value_t* const device_queries = util::cuda_arena_allocator<value_t>(allocator).allocate(count);
            util::u64_t* const matched_counts = util::cuda_arena_allocator<util::u64_t>(allocator).allocate(count);
            util::u64_t* const matched_offsets = util::cuda_arena_allocator<util::u64_t>(allocator).allocate(count + 1);
            node_id_t* const candidate_ids = util::cuda_arena_allocator<node_id_t>(allocator).allocate(listed_count);
            distance_t* const candidate_distances = util::cuda_arena_allocator<distance_t>(allocator).allocate(
                listed_count);
            node_id_t* const matched_ids = util::cuda_arena_allocator<node_id_t>(allocator).allocate(listed_count);
            util::f64_t* const matched_metres = util::cuda_arena_allocator<util::f64_t>(allocator).allocate(
                listed_count);
            if (!device_queries || !matched_counts || !matched_offsets || !candidate_ids || !candidate_distances ||
                !matched_ids || !matched_metres)
                return util::status_code_t::out_of_memory_k;
            us::geospatial::cuda_admit_arguments<node_id_t> admitting = admitting_(face, query_batch);
            admitting.queries = device_queries;
            admitting.candidate_ids = candidate_ids;
            admitting.queries_count = static_cast<util::u32_t>(count);
            admitting.candidates_count = static_cast<util::u32_t>(breadth);
            admitting.matched_ids = matched_ids;
            admitting.matched_metres = matched_metres;
            admitting.matched_counts = matched_counts;
            admitting.matched_offsets = matched_offsets;
            util::cuda_api_t const& api = face.api();
            run_offsets[0] = 0;
            if (cuda_copy_async(api, device_queries, queries.elements, count * sizeof(value_t), context.stream()) !=
                    util::cuda_success_k ||
                cuda_copy_async(api, matched_offsets, run_offsets, sizeof(util::u64_t), context.stream()) !=
                    util::cuda_success_k)
                return util::status_code_t::device_k;
            if (util::status_t const searched = face.search(queries, {candidate_ids, {count, breadth}},
                                                            {candidate_distances, {count, breadth}}, config, context)
                                                    .status;
                failed(searched))
                return searched;
            if (util::status_t const counted = face.launch_within_count_(admitting, context); failed(counted))
                return counted;
            if (util::status_t const written = face.launch_within_write_(admitting, context); failed(written))
                return written;
            if (cuda_copy_async(api, run_offsets, matched_offsets, (count + 1) * sizeof(util::u64_t),
                                context.stream()) != util::cuda_success_k ||
                cuda_copy_async(api, runs_distances + run * listed_count, candidate_distances,
                                listed_count * sizeof(distance_t), context.stream()) != util::cuda_success_k)
                return util::status_code_t::device_k;
            if (util::status_t const waited = context.wait(); failed(waited)) return waited;
            std::size_t const admitted = static_cast<std::size_t>(run_offsets[count]);
            if (cuda_copy_async(api, runs_ids + run * listed_count, matched_ids, admitted * sizeof(node_id_t),
                                context.stream()) != util::cuda_success_k ||
                cuda_copy_async(api, runs_metres + run * listed_count, matched_metres, admitted * sizeof(util::f64_t),
                                context.stream()) != util::cuda_success_k)
                return util::status_code_t::device_k;
            return context.wait();
        };
        auto const [found, status] = index.search_every_shard(
            count, executor, judge, nk::matrix_span<util::uuid128_t> {unused_keys, count, 1},
            nk::matrix_span<util::f64_t> {unused_scores, count, 1}, std::span<std::size_t> {unused_counts, count},
            queries, config, judging_bytes);
        if (failed(status)) return {{}, status};
        stats.computed_distances += found.computed_distances;
        stats.visited_members += found.visited_members;
        stats.restarts += found.restarts;
        // Both read past the search's snapshot, so they cover every entry the walks saw.
        published = index.size();
        util::f64_t const largest_deviation =
            fu::standard_atomic_ref<util::u32_t>(largest_deviation_metres).load(std::memory_order_relaxed);
        for (std::size_t query = 0; query != count; ++query) {
            util::f64_t const query_deviation = encoded[query].deviation_metres;
            util::f64_t const deviations = std::sqrt(query_deviation * query_deviation +
                                                     largest_deviation * largest_deviation);
            util::f64_t const reach = std::ceil((query_batch.tolerance.metres + 3 * deviations) *
                                                us::geospatial::centimetres_per_metre_k);
            util::f64_t const widened = reach * (1.0 + 2.0 * us::geospatial::cone_graph_stretch_k);
            covering_chords[query] = widened * widened;
        }
        // A candidate past the walk's end ranks infinitely far, as nothing else can be reached.
        bool covered = true;
        for (std::size_t run = 0; run != walked; ++run)
            for (std::size_t query = 0; query != count; ++query)
                covered = covered &&
                          static_cast<util::f64_t>(runs_distances[run * listed_count + query * breadth + breadth - 1]) >
                              covering_chords[query];
        if (covered || breadth >= published) break;
    }

    // Each query's matches append shard by shard, as the RAM variants append each shard's ball.
    for (std::size_t run = 0; run != walked; ++run)
        for (std::size_t query = 0; query != count; ++query)
            offsets[query + 1] += static_cast<std::size_t>(runs_offsets[run * (count + 1) + query + 1] -
                                                           runs_offsets[run * (count + 1) + query]);
    for (std::size_t query = 0; query != count; ++query) offsets[query + 1] += offsets[query];
    std::size_t const total = offsets[count];
    usearch_key_t* const keys = carve<usearch_key_t>(pages, total);
    usearch_distance_t* const scores = carve<usearch_distance_t>(pages, total);
    if (total && (!keys || !scores)) return {{}, util::status_code_t::out_of_memory_k};
    for (std::size_t query = 0, slot = 0; query != count; ++query)
        for (std::size_t run = 0; run != walked; ++run) {
            util::u64_t const* const run_offsets = runs_offsets + run * (count + 1);
            for (util::u64_t match = run_offsets[query]; match != run_offsets[query + 1]; ++match, ++slot) {
                std::size_t const position = run * listed_count + static_cast<std::size_t>(match);
                keys[slot] = std::bit_cast<usearch_key_t>(runs_faces[run]->key_of(runs_ids[position]).value);
                scores[slot] = runs_metres[position];
            }
        }
    outputs = {{keys, scores, offsets}, total};
    if (ticks(count, count) == util::continuation_t::cancel_k) return {stats, util::status_code_t::cancelled_k};
    return {stats, util::status_code_t::success_k};
}

#endif

#if USEARCH_ARCH_ROCM_

/* The face's members reading the kit, defined in the class unit this one compiles as. */
extern template struct us::geospatial::vram_amd_index<geospatial_vram_kit<hip_class_k>, util::u32_t,
                                                      geospatial_amd_code_object<hip_class_k>>;

/** Builds one shard of the geospatial face for @p gpu_class_ on a HIP device. */
template <gpu_class_t gpu_class_>
struct geospatial_vram_amd_build {
    using face_t = us::geospatial::vram_amd_index<geospatial_vram_kit<gpu_class_>, util::u32_t,
                                                  geospatial_amd_code_object<gpu_class_>>;

    static util::allocated_pointer<face_t, util::forkunion_allocator_t> operator()(int device) noexcept {
        return util::allocate_unique<face_t>(
            util::forkunion_allocator_t {},
            util::hip_virtual_memory_allocator<util::byte_t> {gpu_drivers().hip, gpu_drivers().extensions.hip, device});
    }
};

/** The geospatial alternative on one AMD GPU of @p gpu_class_ : the basic VRAM shards over
 *  observations under the squared chord with 32-bit node IDs, and the kernel judging each walk's
 *  candidates under a search's relation, lines of sight over an in-place terrain included. A batch
 *  encodes its observations on the host, as the RAM variants do, standing those without an altitude
 *  on the terrain. The judging kernel and the terrain sit on one device, so a search judges the
 *  shards placed there. */
template <gpu_class_t gpu_class_>
struct geospatial_vram_amd_variant {
    using executor_t = util::hip_executor_t;
    using face_t = typename geospatial_vram_amd_build<gpu_class_>::face_t;
    using distance_t = typename face_t::distance_t;
    using index_t =
        basic::vram_amd_indexes<face_t, util::uuid128_t, geospatial_vram_amd_build<gpu_class_>, util::f64_t>;
    using refine_plan_t = typename index_t::refine_plan_t;
    using value_t = us::geospatial::earth_observation_t;
    using node_id_t = typename face_t::node_id_t;
    static constexpr gpu_class_t gpu_class_k = gpu_class_;

    index_t index;

    /** Holds no shard until the handle places it on HIP device @p device, where the judging
     *  kernel and the terrain load. */
    geospatial_vram_amd_variant(int device, geospatial_geometry_t const&) noexcept
        : index(util::forkunion_allocator_t {util::no_memory_domain_k}, geospatial_vram_amd_build<gpu_class_> {}),
          device(device) {}

    /** Selects the device the terrain is freed on, as no call leaves it current. */
    ~geospatial_vram_amd_variant() noexcept { hip_set_device(gpu_drivers().hip, device); }

    geospatial_geometry_t geometry;

    /** The HIP device the judging kernel and the terrain load on, the one the shard sits on. */
    int device = 0;

    /** The terrain lines of sight run over, packed on the host, where it stands the observations
     *  recording no altitude on the ground. */
    geospatial_terrain<cpu_ladder_floor_k> host_terrain;

    /** The terrain's heights and its pack on the index's device, where the judging kernel reads
     *  them; empty for none. */
    util::hip_unique_ptr<util::f32_t> device_heights;
    util::hip_unique_ptr<util::byte_t> device_terrain_pack;

    /** The largest stored deviation in whole metres, raised through a reference; it widens every
     *  radius walk. */
    util::u32_t largest_deviation_metres = 0;

    /** The judging kernel, and the index's code object it comes from, loaded once more on the
     *  index's device. */
    util::hip_module_t admit_module;
    util::hip_function_handle_t admit = nullptr;

    /** Loads the judging kernel onto the index's device. */
    util::status_t load_admit() noexcept {
        auto [module, status] = util::hip_module_t::load(gpu_drivers().hip, device,
                                                         geospatial_amd_code_object<gpu_class_>::bytes());
        if (failed(status)) return status;
        admit_module = std::move(module);
        util::vram_kernel_symbol_t symbol;
        vram_kernel_symbol(symbol, "geospatial", "amd_admit", {"hip_admit_arguments", 1},
                           util::itanium_type<geospatial_vram_kit<gpu_class_>> {}, util::itanium_type<node_id_t> {});
        admit = admit_module.function(symbol.text);
        return admit ? util::status_code_t::success_k : util::status_code_t::device_k;
    }

    util::status_t reserve(reserve_capacity_t capacity) noexcept {
        return vram_amd_reserve(index, capacity.entries, geometry.connectivity, capacity.entries * sizeof(value_t));
    }

    /** Adopts @p grid on the host and copies its heights and pack to the index's device, whose
     *  kernels must be loaded; refuses a grid filled by a callback, which no device can call. */
    util::status_t adopt_terrain(us::geospatial::terrain_t const& grid) noexcept {
        if (grid.callback) return util::status_code_t::unsupported_k;
        if (util::status_t const adopted = host_terrain.adopt_terrain(grid); failed(adopted)) return adopted;
        if (!host_terrain.has_terrain()) return util::status_code_t::success_k;
        us::geospatial::terrain_t const& host_grid = host_terrain.grid;
        std::size_t const heights_bytes = (host_grid.rows - 1) * host_grid.heights_stride +
                                          host_grid.columns * sizeof(util::f32_t);
        std::size_t const pack_bytes = host_terrain.terrain_pack.size();
        util::hip_api_t const& api = gpu_drivers().hip;
        if (hip_set_device(api, device) != util::hip_success_k) return util::status_code_t::device_k;
        device_heights = hip_make_unique(util::hip_device_allocator<util::f32_t> {api},
                                         util::divide_round_up(heights_bytes, sizeof(util::f32_t)));
        device_terrain_pack = hip_make_unique(util::hip_device_allocator_t {api}, pack_bytes);
        if (!device_heights || !device_terrain_pack) return util::status_code_t::out_of_memory_k;
        if (api.copy(device_heights.get(), host_grid.heights, heights_bytes, util::hip_copy_default_k) !=
                util::hip_success_k ||
            api.copy(device_terrain_pack.get(), host_terrain.terrain_pack.data(), pack_bytes,
                     util::hip_copy_default_k) != util::hip_success_k)
            return util::status_code_t::device_k;
        return util::status_code_t::success_k;
    }

    /** Whether a terrain was adopted, which lines of sight need. */
    bool has_terrain() const noexcept { return host_terrain.has_terrain(); }

    /** Bytes the terrain holds: its pack on the host, and its heights and pack on the device. */
    std::size_t terrain_memory_usage() const noexcept {
        return host_terrain.terrain_memory_usage() + device_heights.get_deleter().count * sizeof(util::f32_t) +
               device_terrain_pack.get_deleter().count;
    }

    util::expected<traversal_stats_t> insert(usearch_keys_view_t keys, observations_view_t observations,
                                             insert_config_t config, executor_t& executor,
                                             progress_ticks_t& ticks) noexcept;

    /** Walks every query to candidates of the call's breadth, then keeps the first wanted entries
     *  of all of them that the relation and tolerance admit, on the device too. The queries encode
     *  into @p pages, the call arena's host pages, and the matches land in @p outputs there. A
     *  device walk takes no host predicate. */
    util::expected<traversal_stats_t> search(geospatial_queries_t query_batch, matches_outputs_t& outputs,
                                             search_config_t search,
                                             util::growing_arena<util::forkunion_allocator_t>& pages,
                                             executor_t& executor, progress_ticks_t& ticks) noexcept;

    /** Reports every observation the relation and tolerance admit, doubling the walks' breadth from
     *  the call's until each query's farthest candidate passes the radius the cone graph's spanner
     *  bound widens, every shard counting then writing its admitted candidates on the device,
     *  appended shard by shard into @p outputs on @p pages. An exact scan answers @c unsupported_k,
     *  and a device walk takes no host predicate. */
    util::expected<traversal_stats_t> within(geospatial_queries_t query_batch, within_outputs_t& outputs,
                                             search_config_t search, predicate_t const& predicate,
                                             util::growing_arena<util::forkunion_allocator_t>& pages,
                                             executor_t& executor, progress_ticks_t& ticks) noexcept;

    /** Writes the observations as the RAM variants write them: a lone live shard's monolith, or one
     *  per live shard beside the manifest the path names. */
    util::status_t save(std::string_view path, executor_t& executor, progress_ticks_t& ticks) noexcept {
        std::array<char, 24> connectivity_text;
        std::array<util::safegraphs_custom_field_t, 1> const fields {
            {{"connectivity", decimal_of(geometry.connectivity, connectivity_text)}}};
        util::save_config_t config;
        config.provenance = fields;
        return vram_amd_save(index, path, us::geospatial::earth_observation_codec_t {}, config, token_of(geometry),
                             executor, ticks);
    }

    /** Reads a checkpoint any residency wrote, at a path or in host memory, into the placed shards,
     *  one part per shard. */
    template <typename checkpoint_type_>
    util::status_t load(checkpoint_type_ checkpoint, executor_t& executor, progress_ticks_t& ticks) noexcept {
        if (util::status_t const loaded = index.load(checkpoint, us::geospatial::earth_observation_codec_t {}, executor,
                                                     util::load_config_t {},
                                                     static_cast<util::connectivity_t>(geometry.connectivity), ticks);
            failed(loaded))
            return loaded;
        // The observations went straight to the device, so their deviations come back once.
        util::growing_buffer<value_t, util::forkunion_allocator_t> stored {
            util::forkunion_allocator_t {util::no_memory_domain_k}};
        for (face_t const& shard : index.live_shards()) {
            if (failed(stored.resize_uninitialized(shard.size()))) return util::status_code_t::out_of_memory_k;
            if (stored.empty()) continue;
            if (hip_set_device(shard.api(), shard.device_specs().ordinal) != util::hip_success_k ||
                shard.api().copy(stored.data(), shard.storage().values, stored.size() * sizeof(value_t),
                                 util::hip_copy_default_k) != util::hip_success_k)
                return util::status_code_t::device_k;
            for (value_t const& value : stored)
                raise_to<fu::standard_atomic_ref>(largest_deviation_metres, util::u32_t {value.deviation_metres});
        }
        return util::status_code_t::success_k;
    }

    /** Empties the index, retiring every shard behind a fresh shard generation on the same devices;
     *  the largest deviation stays, as an insertion may have raised it since. */
    util::status_t clear() noexcept { return index.clear(); }

    /** Readies a reshard's targets for radius searches through @ref raise_target_deviations. */
    static void prepare_reshard(std::span<geospatial_vram_amd_variant* const> sources,
                                std::span<geospatial_vram_amd_variant* const> targets) noexcept {
        raise_target_deviations<fu::standard_atomic_ref>(sources, targets);
    }

    /** Sampling answers @c unsupported_k until the shards sample on their devices. */
    util::expected<util::sample_result_t> sample(basic_sample_inputs_t, basic_sample_outputs_t, util::sample_config_t,
                                                 executor_t&) noexcept {
        return {{}, util::status_code_t::unsupported_k};
    }

  private:

    /** The judging arguments every walk of @p query_batch shares on @p face: its storage, the
     *  relation and its tolerance, and the terrain lines of sight clear, if any. */
    us::geospatial::hip_admit_arguments<node_id_t> admitting_(face_t const& face,
                                                              geospatial_queries_t const& query_batch) const noexcept {
        us::geospatial::hip_admit_arguments<node_id_t> admitting;
        admitting.storage = face.storage();
        admitting.relation = static_cast<us::geospatial::relation_t>(query_batch.relation);
        admitting.radius_metres = query_batch.tolerance.metres;
        admitting.slack_milliseconds = query_batch.tolerance.seconds * 1000.0;
        if (device_heights) {
            us::geospatial::terrain_t const& host_grid = host_terrain.grid;
            admitting.terrain_heights = device_heights.get();
            admitting.terrain_pack = device_terrain_pack.get();
            admitting.north_latitude_degrees = host_grid.north_latitude_degrees;
            admitting.west_longitude_degrees = host_grid.west_longitude_degrees;
            admitting.row_step_degrees = host_grid.row_step_degrees;
            admitting.column_step_degrees = host_grid.column_step_degrees;
            admitting.drop_scale = (1.0 - us::geospatial::terrain_refraction_k) / (2.0 * NUMKONG_EARTH_MEAN_RADIUS);
        }
        return admitting;
    }

    /** The @p count observations encoded on @p pages as staged entries, standing those without an
     *  altitude on the terrain. */
    util::expected<util::tape_view<util::byte_t const>> encode_(
        usearch_geospatial_observation_t const* observations, std::size_t count,
        util::growing_arena<util::forkunion_allocator_t>& pages) const noexcept {
        value_t* const values = carve<value_t>(pages, count);
        std::size_t* const offsets = carve<std::size_t>(pages, count + 1);
        if (!values || !offsets) return {{}, util::status_code_t::out_of_memory_k};
        // An in-place grid never grows the sight's buffers, which serve filled grids alone.
        line_of_sight_buffers_t sight {thread_allocator_t {}};
        for (std::size_t offset = 0; offset != count; ++offset) {
            values[offset] = us::geospatial::to_earth_observation(
                geodetic_of(observations[offset]), host_terrain.ground_metres(observations[offset], sight));
            offsets[offset] = offset * sizeof(value_t);
        }
        offsets[count] = count * sizeof(value_t);
        return {{reinterpret_cast<util::byte_t const*>(values), {offsets, count + 1}}, util::status_code_t::success_k};
    }
};

template <gpu_class_t gpu_class_>
util::expected<traversal_stats_t> geospatial_vram_amd_variant<gpu_class_>::insert(usearch_keys_view_t keys,
                                                                                  observations_view_t observations,
                                                                                  insert_config_t config,
                                                                                  executor_t& executor,
                                                                                  progress_ticks_t& ticks) noexcept {
    std::size_t const count = observations.size();
    // The batch's own pages, since batches routed to disjoint shards may land at once.
    util::growing_arena<util::forkunion_allocator_t> staging {util::forkunion_allocator_t {util::no_memory_domain_k}};
    auto const [entries, encode_status] = encode_(observations.data(), count, staging);
    if (failed(encode_status)) return {{}, encode_status};
    value_t const* const values = reinterpret_cast<value_t const*>(entries.elements);
    for (std::size_t entry = 0; entry != count; ++entry)
        raise_to<fu::standard_atomic_ref>(largest_deviation_metres, util::u32_t {values[entry].deviation_metres});
    auto const [inserted, insert_status] = vram_amd_insert(index, keys, entries, geometry.connectivity,
                                                           config.expansion_factor, executor);
    if (failed(insert_status)) return {inserted, insert_status};
    [[maybe_unused]] util::continuation_t const heard = ticks(count, count);
    return {inserted, insert_status};
}

template <gpu_class_t gpu_class_>
util::expected<traversal_stats_t> geospatial_vram_amd_variant<gpu_class_>::search(
    geospatial_queries_t query_batch, matches_outputs_t& outputs, search_config_t search,
    util::growing_arena<util::forkunion_allocator_t>& pages, executor_t& executor, progress_ticks_t& ticks) noexcept {
    std::size_t const count = query_batch.observations.size(), wanted = outputs.wanted,
                      expansion = search.expansion_factor;
    if (!wanted) {
        for (std::size_t query = 0; query != count; ++query) outputs.counts[query] = 0;
        return {{}, util::status_code_t::success_k};
    }
    auto const [queries, encode_status] = encode_(query_batch.observations.data(), count, pages);
    if (failed(encode_status)) return {{}, encode_status};
    // Candidates fewer than the ranking they fill would short every query.
    std::size_t candidates_count = 0;
    typename face_t::search_config_t config {};

    // Past the walk's own scratch: the queries, the judged metres and counts, the candidates and
    // the judged IDs, each column its own aligned carve.
    std::size_t const judged = count * wanted;
    std::size_t listed_count = 0, judging_bytes = 0;
    auto const aligned = [](std::size_t bytes) noexcept {
        return util::round_up_to_multiple(bytes, util::default_alignment_k);
    };
    auto const take_candidates = [&](std::size_t candidates) noexcept {
        candidates_count = candidates, listed_count = count * candidates;
        config = {static_cast<util::u32_t>(candidates), static_cast<util::u32_t>(candidates), search.traversal};
        judging_bytes = aligned(count * sizeof(value_t)) + aligned(judged * sizeof(util::f64_t)) +
                        aligned(count * sizeof(util::u64_t)) + aligned(listed_count * sizeof(node_id_t)) +
                        aligned(listed_count * sizeof(distance_t)) + aligned(judged * sizeof(node_id_t));
    };
    take_candidates(
        util::max_of(expansion ? expansion : util::default_expansion_factor(geometry.connectivity), wanted));
    // Each shard judges its own candidates on its stream into the sharded index's outputs, which
    // merges them by distance.
    auto judge = [&](face_t& face, nk::matrix_span<node_id_t> host_ids, nk::matrix_span<util::f64_t> host_metres,
                     std::span<std::size_t> host_counts, typename face_t::traversal_context_t& context,
                     std::size_t) noexcept -> util::status_t {
        // The judging kernel and the terrain sit on one device, where every judged shard sits too.
        if (face.device_specs().ordinal != device) return util::status_code_t::unsupported_k;
        typename face_t::traversal_context_t::allocator_t const allocator = context.allocator();
        value_t* const device_queries = util::hip_arena_allocator<value_t>(allocator).allocate(count);
        util::f64_t* const matched_metres = util::hip_arena_allocator<util::f64_t>(allocator).allocate(judged);
        util::u64_t* const matched_counts = util::hip_arena_allocator<util::u64_t>(allocator).allocate(count);
        node_id_t* const candidate_ids = util::hip_arena_allocator<node_id_t>(allocator).allocate(listed_count);
        distance_t* const candidate_distances = util::hip_arena_allocator<distance_t>(allocator).allocate(listed_count);
        node_id_t* const matched_ids = util::hip_arena_allocator<node_id_t>(allocator).allocate(judged);
        if (!device_queries || !matched_metres || !matched_counts || !candidate_ids || !candidate_distances ||
            !matched_ids)
            return util::status_code_t::out_of_memory_k;
        us::geospatial::hip_admit_arguments<node_id_t> admitting = admitting_(face, query_batch);
        admitting.queries = device_queries;
        admitting.candidate_ids = candidate_ids;
        admitting.matched_ids = matched_ids;
        admitting.matched_metres = matched_metres;
        admitting.matched_counts = matched_counts;
        admitting.queries_count = static_cast<util::u32_t>(count);
        admitting.candidates_count = static_cast<util::u32_t>(candidates_count);
        admitting.wanted = static_cast<util::u32_t>(wanted);
        util::hip_api_t const& api = admit_module.api();
        if (failed(util::hip_vendor_t::copy(api, device_queries, queries.elements, count * sizeof(value_t),
                                            context.stream())))
            return util::status_code_t::device_k;
        if (util::status_t const searched = face.search(queries, {candidate_ids, {count, candidates_count}},
                                                        {candidate_distances, {count, candidates_count}}, config,
                                                        context)
                                                .status;
            failed(searched))
            return searched;
        util::u32_t const blocks = static_cast<util::u32_t>(
            util::min_of<std::size_t>(util::divide_round_up<std::size_t>(count, util::vram_warps_per_block_k),
                                      std::size_t {face.device_specs().multiprocessor_count} * 8));
        if (failed(hip_launch(api, admit, blocks, util::vram_warps_per_block_k * face.device_specs().warp_lanes, 0,
                              context.stream(), admitting)) ||
            failed(util::hip_vendor_t::copy(api, host_ids.data(), matched_ids, judged * sizeof(node_id_t),
                                            context.stream())) ||
            failed(util::hip_vendor_t::copy(api, host_metres.data(), matched_metres, judged * sizeof(util::f64_t),
                                            context.stream())) ||
            failed(util::hip_vendor_t::copy(api, host_counts.data(), matched_counts, count * sizeof(util::u64_t),
                                            context.stream())))
            return util::status_code_t::device_k;
        return context.wait();
    };
    // A scan judges the exact nearest candidates, so while the relation leaves a query short of its
    // matches and some node went unjudged, it judges twice as many.
    std::size_t const published = index.size();
    traversal_stats_t stats;
    while (true) {
        auto const [found, status] = index.search_every_shard(
            count, executor, judge,
            nk::matrix_span<util::uuid128_t> {reinterpret_cast<util::uuid128_t*>(outputs.keys), count, wanted},
            nk::matrix_span<util::f64_t> {outputs.scores, count, wanted},
            std::span<std::size_t> {outputs.counts, count}, queries, config, judging_bytes);
        if (failed(status)) return {{}, status};
        stats.computed_distances += found.computed_distances;
        stats.visited_members += found.visited_members;
        stats.restarts += found.restarts;
        std::size_t filled = 0;
        for (std::size_t query = 0; query != count; ++query) filled += outputs.counts[query] == wanted;
        if (search.traversal != util::traversal_t::scan_k || filled == count || candidates_count >= published) break;
        take_candidates(util::min_of(candidates_count * 2, published));
    }
    if (ticks(count, count) == util::continuation_t::cancel_k) return {stats, util::status_code_t::cancelled_k};
    return {stats, util::status_code_t::success_k};
}

template <gpu_class_t gpu_class_>
util::expected<traversal_stats_t> geospatial_vram_amd_variant<gpu_class_>::within(
    geospatial_queries_t query_batch, within_outputs_t& outputs, search_config_t search, predicate_t const&,
    util::growing_arena<util::forkunion_allocator_t>& pages, executor_t& executor, progress_ticks_t& ticks) noexcept {
    std::size_t const count = query_batch.observations.size(), shards = index.live_shards_count();
    if (search.traversal == util::traversal_t::scan_k) return {{}, util::status_code_t::unsupported_k};
    std::size_t* const offsets = carve<std::size_t>(pages, count + 1);
    if (!offsets) return {{}, util::status_code_t::out_of_memory_k};
    for (std::size_t query = 0; query != count + 1; ++query) offsets[query] = 0;
    outputs = {{nullptr, nullptr, offsets}, 0};
    if (!count || !shards) return {{}, util::status_code_t::success_k};
    auto const [queries, encode_status] = encode_(query_batch.observations.data(), count, pages);
    if (failed(encode_status)) return {{}, encode_status};
    // The squared chord each query's candidates must pass, the walk's reach as the RAM variants
    // take it, widened by the cone graph's spanner bound.
    util::f64_t* const covering_chords = carve<util::f64_t>(pages, count);
    if (!covering_chords) return {{}, util::status_code_t::out_of_memory_k};
    value_t const* const encoded = reinterpret_cast<value_t const*>(queries.elements);
    // The fan-out's own rankings stay one entry wide and empty, since every shard keeps its run.
    util::uuid128_t* const unused_keys = carve<util::uuid128_t>(pages, count);
    util::f64_t* const unused_scores = carve<util::f64_t>(pages, count);
    std::size_t* const unused_counts = carve<std::size_t>(pages, count);
    if (!unused_keys || !unused_scores || !unused_counts) return {{}, util::status_code_t::out_of_memory_k};
    auto const aligned = [](std::size_t bytes) noexcept {
        return util::round_up_to_multiple(bytes, util::default_alignment_k);
    };
    std::size_t published = index.size();
    std::size_t breadth = search.expansion_factor ? search.expansion_factor
                                                  : util::default_expansion_factor(geometry.connectivity);
    std::size_t listed_count = 0, walked = 0;
    util::u64_t* runs_offsets = nullptr;
    node_id_t* runs_ids = nullptr;
    util::f64_t* runs_metres = nullptr;
    face_t const** runs_faces = nullptr;
    traversal_stats_t stats;
    for (;; breadth = util::min_of(breadth * 2, published)) {
        typename face_t::search_config_t const config {static_cast<util::u32_t>(breadth),
                                                       static_cast<util::u32_t>(breadth)};
        // Each shard's run comes back whole: its offsets from zero, then the IDs and metres they
        // span, at most a breadth per query; the shard is remembered to resolve its IDs into keys.
        listed_count = count * breadth;
        walked = 0;
        runs_offsets = carve<util::u64_t>(pages, shards * (count + 1));
        runs_ids = carve<node_id_t>(pages, shards * listed_count);
        runs_metres = carve<util::f64_t>(pages, shards * listed_count);
        runs_faces = carve<face_t const*>(pages, shards);
        distance_t* const runs_distances = carve<distance_t>(pages, shards * listed_count);
        if (!runs_offsets || !runs_ids || !runs_metres || !runs_faces || !runs_distances)
            return {{}, util::status_code_t::out_of_memory_k};
        std::size_t const judging_bytes = aligned(count * sizeof(value_t)) + aligned(count * sizeof(util::u64_t)) +
                                          aligned((count + 1) * sizeof(util::u64_t)) +
                                          aligned(listed_count * sizeof(node_id_t)) +
                                          aligned(listed_count * sizeof(distance_t)) +
                                          aligned(listed_count * sizeof(node_id_t)) +
                                          aligned(listed_count * sizeof(util::f64_t));
        auto judge = [&](face_t& face, nk::matrix_span<node_id_t>, nk::matrix_span<util::f64_t>,
                         std::span<std::size_t> host_counts, typename face_t::traversal_context_t& context,
                         std::size_t) noexcept -> util::status_t {
            for (std::size_t& counted : host_counts) counted = 0;
            if (face.device_specs().ordinal != device) return util::status_code_t::unsupported_k;
            // A shard opened since the runs were sized has no run to fill.
            if (walked == shards) return util::status_code_t::contended_k;
            std::size_t const run = walked++;
            runs_faces[run] = &face;
            util::u64_t* const run_offsets = runs_offsets + run * (count + 1);
            typename face_t::traversal_context_t::allocator_t const allocator = context.allocator();
            value_t* const device_queries = util::hip_arena_allocator<value_t>(allocator).allocate(count);
            util::u64_t* const matched_counts = util::hip_arena_allocator<util::u64_t>(allocator).allocate(count);
            util::u64_t* const matched_offsets = util::hip_arena_allocator<util::u64_t>(allocator).allocate(count + 1);
            node_id_t* const candidate_ids = util::hip_arena_allocator<node_id_t>(allocator).allocate(listed_count);
            distance_t* const candidate_distances = util::hip_arena_allocator<distance_t>(allocator).allocate(
                listed_count);
            node_id_t* const matched_ids = util::hip_arena_allocator<node_id_t>(allocator).allocate(listed_count);
            util::f64_t* const matched_metres = util::hip_arena_allocator<util::f64_t>(allocator).allocate(
                listed_count);
            if (!device_queries || !matched_counts || !matched_offsets || !candidate_ids || !candidate_distances ||
                !matched_ids || !matched_metres)
                return util::status_code_t::out_of_memory_k;
            us::geospatial::hip_admit_arguments<node_id_t> admitting = admitting_(face, query_batch);
            admitting.queries = device_queries;
            admitting.candidate_ids = candidate_ids;
            admitting.queries_count = static_cast<util::u32_t>(count);
            admitting.candidates_count = static_cast<util::u32_t>(breadth);
            admitting.matched_ids = matched_ids;
            admitting.matched_metres = matched_metres;
            admitting.matched_counts = matched_counts;
            admitting.matched_offsets = matched_offsets;
            util::hip_api_t const& api = face.api();
            run_offsets[0] = 0;
            if (failed(util::hip_vendor_t::copy(api, device_queries, queries.elements, count * sizeof(value_t),
                                                context.stream())) ||
                failed(
                    util::hip_vendor_t::copy(api, matched_offsets, run_offsets, sizeof(util::u64_t), context.stream())))
                return util::status_code_t::device_k;
            if (util::status_t const searched = face.search(queries, {candidate_ids, {count, breadth}},
                                                            {candidate_distances, {count, breadth}}, config, context)
                                                    .status;
                failed(searched))
                return searched;
            if (util::status_t const counted = face.launch_within_count_(admitting, context); failed(counted))
                return counted;
            if (util::status_t const written = face.launch_within_write_(admitting, context); failed(written))
                return written;
            if (failed(util::hip_vendor_t::copy(api, run_offsets, matched_offsets, (count + 1) * sizeof(util::u64_t),
                                                context.stream())) ||
                failed(util::hip_vendor_t::copy(api, runs_distances + run * listed_count, candidate_distances,
                                                listed_count * sizeof(distance_t), context.stream())))
                return util::status_code_t::device_k;
            if (util::status_t const waited = context.wait(); failed(waited)) return waited;
            std::size_t const admitted = static_cast<std::size_t>(run_offsets[count]);
            if (failed(util::hip_vendor_t::copy(api, runs_ids + run * listed_count, matched_ids,
                                                admitted * sizeof(node_id_t), context.stream())) ||
                failed(util::hip_vendor_t::copy(api, runs_metres + run * listed_count, matched_metres,
                                                admitted * sizeof(util::f64_t), context.stream())))
                return util::status_code_t::device_k;
            return context.wait();
        };
        auto const [found, status] = index.search_every_shard(
            count, executor, judge, nk::matrix_span<util::uuid128_t> {unused_keys, count, 1},
            nk::matrix_span<util::f64_t> {unused_scores, count, 1}, std::span<std::size_t> {unused_counts, count},
            queries, config, judging_bytes);
        if (failed(status)) return {{}, status};
        stats.computed_distances += found.computed_distances;
        stats.visited_members += found.visited_members;
        stats.restarts += found.restarts;
        // Both read past the search's snapshot, so they cover every entry the walks saw.
        published = index.size();
        util::f64_t const largest_deviation =
            fu::standard_atomic_ref<util::u32_t>(largest_deviation_metres).load(std::memory_order_relaxed);
        for (std::size_t query = 0; query != count; ++query) {
            util::f64_t const query_deviation = encoded[query].deviation_metres;
            util::f64_t const deviations = std::sqrt(query_deviation * query_deviation +
                                                     largest_deviation * largest_deviation);
            util::f64_t const reach = std::ceil((query_batch.tolerance.metres + 3 * deviations) *
                                                us::geospatial::centimetres_per_metre_k);
            util::f64_t const widened = reach * (1.0 + 2.0 * us::geospatial::cone_graph_stretch_k);
            covering_chords[query] = widened * widened;
        }
        // A candidate past the walk's end ranks infinitely far, as nothing else can be reached.
        bool covered = true;
        for (std::size_t run = 0; run != walked; ++run)
            for (std::size_t query = 0; query != count; ++query)
                covered = covered &&
                          static_cast<util::f64_t>(runs_distances[run * listed_count + query * breadth + breadth - 1]) >
                              covering_chords[query];
        if (covered || breadth >= published) break;
    }

    // Each query's matches append shard by shard, as the RAM variants append each shard's ball.
    for (std::size_t run = 0; run != walked; ++run)
        for (std::size_t query = 0; query != count; ++query)
            offsets[query + 1] += static_cast<std::size_t>(runs_offsets[run * (count + 1) + query + 1] -
                                                           runs_offsets[run * (count + 1) + query]);
    for (std::size_t query = 0; query != count; ++query) offsets[query + 1] += offsets[query];
    std::size_t const total = offsets[count];
    usearch_key_t* const keys = carve<usearch_key_t>(pages, total);
    usearch_distance_t* const scores = carve<usearch_distance_t>(pages, total);
    if (total && (!keys || !scores)) return {{}, util::status_code_t::out_of_memory_k};
    for (std::size_t query = 0, slot = 0; query != count; ++query)
        for (std::size_t run = 0; run != walked; ++run) {
            util::u64_t const* const run_offsets = runs_offsets + run * (count + 1);
            for (util::u64_t match = run_offsets[query]; match != run_offsets[query + 1]; ++match, ++slot) {
                std::size_t const position = run * listed_count + static_cast<std::size_t>(match);
                keys[slot] = std::bit_cast<usearch_key_t>(runs_faces[run]->key_of(runs_ids[position]).value);
                scores[slot] = runs_metres[position];
            }
        }
    outputs = {{keys, scores, offsets}, total};
    if (ticks(count, count) == util::continuation_t::cancel_k) return {stats, util::status_code_t::cancelled_k};
    return {stats, util::status_code_t::success_k};
}

#endif

#pragma endregion Geospatial Variants

#pragma region Geospatial Bodies

/** The geospatial variants each class unit compiles: one per CPU class on the host and on storage,
 *  and one on NVIDIA. */
template <auto class_>
struct geospatial_variants_of<vendored_residency_t::ram_k, class_> {
    using type = type_list<geospatial_ram_variant<class_>>;
};
template <auto class_>
struct geospatial_variants_of<vendored_residency_t::nvme_k, class_> {
    using type = type_list<geospatial_nvme_variant<class_>>;
};
#if USEARCH_ARCH_CUDA_ && USEARCH_TARGET_MONOVERSIONED
template <auto class_>
struct geospatial_variants_of<vendored_residency_t::vram_nvidia_k, class_> {
    using type = type_list<geospatial_vram_nvidia_variant<class_>>;
};
#elif USEARCH_ARCH_CUDA_
template <>
struct geospatial_variants_of<vendored_residency_t::vram_nvidia_k, gpu_class_t::nvidia_ampere_k> {
    using type = type_list<geospatial_vram_nvidia_variant<gpu_class_t::nvidia_ampere_k>>;
};
#endif
#if USEARCH_ARCH_ROCM_
template <auto class_>
struct geospatial_variants_of<vendored_residency_t::vram_amd_k, class_> {
    using type = type_list<geospatial_vram_amd_variant<class_>>;
};
#endif

/** The C form of an engine observation, field by field. */
inline usearch_geospatial_observation_t observation_of(
    us::geospatial::geodetic_observation_t const& observation) noexcept {
    return {observation.latitude_degrees,
            observation.longitude_degrees,
            observation.altitude_metres,
            observation.accuracy_metres,
            observation.heading_degrees,
            observation.pitch_degrees,
            observation.heading_accuracy_degrees,
            observation.field_of_view_degrees,
            observation.range_metres,
            observation.begin_seconds,
            observation.end_seconds};
}

/** The engine's form of a C terrain; a path is refused before it gets here. */
inline us::geospatial::terrain_t terrain_of(usearch_geospatial_terrain_t const& terrain) noexcept {
    return {terrain.rows,
            terrain.columns,
            terrain.north_latitude_degrees,
            terrain.west_longitude_degrees,
            terrain.row_step_degrees,
            terrain.column_step_degrees,
            terrain.heights,
            terrain.heights_stride,
            terrain.callback,
            terrain.state};
}

/** Whether @p variant serves @p relation, which the traits already know: lines of sight need its
 *  terrain, so @c visible without one answers @c unsupported_k. */
template <typename variant_type_>
util::status_t serves_relation(variant_type_ const& variant, usearch_geospatial_relation_t relation) noexcept {
    if (relation != usearch_geospatial_relation_visible_k || variant.has_terrain())
        return util::status_code_t::success_k;
    return util::status_code_t::unsupported_k;
}

/** What the geospatial verbs do to one variant: adopt its terrain, describe it, walk a radius, and
 *  land its observations. */
template <>
struct variant_bodies<geospatial_traits_t> {
    using geometry_t = geospatial_geometry_t;
    using geometry_extras_t = geospatial_traits_t::geometry_extras_t;

    /** What a view keeps of an observation it read: the stored form, decoded as it reaches the
     *  view. */
    using kept_t = us::geospatial::earth_observation_t;

    /** Whether @p source enters @p variant: the same connectivity, since every observation is
     *  scored alike. */
    template <typename variant_type_, typename source_type_>
    static bool matches(variant_type_ const& variant, source_type_ const& source) noexcept {
        return variant.geometry.connectivity == source.geometry.connectivity;
    }

    /** The connectivity @p geometry freezes, a zero taking the cone winners and long links of the
     *  default. */
    static std::size_t connectivity_of(geometry_t const& geometry) noexcept {
        return geometry.connectivity ? geometry.connectivity : us::geospatial::surface_keep_octants_t {}.connectivity;
    }

    /** The widest degree a GPU variant rounds up to a power of two its 32-bit neighbor rows hold. */
    static constexpr std::size_t gpu_rounded_connectivity_max_k = std::size_t {1} << 31;

    /** Takes @p geometry into the CPU @p variant, which adopts @p terrain. */
    template <typename variant_type_>
    static util::status_t adopt(variant_type_& variant, geometry_t const& geometry,
                                geometry_extras_t const& terrain) noexcept {
        variant.geometry.connectivity = connectivity_of(geometry);
        return variant.adopt_terrain(terrain_of(terrain));
    }

#if USEARCH_ARCH_CUDA_

    /** Takes @p geometry into the GPU @p variant, its connectivity rounded up to the power of two a
     *  GPU neighbor row takes, loads its judging kernel, and copies the terrain to its device. */
    template <gpu_class_t gpu_class_>
    static util::status_t adopt(geospatial_vram_nvidia_variant<gpu_class_>& variant, geometry_t const& geometry,
                                geometry_extras_t const& terrain) noexcept {
        if (connectivity_of(geometry) > gpu_rounded_connectivity_max_k)
            return util::status_t {util::status_code_t::overflow_k, "The GPU neighbor row passes 32 bits"};
        variant.geometry.connectivity = std::bit_ceil(connectivity_of(geometry));
        if (util::status_t const loaded = variant.load_admit(); failed(loaded)) return loaded;
        return variant.adopt_terrain(terrain_of(terrain));
    }
#endif
#if USEARCH_ARCH_ROCM_

    /** Takes @p geometry into the AMD GPU @p variant, as the NVIDIA one above. */
    template <gpu_class_t gpu_class_>
    static util::status_t adopt(geospatial_vram_amd_variant<gpu_class_>& variant, geometry_t const& geometry,
                                geometry_extras_t const& terrain) noexcept {
        if (connectivity_of(geometry) > gpu_rounded_connectivity_max_k)
            return util::status_t {util::status_code_t::overflow_k, "The GPU neighbor row passes 32 bits"};
        variant.geometry.connectivity = std::bit_ceil(connectivity_of(geometry));
        if (util::status_t const loaded = variant.load_admit(); failed(loaded)) return loaded;
        return variant.adopt_terrain(terrain_of(terrain));
    }
#endif

    template <typename variant_type_>
    static void describe(variant_type_ const& variant, usearch_geospatial_index_description_t& description) noexcept {
        description.metadata = geospatial_traits_t::metadata_of(variant.geometry);
        description.memory_usage += variant.terrain_memory_usage();
    }

    template <typename variant_type_>
    static util::status_t serves_search(variant_type_ const& variant, geospatial_queries_t const& queries) noexcept {
        return serves_relation(variant, queries.relation);
    }

    static util::status_t keep(nvme_executor_t&, std::size_t, kept_t const& stored, kept_t& kept) noexcept {
        kept = stored;
        return util::status_code_t::success_k;
    }

    /** A device's stored observation, decoded by the codec its checkpoints write. */
    template <typename variant_type_>
    static util::status_t keep_stored(variant_type_ const&, util::bytes_view_t stored, kept_t& kept) noexcept {
        return us::geospatial::earth_observation_codec_t {}.load(stored, kept);
    }

    /** Whether @p variant walks the radius @p queries ask: a relation it serves, and no host
     *  predicate on a device. */
    template <typename variant_type_>
    static util::status_t serves_within(variant_type_ const& variant, geospatial_queries_t const& queries,
                                        predicate_t const& predicate) noexcept {
        if (!std::holds_alternative<no_predicate_t>(predicate) && arena_residency_of(variant) != ram_residency_k)
            return util::status_code_t::unsupported_k;
        return serves_relation(variant, queries.relation);
    }

    /** Writes @p count observations, the @c i th as @p value_at hands it, in @p memory. */
    template <typename variant_type_, typename value_at_type_>
    static util::status_t write_values(variant_type_ const&, std::size_t count, value_at_type_&& value_at,
                                       util::growing_arena<util::forkunion_allocator_t>& memory,
                                       usearch_geospatial_observation_t const** outputs) noexcept {
        usearch_geospatial_observation_t* const observations = carve<usearch_geospatial_observation_t>(memory, count);
        if (count && !observations) return util::status_code_t::out_of_memory_k;
        for (std::size_t entry = 0; entry != count; ++entry)
            observations[entry] = observation_of(us::geospatial::to_geodetic_observation(value_at(entry)));
        *outputs = observations;
        return util::status_code_t::success_k;
    }
};

#pragma endregion Geospatial Bodies
