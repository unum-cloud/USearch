/**
 *  @file include/usearch/shapes/vram_apple_index.hpp
 *  @author Ash Vardanian
 *  @date November 16, 2026
 *  @brief Similarity Search over 3D point clouds on Apple GPUs: the basic Apple graph under the
 *      kits of @c vram_apple_metric.metal, over f16 packs.
 *
 *  Plain C++ for a unit building with Metal, as every Apple face: the kit is MSL the graph compiles
 *  at its first @c reserve from NumKong's Metal shapes source and the kit, so the host members
 *  reading it live here. Each walk family's kits compile into a library of their own, Chamfer's
 *  serving Hausdorff too and superposition's one per distance scale, so an index compiles only its
 *  family's walks. Shapes are NumKong packs end to end, as @c nk::shapes_pack lays them out, in the
 *  caller's tape and in the index; a load packs its saved clouds on the host, straight into the
 *  unified tape. f16 packs score in f32 math; NumKong ships no f32 Metal body meeting CUDA's f32
 *  guarantee, so a face over f32 clouds refuses its first @c reserve with @c unsupported_k.
 */
#pragma once

#include <cstddef> // `std::size_t` - counts & byte offsets

#include <limits>      // `std::numeric_limits` - a scratch size past 64 bits saturates
#include <span>        // `std::span` - a batch's offsets and a reshard's sources and targets
#include <type_traits> // `std::is_same_v` - the one scalar Apple GPUs score

#include <numkong/capabilities.h> // `nk_kernel_chamfers_packed_k` & kin - the metric the kit scores under
#include <numkong/types.hpp>      // `nk::a_shapes_dtype` - the scalars a kit stores
#include <numkong/shapes/metal.h> // `nk_shapes_source_metal_` - every family's kernels & scratch bytes

#include "usearch/utilities/types.hpp"            // `status_t`, `expected`, `score_role_t` - what every verb answers
#include "usearch/shapes/ram_metric.hpp"          // `shapes_ladder` - the serial kit packing a load's clouds
#include "usearch/shapes/ram_index.hpp"           // `codec` - a pack's cloud in and out
#include "usearch/shapes/vram_apple_metric.metal" // `metal_superposition_scratch_bytes` - the sizes alone, on a host
#include "usearch/basic/vram_apple_index.hpp"     // `vram_apple_graph` - the graph under the values

namespace unum::usearch::shapes {
using namespace unum::usearch::utilities;

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif

/** The shapes kit, spliced after NumKong's shapes source. */
inline constexpr char metal_shapes_metric_source_k[] = {
#embed "vram_apple_metric.metal" suffix(, 0)
};

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#pragma region Face

/** The MSL kit walking by @p family , as the prelude names it, at the distance scale @p scale for
 *  superposition. */
constexpr char const* metal_shapes_kit_name(u32_t family, superposition_scale_t<f32_t> scale = nullptr) noexcept {
    return family == nk_kernel_wassersteinprocrustes_packed_k ? "shapes::metal_f16_wasserstein_procrustes_kit_t"
           : family == nk_kernel_gromovwassersteins_packed_k  ? "shapes::metal_f16_gromov_wasserstein_kit_t"
           : family == nk_kernel_warpingprocrustes_packed_k   ? "shapes::metal_f16_warping_procrustes_kit_t"
           : family != nk_kernel_superposition_k              ? "shapes::metal_f16_chamfer_kit_t"
           : scale == &rna_superposition_scale<f32_t>         ? "shapes::metal_f16_rna_superposition_kit_t"
                                                              : "shapes::metal_f16_protein_superposition_kit_t";
}

/** Bytes a simdgroup keeps to itself scoring f16 packs of @p bytes at most under the walk family
 *  @p family , a multiple of 16: its state for as many points as the pack's axes hold, none for
 *  Chamfer and Hausdorff. */
inline std::size_t metal_shapes_scratch_bytes(std::size_t bytes, u32_t family) noexcept {
    constexpr std::size_t saturated_k = (std::numeric_limits<std::size_t>::max)();
    std::size_t const points = bytes / (3 * sizeof(nk_f16_t));
    // Past these counts a state passes 32 bits, which the fit checks refuse, before it can wrap 64.
    if (family == nk_kernel_wassersteinprocrustes_packed_k && points > (std::numeric_limits<u32_t>::max)())
        return saturated_k;
    if (family == nk_kernel_gromovwassersteins_packed_k && points > (std::numeric_limits<u16_t>::max)())
        return saturated_k;
    std::size_t const state = family == nk_kernel_wassersteinprocrustes_packed_k
                                  ? nk_wassersteinprocrustes_simdgroup_scratch_bytes_f16_metal_(points)
                              : family == nk_kernel_gromovwassersteins_packed_k
                                  ? nk_gromovwassersteins_simdgroup_scratch_bytes_f16_metal_(points)
                              : family == nk_kernel_warpingprocrustes_packed_k
                                  ? nk_warpingprocrustes_simdgroup_scratch_bytes_f16_metal_(points)
                              : family == nk_kernel_superposition_k
                                  ? std::size_t {metal_superposition_scratch_bytes(points)}
                                  : 0;
    return state > saturated_k - 15 ? saturated_k : round_up_to_multiple<std::size_t>(state, 16);
}

/** The kit hooks a shapes graph on Apple GPUs reads: the walk family walking by the kernel kind
 *  @p family_ between packs of @p scalar_ clouds, at the distance scale @p scale_ names for
 *  superposition, over node IDs of @p node_id_type_. Only f16 packs score; the face refuses others
 *  before any of these runs. */
template <nk::a_shapes_dtype scalar_, typename node_id_type_, u32_t family_,
          superposition_scale_t<f32_t> scale_ = nullptr>
struct vram_apple_kits {
    static_assert(scale_ == nullptr
                      ? family_ != nk_kernel_superposition_k
                      : family_ == nk_kernel_superposition_k && (scale_ == &protein_superposition_scale<f32_t> ||
                                                                 scale_ == &rna_superposition_scale<f32_t>),
                  "the Metal superposition kits score at TM-score's or US-align's scale alone");

    using distance_t = f32_t;

    /** Rungs of the kit's canonical kernels: one, walking by its family's kernel kind and serving
     *  every cloud, which its builders compile on too. */
    inline static constexpr std::size_t canonical_rungs_count_k = 1;
    inline static constexpr std::size_t build_rungs_count_k = canonical_rungs_count_k;

    /** Simdgroups of a threadgroup of one walker: a transport's take one per sign flip, as a wider
     *  threadgroup would idle in its rounds, Chamfer's as many as an entry has lanes, and a family
     *  scoring a pair on one simdgroup in its own scratch the fewest, as each carves its own. */
    inline static constexpr u32_t block_warps_k = family_ == nk_kernel_chamfers_packed_k ? metal_simdgroup_width_k
                                                  : family_ == nk_kernel_wassersteinprocrustes_packed_k ||
                                                          family_ == nk_kernel_gromovwassersteins_packed_k
                                                      ? 8
                                                      : metal_simdgroups_k;

    /** Whether the kits' family walks by @p kernel , which admits the metric naming it. */
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept { return shapes_family_of(kernel) == family_; }

    inline static constexpr char const* metal_kit_name_k = metal_shapes_kit_name(family_, scale_);
    inline static constexpr char const* metal_sources_k[] = {nk_shapes_source_metal_, metal_shapes_metric_source_k};

  private:
    template <typename, typename, typename, typename>
    friend struct basic::vram_apple_graph;
    template <nk::a_shapes_dtype, typename, u32_t, superposition_scale_t<f32_t>>
    friend struct vram_apple_index;

    /** The serial kit a pack's cloud goes in and out through. */
    using pack_kit_t = typename shapes_ladder<scalar_, nk_cap_serial_k>::kit_t;

    /** The one rung serves every cloud under a kernel the family walks by, and every chain up to the
     *  widest under superposition, for either role; none serves another kernel or a longer chain. */
    std::size_t rung_serving_(score_role_t, std::size_t longest) const noexcept {
        if (!walks(kernel_)) return canonical_rungs_count_k;
        if constexpr (scale_ == nullptr) return 0;
        else {
            nk_workspace_t widest {};
            bool const fits = pack_kit_t::pack_size(metal_superposition_widest_points_k, &widest) == nk_success_k &&
                              longest <= widest.device.fastest_bytes;
            return fits ? 0 : canonical_rungs_count_k;
        }
    }

    /** A simdgroup scores a shape for either role, its lanes splitting the outer cloud's points. */
    static u32_t lanes_per_entry_(score_role_t, std::size_t) noexcept { return metal_simdgroup_width_k; }

    /** A query is its own pack where it lies, so it prepares into no span for either role. */
    static std::size_t span_bytes_(score_role_t, byte_t const*, std::size_t) noexcept { return 0; }

    /** Bytes each simdgroup keeps to itself, scoring packs of @p longest bytes at most against
     *  stored ones of @p stored bytes at most, a multiple of 16. */
    static std::size_t canonical_scratch_bytes_(score_role_t, std::size_t longest, std::size_t stored) noexcept {
        return metal_shapes_scratch_bytes(max_of(longest, stored), family_);
    }

    /** Bytes the @p stored pack saves into: its cloud unpacked, @b [points,3] scalars, as the RAM
     *  codec saves a cloud. */
    static expected<std::size_t> saved_bytes_(bytes_view_t stored) noexcept {
        nk_size_t points = 0;
        if (status_t const read = status_of(
                pack_kit_t::packed_shape(stored.data(), &points, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
            failed(read))
            return {0, read};
        return {points * 3 * sizeof(typename scalar_::raw_t), status_code_t::success_k};
    }

    /**
     *  @brief Unpacks the @p stored pack into @p saved.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p saved bytes hold other than the pack's points.
     */
    static status_t save_value_(bytes_view_t stored, bytes_span_t saved) noexcept {
        return codec<pack_kit_t>::save_pack(stored, saved);
    }

    /** Bytes a cloud of @p saved bytes stores into once packed; @c malformed_k unless it holds
     *  whole points. */
    static expected<std::size_t> stored_bytes_(std::size_t saved) noexcept {
        constexpr std::size_t point_bytes_k = 3 * sizeof(typename scalar_::raw_t);
        if (saved % point_bytes_k) return {0, status_code_t::malformed_k};
        nk_workspace_t pack {};
        if (status_t const sized = status_of(pack_kit_t::pack_size(saved / point_bytes_k, &pack)); failed(sized))
            return {0, sized};
        return {pack.device.fastest_bytes, status_code_t::success_k};
    }

    /** Packs a step's clouds on the host, straight into their planned starts in the unified tape:
     *  the one kit whose stored bytes differ from the saved ones; spans take nothing. */
    status_t queue_load_values_(basic::metal_load_step<node_id_type_> const& step) const noexcept {
        constexpr std::size_t scalar_bytes_k = sizeof(typename scalar_::raw_t);
        u64_t const first_saved = step.saved_offsets[0], first_stored = step.stored_offsets[0];
        for (std::size_t node = 0; node != step.arguments.count; ++node) {
            bytes_view_t const pose {step.saved.data() + (step.saved_offsets[node] - first_saved) * scalar_bytes_k,
                                     (step.saved_offsets[node + 1] - step.saved_offsets[node]) * scalar_bytes_k};
            bytes_span_t const pack {step.stored + (step.stored_offsets[node] - first_stored),
                                     step.stored_offsets[node + 1] - step.stored_offsets[node]};
            if (status_t const packed = codec<pack_kit_t>::load_pack(pose, pack); failed(packed)) return packed;
        }
        return status_code_t::success_k;
    }

    /** The kit reads no parameters, so none upload. */
    static status_t upload_parameters_(metal_context_t&) noexcept { return status_code_t::success_k; }

    /** The kit reads no parameters; the graph binds the tape in their slot. */
    metal_buffer_t const& parameters_() const noexcept { return none_; }
    metal_buffer_t none_;

    /** The kernel kind the face scores under, which the family must walk by. */
    nk_kernel_kind_t kernel_ = nk_kernel_unknown_k;
};

/** Similarity Search over 3D point clouds of @p scalar_ on Apple GPUs, under the kernel kind it is
 *  built with, walking by the kits of the family @p family_ names, at the distance scale @p scale_
 *  names for superposition: a threadgroup walks each query, a simdgroup scoring each candidate or
 *  the threadgroup's simdgroups one together. Node IDs are @p node_id_type_. It owns a
 *  @c basic::vram_apple_graph over its kits and forwards its verbs, types and constants, which that
 *  graph documents. */
template <nk::a_shapes_dtype scalar_, typename node_id_type_, u32_t family_,
          superposition_scale_t<f32_t> scale_ = nullptr>
struct vram_apple_index {
    /* Components */
    using kits_t = vram_apple_kits<scalar_, node_id_type_, family_, scale_>;
    using graph_t = basic::vram_apple_graph<node_id_type_, kits_t>;
    using traversal_context_t = typename graph_t::traversal_context_t;

    /* IDs and Keys */
    using node_id_t = typename graph_t::node_id_t;
    using key_t = typename graph_t::key_t;
    using keyed_t = typename graph_t::keyed_t;
    using distance_t = typename graph_t::distance_t;
    using candidates_count_t = typename graph_t::candidates_count_t;

    /* Configs and Results */
    using reserve_capacity_t = typename graph_t::reserve_capacity_t;
    using insert_config_t = typename graph_t::insert_config_t;
    using insert_result_t = typename graph_t::insert_result_t;
    using insert_plan_t = typename graph_t::insert_plan_t;
    using search_config_t = typename graph_t::search_config_t;
    using search_result_t = typename graph_t::search_result_t;
    using refine_config_t = typename graph_t::refine_config_t;
    using reshard_config_t = typename graph_t::reshard_config_t;
    using refine_report_t = typename graph_t::refine_report_t;
    using reachability_t = typename graph_t::reachability_t;

    /* Plans */
    using refine_plan_t = typename graph_t::refine_plan_t;
    using reshard_plan_t = typename graph_t::reshard_plan_t;
    using save_plan_t = typename graph_t::save_plan_t;
    using load_plan_t = typename graph_t::load_plan_t;

    inline static constexpr std::size_t max_node_count_k = graph_t::max_node_count_k;
    inline static constexpr synchronization_t synchronization_ceiling_k = graph_t::synchronization_ceiling_k;

    /** Pins the index to the allocator's device, scoring under @p kernel, which the family walks
     *  by: @c nk_kernel_chamfers_packed_k or @c nk_kernel_hausdorffs_packed_k for Chamfer's, else
     *  @c nk_kernel_wassersteinprocrustes_packed_k, @c nk_kernel_gromovwassersteins_packed_k or
     *  @c nk_kernel_warpingprocrustes_packed_k, or @c nk_kernel_superposition_k under a scale. */
    explicit vram_apple_index(nk_kernel_kind_t kernel, metal_unified_allocator_t const& allocator = {}) noexcept
        : graph_(kernel, allocator) {
        graph_.kits().kernel_ = kernel;
    }

    /**
     *  @brief Reserves the graph, refusing clouds of any scalar but f16.
     *
     *  @par Statuses:
     *  - @c unsupported_k The clouds are f32, which no Metal body scores to CUDA's f32 guarantee.
     */
    expected<std::size_t> reserve(reserve_capacity_t config) noexcept {
        if constexpr (!std::is_same_v<scalar_, nk::f16_t>) return {0, status_code_t::unsupported_k};
        else return graph_.reserve(config);
    }

    std::size_t size() const noexcept { return graph_.size(); }
    status_t status() const noexcept { return graph_.status(); }
    std::size_t connectivity() const noexcept { return graph_.connectivity(); }
    std::size_t capacity() const noexcept { return graph_.capacity(); }
    std::size_t bytes_capacity() const noexcept { return graph_.bytes_capacity(); }
    std::size_t memory_usage() const noexcept { return graph_.memory_usage(); }
    metal_device_specs_t const& device_specs() const noexcept { return graph_.device_specs(); }
    metal_context_t* context() const noexcept { return graph_.context(); }
    nk_kernel_kind_t kernel() const noexcept { return graph_.kernel(); }
    basic::metal_ragged_storage<node_id_t> storage() const noexcept { return graph_.storage(); }

    /** The scratch a call of these arguments needs ahead of time: none, as a Metal context grows
     *  its own buffers; spelled for every verb the NVIDIA faces size. */
    template <typename... usage_types_>
    std::size_t traversal_memory_usage(usage_types_ const&... usage) const noexcept {
        return graph_.traversal_memory_usage(usage...);
    }

    expected<insert_plan_t> plan_insert(std::size_t entries) noexcept { return graph_.plan_insert(entries); }
    expected<insert_result_t> insert(std::span<key_t const> keys, tape_view<byte_t const> tape,
                                     traversal_context_t& context, insert_config_t config = {}) noexcept {
        return graph_.insert(keys, tape, context, config);
    }
    expected<search_result_t> search(tape_view<byte_t const> queries, nk::matrix_span<node_id_t> result_ids,
                                     nk::matrix_span<distance_t> result_distances, search_config_t config,
                                     traversal_context_t& context) noexcept {
        return graph_.search(queries, result_ids, result_distances, config, context);
    }

    expected<refine_plan_t> plan_refine(refine_config_t config, traversal_context_t& context) noexcept {
        return graph_.plan_refine(config, context);
    }
    expected<refine_report_t> refine(refine_config_t config, traversal_context_t& context) noexcept {
        return graph_.refine(config, context);
    }
    expected<reshard_plan_t> plan_reshard(std::span<vram_apple_index* const> sources,
                                          std::span<vram_apple_index* const> targets, reshard_config_t config,
                                          traversal_context_t& context) noexcept {
        return graph_.plan_reshard(sources, targets, &vram_apple_index::graph_, config, context);
    }
    expected<refine_report_t> reshard(std::span<vram_apple_index* const> sources,
                                      std::span<vram_apple_index* const> targets, reshard_config_t config,
                                      traversal_context_t& context) noexcept {
        return graph_.reshard(sources, targets, &vram_apple_index::graph_, config, context);
    }
    expected<reachability_t> health(traversal_context_t& context) noexcept { return graph_.health(context); }

    expected<basic::columns_extents_t> columns_extents(traversal_context_t& context) noexcept {
        return graph_.columns_extents(context);
    }
    expected<save_plan_t> plan_save(basic::columns<key_t, node_id_t, byte_t, u64_t> columns,
                                    traversal_context_t& context) noexcept {
        return graph_.plan_save(columns, context);
    }
    status_t save(basic::columns<key_t, node_id_t, byte_t, u64_t> columns, traversal_context_t& context) noexcept {
        return graph_.save(columns, context);
    }
    expected<load_plan_t> plan_load(safegraphs_saved_columns<node_id_t> const& saved,
                                    traversal_context_t& context) noexcept {
        return graph_.plan_load(saved, context);
    }
    status_t load(safegraphs_saved_columns<node_id_t> const& saved, traversal_context_t& context) noexcept {
        return graph_.load(saved, context);
    }

    keyed_t const& keys() const noexcept { return graph_.keys(); }
    expected<key_t> key_of(node_id_t node) const noexcept { return graph_.key_of(node); }
    template <typename callback_type_>
    void find_each(key_t const& key, callback_type_&& callback) const noexcept {
        graph_.find_each(key, callback);
    }
    status_t neighbors(node_id_t first, std::span<node_id_t> rows) const noexcept {
        return graph_.neighbors(first, rows);
    }
    std::size_t count(key_t const& key) const noexcept { return graph_.count(key); }
    bool contains(key_t const& key) const noexcept { return graph_.contains(key); }

    /** Copies the values of the @p listed nodes back to back into @p outputs, their offsets into
     *  @p output_offsets from the base its first holds, on the host over unified memory. */
    status_t gather_tape_(std::span<node_id_t const> listed, byte_t* outputs,
                          std::span<u64_t> output_offsets) const noexcept {
        return graph_.gather_tape_(listed, outputs, output_offsets);
    }

  private:

    /** A sharded index's shard table measures, closes and reopens the graph's claims. */
    template <typename, template <typename> class atomic_ref_template_, typename, typename>
    friend struct util::shard_set;

    /** A sharded index walks the graph below its snapshot and publishes its batches inside one
     *  commit. */
    template <typename index_type_, typename, typename, typename, typename>
        requires std::same_as<typename index_type_::node_id_t, u32_t>
    friend struct basic::vram_apple_indexes;

    std::size_t claimed_() const noexcept { return graph_.claimed_(); }
    status_t close_() noexcept { return graph_.close_(); }
    void reopen_() noexcept { graph_.reopen_(); }
    void retire_() noexcept { graph_.retire_(); }

    graph_t graph_;
};

#pragma endregion Face

} // namespace unum::usearch::shapes
