/**
 *  @file include/usearch/shapes/vram_amd_metric.hip
 *  @author Ash Vardanian
 *  @date November 16, 2026
 *  @brief Device kits for the shapes VRAM indexes on AMD GPUs, the GPU twin of @c ram_metric.hpp,
 *      their ladder, the kernels, and the members of @c vram_amd_index.hpp reading them.
 *
 *  A kit binds the shapes distances over one scalar's packs to one AMD generation, named like the
 *  dense kits: @c cdna3 kits run on the 64-lane wavefronts of gfx942 and gfx950, @c cdna5 kits on
 *  the 32-lane wavefronts of gfx1250 and gfx1251. The ROCm SIMT bodies score two packs in place,
 *  f16 packs in f32 math and f32 packs in f64 math as the CPU and NVIDIA kits do, and stop once a
 *  candidate lies past the walk's radius. One rung of the kit covers Chamfer and Hausdorff, picked
 *  at run time by the kernel kind the view names, as dense quads kits pick their metric.
 *
 *  Wasserstein-Procrustes and Gromov-Wasserstein walk on a rung each, in a code object of their
 *  own, so neither walk carries the other's frame. They score exactly at any radius through
 *  NumKong's walker entries, which solve a pair's eight sign flips in a team's own scratch, and out
 *  of line, so a unit compiles each once. When a round holds too few candidates to keep a block's
 *  teams busy, the teams split each candidate's flips and meet through records the block shares.
 *
 *  A stored shape is its pack byte for byte, and a walk prepares one by copying it into its span,
 *  where the bodies read the same pack as in the tape. A team of 32 lanes scores one candidate, its
 *  lanes splitting the outer cloud's points: a whole CDNA5 wavefront, or either half of a CDNA3
 *  one, whose shuffles under 32 lanes stay within the half, which lets one 64-lane wavefront score
 *  two candidates at once, each team in its own half of the wavefront's scratch. A block walks each
 *  query while its wavefronts score the candidates, and each AMD class unit compiles this file
 *  under its own ceiling, for dispatch to name a class and never a kit.
 */
#pragma once

#include <cstddef> // `std::size_t`

#include <iterator>    // `std::size` - every rung's kernels
#include <limits>      // `std::numeric_limits` - a transport's saturated f32 distance
#include <span>        // `std::span` - the kits' rungs
#include <type_traits> // `std::is_same_v` - a load's and a pack's scalar
#include <utility>     // `std::index_sequence` - every rung's kernels

#include <numkong/shapes.h>        // `nk_shapes_pack_f16_serial` & kin, which `shapes/serial.h` expects declared ahead
#include <numkong/shapes/rocm.cuh> // `nk_chamfer_warp_packed_f16_rocm_`, the transports' warp entries & kin
#include <numkong/shapes/simt.cuh> // `nk_wassersteinprocrustes_warp_scratch_bytes_f16_simt_` & kin
#include <numkong/types.hpp>       // `nk::type_for` - a kernel's scalar

#include "usearch/utilities/types.hpp"
#include "usearch/utilities/vram_device.hpp"     // `vram_kernel_symbol` - a kernel's symbol
#include "usearch/utilities/vram_amd_device.hip" // `hip_warp`, `cdna3_scan_t`, `cdna5_scan_t`
#include "usearch/basic/vram_index.cuh"
#include "usearch/basic/vram_amd_index.hip" // `basic::hip_kernel_body`
#include "usearch/shapes/ram_metric.hpp"    // `shapes_ladder`
#include "usearch/shapes/ram_index.hpp"     // `codec::save_pack`, `codec::load_pack` - the pose conversion
#include "usearch/shapes/vram_amd_index.hpp"
#include "usearch/shapes/vram_superposition.cuh" // `vram_superposition_distance` - the superposition kits

namespace unum::usearch::shapes {
using namespace unum::usearch::utilities;

#pragma region Kits

/** The pack a walk scores against, in the walking warp's span. */
struct vram_pack_query_t {
    byte_t const* pack;
};

/** Lays the pack @p shape holds out in @p span, every lane of the @p warp_type_ wavefront copying
 *  16 bytes at a time; packs are whole alignment lines, so no tail remains. */
template <typename warp_type_>
__device__ __forceinline__ vram_pack_query_t hip_prepare_pack(vram_bytes_view_u32_t shape, byte_t* span,
                                                              u32_t lane) noexcept {
    using line_t = uint4;
    line_t const* const source = reinterpret_cast<line_t const*>(shape.start);
    line_t* const target = reinterpret_cast<line_t*>(span);
    for (u32_t line = lane; line < shape.bytes / sizeof(line_t); line += warp_type_::width_k)
        target[line] = source[line];
    warp_type_::sync();
    return {span};
}

/** Packs every cloud of @p load 's run into the tape, a team of 32 lanes per cloud, laid out as the
 *  serial pack lays one; the saved sums count scalars, three for every point. */
template <typename scalar_type_, typename node_id_type_>
__device__ __forceinline__ void hip_shapes_load_values(basic::vram_load<node_id_type_> const& load) noexcept {
    vram_grid_warp_t const team = vram_grid_warp<hip_warp<32>>();
    u64_t const first = load.saved_offsets[0];
    for (u32_t node = team.index; node < load.count; node += team.count) {
        scalar_type_ const* const points = reinterpret_cast<scalar_type_ const*>(load.saved) +
                                           (load.saved_offsets[node] - first);
        nk_size_t const count = static_cast<nk_size_t>(load.saved_offsets[node + 1] - load.saved_offsets[node]) / 3;
        void* const packed = load.tape + load.stored_offsets[node];
        if constexpr (std::is_same_v<scalar_type_, nk_f32_t>) nk_shapes_pack_f32_rocm_(points, count, packed);
        else nk_shapes_pack_f16_rocm_(points, count, packed);
    }
}

/** The kernel kind each rung of the kits walks by: Chamfer's, which serves Hausdorff too, each
 *  transport's, then Warping-Procrustes'. */
inline constexpr u32_t hip_shapes_rungs_k[] = {nk_kernel_chamfers_packed_k, nk_kernel_wassersteinprocrustes_packed_k,
                                               nk_kernel_gromovwassersteins_packed_k,
                                               nk_kernel_warpingprocrustes_packed_k};

/** Wavefronts of @p warp_type_ in a block that score one pair together on the rung walking by
 *  @p rung : one for Chamfer, Hausdorff and Warping-Procrustes, and for a transport as many as
 *  hold a team of 32 lanes for each of its sign flips. */
template <typename warp_type_>
constexpr u32_t hip_shapes_team_warps(u32_t rung) noexcept {
    bool const alone = rung == nk_kernel_chamfers_packed_k || rung == nk_kernel_warpingprocrustes_packed_k;
    return alone ? 1 : nk_shapes_pair_threads_simt_k / warp_type_::width_k;
}

/** Bytes of the records a block's teams meet through while they score one pair of packs of
 *  @p scalar_type_ points together on the rung walking by @p rung : its transport's, none for
 *  Chamfer and Hausdorff. */
template <typename scalar_type_>
constexpr u32_t hip_shapes_records_bytes(u32_t rung) noexcept {
    constexpr bool f32_k = std::is_same_v<scalar_type_, nk::f32_t>;
    if (rung == nk_kernel_wassersteinprocrustes_packed_k)
        return static_cast<u32_t>(f32_k ? nk_wassersteinprocrustes_warp_records_bytes_f32_simt_()
                                        : nk_wassersteinprocrustes_warp_records_bytes_f16_simt_());
    if (rung == nk_kernel_gromovwassersteins_packed_k)
        return static_cast<u32_t>(f32_k ? nk_gromovwassersteins_warp_records_bytes_f32_simt_()
                                        : nk_gromovwassersteins_warp_records_bytes_f16_simt_());
    return 0;
}

/** Bytes a wavefront of @p warp_type_ keeps to itself scoring packs of @p scalar_type_ points of
 *  @p bytes at most under @p kernel, a multiple of 16: for each of its teams of 32 lanes, the
 *  transport's or Warping-Procrustes' state for as many points as the pack's axes hold, none for
 *  Chamfer and Hausdorff. */
template <typename scalar_type_, typename warp_type_>
constexpr std::size_t hip_shapes_scratch_bytes(std::size_t bytes, nk_kernel_kind_t kernel) noexcept {
    std::size_t const points = bytes / (3 * sizeof(typename scalar_type_::raw_t));
    constexpr bool f32_k = std::is_same_v<scalar_type_, nk::f32_t>;
    constexpr std::size_t teams_k = warp_type_::width_k / nk_shapes_lanes_simt_k;
    std::size_t const state = kernel == nk_kernel_wassersteinprocrustes_packed_k
                                  ? (f32_k ? nk_wassersteinprocrustes_warp_scratch_bytes_f32_simt_(points)
                                           : nk_wassersteinprocrustes_warp_scratch_bytes_f16_simt_(points))
                              : kernel == nk_kernel_gromovwassersteins_packed_k
                                  ? (f32_k ? nk_gromovwassersteins_warp_scratch_bytes_f32_simt_(points)
                                           : nk_gromovwassersteins_warp_scratch_bytes_f16_simt_(points))
                              : kernel == nk_kernel_warpingprocrustes_packed_k
                                  ? (f32_k ? nk_warpingprocrustes_warp_scratch_bytes_f32_simt_(points)
                                           : nk_warpingprocrustes_warp_scratch_bytes_f16_simt_(points))
                                  : 0;
    return teams_k * round_up_to_multiple<std::size_t>(state, 16);
}

/** An f32 pack's transport distance, scored in f64, as the f32 the walks keep: a finite one past
 *  the largest finite f32 saturates there, so only an infinite or NaN distance reads as one. */
__device__ __forceinline__ distance_t hip_shapes_narrowed(nk_f64_t distance) noexcept {
    constexpr nk_f64_t largest = (std::numeric_limits<distance_t>::max)();
    bool const saturates = distance > largest && distance <= (std::numeric_limits<nk_f64_t>::max)();
    return saturates ? (std::numeric_limits<distance_t>::max)() : static_cast<distance_t>(distance);
}

/** The Wasserstein-Procrustes distance between the packs @p query and @p shape of @p scalar_type_
 *  points on the team of 32 lanes holding @p lane , in its share of the wavefront's @p scratch : on
 *  that team alone where @p warps is one, else as one of the teams of @p warps wavefronts of
 *  @p warp_type_ from wavefront @p rank , meeting through @p records ; out of line, so only this
 *  transport's walks carry its frame. */
template <typename scalar_type_, typename warp_type_>
__device__ __noinline__ distance_t hip_wasserstein_procrustes(byte_t const* query, byte_t const* shape,
                                                              vram_bytes_span_u32_t scratch, byte_t* records,
                                                              u32_t rank, u32_t warps, u32_t lane) noexcept {
    constexpr u32_t teams_k = warp_type_::width_k / nk_shapes_lanes_simt_k;
    u32_t const team = lane / nk_shapes_lanes_simt_k, team_lane = lane % nk_shapes_lanes_simt_k;
    byte_t* const team_scratch = scratch.start + team * (scratch.bytes / teams_k);
    u32_t const team_rank = warps == 1 ? 0 : rank * teams_k + team, teams = warps == 1 ? 1 : warps * teams_k;
    if constexpr (std::is_same_v<scalar_type_, nk::f32_t>)
        return hip_shapes_narrowed(nk_wassersteinprocrustes_warp_packed_f32_rocm_(
            query, shape, team_scratch, reinterpret_cast<nk_f64_t*>(records), team_rank, teams, team_lane));
    else
        return nk_wassersteinprocrustes_warp_packed_f16_rocm_(
            query, shape, team_scratch, reinterpret_cast<nk_f32_t*>(records), team_rank, teams, team_lane);
}

/** The Gromov-Wasserstein distance between two packs, as @ref hip_wasserstein_procrustes scores
 *  its own. */
template <typename scalar_type_, typename warp_type_>
__device__ __noinline__ distance_t hip_gromov_wasserstein(byte_t const* query, byte_t const* shape,
                                                          vram_bytes_span_u32_t scratch, byte_t* records, u32_t rank,
                                                          u32_t warps, u32_t lane) noexcept {
    constexpr u32_t teams_k = warp_type_::width_k / nk_shapes_lanes_simt_k;
    u32_t const team = lane / nk_shapes_lanes_simt_k, team_lane = lane % nk_shapes_lanes_simt_k;
    byte_t* const team_scratch = scratch.start + team * (scratch.bytes / teams_k);
    u32_t const team_rank = warps == 1 ? 0 : rank * teams_k + team, teams = warps == 1 ? 1 : warps * teams_k;
    if constexpr (std::is_same_v<scalar_type_, nk::f32_t>)
        return hip_shapes_narrowed(nk_gromovwassersteins_warp_packed_f32_rocm_(
            query, shape, team_scratch, reinterpret_cast<nk_f64_t*>(records), team_rank, teams, team_lane));
    else
        return nk_gromovwassersteins_warp_packed_f16_rocm_(
            query, shape, team_scratch, reinterpret_cast<nk_f32_t*>(records), team_rank, teams, team_lane);
}

/** The Warping-Procrustes distance between the packs @p query and @p shape of @p scalar_type_
 *  points on the team of 32 lanes holding @p lane , alone in its share of the wavefront's
 *  @p scratch ; out of line, as @ref hip_wasserstein_procrustes . */
template <typename scalar_type_, typename warp_type_>
__device__ __noinline__ distance_t hip_warping_procrustes(byte_t const* query, byte_t const* shape,
                                                          vram_bytes_span_u32_t scratch, u32_t lane) noexcept {
    constexpr u32_t teams_k = warp_type_::width_k / nk_shapes_lanes_simt_k;
    u32_t const team = lane / nk_shapes_lanes_simt_k, team_lane = lane % nk_shapes_lanes_simt_k;
    byte_t* const team_scratch = scratch.start + team * (scratch.bytes / teams_k);
    if constexpr (std::is_same_v<scalar_type_, nk::f32_t>)
        return hip_shapes_narrowed(nk_warpingprocrustes_warp_packed_f32_rocm_(query, shape, team_scratch, team_lane));
    else return nk_warpingprocrustes_warp_packed_f16_rocm_(query, shape, team_scratch, team_lane);
}

/** Chamfer, Hausdorff, both transports and Warping-Procrustes between f16 packs in f32 math on
 *  the 64-lane wavefronts of CDNA3 and CDNA4, two teams to a wavefront. */
struct f16_cdna3_shapes_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_cdna3_k;

    /** The kit's identity in kernel symbols. */
    inline static constexpr char name_k[] = "f16_cdna3_shapes_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = hip_shapes_rungs_k;

    using warp_t = hip_warp<64>;
    using scan_t = cdna3_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f16_t;

    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return nk_shapes_lanes_simt_k; }
    static constexpr u32_t canonical_team_warps(u32_t rung) noexcept { return hip_shapes_team_warps<warp_t>(rung); }
    static constexpr u32_t canonical_records_bytes(u32_t rung) noexcept {
        return hip_shapes_records_bytes<scalar_t>(rung);
    }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t kernel) noexcept {
        return hip_shapes_scratch_bytes<scalar_t, warp_t>(bytes, kernel);
    }

    /** Whether a rung of the kit walks by @p kernel , which admits the metric naming it. */
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept {
        return shapes_rung_walking(canonical_rungs_k, kernel) != canonical_rungs_k.size();
    }

    /** Packs a load's clouds into the tape on the device. */
    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        hip_shapes_load_values<nk_f16_t>(load);
    }

    /** Bytes the pack at @p data takes once prepared: the pack itself. */
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }

    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return hip_prepare_pack<warp_t>(shape, span, lane);
    }

    /** The gap between the two clouds' largest radii, from their headers alone, bounds Hausdorff;
     *  nothing bounds Chamfer. */
    static __device__ __forceinline__ distance_t canonical_lower_bound(nk_kernel_kind_t kernel,
                                                                       canonical_query_t const& query,
                                                                       vram_bytes_view_u32_t shape) noexcept {
        return kernel == nk_kernel_hausdorffs_packed_k ? nk_hausdorff_bound_packed_f16_simt_(query.pack, shape.start)
                                                       : 0;
    }

    /** Scores on the team holding @p lane: Chamfer and Hausdorff with its lanes splitting the outer
     *  cloud's points, a transport through its scorer, alone or beside the block's other teams. */
    template <u32_t rung_>
    static __device__ __forceinline__ distance_t canonical_distance(
        nk_kernel_kind_t kernel, canonical_query_t const& query, vram_bytes_view_u32_t shape, distance_t radius,
        vram_bytes_span_u32_t canonical_scratch, byte_t* records, u32_t rank, u32_t warps, u32_t lane) noexcept {
        if constexpr (rung_ == nk_kernel_wassersteinprocrustes_packed_k)
            return hip_wasserstein_procrustes<scalar_t, warp_t>(query.pack, shape.start, canonical_scratch, records,
                                                                rank, warps, lane);
        else if constexpr (rung_ == nk_kernel_gromovwassersteins_packed_k)
            return hip_gromov_wasserstein<scalar_t, warp_t>(query.pack, shape.start, canonical_scratch, records, rank,
                                                            warps, lane);
        else if constexpr (rung_ == nk_kernel_warpingprocrustes_packed_k)
            return hip_warping_procrustes<scalar_t, warp_t>(query.pack, shape.start, canonical_scratch, lane);
        else {
            u32_t const team_lane = lane % nk_shapes_lanes_simt_k;
            return kernel == nk_kernel_hausdorffs_packed_k
                       ? nk_hausdorff_warp_packed_f16_rocm_(query.pack, shape.start, radius, team_lane)
                       : nk_chamfer_warp_packed_f16_rocm_(query.pack, shape.start, radius, team_lane);
        }
    }
};

/** Chamfer, Hausdorff, both transports and Warping-Procrustes between f16 packs in f32 math on
 *  the 32-lane wavefronts of CDNA5, a team to a wavefront. */
struct f16_cdna5_shapes_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_cdna5_k;

    /** The kit's identity in kernel symbols. */
    inline static constexpr char name_k[] = "f16_cdna5_shapes_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = hip_shapes_rungs_k;

    using warp_t = hip_warp<32>;
    using scan_t = cdna5_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f16_t;

    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return nk_shapes_lanes_simt_k; }
    static constexpr u32_t canonical_team_warps(u32_t rung) noexcept { return hip_shapes_team_warps<warp_t>(rung); }
    static constexpr u32_t canonical_records_bytes(u32_t rung) noexcept {
        return hip_shapes_records_bytes<scalar_t>(rung);
    }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t kernel) noexcept {
        return hip_shapes_scratch_bytes<scalar_t, warp_t>(bytes, kernel);
    }

    /** Whether a rung of the kit walks by @p kernel , which admits the metric naming it. */
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept {
        return shapes_rung_walking(canonical_rungs_k, kernel) != canonical_rungs_k.size();
    }

    /** Packs a load's clouds into the tape on the device. */
    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        hip_shapes_load_values<nk_f16_t>(load);
    }

    /** Bytes the pack at @p data takes once prepared: the pack itself. */
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }

    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return hip_prepare_pack<warp_t>(shape, span, lane);
    }

    /** The gap between the two clouds' largest radii, from their headers alone, bounds Hausdorff;
     *  nothing bounds Chamfer. */
    static __device__ __forceinline__ distance_t canonical_lower_bound(nk_kernel_kind_t kernel,
                                                                       canonical_query_t const& query,
                                                                       vram_bytes_view_u32_t shape) noexcept {
        return kernel == nk_kernel_hausdorffs_packed_k ? nk_hausdorff_bound_packed_f16_simt_(query.pack, shape.start)
                                                       : 0;
    }

    /** Scores on the team holding @p lane: Chamfer and Hausdorff with its lanes splitting the outer
     *  cloud's points, a transport through its scorer, alone or beside the block's other teams. */
    template <u32_t rung_>
    static __device__ __forceinline__ distance_t canonical_distance(
        nk_kernel_kind_t kernel, canonical_query_t const& query, vram_bytes_view_u32_t shape, distance_t radius,
        vram_bytes_span_u32_t canonical_scratch, byte_t* records, u32_t rank, u32_t warps, u32_t lane) noexcept {
        if constexpr (rung_ == nk_kernel_wassersteinprocrustes_packed_k)
            return hip_wasserstein_procrustes<scalar_t, warp_t>(query.pack, shape.start, canonical_scratch, records,
                                                                rank, warps, lane);
        else if constexpr (rung_ == nk_kernel_gromovwassersteins_packed_k)
            return hip_gromov_wasserstein<scalar_t, warp_t>(query.pack, shape.start, canonical_scratch, records, rank,
                                                            warps, lane);
        else if constexpr (rung_ == nk_kernel_warpingprocrustes_packed_k)
            return hip_warping_procrustes<scalar_t, warp_t>(query.pack, shape.start, canonical_scratch, lane);
        else {
            u32_t const team_lane = lane % nk_shapes_lanes_simt_k;
            return kernel == nk_kernel_hausdorffs_packed_k
                       ? nk_hausdorff_warp_packed_f16_rocm_(query.pack, shape.start, radius, team_lane)
                       : nk_chamfer_warp_packed_f16_rocm_(query.pack, shape.start, radius, team_lane);
        }
    }
};

/** Chamfer, Hausdorff, both transports and Warping-Procrustes between f32 packs in f64 math on
 *  the 64-lane wavefronts of CDNA3 and CDNA4, two teams to a wavefront. */
struct f32_cdna3_shapes_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_cdna3_k;

    /** The kit's identity in kernel symbols. */
    inline static constexpr char name_k[] = "f32_cdna3_shapes_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = hip_shapes_rungs_k;

    using warp_t = hip_warp<64>;
    using scan_t = cdna3_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f32_t;

    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return nk_shapes_lanes_simt_k; }
    static constexpr u32_t canonical_team_warps(u32_t rung) noexcept { return hip_shapes_team_warps<warp_t>(rung); }
    static constexpr u32_t canonical_records_bytes(u32_t rung) noexcept {
        return hip_shapes_records_bytes<scalar_t>(rung);
    }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t kernel) noexcept {
        return hip_shapes_scratch_bytes<scalar_t, warp_t>(bytes, kernel);
    }

    /** Whether a rung of the kit walks by @p kernel , which admits the metric naming it. */
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept {
        return shapes_rung_walking(canonical_rungs_k, kernel) != canonical_rungs_k.size();
    }

    /** Packs a load's clouds into the tape on the device. */
    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        hip_shapes_load_values<nk_f32_t>(load);
    }

    /** Bytes the pack at @p data takes once prepared: the pack itself. */
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }

    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return hip_prepare_pack<warp_t>(shape, span, lane);
    }

    /** The gap between the two clouds' largest radii, from their headers alone, bounds Hausdorff;
     *  nothing bounds Chamfer. */
    static __device__ __forceinline__ distance_t canonical_lower_bound(nk_kernel_kind_t kernel,
                                                                       canonical_query_t const& query,
                                                                       vram_bytes_view_u32_t shape) noexcept {
        return kernel == nk_kernel_hausdorffs_packed_k
                   ? static_cast<distance_t>(nk_hausdorff_bound_packed_f32_simt_(query.pack, shape.start))
                   : 0;
    }

    /** Scores on the team holding @p lane: Chamfer and Hausdorff with its lanes splitting the outer
     *  cloud's points, a transport through its scorer, alone or beside the block's other teams. */
    template <u32_t rung_>
    static __device__ __forceinline__ distance_t canonical_distance(
        nk_kernel_kind_t kernel, canonical_query_t const& query, vram_bytes_view_u32_t shape, distance_t radius,
        vram_bytes_span_u32_t canonical_scratch, byte_t* records, u32_t rank, u32_t warps, u32_t lane) noexcept {
        if constexpr (rung_ == nk_kernel_wassersteinprocrustes_packed_k)
            return hip_wasserstein_procrustes<scalar_t, warp_t>(query.pack, shape.start, canonical_scratch, records,
                                                                rank, warps, lane);
        else if constexpr (rung_ == nk_kernel_gromovwassersteins_packed_k)
            return hip_gromov_wasserstein<scalar_t, warp_t>(query.pack, shape.start, canonical_scratch, records, rank,
                                                            warps, lane);
        else if constexpr (rung_ == nk_kernel_warpingprocrustes_packed_k)
            return hip_warping_procrustes<scalar_t, warp_t>(query.pack, shape.start, canonical_scratch, lane);
        else {
            u32_t const team_lane = lane % nk_shapes_lanes_simt_k;
            return static_cast<distance_t>(
                kernel == nk_kernel_hausdorffs_packed_k
                    ? nk_hausdorff_warp_packed_f32_rocm_(query.pack, shape.start, radius, team_lane)
                    : nk_chamfer_warp_packed_f32_rocm_(query.pack, shape.start, radius, team_lane));
        }
    }
};

/** Chamfer, Hausdorff, both transports and Warping-Procrustes between f32 packs in f64 math on
 *  the 32-lane wavefronts of CDNA5, a team to a wavefront. */
struct f32_cdna5_shapes_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_cdna5_k;

    /** The kit's identity in kernel symbols. */
    inline static constexpr char name_k[] = "f32_cdna5_shapes_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = hip_shapes_rungs_k;

    using warp_t = hip_warp<32>;
    using scan_t = cdna5_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f32_t;

    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return nk_shapes_lanes_simt_k; }
    static constexpr u32_t canonical_team_warps(u32_t rung) noexcept { return hip_shapes_team_warps<warp_t>(rung); }
    static constexpr u32_t canonical_records_bytes(u32_t rung) noexcept {
        return hip_shapes_records_bytes<scalar_t>(rung);
    }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t kernel) noexcept {
        return hip_shapes_scratch_bytes<scalar_t, warp_t>(bytes, kernel);
    }

    /** Whether a rung of the kit walks by @p kernel , which admits the metric naming it. */
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept {
        return shapes_rung_walking(canonical_rungs_k, kernel) != canonical_rungs_k.size();
    }

    /** Packs a load's clouds into the tape on the device. */
    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        hip_shapes_load_values<nk_f32_t>(load);
    }

    /** Bytes the pack at @p data takes once prepared: the pack itself. */
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }

    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return hip_prepare_pack<warp_t>(shape, span, lane);
    }

    /** The gap between the two clouds' largest radii, from their headers alone, bounds Hausdorff;
     *  nothing bounds Chamfer. */
    static __device__ __forceinline__ distance_t canonical_lower_bound(nk_kernel_kind_t kernel,
                                                                       canonical_query_t const& query,
                                                                       vram_bytes_view_u32_t shape) noexcept {
        return kernel == nk_kernel_hausdorffs_packed_k
                   ? static_cast<distance_t>(nk_hausdorff_bound_packed_f32_simt_(query.pack, shape.start))
                   : 0;
    }

    /** Scores on the team holding @p lane: Chamfer and Hausdorff with its lanes splitting the outer
     *  cloud's points, a transport through its scorer, alone or beside the block's other teams. */
    template <u32_t rung_>
    static __device__ __forceinline__ distance_t canonical_distance(
        nk_kernel_kind_t kernel, canonical_query_t const& query, vram_bytes_view_u32_t shape, distance_t radius,
        vram_bytes_span_u32_t canonical_scratch, byte_t* records, u32_t rank, u32_t warps, u32_t lane) noexcept {
        if constexpr (rung_ == nk_kernel_wassersteinprocrustes_packed_k)
            return hip_wasserstein_procrustes<scalar_t, warp_t>(query.pack, shape.start, canonical_scratch, records,
                                                                rank, warps, lane);
        else if constexpr (rung_ == nk_kernel_gromovwassersteins_packed_k)
            return hip_gromov_wasserstein<scalar_t, warp_t>(query.pack, shape.start, canonical_scratch, records, rank,
                                                            warps, lane);
        else if constexpr (rung_ == nk_kernel_warpingprocrustes_packed_k)
            return hip_warping_procrustes<scalar_t, warp_t>(query.pack, shape.start, canonical_scratch, lane);
        else {
            u32_t const team_lane = lane % nk_shapes_lanes_simt_k;
            return static_cast<distance_t>(
                kernel == nk_kernel_hausdorffs_packed_k
                    ? nk_hausdorff_warp_packed_f32_rocm_(query.pack, shape.start, radius, team_lane)
                    : nk_chamfer_warp_packed_f32_rocm_(query.pack, shape.start, radius, team_lane));
        }
    }
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_rocm_k) != 0)
struct shapes_ladder<nk::f16_t, caps_> {
    using kit_t = typename highest_kit<caps_, f16_cdna3_shapes_kit_t, f16_cdna5_shapes_kit_t>::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_rocm_k) != 0)
struct shapes_ladder<nk::f32_t, caps_> {
    using kit_t = typename highest_kit<caps_, f32_cdna3_shapes_kit_t, f32_cdna5_shapes_kit_t>::type;
};

/** The kernel kind the superposition kits' one rung walks by. */
inline constexpr u32_t hip_superposition_rungs_k[] = {nk_kernel_superposition_k};

/** Protein superposition between f16 packs in f32 math on the 64-lane wavefronts of CDNA3 and
 *  CDNA4, a wavefront to a pair over its own scratch. */
struct f16_cdna3_protein_superposition_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_cdna3_k;
    inline static constexpr char name_k[] = "f16_cdna3_protein_superposition_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = hip_superposition_rungs_k;

    using warp_t = hip_warp<64>;
    using scan_t = cdna3_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f16_t;
    using math_t = nk_f32_t;
    using scale_t = protein_superposition_scale_t;

    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return warp_t::width_k; }
    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_team_warps(u32_t) noexcept { return 1; }
    static constexpr u32_t canonical_records_bytes(u32_t) noexcept { return 0; }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t) noexcept {
        return vram_superposition_scratch_bytes<math_t>(bytes / (3 * sizeof(nk_f16_t)));
    }
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept { return kernel == nk_kernel_superposition_k; }

    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        hip_shapes_load_values<nk_f16_t>(load);
    }
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }
    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return hip_prepare_pack<warp_t>(shape, span, lane);
    }
    static __device__ __forceinline__ distance_t canonical_lower_bound(nk_kernel_kind_t, canonical_query_t const& query,
                                                                       vram_bytes_view_u32_t shape) noexcept {
        return vram_superposition_bound<scalar_t>(query.pack, shape.start);
    }
    template <u32_t rung_>
    static __device__ __forceinline__ distance_t canonical_distance(nk_kernel_kind_t, canonical_query_t const& query,
                                                                    vram_bytes_view_u32_t shape, distance_t,
                                                                    vram_bytes_span_u32_t canonical_scratch, byte_t*,
                                                                    u32_t, u32_t, u32_t lane) noexcept {
        return static_cast<distance_t>(vram_superposition_distance<warp_t, scalar_t, math_t, scale_t>(
            query.pack, shape.start, canonical_scratch, lane));
    }
};

/** Protein superposition between f16 packs in f32 math on the 32-lane wavefronts of CDNA5, a
 *  wavefront to a pair over its own scratch. */
struct f16_cdna5_protein_superposition_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_cdna5_k;
    inline static constexpr char name_k[] = "f16_cdna5_protein_superposition_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = hip_superposition_rungs_k;

    using warp_t = hip_warp<32>;
    using scan_t = cdna5_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f16_t;
    using math_t = nk_f32_t;
    using scale_t = protein_superposition_scale_t;

    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return warp_t::width_k; }
    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_team_warps(u32_t) noexcept { return 1; }
    static constexpr u32_t canonical_records_bytes(u32_t) noexcept { return 0; }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t) noexcept {
        return vram_superposition_scratch_bytes<math_t>(bytes / (3 * sizeof(nk_f16_t)));
    }
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept { return kernel == nk_kernel_superposition_k; }

    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        hip_shapes_load_values<nk_f16_t>(load);
    }
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }
    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return hip_prepare_pack<warp_t>(shape, span, lane);
    }
    static __device__ __forceinline__ distance_t canonical_lower_bound(nk_kernel_kind_t, canonical_query_t const& query,
                                                                       vram_bytes_view_u32_t shape) noexcept {
        return vram_superposition_bound<scalar_t>(query.pack, shape.start);
    }
    template <u32_t rung_>
    static __device__ __forceinline__ distance_t canonical_distance(nk_kernel_kind_t, canonical_query_t const& query,
                                                                    vram_bytes_view_u32_t shape, distance_t,
                                                                    vram_bytes_span_u32_t canonical_scratch, byte_t*,
                                                                    u32_t, u32_t, u32_t lane) noexcept {
        return static_cast<distance_t>(vram_superposition_distance<warp_t, scalar_t, math_t, scale_t>(
            query.pack, shape.start, canonical_scratch, lane));
    }
};

/** RNA superposition between f16 packs in f32 math on the 64-lane wavefronts of CDNA3 and CDNA4, a
 *  wavefront to a pair over its own scratch. */
struct f16_cdna3_rna_superposition_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_cdna3_k;
    inline static constexpr char name_k[] = "f16_cdna3_rna_superposition_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = hip_superposition_rungs_k;

    using warp_t = hip_warp<64>;
    using scan_t = cdna3_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f16_t;
    using math_t = nk_f32_t;
    using scale_t = rna_superposition_scale_t;

    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return warp_t::width_k; }
    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_team_warps(u32_t) noexcept { return 1; }
    static constexpr u32_t canonical_records_bytes(u32_t) noexcept { return 0; }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t) noexcept {
        return vram_superposition_scratch_bytes<math_t>(bytes / (3 * sizeof(nk_f16_t)));
    }
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept { return kernel == nk_kernel_superposition_k; }

    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        hip_shapes_load_values<nk_f16_t>(load);
    }
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }
    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return hip_prepare_pack<warp_t>(shape, span, lane);
    }
    static __device__ __forceinline__ distance_t canonical_lower_bound(nk_kernel_kind_t, canonical_query_t const& query,
                                                                       vram_bytes_view_u32_t shape) noexcept {
        return vram_superposition_bound<scalar_t>(query.pack, shape.start);
    }
    template <u32_t rung_>
    static __device__ __forceinline__ distance_t canonical_distance(nk_kernel_kind_t, canonical_query_t const& query,
                                                                    vram_bytes_view_u32_t shape, distance_t,
                                                                    vram_bytes_span_u32_t canonical_scratch, byte_t*,
                                                                    u32_t, u32_t, u32_t lane) noexcept {
        return static_cast<distance_t>(vram_superposition_distance<warp_t, scalar_t, math_t, scale_t>(
            query.pack, shape.start, canonical_scratch, lane));
    }
};

/** RNA superposition between f16 packs in f32 math on the 32-lane wavefronts of CDNA5, a wavefront
 *  to a pair over its own scratch. */
struct f16_cdna5_rna_superposition_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_cdna5_k;
    inline static constexpr char name_k[] = "f16_cdna5_rna_superposition_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = hip_superposition_rungs_k;

    using warp_t = hip_warp<32>;
    using scan_t = cdna5_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f16_t;
    using math_t = nk_f32_t;
    using scale_t = rna_superposition_scale_t;

    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return warp_t::width_k; }
    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_team_warps(u32_t) noexcept { return 1; }
    static constexpr u32_t canonical_records_bytes(u32_t) noexcept { return 0; }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t) noexcept {
        return vram_superposition_scratch_bytes<math_t>(bytes / (3 * sizeof(nk_f16_t)));
    }
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept { return kernel == nk_kernel_superposition_k; }

    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        hip_shapes_load_values<nk_f16_t>(load);
    }
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }
    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return hip_prepare_pack<warp_t>(shape, span, lane);
    }
    static __device__ __forceinline__ distance_t canonical_lower_bound(nk_kernel_kind_t, canonical_query_t const& query,
                                                                       vram_bytes_view_u32_t shape) noexcept {
        return vram_superposition_bound<scalar_t>(query.pack, shape.start);
    }
    template <u32_t rung_>
    static __device__ __forceinline__ distance_t canonical_distance(nk_kernel_kind_t, canonical_query_t const& query,
                                                                    vram_bytes_view_u32_t shape, distance_t,
                                                                    vram_bytes_span_u32_t canonical_scratch, byte_t*,
                                                                    u32_t, u32_t, u32_t lane) noexcept {
        return static_cast<distance_t>(vram_superposition_distance<warp_t, scalar_t, math_t, scale_t>(
            query.pack, shape.start, canonical_scratch, lane));
    }
};

/** Protein superposition between f32 packs in f64 math on the 64-lane wavefronts of CDNA3 and
 *  CDNA4, a wavefront to a pair over its own scratch. */
struct f32_cdna3_protein_superposition_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_cdna3_k;
    inline static constexpr char name_k[] = "f32_cdna3_protein_superposition_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = hip_superposition_rungs_k;

    using warp_t = hip_warp<64>;
    using scan_t = cdna3_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f32_t;
    using math_t = nk_f64_t;
    using scale_t = protein_superposition_scale_t;

    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return warp_t::width_k; }
    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_team_warps(u32_t) noexcept { return 1; }
    static constexpr u32_t canonical_records_bytes(u32_t) noexcept { return 0; }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t) noexcept {
        return vram_superposition_scratch_bytes<math_t>(bytes / (3 * sizeof(nk_f32_t)));
    }
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept { return kernel == nk_kernel_superposition_k; }

    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        hip_shapes_load_values<nk_f32_t>(load);
    }
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }
    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return hip_prepare_pack<warp_t>(shape, span, lane);
    }
    static __device__ __forceinline__ distance_t canonical_lower_bound(nk_kernel_kind_t, canonical_query_t const& query,
                                                                       vram_bytes_view_u32_t shape) noexcept {
        return vram_superposition_bound<scalar_t>(query.pack, shape.start);
    }
    template <u32_t rung_>
    static __device__ __forceinline__ distance_t canonical_distance(nk_kernel_kind_t, canonical_query_t const& query,
                                                                    vram_bytes_view_u32_t shape, distance_t,
                                                                    vram_bytes_span_u32_t canonical_scratch, byte_t*,
                                                                    u32_t, u32_t, u32_t lane) noexcept {
        return static_cast<distance_t>(vram_superposition_distance<warp_t, scalar_t, math_t, scale_t>(
            query.pack, shape.start, canonical_scratch, lane));
    }
};

/** Protein superposition between f32 packs in f64 math on the 32-lane wavefronts of CDNA5, a
 *  wavefront to a pair over its own scratch. */
struct f32_cdna5_protein_superposition_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_cdna5_k;
    inline static constexpr char name_k[] = "f32_cdna5_protein_superposition_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = hip_superposition_rungs_k;

    using warp_t = hip_warp<32>;
    using scan_t = cdna5_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f32_t;
    using math_t = nk_f64_t;
    using scale_t = protein_superposition_scale_t;

    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return warp_t::width_k; }
    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_team_warps(u32_t) noexcept { return 1; }
    static constexpr u32_t canonical_records_bytes(u32_t) noexcept { return 0; }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t) noexcept {
        return vram_superposition_scratch_bytes<math_t>(bytes / (3 * sizeof(nk_f32_t)));
    }
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept { return kernel == nk_kernel_superposition_k; }

    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        hip_shapes_load_values<nk_f32_t>(load);
    }
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }
    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return hip_prepare_pack<warp_t>(shape, span, lane);
    }
    static __device__ __forceinline__ distance_t canonical_lower_bound(nk_kernel_kind_t, canonical_query_t const& query,
                                                                       vram_bytes_view_u32_t shape) noexcept {
        return vram_superposition_bound<scalar_t>(query.pack, shape.start);
    }
    template <u32_t rung_>
    static __device__ __forceinline__ distance_t canonical_distance(nk_kernel_kind_t, canonical_query_t const& query,
                                                                    vram_bytes_view_u32_t shape, distance_t,
                                                                    vram_bytes_span_u32_t canonical_scratch, byte_t*,
                                                                    u32_t, u32_t, u32_t lane) noexcept {
        return static_cast<distance_t>(vram_superposition_distance<warp_t, scalar_t, math_t, scale_t>(
            query.pack, shape.start, canonical_scratch, lane));
    }
};

/** RNA superposition between f32 packs in f64 math on the 64-lane wavefronts of CDNA3 and CDNA4, a
 *  wavefront to a pair over its own scratch. */
struct f32_cdna3_rna_superposition_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_cdna3_k;
    inline static constexpr char name_k[] = "f32_cdna3_rna_superposition_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = hip_superposition_rungs_k;

    using warp_t = hip_warp<64>;
    using scan_t = cdna3_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f32_t;
    using math_t = nk_f64_t;
    using scale_t = rna_superposition_scale_t;

    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return warp_t::width_k; }
    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_team_warps(u32_t) noexcept { return 1; }
    static constexpr u32_t canonical_records_bytes(u32_t) noexcept { return 0; }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t) noexcept {
        return vram_superposition_scratch_bytes<math_t>(bytes / (3 * sizeof(nk_f32_t)));
    }
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept { return kernel == nk_kernel_superposition_k; }

    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        hip_shapes_load_values<nk_f32_t>(load);
    }
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }
    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return hip_prepare_pack<warp_t>(shape, span, lane);
    }
    static __device__ __forceinline__ distance_t canonical_lower_bound(nk_kernel_kind_t, canonical_query_t const& query,
                                                                       vram_bytes_view_u32_t shape) noexcept {
        return vram_superposition_bound<scalar_t>(query.pack, shape.start);
    }
    template <u32_t rung_>
    static __device__ __forceinline__ distance_t canonical_distance(nk_kernel_kind_t, canonical_query_t const& query,
                                                                    vram_bytes_view_u32_t shape, distance_t,
                                                                    vram_bytes_span_u32_t canonical_scratch, byte_t*,
                                                                    u32_t, u32_t, u32_t lane) noexcept {
        return static_cast<distance_t>(vram_superposition_distance<warp_t, scalar_t, math_t, scale_t>(
            query.pack, shape.start, canonical_scratch, lane));
    }
};

/** RNA superposition between f32 packs in f64 math on the 32-lane wavefronts of CDNA5, a wavefront
 *  to a pair over its own scratch. */
struct f32_cdna5_rna_superposition_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_cdna5_k;
    inline static constexpr char name_k[] = "f32_cdna5_rna_superposition_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = hip_superposition_rungs_k;

    using warp_t = hip_warp<32>;
    using scan_t = cdna5_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f32_t;
    using math_t = nk_f64_t;
    using scale_t = rna_superposition_scale_t;

    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return warp_t::width_k; }
    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_team_warps(u32_t) noexcept { return 1; }
    static constexpr u32_t canonical_records_bytes(u32_t) noexcept { return 0; }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t) noexcept {
        return vram_superposition_scratch_bytes<math_t>(bytes / (3 * sizeof(nk_f32_t)));
    }
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept { return kernel == nk_kernel_superposition_k; }

    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        hip_shapes_load_values<nk_f32_t>(load);
    }
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }
    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return hip_prepare_pack<warp_t>(shape, span, lane);
    }
    static __device__ __forceinline__ distance_t canonical_lower_bound(nk_kernel_kind_t, canonical_query_t const& query,
                                                                       vram_bytes_view_u32_t shape) noexcept {
        return vram_superposition_bound<scalar_t>(query.pack, shape.start);
    }
    template <u32_t rung_>
    static __device__ __forceinline__ distance_t canonical_distance(nk_kernel_kind_t, canonical_query_t const& query,
                                                                    vram_bytes_view_u32_t shape, distance_t,
                                                                    vram_bytes_span_u32_t canonical_scratch, byte_t*,
                                                                    u32_t, u32_t, u32_t lane) noexcept {
        return static_cast<distance_t>(vram_superposition_distance<warp_t, scalar_t, math_t, scale_t>(
            query.pack, shape.start, canonical_scratch, lane));
    }
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_rocm_k) != 0)
struct superposition_ladder<nk::f16_t, caps_, protein_superposition_scale_t> {
    using kit_t =
        typename highest_kit<caps_, f16_cdna3_protein_superposition_kit_t, f16_cdna5_protein_superposition_kit_t>::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_rocm_k) != 0)
struct superposition_ladder<nk::f16_t, caps_, rna_superposition_scale_t> {
    using kit_t =
        typename highest_kit<caps_, f16_cdna3_rna_superposition_kit_t, f16_cdna5_rna_superposition_kit_t>::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_rocm_k) != 0)
struct superposition_ladder<nk::f32_t, caps_, protein_superposition_scale_t> {
    using kit_t =
        typename highest_kit<caps_, f32_cdna3_protein_superposition_kit_t, f32_cdna5_protein_superposition_kit_t>::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_rocm_k) != 0)
struct superposition_ladder<nk::f32_t, caps_, rna_superposition_scale_t> {
    using kit_t =
        typename highest_kit<caps_, f32_cdna3_rna_superposition_kit_t, f32_cdna5_rna_superposition_kit_t>::type;
};

#pragma endregion Kits

#pragma region Face

/** Spells a shapes kit into a kernel's symbol by its name, inside the kernel's own scope, @c S1_,
 *  as @c vram_kernel_symbol documents. */
template <typename kit_type_>
    requires requires { kit_type_::name_k; }
void append_itanium_argument(vram_kernel_symbol_t& symbol, itanium_type<kit_type_>) noexcept {
    symbol.append("NS1_");
    symbol.append_name(kit_type_::name_k);
    symbol.append("E");
}

template <typename kit_type_, typename node_id_type_, typename kernels_type_>
std::size_t vram_amd_kits<kit_type_, node_id_type_, kernels_type_>::rung_serving_(score_role_t,
                                                                                  std::size_t longest) const noexcept {
    return kit_type_::canonical_serves(longest) ? shapes_rung_walking(kernels_type_::rungs_k, kernel_)
                                                : canonical_rungs_count_k;
}

template <typename kit_type_, typename node_id_type_, typename kernels_type_>
u32_t vram_amd_kits<kit_type_, node_id_type_, kernels_type_>::lanes_per_entry_(score_role_t,
                                                                               std::size_t rung) noexcept {
    u32_t const walked = kernels_type_::rungs_k[rung];
    u32_t const lanes = kit_type_::canonical_lanes_per_entry(walked);
    // A transport's teams take a sign flip each, so a block wider than one team would idle.
    u32_t const team = kit_type_::canonical_team_warps(walked);
    return team > 1 ? min_of(lanes, team) : lanes;
}

template <typename kit_type_, typename node_id_type_, typename kernels_type_>
std::size_t vram_amd_kits<kit_type_, node_id_type_, kernels_type_>::span_bytes_(score_role_t, byte_t const* data,
                                                                                std::size_t bytes) noexcept {
    return kit_type_::canonical_span_bytes(data, bytes);
}

template <typename kit_type_, typename node_id_type_, typename kernels_type_>
std::size_t vram_amd_kits<kit_type_, node_id_type_, kernels_type_>::canonical_scratch_bytes_(
    score_role_t, std::size_t longest, std::size_t stored) const noexcept {
    return kit_type_::canonical_scratch_bytes(max_of(longest, stored), kernel_);
}

template <typename kit_type_, typename node_id_type_, typename kernels_type_>
expected<std::size_t> vram_amd_kits<kit_type_, node_id_type_, kernels_type_>::saved_bytes_(
    bytes_view_t stored) noexcept {
    using pack_kit_t = typename shapes_ladder<typename kit_type_::scalar_t, nk_cap_serial_k>::kit_t;
    nk_size_t points = 0;
    if (status_t const read = status_of(
            pack_kit_t::packed_shape(stored.data(), &points, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
        failed(read))
        return {0, read};
    return {points * 3 * sizeof(typename kit_type_::scalar_t::raw_t), status_code_t::success_k};
}

template <typename kit_type_, typename node_id_type_, typename kernels_type_>
status_t vram_amd_kits<kit_type_, node_id_type_, kernels_type_>::save_value_(bytes_view_t stored,
                                                                             bytes_span_t saved) noexcept {
    using pack_kit_t = typename shapes_ladder<typename kit_type_::scalar_t, nk_cap_serial_k>::kit_t;
    return codec<pack_kit_t>::save_pack(stored, saved);
}

template <typename kit_type_, typename node_id_type_, typename kernels_type_>
expected<std::size_t> vram_amd_kits<kit_type_, node_id_type_, kernels_type_>::stored_bytes_(
    std::size_t saved) noexcept {
    using pack_kit_t = typename shapes_ladder<typename kit_type_::scalar_t, nk_cap_serial_k>::kit_t;
    constexpr std::size_t point_bytes_k = 3 * sizeof(typename kit_type_::scalar_t::raw_t);
    if (saved % point_bytes_k) return {0, status_code_t::malformed_k};
    nk_size_t bytes = 0;
    if (status_t const sized = status_of(pack_kit_t::pack_size(saved / point_bytes_k, &bytes)); failed(sized))
        return {0, sized};
    return {bytes, status_code_t::success_k};
}

template <typename kit_type_, typename node_id_type_, typename kernels_type_>
void vram_amd_kits<kit_type_, node_id_type_, kernels_type_>::spell_kits_kernel_(
    vram_kernel_symbol_t& symbol, std::size_t rung, basic::amd_rung_t instantiated) noexcept {
    vram_kernel_symbol(symbol, "shapes", "amd_kernel", {"vram_arguments", 3, itanium_scope_t::basic_k},
                       instantiated.kernel, itanium_type<kit_type_> {}, kernels_type_::rungs_k[rung],
                       itanium_type<node_id_type_> {}, instantiated.slots);
}

/** Every AMD shapes kernel: @p kernel_ picks the walk, @p kit_type_ scores on the rung walking by
 *  the kernel kind @p rung_ , @p node_id_type_ names the IDs of the records, and @p slots_ the
 *  register rung. A block takes up to every wavefront the blocks @c hip_resident_blocks keeps per
 *  compute unit hold, and the waves each SIMD keeps resident follow from those blocks. */
template <vram_kernel_t kernel_, typename kit_type_, u32_t rung_, typename node_id_type_, u32_t slots_>
__global__ void __launch_bounds__(basic::hip_resident_blocks(kernel_, slots_) * vram_warps_per_block_k *
                                      kit_type_::warp_t::width_k,
                                  basic::hip_resident_blocks(kernel_, slots_) * vram_warps_per_block_k / 4)
    amd_kernel(basic::vram_arguments<node_id_type_> arguments) {
    basic::hip_kernel_body<kernel_, kit_type_, rung_, slots_>(arguments);
}

/** Instantiates the kernel at @p position_ of @c basic::amd_rungs for @p kit_type_ on its
 *  @p rung_ , but a seeding walk, which a kit storing no sketch never runs. */
template <typename kit_type_, u32_t rung_, typename node_id_type_, std::size_t position_>
void amd_instantiate_rung() noexcept {
    constexpr basic::amd_rung_t instantiated_k = basic::amd_rungs[position_];
    if constexpr (instantiated_k.kernel != vram_kernel_t::seed_k)
        static_cast<void>(&amd_kernel<instantiated_k.kernel, kit_type_, rung_, node_id_type_, instantiated_k.slots>);
}

template <typename kit_type_, u32_t rung_, typename node_id_type_, std::size_t... rungs_>
void amd_instantiate_rungs(std::index_sequence<rungs_...>) noexcept {
    (amd_instantiate_rung<kit_type_, rung_, node_id_type_, rungs_>(), ...);
}

/** Instantiates every kernel of @p kit_type_ on its rung walking by @p rung_ with @p node_id_type_
 *  IDs, and there the kernels storing a load's values and sketching an insert's, so the code object
 *  of the rung's family loads its values alone; the unit compiling that code object names it once
 *  per kit and node-ID type. It takes the addresses on the host, since HIP-Clang refuses a kernel's
 *  address in device code while a host reference still makes the device pass emit it; only a
 *  device-only unit names it, so the host pass emits no launch stub. */
template <typename kit_type_, typename node_id_type_, u32_t rung_>
void amd_instantiate_family() noexcept {
    amd_instantiate_rungs<kit_type_, rung_, node_id_type_>(std::make_index_sequence<std::size(basic::amd_rungs)> {});
    static_cast<void>(&amd_kernel<vram_kernel_t::load_values_k, kit_type_, rung_, node_id_type_, 0>);
    static_cast<void>(&amd_kernel<vram_kernel_t::sketch_values_k, kit_type_, rung_, node_id_type_, 0>);
}

#pragma endregion Face

} // namespace unum::usearch::shapes
