/**
 *  @file include/usearch/shapes/vram_nvidia_metric.cuh
 *  @author Ash Vardanian
 *  @date October 15, 2026
 *  @brief Device kits for the shapes VRAM indexes, the GPU twin of @c ram_metric.hpp, their ladder,
 *      the kernels, and the members of @c vram_nvidia_index.hpp reading them.
 *
 *  A kit binds the shapes distances over one scalar's packs to one GPU generation, named like the
 *  dense kits; the generation slot names the oldest tier whose instructions it needs. Chamfer and
 *  Hausdorff need nothing past the @c ampere floor: NumKong's SIMT bodies score two packs in place,
 *  f16 packs in f32 math and f32 packs in f64 math as the CPU kits do, and stop once a candidate
 *  lies past the walk's radius. Datacenter Blackwell scores f16 packs through packed f32x2 and
 *  mixed-precision math to the same bits. One rung of the kit covers both, picked at run time by
 *  the kernel kind the view names, as dense quads kits pick their metric.
 *
 *  Wasserstein-Procrustes and Gromov-Wasserstein walk on a rung each, in a fatbin of their own, so
 *  neither walk carries the other's frame. They score exactly at any radius through NumKong's
 *  walker entries, which solve a pair's eight sign flips in a warp's own scratch, and out of line,
 *  so a unit compiles each once. When a round holds too few candidates to keep a block's warps
 *  busy, the warps split each candidate's flips and meet through records the block shares.
 *
 *  A stored shape is its NumKong pack byte for byte, and a walk prepares one by copying it into its
 *  span, so the bodies read the same pack either way. The whole warp scores one candidate, its
 *  lanes splitting the outer cloud's points: a lane alone wins only on clouds of a few points,
 *  which a pack's bytes cannot tell apart from larger ones. A block walks each query while its four
 *  warps score a candidate each. Each NVIDIA class unit compiles this file under its own ceiling,
 *  so dispatch names a class, never a kit.
 */
#pragma once

#include <cstddef> // `std::size_t`

#include <iterator>    // `std::size` - every rung's kernels
#include <limits>      // `std::numeric_limits` - a transport's saturated f32 distance
#include <span>        // `std::span` - the kits' rungs
#include <type_traits> // `std::is_same_v` - a pack's scalar
#include <utility>     // `std::index_sequence` - every rung's kernels

#include <numkong/shapes.h>        // `nk_shapes_pack_f16_serial` & kin, which `shapes/serial.h` expects declared ahead
#include <numkong/shapes/cuda.cuh> // `nk_chamfer_warp_packed_f16_cuda_`, `nk_wassersteinprocrustes_warp_packed_f16_cuda_`
#include <numkong/shapes/blackwell.cuh> // `nk_chamfer_warp_packed_f16_blackwell_` & kin
#include <numkong/shapes/simt.cuh>      // `nk_wassersteinprocrustes_warp_scratch_bytes_f16_simt_` & kin
#include <numkong/types.hpp>            // `nk::type_for` - a kernel's scalar

#include "usearch/utilities/types.hpp"
#include "usearch/utilities/vram_device.hpp"        // `vram_kernel_symbol` - a kernel's symbol
#include "usearch/utilities/vram_nvidia_device.cuh" // `cuda_warp_t`, `ampere_scan_t` - the NVIDIA warp and scans
#include "usearch/basic/vram_index.cuh"
#include "usearch/basic/vram_nvidia_index.cuh" // `basic::cuda_kernel_body`
#include "usearch/shapes/ram_metric.hpp"       // `shapes_ladder`
#include "usearch/shapes/ram_index.hpp"        // `codec::save_pack`, `codec::load_pack` - the pose conversion
#include "usearch/shapes/vram_nvidia_index.hpp"
#include "usearch/shapes/vram_superposition.cuh" // `vram_superposition_distance` - the ordered kinds' warp body

namespace unum::usearch::shapes {
using namespace unum::usearch::utilities;

#pragma region Kits

/** The pack a walk scores against, in the walking warp's span. */
struct vram_pack_query_t {
    byte_t const* pack;
};

/** Lays the pack @p shape holds out in @p span, every lane of the warp copying 16 bytes at a time;
 *  packs are whole alignment lines, so no tail remains. */
__device__ __forceinline__ vram_pack_query_t vram_prepare_pack(vram_bytes_view_u32_t shape, byte_t* span,
                                                               u32_t lane) noexcept {
    using line_t = uint4;
    line_t const* const source = reinterpret_cast<line_t const*>(shape.start);
    line_t* const target = reinterpret_cast<line_t*>(span);
    for (u32_t line = lane; line < shape.bytes / sizeof(line_t); line += cuda_warp_t::width_k)
        target[line] = source[line];
    cuda_warp_t::sync();
    return {span};
}

/** Packs every cloud of @p load 's run into the tape, a warp per cloud, as the serial pack lays one
 *  out; the saved sums count scalars, three per point. */
template <typename scalar_type_, typename node_id_type_>
__device__ __forceinline__ void cuda_shapes_load_values(basic::vram_load<node_id_type_> const& load) noexcept {
    vram_grid_warp_t const warp = vram_grid_warp<cuda_warp_t>();
    u64_t const first = load.saved_offsets[0];
    for (u32_t node = warp.index; node < load.count; node += warp.count) {
        scalar_type_ const* const points = reinterpret_cast<scalar_type_ const*>(load.saved) +
                                           (load.saved_offsets[node] - first);
        nk_size_t const count = static_cast<nk_size_t>(load.saved_offsets[node + 1] - load.saved_offsets[node]) / 3;
        void* const packed = load.tape + load.stored_offsets[node];
        if constexpr (std::is_same_v<scalar_type_, nk_f32_t>) nk_shapes_pack_f32_cuda_(points, count, packed);
        else nk_shapes_pack_f16_cuda_(points, count, packed);
    }
}

/** The kernel kind each rung of the kits walks by: Chamfer's, which serves Hausdorff too, each
 *  transport's, then Warping-Procrustes'. */
inline constexpr u32_t cuda_shapes_rungs_k[] = {nk_kernel_chamfers_packed_k, nk_kernel_wassersteinprocrustes_packed_k,
                                                nk_kernel_gromovwassersteins_packed_k,
                                                nk_kernel_warpingprocrustes_packed_k};

/** Warps of a block that score one pair together on the rung walking by @p rung : a warp per sign
 *  flip of a transport, one for Chamfer, Hausdorff and Warping-Procrustes. */
constexpr u32_t cuda_shapes_team_warps(u32_t rung) noexcept {
    bool const alone = rung == nk_kernel_chamfers_packed_k || rung == nk_kernel_warpingprocrustes_packed_k;
    return alone ? 1 : nk_shapes_pair_threads_simt_k / cuda_warp_t::width_k;
}

/** Bytes of the records a block's warps meet through while they score one pair of packs of
 *  @p scalar_type_ points together on the rung walking by @p rung : its transport's, none for
 *  Chamfer and Hausdorff. */
template <typename scalar_type_>
constexpr u32_t cuda_shapes_records_bytes(u32_t rung) noexcept {
    constexpr bool f32_k = std::is_same_v<scalar_type_, nk::f32_t>;
    if (rung == nk_kernel_wassersteinprocrustes_packed_k)
        return static_cast<u32_t>(f32_k ? nk_wassersteinprocrustes_warp_records_bytes_f32_simt_()
                                        : nk_wassersteinprocrustes_warp_records_bytes_f16_simt_());
    if (rung == nk_kernel_gromovwassersteins_packed_k)
        return static_cast<u32_t>(f32_k ? nk_gromovwassersteins_warp_records_bytes_f32_simt_()
                                        : nk_gromovwassersteins_warp_records_bytes_f16_simt_());
    return 0;
}

/** Bytes a warp keeps to itself scoring packs of @p scalar_type_ points of @p bytes at most under
 *  @p kernel, a multiple of 16: the transport's state for as many points as the pack's axes hold,
 *  none for Chamfer and Hausdorff. */
template <typename scalar_type_>
constexpr std::size_t cuda_shapes_scratch_bytes(std::size_t bytes, nk_kernel_kind_t kernel) noexcept {
    std::size_t const points = bytes / (3 * sizeof(typename scalar_type_::raw_t));
    constexpr bool f32_k = std::is_same_v<scalar_type_, nk::f32_t>;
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
    return round_up_to_multiple<std::size_t>(state, 16);
}

/** An f32 pack's transport distance, scored in f64, as the f32 the walks keep: a finite one past
 *  the largest finite f32 saturates there, so only an infinite or NaN distance reads as one. */
__device__ __forceinline__ distance_t cuda_shapes_narrowed(nk_f64_t distance) noexcept {
    constexpr nk_f64_t largest = (std::numeric_limits<distance_t>::max)();
    bool const saturates = distance > largest && distance <= (std::numeric_limits<nk_f64_t>::max)();
    return saturates ? (std::numeric_limits<distance_t>::max)() : static_cast<distance_t>(distance);
}

/** The Wasserstein-Procrustes distance between the packs @p query and @p shape of @p scalar_type_
 *  points on warp @p rank of the @p warps scoring it, each in its own @p scratch , meeting through
 *  @p records ; out of line, so only this transport's walks carry its frame. */
template <typename scalar_type_>
__device__ __noinline__ distance_t cuda_wasserstein_procrustes(byte_t const* query, byte_t const* shape,
                                                               vram_bytes_span_u32_t scratch, byte_t* records,
                                                               u32_t rank, u32_t warps, u32_t lane) noexcept {
    if constexpr (std::is_same_v<scalar_type_, nk::f32_t>)
        return cuda_shapes_narrowed(nk_wassersteinprocrustes_warp_packed_f32_cuda_(
            query, shape, scratch.start, reinterpret_cast<nk_f64_t*>(records), rank, warps, lane));
    else
        return nk_wassersteinprocrustes_warp_packed_f16_cuda_(query, shape, scratch.start,
                                                              reinterpret_cast<nk_f32_t*>(records), rank, warps, lane);
}

/** The Warping-Procrustes distance between the packs @p query and @p shape of @p scalar_type_ points
 *  on one warp in its own @p scratch ; out of line, so only its walks carry its frame. */
template <typename scalar_type_>
__device__ __noinline__ distance_t cuda_warping_procrustes(byte_t const* query, byte_t const* shape,
                                                           vram_bytes_span_u32_t scratch, u32_t lane) noexcept {
    if constexpr (std::is_same_v<scalar_type_, nk::f32_t>)
        return cuda_shapes_narrowed(nk_warpingprocrustes_warp_packed_f32_cuda_(query, shape, scratch.start, lane));
    else return nk_warpingprocrustes_warp_packed_f16_cuda_(query, shape, scratch.start, lane);
}

/** The Gromov-Wasserstein distance between two packs, as @ref cuda_wasserstein_procrustes scores
 *  its own. */
template <typename scalar_type_>
__device__ __noinline__ distance_t cuda_gromov_wasserstein(byte_t const* query, byte_t const* shape,
                                                           vram_bytes_span_u32_t scratch, byte_t* records, u32_t rank,
                                                           u32_t warps, u32_t lane) noexcept {
    if constexpr (std::is_same_v<scalar_type_, nk::f32_t>)
        return cuda_shapes_narrowed(nk_gromovwassersteins_warp_packed_f32_cuda_(
            query, shape, scratch.start, reinterpret_cast<nk_f64_t*>(records), rank, warps, lane));
    else
        return nk_gromovwassersteins_warp_packed_f16_cuda_(query, shape, scratch.start,
                                                           reinterpret_cast<nk_f32_t*>(records), rank, warps, lane);
}

/** Chamfer, Hausdorff and both transports between f16 packs in f32 math, a warp to a shape. */
struct f16_ampere_shapes_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_ampere_k;

    /** The kit's identity in kernel symbols. */
    inline static constexpr char name_k[] = "f16_ampere_shapes_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = cuda_shapes_rungs_k;

    using warp_t = cuda_warp_t;
    using scan_t = ampere_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f16_t;

    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return warp_t::width_k; }
    static constexpr u32_t canonical_team_warps(u32_t rung) noexcept { return cuda_shapes_team_warps(rung); }
    static constexpr u32_t canonical_records_bytes(u32_t rung) noexcept {
        return cuda_shapes_records_bytes<scalar_t>(rung);
    }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t kernel) noexcept {
        return cuda_shapes_scratch_bytes<scalar_t>(bytes, kernel);
    }

    /** Whether a rung of the kit walks by @p kernel , which admits the metric naming it. */
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept {
        return shapes_rung_walking(canonical_rungs_k, kernel) != canonical_rungs_k.size();
    }

    /** Packs a load's clouds into the tape on the device. */
    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        cuda_shapes_load_values<nk_f16_t>(load);
    }

    /** Bytes the pack at @p data takes once prepared: the pack itself. */
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }

    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return vram_prepare_pack(shape, span, lane);
    }

    /** The gap between the two clouds' largest radii, from their headers alone, bounds Hausdorff;
     *  nothing bounds Chamfer. */
    static __device__ __forceinline__ distance_t canonical_lower_bound(nk_kernel_kind_t kernel,
                                                                       canonical_query_t const& query,
                                                                       vram_bytes_view_u32_t shape) noexcept {
        return kernel == nk_kernel_hausdorffs_packed_k ? nk_hausdorff_bound_packed_f16_simt_(query.pack, shape.start)
                                                       : 0;
    }

    template <u32_t rung_>
    static __device__ __forceinline__ distance_t canonical_distance(
        nk_kernel_kind_t kernel, canonical_query_t const& query, vram_bytes_view_u32_t shape, distance_t radius,
        vram_bytes_span_u32_t canonical_scratch, byte_t* records, u32_t rank, u32_t warps, u32_t lane) noexcept {
        if constexpr (rung_ == nk_kernel_wassersteinprocrustes_packed_k)
            return cuda_wasserstein_procrustes<scalar_t>(query.pack, shape.start, canonical_scratch, records, rank,
                                                         warps, lane);
        else if constexpr (rung_ == nk_kernel_gromovwassersteins_packed_k)
            return cuda_gromov_wasserstein<scalar_t>(query.pack, shape.start, canonical_scratch, records, rank, warps,
                                                     lane);
        else if constexpr (rung_ == nk_kernel_warpingprocrustes_packed_k)
            return cuda_warping_procrustes<scalar_t>(query.pack, shape.start, canonical_scratch, lane);
        else
            return kernel == nk_kernel_hausdorffs_packed_k
                       ? nk_hausdorff_warp_packed_f16_cuda_(query.pack, shape.start, radius, lane)
                       : nk_chamfer_warp_packed_f16_cuda_(query.pack, shape.start, radius, lane);
    }
};

/** Chamfer and Hausdorff between f16 packs in f32 math, a warp to a shape, each lane scanning two
 *  inner points per step through packed f32x2 and the f16 widening folded into every difference,
 *  and both transports through the bodies the Ampere kit scores them by. */
struct f16_blackwell_shapes_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_blackwell_k;

    /** The kit's identity in kernel symbols. */
    inline static constexpr char name_k[] = "f16_blackwell_shapes_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = cuda_shapes_rungs_k;

    using warp_t = cuda_warp_t;
    using scan_t = ampere_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f16_t;

    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return warp_t::width_k; }
    static constexpr u32_t canonical_team_warps(u32_t rung) noexcept { return cuda_shapes_team_warps(rung); }
    static constexpr u32_t canonical_records_bytes(u32_t rung) noexcept {
        return cuda_shapes_records_bytes<scalar_t>(rung);
    }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t kernel) noexcept {
        return cuda_shapes_scratch_bytes<scalar_t>(bytes, kernel);
    }

    /** Whether a rung of the kit walks by @p kernel , which admits the metric naming it. */
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept {
        return shapes_rung_walking(canonical_rungs_k, kernel) != canonical_rungs_k.size();
    }

    /** Packs a load's clouds into the tape on the device. */
    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        cuda_shapes_load_values<nk_f16_t>(load);
    }

    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }

    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return vram_prepare_pack(shape, span, lane);
    }
    static __device__ __forceinline__ distance_t canonical_lower_bound(nk_kernel_kind_t kernel,
                                                                       canonical_query_t const& query,
                                                                       vram_bytes_view_u32_t shape) noexcept {
        return kernel == nk_kernel_hausdorffs_packed_k ? nk_hausdorff_bound_packed_f16_simt_(query.pack, shape.start)
                                                       : 0;
    }
    template <u32_t rung_>
    static __device__ __forceinline__ distance_t canonical_distance(
        nk_kernel_kind_t kernel, canonical_query_t const& query, vram_bytes_view_u32_t shape, distance_t radius,
        vram_bytes_span_u32_t canonical_scratch, byte_t* records, u32_t rank, u32_t warps, u32_t lane) noexcept {
        if constexpr (rung_ == nk_kernel_wassersteinprocrustes_packed_k)
            return cuda_wasserstein_procrustes<scalar_t>(query.pack, shape.start, canonical_scratch, records, rank,
                                                         warps, lane);
        else if constexpr (rung_ == nk_kernel_gromovwassersteins_packed_k)
            return cuda_gromov_wasserstein<scalar_t>(query.pack, shape.start, canonical_scratch, records, rank, warps,
                                                     lane);
        else if constexpr (rung_ == nk_kernel_warpingprocrustes_packed_k)
            return cuda_warping_procrustes<scalar_t>(query.pack, shape.start, canonical_scratch, lane);
        else
            return kernel == nk_kernel_hausdorffs_packed_k
                       ? nk_hausdorff_warp_packed_f16_blackwell_(query.pack, shape.start, radius, lane)
                       : nk_chamfer_warp_packed_f16_blackwell_(query.pack, shape.start, radius, lane);
    }
};

/** Chamfer, Hausdorff and both transports between f32 packs in f64 math, a warp to a shape. */
struct f32_ampere_shapes_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_ampere_k;

    /** The kit's identity in kernel symbols. */
    inline static constexpr char name_k[] = "f32_ampere_shapes_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = cuda_shapes_rungs_k;

    using warp_t = cuda_warp_t;
    using scan_t = ampere_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f32_t;

    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return warp_t::width_k; }
    static constexpr u32_t canonical_team_warps(u32_t rung) noexcept { return cuda_shapes_team_warps(rung); }
    static constexpr u32_t canonical_records_bytes(u32_t rung) noexcept {
        return cuda_shapes_records_bytes<scalar_t>(rung);
    }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t kernel) noexcept {
        return cuda_shapes_scratch_bytes<scalar_t>(bytes, kernel);
    }

    /** Whether a rung of the kit walks by @p kernel , which admits the metric naming it. */
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept {
        return shapes_rung_walking(canonical_rungs_k, kernel) != canonical_rungs_k.size();
    }

    /** Packs a load's clouds into the tape on the device. */
    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        cuda_shapes_load_values<nk_f32_t>(load);
    }

    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }

    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return vram_prepare_pack(shape, span, lane);
    }
    static __device__ __forceinline__ distance_t canonical_lower_bound(nk_kernel_kind_t kernel,
                                                                       canonical_query_t const& query,
                                                                       vram_bytes_view_u32_t shape) noexcept {
        return kernel == nk_kernel_hausdorffs_packed_k
                   ? static_cast<distance_t>(nk_hausdorff_bound_packed_f32_simt_(query.pack, shape.start))
                   : 0;
    }
    template <u32_t rung_>
    static __device__ __forceinline__ distance_t canonical_distance(
        nk_kernel_kind_t kernel, canonical_query_t const& query, vram_bytes_view_u32_t shape, distance_t radius,
        vram_bytes_span_u32_t canonical_scratch, byte_t* records, u32_t rank, u32_t warps, u32_t lane) noexcept {
        if constexpr (rung_ == nk_kernel_wassersteinprocrustes_packed_k)
            return cuda_wasserstein_procrustes<scalar_t>(query.pack, shape.start, canonical_scratch, records, rank,
                                                         warps, lane);
        else if constexpr (rung_ == nk_kernel_gromovwassersteins_packed_k)
            return cuda_gromov_wasserstein<scalar_t>(query.pack, shape.start, canonical_scratch, records, rank, warps,
                                                     lane);
        else if constexpr (rung_ == nk_kernel_warpingprocrustes_packed_k)
            return cuda_warping_procrustes<scalar_t>(query.pack, shape.start, canonical_scratch, lane);
        else
            return static_cast<distance_t>(
                kernel == nk_kernel_hausdorffs_packed_k
                    ? nk_hausdorff_warp_packed_f32_cuda_(query.pack, shape.start, radius, lane)
                    : nk_chamfer_warp_packed_f32_cuda_(query.pack, shape.start, radius, lane));
    }
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cuda_k) != 0)
struct shapes_ladder<nk::f16_t, caps_> {
    using kit_t = typename highest_kit<caps_, f16_ampere_shapes_kit_t, f16_blackwell_shapes_kit_t>::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cuda_k) != 0)
struct shapes_ladder<nk::f32_t, caps_> {
    using kit_t = typename highest_kit<caps_, f32_ampere_shapes_kit_t>::type;
};

/** The kernel kind the superposition kits' one rung walks by. */
inline constexpr u32_t cuda_superposition_rungs_k[] = {nk_kernel_superposition_k};

/** Protein superposition between f16 packs in f32 math, a warp to a pair over its own scratch. */
struct f16_ampere_protein_superposition_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_ampere_k;
    inline static constexpr char name_k[] = "f16_ampere_protein_superposition_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = cuda_superposition_rungs_k;

    using warp_t = cuda_warp_t;
    using scan_t = ampere_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f16_t;
    using math_t = nk_f32_t;
    using scale_t = protein_superposition_scale_t;

    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return warp_t::width_k; }
    static constexpr u32_t canonical_team_warps(u32_t) noexcept { return 1; }
    static constexpr u32_t canonical_records_bytes(u32_t) noexcept { return 0; }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t) noexcept {
        return vram_superposition_scratch_bytes<math_t>(bytes / (3 * sizeof(nk_f16_t)));
    }
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept { return kernel == nk_kernel_superposition_k; }

    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        cuda_shapes_load_values<nk_f16_t>(load);
    }
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }
    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return vram_prepare_pack(shape, span, lane);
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

/** RNA superposition between f16 packs in f32 math, a warp to a pair over its own scratch. */
struct f16_ampere_rna_superposition_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_ampere_k;
    inline static constexpr char name_k[] = "f16_ampere_rna_superposition_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = cuda_superposition_rungs_k;

    using warp_t = cuda_warp_t;
    using scan_t = ampere_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f16_t;
    using math_t = nk_f32_t;
    using scale_t = rna_superposition_scale_t;

    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return warp_t::width_k; }
    static constexpr u32_t canonical_team_warps(u32_t) noexcept { return 1; }
    static constexpr u32_t canonical_records_bytes(u32_t) noexcept { return 0; }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t) noexcept {
        return vram_superposition_scratch_bytes<math_t>(bytes / (3 * sizeof(nk_f16_t)));
    }
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept { return kernel == nk_kernel_superposition_k; }

    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        cuda_shapes_load_values<nk_f16_t>(load);
    }
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }
    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return vram_prepare_pack(shape, span, lane);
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

/** Protein superposition between f32 packs in f64 math, a warp to a pair over its own scratch. */
struct f32_ampere_protein_superposition_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_ampere_k;
    inline static constexpr char name_k[] = "f32_ampere_protein_superposition_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = cuda_superposition_rungs_k;

    using warp_t = cuda_warp_t;
    using scan_t = ampere_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f32_t;
    using math_t = nk_f64_t;
    using scale_t = protein_superposition_scale_t;

    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return warp_t::width_k; }
    static constexpr u32_t canonical_team_warps(u32_t) noexcept { return 1; }
    static constexpr u32_t canonical_records_bytes(u32_t) noexcept { return 0; }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t) noexcept {
        return vram_superposition_scratch_bytes<math_t>(bytes / (3 * sizeof(nk_f32_t)));
    }
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept { return kernel == nk_kernel_superposition_k; }

    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        cuda_shapes_load_values<nk_f32_t>(load);
    }
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }
    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return vram_prepare_pack(shape, span, lane);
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

/** RNA superposition between f32 packs in f64 math, a warp to a pair over its own scratch. */
struct f32_ampere_rna_superposition_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_ampere_k;
    inline static constexpr char name_k[] = "f32_ampere_rna_superposition_kit_t";
    inline static constexpr std::span<u32_t const> canonical_rungs_k = cuda_superposition_rungs_k;

    using warp_t = cuda_warp_t;
    using scan_t = ampere_scan_t;
    using canonical_query_t = vram_pack_query_t;
    using selector_t = basic::vram_keep_diverse_t;
    using scalar_t = nk::f32_t;
    using math_t = nk_f64_t;
    using scale_t = rna_superposition_scale_t;

    static constexpr bool canonical_serves(std::size_t) noexcept { return true; }
    static constexpr u32_t canonical_lanes_per_entry(u32_t) noexcept { return warp_t::width_k; }
    static constexpr u32_t canonical_team_warps(u32_t) noexcept { return 1; }
    static constexpr u32_t canonical_records_bytes(u32_t) noexcept { return 0; }
    static constexpr std::size_t canonical_scratch_bytes(std::size_t bytes, nk_kernel_kind_t) noexcept {
        return vram_superposition_scratch_bytes<math_t>(bytes / (3 * sizeof(nk_f32_t)));
    }
    static constexpr bool walks(nk_kernel_kind_t kernel) noexcept { return kernel == nk_kernel_superposition_k; }

    template <typename node_id_type_>
    static __device__ __forceinline__ void load_values(basic::vram_load<node_id_type_> const& load) noexcept {
        cuda_shapes_load_values<nk_f32_t>(load);
    }
    static constexpr std::size_t canonical_span_bytes(byte_t const*, std::size_t bytes) noexcept {
        return round_up_to_multiple<std::size_t>(bytes, 16);
    }
    static __device__ __forceinline__ canonical_query_t canonical_prepare(vram_bytes_view_u32_t shape, byte_t* span,
                                                                          u32_t lane) noexcept {
        return vram_prepare_pack(shape, span, lane);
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
    requires((caps_ & nk_cap_cuda_k) != 0)
struct superposition_ladder<nk::f16_t, caps_, protein_superposition_scale_t> {
    using kit_t = typename highest_kit<caps_, f16_ampere_protein_superposition_kit_t>::type;
};
template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cuda_k) != 0)
struct superposition_ladder<nk::f16_t, caps_, rna_superposition_scale_t> {
    using kit_t = typename highest_kit<caps_, f16_ampere_rna_superposition_kit_t>::type;
};
template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cuda_k) != 0)
struct superposition_ladder<nk::f32_t, caps_, protein_superposition_scale_t> {
    using kit_t = typename highest_kit<caps_, f32_ampere_protein_superposition_kit_t>::type;
};
template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cuda_k) != 0)
struct superposition_ladder<nk::f32_t, caps_, rna_superposition_scale_t> {
    using kit_t = typename highest_kit<caps_, f32_ampere_rna_superposition_kit_t>::type;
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
std::size_t vram_nvidia_kits<kit_type_, node_id_type_, kernels_type_>::rung_serving_(
    score_role_t, std::size_t longest) const noexcept {
    return kit_type_::canonical_serves(longest) ? shapes_rung_walking(kernels_type_::rungs_k, kernel_)
                                                : canonical_rungs_count_k;
}

template <typename kit_type_, typename node_id_type_, typename kernels_type_>
basic::cuda_block_layout_t vram_nvidia_kits<kit_type_, node_id_type_, kernels_type_>::block_layout_(
    score_role_t, std::size_t, u32_t walkers) noexcept {
    static_assert(canonical_rungs_count_k == 1, "A shapes fatbin walks by one family");
    constexpr u32_t walked = kernels_type_::rungs_k[0];
    basic::cuda_block_layout_t layout =
        basic::cuda_block_layout<kit_type_, score_role_t::search_k, node_id_type_,
                                 basic::vram_records_bytes<kit_type_, score_role_t::search_k, walked>()>(
            walkers, kit_type_::canonical_lanes_per_entry(walked));
    // A transport's team takes a warp per sign flip, so a wider block would idle in its rounds.
    constexpr u32_t team = kit_type_::canonical_team_warps(walked);
    if (team > 1) layout.widest_warps = min_of(layout.widest_warps, team);
    return layout;
}

template <typename kit_type_, typename node_id_type_, typename kernels_type_>
std::size_t vram_nvidia_kits<kit_type_, node_id_type_, kernels_type_>::span_bytes_(score_role_t, byte_t const* data,
                                                                                   std::size_t bytes) noexcept {
    return kit_type_::canonical_span_bytes(data, bytes);
}

template <typename kit_type_, typename node_id_type_, typename kernels_type_>
std::size_t vram_nvidia_kits<kit_type_, node_id_type_, kernels_type_>::canonical_scratch_bytes_(
    score_role_t, std::size_t longest, std::size_t stored) const noexcept {
    return kit_type_::canonical_scratch_bytes(max_of(longest, stored), kernel_);
}

template <typename kit_type_, typename node_id_type_, typename kernels_type_>
expected<std::size_t> vram_nvidia_kits<kit_type_, node_id_type_, kernels_type_>::saved_bytes_(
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
status_t vram_nvidia_kits<kit_type_, node_id_type_, kernels_type_>::save_value_(bytes_view_t stored,
                                                                                bytes_span_t saved) noexcept {
    using pack_kit_t = typename shapes_ladder<typename kit_type_::scalar_t, nk_cap_serial_k>::kit_t;
    return codec<pack_kit_t>::save_pack(stored, saved);
}

template <typename kit_type_, typename node_id_type_, typename kernels_type_>
expected<std::size_t> vram_nvidia_kits<kit_type_, node_id_type_, kernels_type_>::stored_bytes_(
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
void vram_nvidia_kits<kit_type_, node_id_type_, kernels_type_>::spell_kits_kernel_(
    vram_kernel_symbol_t& symbol, std::size_t rung, basic::cuda_rung_t instantiated) noexcept {
    vram_kernel_symbol(symbol, "shapes", "cuda_kernel", {"vram_arguments", 3, itanium_scope_t::basic_k},
                       instantiated.kernel, itanium_type<kit_type_> {}, kernels_type_::rungs_k[rung],
                       itanium_type<node_id_type_> {}, instantiated.slots, instantiated.walkers);
}

/** Every NVIDIA shapes kernel: @p kernel_ picks the walk, @p kit_type_ scores on the rung walking
 *  by the kernel kind @p rung_ , @p node_id_type_ names the IDs of the records, @p slots_ the
 *  register rung, and @p walkers_ the walkers each of its blocks hosts. Its bounds let one block
 *  take every warp its resident blocks would, under the same cap on registers. */
template <vram_kernel_t kernel_, typename kit_type_, u32_t rung_, typename node_id_type_, u32_t slots_, u32_t walkers_>
__global__ void __launch_bounds__(basic::cuda_resident_blocks(kernel_, slots_) * vram_warps_per_block_k * 32, 1)
    cuda_kernel(basic::vram_arguments<node_id_type_> arguments) {
    basic::cuda_kernel_body<kernel_, kit_type_, rung_, slots_, walkers_>(arguments);
}

/** Instantiates the kernel at @p position_ of @c basic::cuda_rungs for @p kit_type_ on its
 *  @p rung_ , but a seeding walk, which a kit storing no sketch never runs. */
template <typename kit_type_, u32_t rung_, typename node_id_type_, std::size_t position_>
__device__ void cuda_instantiate_rung() noexcept {
    constexpr basic::cuda_rung_t instantiated_k = basic::cuda_rungs[position_];
    constexpr bool compiled_k = instantiated_k.kernel != vram_kernel_t::seed_k;
    constexpr bool block_scored_k = compiled_k &&
                                    basic::a_cuda_block_scorable_kit<kit_type_, score_role_t::search_k, rung_>;
    if constexpr (compiled_k)
        static_cast<void>(&cuda_kernel<instantiated_k.kernel, kit_type_, rung_, node_id_type_, instantiated_k.slots,
                                       vram_warps_per_block_k>);
    if constexpr (block_scored_k)
        static_cast<void>(
            &cuda_kernel<instantiated_k.kernel, kit_type_, rung_, node_id_type_, instantiated_k.slots, 1>);
}

template <typename kit_type_, u32_t rung_, typename node_id_type_, std::size_t... rungs_>
__device__ void cuda_instantiate_rungs(std::index_sequence<rungs_...>) noexcept {
    (cuda_instantiate_rung<kit_type_, rung_, node_id_type_, rungs_>(), ...);
}

/** Instantiates every kernel of @p kit_type_ on its rung walking by @p rung_ with @p node_id_type_
 *  IDs, and there the kernels storing a load's values and sketching an insert's, so the fatbin of
 *  the rung's family loads its values alone; the unit compiling that fatbin names it once per kit
 *  and node-ID type. Taking the kernels' addresses in device code makes NVCC emit them, while a
 *  host-only pass emits no launch stub. */
template <typename kit_type_, typename node_id_type_, u32_t rung_>
__device__ void cuda_instantiate_family() noexcept {
    cuda_instantiate_rungs<kit_type_, rung_, node_id_type_>(std::make_index_sequence<std::size(basic::cuda_rungs)> {});
    static_cast<void>(
        &cuda_kernel<vram_kernel_t::load_values_k, kit_type_, rung_, node_id_type_, 0, vram_warps_per_block_k>);
    static_cast<void>(
        &cuda_kernel<vram_kernel_t::sketch_values_k, kit_type_, rung_, node_id_type_, 0, vram_warps_per_block_k>);
}

#pragma endregion Face

} // namespace unum::usearch::shapes
