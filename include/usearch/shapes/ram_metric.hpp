/**
 *  @file include/usearch/shapes/ram_metric.hpp
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief Batched shape distances between 3D point clouds of any size, over NumKong's many-to-many
 *      kernels.
 *
 *  The shapes index scores a quad at a time: @c reset opens it for a query pack, @c push stages up
 *  to a quad of candidate packs, and @c drain scores them in one kernel call. A metric here owns
 *  its arena, so one instance serves one thread and allocates on the scoring path only when a pair
 *  is wider than every pair it has seen.
 *
 *  @section shapes_ram_metric_kits Kits
 *
 *  A kit binds one ISA's five kernels, Chamfer, Hausdorff, Wasserstein-Procrustes,
 *  Gromov-Wasserstein and Warping-Procrustes, with their four workspace sizes, its pack kernel, the
 *  unpack and pack-reading kernels, which every ISA shares, the superposition the ordered kinds fit
 *  with, and the cast that brings a caller's coordinates into the stored dtype and back out.
 *  @c shapes_ladder picks the widest kit this build compiled in under the requested capability
 *  mask, at compile time, so no capability is tested at run time.
 *
 *  @section shapes_ram_metric_bounds Bounds
 *
 *  A pack keeps the descending eigenvalues of its points' second moments and its largest point
 *  norm, and those bound two kinds the way norms bound dense distances:
 *
 *  - Wasserstein-Procrustes ≥ √Σₖ (√λq,ₖ − √λs,ₖ)², the Gelbrich bound minimized over rotations and
 *    reflections
 *  - Hausdorff ≥ |Rq − Rs|, since the farthest point of one cloud is at least that far from every
 *    point of the other
 *
 *  Both hold for the exact definitions and are symmetric. Chamfer and Hausdorff kernels take the
 *  round's radius and apply these themselves, as the GPU metric's do, while the transport and
 *  ordered kinds evaluate every candidate without a radius cutoff.
 */
#pragma once

#include <cmath>   // `std::sqrt`, `std::cbrt`, `std::exp`, `std::isnan` - the superposition's scales and features
#include <cstddef> // `std::size_t`
#include <cstring> // `std::memcmp` - a superposed pair's canonical order

#include <array>       // `std::array` - a superposition's fits and level sizes
#include <limits>      // `std::numeric_limits` - the distance a failed round reports
#include <span>        // `std::span`
#include <type_traits> // `std::is_same_v`, `std::conditional_t` - the dtype of a superposition's math, a pack's pose
#include <utility>     // `std::swap` - the median's partitions, `std::in_range`

#include <numkong/cast.h>       // `nk_cast_serial` & kin - the kits' scalar casts
#include <numkong/shapes.h>     // `nk_shapes_pack_f16_neon` & kin - the per-backend kernels
#include <numkong/alignments.h> // `nk_superposition_f32_serial` & kin - the ordered kinds' rigid fits
#include <numkong/tensor.hpp>   // `nk::matrix_view` - the staged clouds a round packs

#include "usearch/utilities/types.hpp"
#include "usearch/utilities/ram_buffers.hpp"
#include "usearch/utilities/ram_device.hpp" // `forkunion_allocator_t`
#include "usearch/basic/ram_index.hpp"      // `basic::metric_staging_t`
#include "usearch/shapes/types.hpp"         // `shapes_packed_matrix`

namespace unum::usearch::shapes {
using namespace unum::usearch::utilities;

/** What one stored cloud's pack opens with: its points, centroid and principal frame. */
template <nk::a_shapes_dtype scalar_type_>
using cloud_pose_t = std::conditional_t<std::is_same_v<scalar_type_, nk::f16_t>, nk_shapes_packed_header_f32_t,
                                        nk_shapes_packed_header_f64_t>;

/**
 *  @brief The USearch status of a NumKong one.
 *
 *  @par Statuses:
 *  - @c shape_mismatch_k NumKong found unexpected dimensions.
 *  - @c device_k NumKong found device code or memory of another device.
 *  - @c unsupported_k NumKong is missing the kernel or its library.
 *  - @c unsupported_layout_k NumKong found misaligned memory.
 */
inline status_t status_of(nk_status_t status) noexcept {
    switch (status) {
    case nk_success_k: return status_code_t::success_k;
    case nk_bad_alloc_k: return status_code_t::out_of_memory_k;
    case nk_unexpected_dimensions_k: return status_code_t::shape_mismatch_k;
    case nk_missing_gpu_k:
    case nk_device_code_mismatch_k:
    case nk_device_memory_mismatch_k: return status_code_t::device_k;
    case nk_missing_kernel_k:
    case nk_missing_library_k: return status_code_t::unsupported_k;
    case nk_misaligned_k: return status_code_t::unsupported_layout_k;
    default: return status_code_t::internal_k;
    }
}

/**
 *  @brief The USearch status of a NumKong C++ one, whose codes are the C ones.
 *
 *  @par Statuses:
 *  - @c shape_mismatch_k NumKong found unexpected dimensions.
 *  - @c device_k NumKong found device code or memory of another device.
 *  - @c unsupported_k NumKong is missing the kernel or its library.
 *  - @c unsupported_layout_k NumKong found misaligned memory.
 */
inline status_t status_of(nk::status_t status) noexcept { return status_of(static_cast<nk_status_t>(status)); }

template <nk::a_shapes_dtype scalar_type_>
cloud_pose_t<scalar_type_> const& cloud_pose(void const* pack) noexcept {
    return *static_cast<cloud_pose_t<scalar_type_> const*>(pack);
}

#pragma region Kits

/** The steps around a pair's f32 kernel, which NumKong writes once for every CPU. */
struct f32_shapes_steps_t {
    using scalar_t = nk::f32_t;
    using distance_t = nk_f64_t;
    static constexpr auto finite = nk_shapes_packs_finite_f64_serial_;
    static constexpr auto best_flip = nk_shapes_best_flip_f64_serial_;
    static constexpr auto square_root = nk_sqrt_f64_serial_;

    using mutual_t = nk_shapes_mutual_f32_t;
    static constexpr auto chamfers_workspace = nk_chamfers_packed_workspace_f32_serial;
    static constexpr auto open_mutual = nk_shapes_mutual_init_f32_serial_;

    using transport_t = nk_shapes_workspace_f64_serial_t;
    using transport_pair_t = nk_shapes_pair_f64_serial_t;
    static constexpr auto wassersteinprocrustes_workspace = nk_wassersteinprocrustes_packed_workspace_f32_serial;
    static constexpr auto gromovwassersteins_workspace = nk_gromovwassersteins_packed_workspace_f32_serial;
    static constexpr auto carve_transport = nk_shapes_workspace_f64_serial_;
    static constexpr auto open_transport = nk_shapes_pair_init_f32_serial_;

    using warping_t = nk_warpingprocrustes_views_f64_serial_t;
    using warping_pair_t = nk_warpingprocrustes_pair_f64_serial_t;
    static constexpr auto warpingprocrustes_workspace = nk_warpingprocrustes_packed_workspace_f32_serial;
    static constexpr auto carve_warping = nk_warpingprocrustes_views_f64_serial_;
    static constexpr auto open_warping = nk_warpingprocrustes_pair_init_f32_serial_;
    static constexpr auto close_warping = nk_warpingprocrustes_pair_finalize_f64_serial_;

    /** The loss @p kernel reaches for an opened pair, from both clouds' distance matrices. */
    template <typename kernel_type_>
    static distance_t gromov_loss(kernel_type_ kernel, transport_t const& views, transport_pair_t& pair) noexcept {
        distance_t* const row_distances = views.matrices + 3 * views.matrix_stride;
        distance_t* const column_distances = row_distances + pair.rows * pair.rows;
        nk_shapes_distances_f64_serial_(views.row_points, pair.rows, views.points_stride, row_distances);
        nk_shapes_distances_f64_serial_(views.column_points, pair.columns, views.points_stride, column_distances);
        return kernel(&views, pair.rows, pair.columns, pair.tolerance, row_distances, column_distances, pair.inner);
    }
};

/** The steps around a pair's f16 kernel, which NumKong writes once for every CPU. */
struct f16_shapes_steps_t {
    using scalar_t = nk::f16_t;
    using distance_t = nk_f32_t;
    static constexpr auto finite = nk_shapes_packs_finite_f32_serial_;
    static constexpr auto best_flip = nk_shapes_best_flip_f32_serial_;
    static constexpr auto square_root = nk_sqrt_f32_serial_;

    using mutual_t = nk_shapes_mutual_f16_t;
    static constexpr auto chamfers_workspace = nk_chamfers_packed_workspace_f16_serial;
    static constexpr auto open_mutual = nk_shapes_mutual_init_f16_serial_;

    using transport_t = nk_shapes_workspace_f16_serial_t;
    using transport_pair_t = nk_shapes_pair_f16_serial_t;
    static constexpr auto wassersteinprocrustes_workspace = nk_wassersteinprocrustes_packed_workspace_f16_serial;
    static constexpr auto gromovwassersteins_workspace = nk_gromovwassersteins_packed_workspace_f16_serial;
    static constexpr auto carve_transport = nk_shapes_workspace_f16_serial_;
    static constexpr auto open_transport = nk_shapes_pair_init_f16_serial_;

    using warping_t = nk_warpingprocrustes_views_f32_serial_t;
    using warping_pair_t = nk_warpingprocrustes_pair_f32_serial_t;
    static constexpr auto warpingprocrustes_workspace = nk_warpingprocrustes_packed_workspace_f16_serial;
    static constexpr auto carve_warping = nk_warpingprocrustes_views_f32_serial_;
    static constexpr auto open_warping = nk_warpingprocrustes_pair_init_f16_serial_;
    static constexpr auto close_warping = nk_warpingprocrustes_pair_finalize_f32_serial_;

    /** The loss @p kernel reaches for an opened pair, in fixed point scaled by both radii. */
    template <typename kernel_type_>
    static distance_t gromov_loss(kernel_type_ kernel, transport_t const& views, transport_pair_t& pair) noexcept {
        return kernel(&views, pair.rows, pair.columns, pair.tolerance,
                      cloud_pose<scalar_t>(pair.row_packed).max_radius * pair.factors[0],
                      cloud_pose<scalar_t>(pair.column_packed).max_radius * pair.factors[1], pair.inner);
    }
};

/** The f32 shape kernels for any CPU. */
struct f32_serial_shapes_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk::f32_t;
    using distance_t = nk_f64_t;
    using steps_t = f32_shapes_steps_t;
    static constexpr auto cast = nk_cast_serial;
    static constexpr auto pack_size = nk_shapes_cloud_bytes_f32_serial_;
    static constexpr auto pack = nk_shapes_pack_cloud_f32_serial_;
    static constexpr auto unpack = nk_shapes_unpack_f32_serial_;
    static constexpr auto chamfer_flips = nk_shapes_chamfer_flips_f32_serial_;
    static constexpr auto hausdorff_flips = nk_shapes_hausdorff_flips_f32_serial_;
    static constexpr auto wasserstein_procrustes = nk_shapes_wasserstein_procrustes_f32_serial_;
    static constexpr auto gromov_wasserstein = nk_shapes_gromov_wasserstein_f32_serial_;
    static constexpr auto warping_search = nk_warpingprocrustes_search_f64_serial_;
    static constexpr auto superposition = nk_superposition_f64_serial;
};

#if NUMKONG_TARGET_NEON

/** The f32 shape kernels for Arm NEON. */
struct f32_neon_shapes_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    using scalar_t = nk::f32_t;
    using distance_t = nk_f64_t;
    using steps_t = f32_shapes_steps_t;
    static constexpr auto cast = nk_cast_neon;
    static constexpr auto pack_size = nk_shapes_cloud_bytes_f32_serial_;
    static constexpr auto pack = nk_shapes_pack_cloud_f32_neon_;
    static constexpr auto unpack = nk_shapes_unpack_f32_serial_;
    static constexpr auto chamfer_flips = nk_shapes_chamfer_flips_f32_neon_;
    static constexpr auto hausdorff_flips = nk_shapes_hausdorff_flips_f32_neon_;
    static constexpr auto wasserstein_procrustes = nk_shapes_wasserstein_procrustes_f32_neon_;
    static constexpr auto gromov_wasserstein = nk_shapes_gromov_wasserstein_f32_neon_;
    static constexpr auto warping_search = nk_warpingprocrustes_search_f64_neon_;
    static constexpr auto superposition = nk_superposition_f64_neon;
};
#else
using f32_neon_shapes_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_HASWELL

/** Runs @p kernel_ from a function under Haswell's target, as the units compile at the floor and
 *  Clang 22 crashes on a kernel forced inline there. */
template <auto kernel_>
struct haswell_entry_;

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2")
#endif

template <typename result_type_, typename... arguments_types_, result_type_ (*kernel_)(arguments_types_...)>
struct haswell_entry_<kernel_> {
    static result_type_ invoke(arguments_types_... arguments) noexcept { return kernel_(arguments...); }
};

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

/** The f32 shape kernels for Intel Haswell AVX2. */
struct f32_haswell_shapes_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::f32_t;
    using distance_t = nk_f64_t;
    using steps_t = f32_shapes_steps_t;
    static constexpr auto cast = nk_cast_haswell;
    static constexpr auto pack_size = nk_shapes_cloud_bytes_f32_serial_;
    static constexpr auto pack = haswell_entry_<nk_shapes_pack_cloud_f32_haswell_>::invoke;
    static constexpr auto unpack = nk_shapes_unpack_f32_serial_;
    static constexpr auto chamfer_flips = haswell_entry_<nk_shapes_chamfer_flips_f32_haswell_>::invoke;
    static constexpr auto hausdorff_flips = haswell_entry_<nk_shapes_hausdorff_flips_f32_haswell_>::invoke;
    static constexpr auto wasserstein_procrustes =
        haswell_entry_<nk_shapes_wasserstein_procrustes_f32_haswell_>::invoke;
    static constexpr auto gromov_wasserstein = haswell_entry_<nk_shapes_gromov_wasserstein_f32_haswell_>::invoke;
    static constexpr auto warping_search = haswell_entry_<nk_warpingprocrustes_search_f64_haswell_>::invoke;
    static constexpr auto superposition = nk_superposition_f64_haswell;
};
#else
using f32_haswell_shapes_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE

/** Runs @p kernel_ from a function under Skylake's target, as the units compile at the floor and
 *  Clang 22 crashes on a kernel forced inline there. */
template <auto kernel_>
struct skylake_entry_;

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,f16c,fma,bmi,bmi2"))), \
                             apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "f16c", "fma", "bmi", "bmi2")
#endif

template <typename result_type_, typename... arguments_types_, result_type_ (*kernel_)(arguments_types_...)>
struct skylake_entry_<kernel_> {
    static result_type_ invoke(arguments_types_... arguments) noexcept { return kernel_(arguments...); }
};

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

/** The f32 shape kernels for Intel Skylake-X AVX-512. */
struct f32_skylake_shapes_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::f32_t;
    using distance_t = nk_f64_t;
    using steps_t = f32_shapes_steps_t;
    static constexpr auto cast = nk_cast_skylake;
    static constexpr auto pack_size = nk_shapes_cloud_bytes_f32_serial_;
    static constexpr auto pack = skylake_entry_<nk_shapes_pack_cloud_f32_skylake_>::invoke;
    static constexpr auto unpack = nk_shapes_unpack_f32_serial_;
    static constexpr auto chamfer_flips = skylake_entry_<nk_shapes_chamfer_flips_f32_skylake_>::invoke;
    static constexpr auto hausdorff_flips = skylake_entry_<nk_shapes_hausdorff_flips_f32_skylake_>::invoke;
    static constexpr auto wasserstein_procrustes =
        skylake_entry_<nk_shapes_wasserstein_procrustes_f32_skylake_>::invoke;
    static constexpr auto gromov_wasserstein = skylake_entry_<nk_shapes_gromov_wasserstein_f32_skylake_>::invoke;
    static constexpr auto warping_search = skylake_entry_<nk_warpingprocrustes_search_f64_skylake_>::invoke;
    static constexpr auto superposition = nk_superposition_f64_skylake;
};
#else
using f32_skylake_shapes_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_RVV

/** Runs @p kernel_ from a function under RVV's target, as the units compile at the floor and
 *  Clang 22 crashes on a kernel forced inline there. */
template <auto kernel_>
struct rvv_entry_;

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#endif

template <typename result_type_, typename... arguments_types_, result_type_ (*kernel_)(arguments_types_...)>
struct rvv_entry_<kernel_> {
    static result_type_ invoke(arguments_types_... arguments) noexcept { return kernel_(arguments...); }
};

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

/** The f32 shape kernels for the RISC-V Vector extension. */
struct f32_rvv_shapes_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    using scalar_t = nk::f32_t;
    using distance_t = nk_f64_t;
    using steps_t = f32_shapes_steps_t;
    static constexpr auto cast = nk_cast_rvv;
    static constexpr auto pack_size = nk_shapes_cloud_bytes_f32_serial_;
    static constexpr auto pack = rvv_entry_<nk_shapes_pack_cloud_f32_rvv_>::invoke;
    static constexpr auto unpack = nk_shapes_unpack_f32_serial_;
    static constexpr auto chamfer_flips = rvv_entry_<nk_shapes_chamfer_flips_f32_rvv_>::invoke;
    static constexpr auto hausdorff_flips = rvv_entry_<nk_shapes_hausdorff_flips_f32_rvv_>::invoke;
    static constexpr auto wasserstein_procrustes = rvv_entry_<nk_shapes_wasserstein_procrustes_f32_rvv_>::invoke;
    static constexpr auto gromov_wasserstein = rvv_entry_<nk_shapes_gromov_wasserstein_f32_rvv_>::invoke;
    static constexpr auto warping_search = rvv_entry_<nk_warpingprocrustes_search_f64_rvv_>::invoke;
    static constexpr auto superposition = nk_superposition_f64_rvv;
};
#else
using f32_rvv_shapes_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_POWERVSX

/** The f32 shape kernels for IBM Power VSX. */
struct f32_powervsx_shapes_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    using scalar_t = nk::f32_t;
    using distance_t = nk_f64_t;
    using steps_t = f32_shapes_steps_t;
    static constexpr auto cast = nk_cast_powervsx;
    static constexpr auto pack_size = nk_shapes_cloud_bytes_f32_serial_;
    static constexpr auto pack = nk_shapes_pack_cloud_f32_powervsx_;
    static constexpr auto unpack = nk_shapes_unpack_f32_serial_;
    static constexpr auto chamfer_flips = nk_shapes_chamfer_flips_f32_powervsx_;
    static constexpr auto hausdorff_flips = nk_shapes_hausdorff_flips_f32_powervsx_;
    static constexpr auto wasserstein_procrustes = nk_shapes_wasserstein_procrustes_f32_powervsx_;
    static constexpr auto gromov_wasserstein = nk_shapes_gromov_wasserstein_f32_powervsx_;
    static constexpr auto warping_search = nk_warpingprocrustes_search_f64_powervsx_;
    static constexpr auto superposition = nk_superposition_f64_powervsx;
};
#else
using f32_powervsx_shapes_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_POWERVSX

#if NUMKONG_TARGET_V128RELAXED

/** The f32 shape kernels for WebAssembly Relaxed SIMD. */
struct f32_v128relaxed_shapes_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::f32_t;
    using distance_t = nk_f64_t;
    using steps_t = f32_shapes_steps_t;
    static constexpr auto cast = nk_cast_v128relaxed;
    static constexpr auto pack_size = nk_shapes_cloud_bytes_f32_serial_;
    static constexpr auto pack = nk_shapes_pack_cloud_f32_v128relaxed_;
    static constexpr auto unpack = nk_shapes_unpack_f32_serial_;
    static constexpr auto chamfer_flips = nk_shapes_chamfer_flips_f32_v128relaxed_;
    static constexpr auto hausdorff_flips = nk_shapes_hausdorff_flips_f32_v128relaxed_;
    static constexpr auto wasserstein_procrustes = nk_shapes_wasserstein_procrustes_f32_v128relaxed_;
    static constexpr auto gromov_wasserstein = nk_shapes_gromov_wasserstein_f32_v128relaxed_;
    static constexpr auto warping_search = nk_warpingprocrustes_search_f64_v128relaxed_;
    static constexpr auto superposition = nk_superposition_f64_v128relaxed;
};
#else
using f32_v128relaxed_shapes_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

/** The f16 shape kernels for any CPU. */
struct f16_serial_shapes_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk::f16_t;
    using distance_t = nk_f32_t;
    using steps_t = f16_shapes_steps_t;
    static constexpr auto cast = nk_cast_serial;
    static constexpr auto pack_size = nk_shapes_cloud_bytes_f16_serial_;
    static constexpr auto pack = nk_shapes_pack_cloud_f16_serial_;
    static constexpr auto unpack = nk_shapes_unpack_f16_serial_;
    static constexpr auto chamfer_flips = nk_shapes_chamfer_flips_f16_serial_;
    static constexpr auto hausdorff_flips = nk_shapes_hausdorff_flips_f16_serial_;
    static constexpr auto wasserstein_procrustes = nk_shapes_wasserstein_procrustes_f16_serial_;
    static constexpr auto gromov_wasserstein = nk_shapes_gromov_wasserstein_f16_serial_;
    static constexpr auto warping_search = nk_warpingprocrustes_search_f32_serial_;
    static constexpr auto superposition = nk_superposition_f32_serial;
};

#if NUMKONG_TARGET_NEON

/** The f16 shape kernels for Arm NEON. */
struct f16_neon_shapes_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    using scalar_t = nk::f16_t;
    using distance_t = nk_f32_t;
    using steps_t = f16_shapes_steps_t;
    static constexpr auto cast = nk_cast_neon;
    static constexpr auto pack_size = nk_shapes_cloud_bytes_f16_serial_;
    static constexpr auto pack = nk_shapes_pack_cloud_f16_neon_;
    static constexpr auto unpack = nk_shapes_unpack_f16_serial_;
    static constexpr auto chamfer_flips = nk_shapes_chamfer_flips_f16_neon_;
    static constexpr auto hausdorff_flips = nk_shapes_hausdorff_flips_f16_neon_;
    static constexpr auto wasserstein_procrustes = nk_shapes_wasserstein_procrustes_f16_neon_;
    static constexpr auto gromov_wasserstein = nk_shapes_gromov_wasserstein_f16_neon_;
    static constexpr auto warping_search = nk_warpingprocrustes_search_f32_neon_;
    static constexpr auto superposition = nk_superposition_f32_neon;
};
#else
using f16_neon_shapes_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONFHM && NUMKONG_TARGET_NEON

/** Runs @p kernel_ from a function under NEON FHM's target, as the units compile at the floor and
 *  Clang 22 crashes on a kernel forced inline there. */
template <auto kernel_>
struct neonfhm_entry_;

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+fp16+fp16fml"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+fp16+fp16fml")
#endif

template <typename result_type_, typename... arguments_types_, result_type_ (*kernel_)(arguments_types_...)>
struct neonfhm_entry_<kernel_> {
    static result_type_ invoke(arguments_types_... arguments) noexcept { return kernel_(arguments...); }
};

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

/** The f16 shape kernels for Arm NEON with FP16 multiply-accumulate: its own nearest-point kinds
 *  beside NEON's transport kinds. */
struct f16_neonfhm_shapes_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfhm_k;
    using scalar_t = nk::f16_t;
    using distance_t = nk_f32_t;
    using steps_t = f16_shapes_steps_t;
    static constexpr auto cast = nk_cast_neon;
    static constexpr auto pack_size = nk_shapes_cloud_bytes_f16_serial_;
    static constexpr auto pack = nk_shapes_pack_cloud_f16_neon_;
    static constexpr auto unpack = nk_shapes_unpack_f16_serial_;
    static constexpr auto chamfer_flips = neonfhm_entry_<nk_shapes_chamfer_flips_f16_neonfhm_>::invoke;
    static constexpr auto hausdorff_flips = neonfhm_entry_<nk_shapes_hausdorff_flips_f16_neonfhm_>::invoke;
    static constexpr auto wasserstein_procrustes = nk_shapes_wasserstein_procrustes_f16_neon_;
    static constexpr auto gromov_wasserstein = nk_shapes_gromov_wasserstein_f16_neon_;
    static constexpr auto warping_search = nk_warpingprocrustes_search_f32_neon_;
    static constexpr auto superposition = nk_superposition_f32_neon;
};
#else
using f16_neonfhm_shapes_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_HASWELL

/** The f16 shape kernels for Intel Haswell AVX2. */
struct f16_haswell_shapes_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::f16_t;
    using distance_t = nk_f32_t;
    using steps_t = f16_shapes_steps_t;
    static constexpr auto cast = nk_cast_haswell;
    static constexpr auto pack_size = nk_shapes_cloud_bytes_f16_serial_;
    static constexpr auto pack = haswell_entry_<nk_shapes_pack_cloud_f16_haswell_>::invoke;
    static constexpr auto unpack = nk_shapes_unpack_f16_serial_;
    static constexpr auto chamfer_flips = haswell_entry_<nk_shapes_chamfer_flips_f16_haswell_>::invoke;
    static constexpr auto hausdorff_flips = haswell_entry_<nk_shapes_hausdorff_flips_f16_haswell_>::invoke;
    static constexpr auto wasserstein_procrustes =
        haswell_entry_<nk_shapes_wasserstein_procrustes_f16_haswell_>::invoke;
    static constexpr auto gromov_wasserstein = haswell_entry_<nk_shapes_gromov_wasserstein_f16_haswell_>::invoke;
    static constexpr auto warping_search = haswell_entry_<nk_warpingprocrustes_search_f32_haswell_>::invoke;
    static constexpr auto superposition = nk_superposition_f32_haswell;
};
#else
using f16_haswell_shapes_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE

/** The f16 shape kernels for Intel Skylake-X AVX-512. */
struct f16_skylake_shapes_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::f16_t;
    using distance_t = nk_f32_t;
    using steps_t = f16_shapes_steps_t;
    static constexpr auto cast = nk_cast_skylake;
    static constexpr auto pack_size = nk_shapes_cloud_bytes_f16_serial_;
    static constexpr auto pack = skylake_entry_<nk_shapes_pack_cloud_f16_skylake_>::invoke;
    static constexpr auto unpack = nk_shapes_unpack_f16_serial_;
    static constexpr auto chamfer_flips = skylake_entry_<nk_shapes_chamfer_flips_f16_skylake_>::invoke;
    static constexpr auto hausdorff_flips = skylake_entry_<nk_shapes_hausdorff_flips_f16_skylake_>::invoke;
    static constexpr auto wasserstein_procrustes =
        skylake_entry_<nk_shapes_wasserstein_procrustes_f16_skylake_>::invoke;
    static constexpr auto gromov_wasserstein = skylake_entry_<nk_shapes_gromov_wasserstein_f16_skylake_>::invoke;
    static constexpr auto warping_search = skylake_entry_<nk_warpingprocrustes_search_f32_skylake_>::invoke;
    static constexpr auto superposition = nk_superposition_f32_skylake;
};
#else
using f16_skylake_shapes_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_RVV

/** The f16 shape kernels for the RISC-V Vector extension. */
struct f16_rvv_shapes_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    using scalar_t = nk::f16_t;
    using distance_t = nk_f32_t;
    using steps_t = f16_shapes_steps_t;
    static constexpr auto cast = nk_cast_rvv;
    static constexpr auto pack_size = nk_shapes_cloud_bytes_f16_serial_;
    static constexpr auto pack = rvv_entry_<nk_shapes_pack_cloud_f16_rvv_>::invoke;
    static constexpr auto unpack = nk_shapes_unpack_f16_serial_;
    static constexpr auto chamfer_flips = rvv_entry_<nk_shapes_chamfer_flips_f16_rvv_>::invoke;
    static constexpr auto hausdorff_flips = rvv_entry_<nk_shapes_hausdorff_flips_f16_rvv_>::invoke;
    static constexpr auto wasserstein_procrustes = rvv_entry_<nk_shapes_wasserstein_procrustes_f16_rvv_>::invoke;
    static constexpr auto gromov_wasserstein = rvv_entry_<nk_shapes_gromov_wasserstein_f16_rvv_>::invoke;
    static constexpr auto warping_search = rvv_entry_<nk_warpingprocrustes_search_f32_rvv_>::invoke;
    static constexpr auto superposition = nk_superposition_f32_rvv;
};
#else
using f16_rvv_shapes_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_POWERVSX

/** The f16 shape kernels for IBM Power VSX. */
struct f16_powervsx_shapes_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    using scalar_t = nk::f16_t;
    using distance_t = nk_f32_t;
    using steps_t = f16_shapes_steps_t;
    static constexpr auto cast = nk_cast_powervsx;
    static constexpr auto pack_size = nk_shapes_cloud_bytes_f16_serial_;
    static constexpr auto pack = nk_shapes_pack_cloud_f16_powervsx_;
    static constexpr auto unpack = nk_shapes_unpack_f16_serial_;
    static constexpr auto chamfer_flips = nk_shapes_chamfer_flips_f16_powervsx_;
    static constexpr auto hausdorff_flips = nk_shapes_hausdorff_flips_f16_powervsx_;
    static constexpr auto wasserstein_procrustes = nk_shapes_wasserstein_procrustes_f16_powervsx_;
    static constexpr auto gromov_wasserstein = nk_shapes_gromov_wasserstein_f16_powervsx_;
    static constexpr auto warping_search = nk_warpingprocrustes_search_f32_powervsx_;
    static constexpr auto superposition = nk_superposition_f32_powervsx;
};
#else
using f16_powervsx_shapes_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_POWERVSX

#if NUMKONG_TARGET_V128RELAXED

/** The f16 shape kernels for WebAssembly Relaxed SIMD. */
struct f16_v128relaxed_shapes_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::f16_t;
    using distance_t = nk_f32_t;
    using steps_t = f16_shapes_steps_t;
    static constexpr auto cast = nk_cast_v128relaxed;
    static constexpr auto pack_size = nk_shapes_cloud_bytes_f16_serial_;
    static constexpr auto pack = nk_shapes_pack_cloud_f16_v128relaxed_;
    static constexpr auto unpack = nk_shapes_unpack_f16_serial_;
    static constexpr auto chamfer_flips = nk_shapes_chamfer_flips_f16_v128relaxed_;
    static constexpr auto hausdorff_flips = nk_shapes_hausdorff_flips_f16_v128relaxed_;
    static constexpr auto wasserstein_procrustes = nk_shapes_wasserstein_procrustes_f16_v128relaxed_;
    static constexpr auto gromov_wasserstein = nk_shapes_gromov_wasserstein_f16_v128relaxed_;
    static constexpr auto warping_search = nk_warpingprocrustes_search_f32_v128relaxed_;
    static constexpr auto superposition = nk_superposition_f32_v128relaxed;
};
#else
using f16_v128relaxed_shapes_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

/** The widest shapes kit of @p scalar_ this build compiled in among the backends @p caps_ admits,
 *  newest first; each kit states its @c capability_k, and a stub is @c uncompiled_kit_t, so an
 *  unselected kit's body never has to exist. Only the scalars some kit stores specialize it. */
template <nk::a_shapes_dtype scalar_, nk_capability_t caps_>
struct shapes_ladder;

/** The device kit superposing ordered chains of @p scalar_ at the distance scale @p scale_type_
 *  under @p caps_ ; each GPU vendor's metric specializes it. */
template <nk::a_shapes_dtype scalar_, nk_capability_t caps_, typename scale_type_>
struct superposition_ladder;

/** The kernel kind the walk family scoring by @p kernel walks by: Chamfer's for Hausdorff, which
 *  walks on Chamfer's rung, and @p kernel itself for the others. */
constexpr u32_t shapes_family_of(nk_kernel_kind_t kernel) noexcept {
    return kernel == nk_kernel_hausdorffs_packed_k ? nk_kernel_chamfers_packed_k : kernel;
}

/** The position among @p rungs , the kernel kinds a device kit's rungs walk by, of the rung walking
 *  by @p kernel , or the count of @p rungs where none does. */
constexpr std::size_t shapes_rung_walking(std::span<u32_t const> rungs, nk_kernel_kind_t kernel) noexcept {
    std::size_t rung = 0;
    while (rung != rungs.size() && rungs[rung] != shapes_family_of(kernel)) ++rung;
    return rung;
}

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct shapes_ladder<nk::f16_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        f16_serial_shapes_kit_t,        //
        f16_skylake_shapes_kit_t,       //
        f16_haswell_shapes_kit_t,       //
        f16_neonfhm_shapes_kit_t,       //
        f16_neon_shapes_kit_t,          //
        f16_rvv_shapes_kit_t,           //
        f16_powervsx_shapes_kit_t,      //
        f16_v128relaxed_shapes_kit_t    //
        >::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct shapes_ladder<nk::f32_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        f32_serial_shapes_kit_t,        //
        f32_skylake_shapes_kit_t,       //
        f32_haswell_shapes_kit_t,       //
        f32_neon_shapes_kit_t,          //
        f32_rvv_shapes_kit_t,           //
        f32_powervsx_shapes_kit_t,      //
        f32_v128relaxed_shapes_kit_t    //
        >::type;
};

#pragma endregion Kits

#pragma region Pairs

/** One pair of clouds under the shape kind @p kernel_ , scored by the kernels of one kit over a
 *  workspace opened for the round's widest cloud. */
template <typename kit_type_, nk_kernel_kind_t kernel_>
class shapes_pair {
  public:
    using kit_t = kit_type_;
    using steps_t = typename kit_t::steps_t;
    using distance_t = typename kit_t::distance_t;

    static constexpr bool chamfers_k = kernel_ == nk_kernel_chamfers_packed_k;
    static constexpr bool hausdorffs_k = kernel_ == nk_kernel_hausdorffs_packed_k;
    static constexpr bool warps_k = kernel_ == nk_kernel_warpingprocrustes_packed_k;
    static constexpr bool matches_metrics_k = kernel_ == nk_kernel_gromovwassersteins_packed_k;
    static constexpr bool transports_k = kernel_ == nk_kernel_wassersteinprocrustes_packed_k || matches_metrics_k;
    static constexpr bool flips_k = chamfers_k || hausdorffs_k;
    static_assert(flips_k || warps_k || transports_k, "a pair scores one of five kinds");

    /**
     *  @brief Carves what the kind needs for clouds of up to @p points points from @p arena .
     *
     *  @par Statuses:
     *  - @c shape_mismatch_k The clouds pass what the kind can size.
     *  - @c out_of_memory_k The arena cannot hold the workspace.
     */
    template <typename arena_type_>
    status_t open(arena_type_& arena, std::size_t points) noexcept {
        nk_workspace_t needs {};
        if (nk_status_t const sized = size_(points, needs); sized != nk_success_k) return status_of(sized);
        workspace_bytes_ = needs.device.fastest_bytes;
        if (!workspace_bytes_) return status_code_t::success_k;
        workspace_ = reinterpret_cast<byte_t*>(arena.allocate(workspace_bytes_, nk_default_alignment_k));
        if (!workspace_) return status_code_t::out_of_memory_k;
        carve_(points);
        return status_code_t::success_k;
    }

    /** The distance between the clouds @p first and @p second pack. Chamfer's and Hausdorff's are
     *  exact up to @p radius , and past it any value past it. */
    distance_t distance(void const* first, void const* second, distance_t radius) noexcept
        requires flips_k
    {
        distance_t result = 0;
        if (!steps_t::finite(first, second, &result, nullptr)) return result;
        std::array<distance_t, 8> flips {};
        flips_(first, second, radius, flips.data());
        steps_t::best_flip(flips.data(), first, second, &result, nullptr);
        return result;
    }
    distance_t distance(void const* first, void const* second, distance_t) noexcept
        requires transports_k
    {
        distance_t result = 0;
        if (!steps_t::finite(first, second, &result, nullptr)) return result;
        typename steps_t::transport_pair_t pair;
        if (!steps_t::open_transport(&pair, first, second, &views_))
            return pair.rows == pair.columns ? 0 : std::numeric_limits<distance_t>::infinity();
        return pair.unit * transported_(pair);
    }
    distance_t distance(void const* first, void const* second, distance_t) noexcept
        requires warps_k
    {
        distance_t result = 0;
        typename steps_t::warping_pair_t pair;
        if (!steps_t::open_warping(first, second, &views_, &result, nullptr, &pair)) return result;
        kit_t::warping_search(&views_, &pair);
        steps_t::close_warping(&pair, &result, nullptr);
        return result;
    }

  private:
    byte_t* workspace_ = nullptr;
    nk_size_t workspace_bytes_ = 0;

    /** The workspace as the transport or warping kernels read it. */
    std::conditional_t<warps_k, typename steps_t::warping_t, typename steps_t::transport_t> views_ {};

    static nk_status_t size_(std::size_t points, nk_workspace_t& needs) noexcept {
        if constexpr (hausdorffs_k) return nk_success_k;
        else if constexpr (chamfers_k) return steps_t::chamfers_workspace(points, points, &needs, nullptr);
        else if constexpr (warps_k) return steps_t::warpingprocrustes_workspace(points, points, &needs, nullptr);
        else if constexpr (matches_metrics_k)
            return steps_t::gromovwassersteins_workspace(points, points, &needs, nullptr);
        else return steps_t::wassersteinprocrustes_workspace(points, points, &needs, nullptr);
    }

    void carve_(std::size_t points) noexcept {
        if constexpr (transports_k)
            steps_t::carve_transport(points, points, reinterpret_cast<nk_u8_t*>(workspace_), &views_);
        else if constexpr (warps_k) steps_t::carve_warping(points, workspace_, &views_);
    }

    /** The distance under each of the 8 flips of the principal axes. */
    void flips_(void const* first, void const* second, distance_t radius, distance_t* flips) noexcept {
        if constexpr (hausdorffs_k) kit_t::hausdorff_flips(first, second, radius, flips);
        else chamfer_flips_(kit_t::chamfer_flips, first, second, radius, flips);
    }

    /** The serial Chamfer kernel takes the packs. */
    void chamfer_flips_(void (*kernel)(void const*, void const*, distance_t, distance_t*), void const* first,
                        void const* second, distance_t radius, distance_t* flips) noexcept {
        kernel(first, second, radius, flips);
    }

    /** Every other one takes the pair opened over the shorter cloud's running minima. */
    void chamfer_flips_(void (*kernel)(typename steps_t::mutual_t const*, distance_t, distance_t*), void const* first,
                        void const* second, distance_t radius, distance_t* flips) noexcept {
        typename steps_t::mutual_t mutual;
        nk_status_t const opened = steps_t::open_mutual(first, second, workspace_, workspace_bytes_, flips, &mutual);
        if (opened == nk_success_k && mutual.outer_count) kernel(&mutual, radius, flips);
    }

    /** The root of the plan's cost, or half the root of Gromov-Wasserstein's loss. */
    distance_t transported_(typename steps_t::transport_pair_t& pair) noexcept {
        if constexpr (matches_metrics_k)
            return steps_t::square_root(
                       max_of(steps_t::gromov_loss(kit_t::gromov_wasserstein, views_, pair), distance_t(0))) /
                   2;
        else
            return steps_t::square_root(
                kit_t::wasserstein_procrustes(&views_, pair.rows, pair.columns, pair.tolerance, pair.inner));
    }
};

#pragma endregion Pairs

#pragma region Superposition

/** A superposition kind's distance scale d0 at the chains' mean length, in the pair's math. */
template <typename math_type_>
using superposition_scale_t = math_type_ (*)(math_type_ length) noexcept;

/** TM-score's distance scale for Cα backbones at mean chain length @p length, floored at 0.5. */
template <typename math_type_>
math_type_ protein_superposition_scale(math_type_ length) noexcept {
    math_type_ const scale = length > 15 ? math_type_(1.24) * std::cbrt(length - 15) - math_type_(1.8) : math_type_(0);
    return scale > math_type_(0.5) ? scale : math_type_(0.5);
}

/** US-align's distance scale for RNA C3′ traces at mean chain length @p length. */
template <typename math_type_>
math_type_ rna_superposition_scale(math_type_ length) noexcept {
    return length <= 11   ? math_type_(0.3)
           : length <= 15 ? math_type_(0.4)
           : length <= 19 ? math_type_(0.5)
           : length <= 23 ? math_type_(0.6)
           : length < 30  ? math_type_(0.7)
                          : math_type_(0.6) * std::sqrt(length - math_type_(0.5)) - math_type_(2.5);
}

/**
 *  @brief TM-align's semiglobal alignment of @p rows × @p columns @p similarities , each row over
 *      its band from @p band_begins to @p band_ends , and @p cells_per_row cells apart.
 *
 *  A row's cells start at its band's first column. A gap costs 0.6 when it opens after a match and
 *  nothing as it extends; cells outside a band read as fresh starts, ties go diagonal, then left,
 *  then up, and the traceback starts from the best cell. Takes two rows of @p values and
 *  @p matched flags, @p columns + 1 long, and a step per cell in @p steps ; writes the matched
 *  pairs first pair first and returns their count.
 */
template <typename math_type_>
std::size_t superposition_alignment(math_type_ const* similarities, std::size_t rows, std::size_t columns,
                                    std::size_t cells_per_row, nk_u32_t const* band_begins, nk_u32_t const* band_ends,
                                    math_type_* values, nk_u8_t* matched, nk_u8_t* steps, nk_u32_t* path_rows,
                                    nk_u32_t* path_columns) noexcept {
    constexpr math_type_ gap = 0.6;
    math_type_ *previous = values, *current = values + columns + 1;
    nk_u8_t *previous_matched = matched, *current_matched = matched + columns + 1;
    for (std::size_t column = 0; column <= columns; ++column)
        previous[column] = current[column] = 0, previous_matched[column] = current_matched[column] = 0;
    // Each row clears the band it held two rows ago, so cells outside a band read as fresh starts
    std::array<std::size_t, 2> stale_begins {}, stale_ends {};
    math_type_ best = 0;
    std::size_t best_row = 0, best_column = 0;
    for (std::size_t row = 0; row != rows; ++row) {
        std::size_t const begin = band_begins[row], end = band_ends[row];
        for (std::size_t column = stale_begins[row & 1]; column < stale_ends[row & 1]; ++column)
            current[column] = 0, current_matched[column] = 0;
        current[begin] = 0, current_matched[begin] = 0;
        std::size_t const row_cells = row * cells_per_row - begin;
        for (std::size_t column = begin; column != end; ++column) {
            math_type_ const diagonal = previous[column] + similarities[row_cells + column];
            math_type_ const up = previous[column + 1] - (previous_matched[column + 1] ? gap : 0);
            math_type_ const left = current[column] - (current_matched[column] ? gap : 0);
            nk_u8_t const step = diagonal >= up && diagonal >= left ? 1 : left >= up ? 3 : 2;
            math_type_ const value = step == 1 ? diagonal : step == 3 ? left : up;
            current[column + 1] = value, current_matched[column + 1] = step == 1, steps[row_cells + column] = step;
            if (value > best) best = value, best_row = row + 1, best_column = column + 1;
        }
        stale_begins[row & 1] = begin, stale_ends[row & 1] = end + 1;
        std::swap(previous, current), std::swap(previous_matched, current_matched);
    }
    std::size_t count = 0;
    for (std::size_t row = best_row, column = best_column;
         row && column && column - 1 >= band_begins[row - 1] && column - 1 < band_ends[row - 1];) {
        nk_u8_t const step = steps[(row - 1) * cells_per_row + column - 1 - band_begins[row - 1]];
        if (step == 1)
            path_rows[count] = static_cast<nk_u32_t>(--row), path_columns[count++] = static_cast<nk_u32_t>(--column);
        else if (step == 2) --row;
        else --column;
    }
    for (std::size_t low = 0, high = count; low + 1 < high; ++low, --high)
        std::swap(path_rows[low], path_rows[high - 1]), std::swap(path_columns[low], path_columns[high - 1]);
    return count;
}

/**
 *  @brief One pair of chains under the superposition kinds' metric: the column chain is moved onto
 *      the row chain, level by level, and the best saturating score of any fit is kept.
 *
 *  Points are @b [count,3] in each pack's principal frame, every chain followed by its halving
 *  levels. The buffers are one slice of the round arena, carved for the round's longest chain.
 */
template <typename kit_type_>
class superposition_pair {
  public:
    using kit_t = kit_type_;
    using scalar_t = typename kit_t::scalar_t;
    using math_t = typename kit_t::distance_t;

    /**
     *  @brief Carves the buffers for chains of up to @p points points from @p arena in one slice.
     *
     *  @par Statuses:
     *  - @c overflow_k The chains pass 32-bit point indices, or the buffers the address space.
     *  - @c out_of_memory_k The arena cannot hold the buffers.
     */
    template <typename arena_type_>
    status_t open(arena_type_& arena, std::size_t points) noexcept {
        if (points >= (std::numeric_limits<nk_u32_t>::max)()) return status_code_t::overflow_k;
        u64_t const count = max_of<std::size_t>(points, 1), cells = count * cells_per_point_k;
        u64_t const level_coordinates = 3 * (2 * count + coarse_points_k);
        std::array<u64_t, 20> const bytes {3 * count * sizeof(scalar_t),
                                           level_coordinates * sizeof(math_t),
                                           level_coordinates * sizeof(math_t),
                                           3 * count * sizeof(math_t),
                                           5 * count * sizeof(math_t),
                                           5 * count * sizeof(math_t),
                                           cells * sizeof(math_t),
                                           count * sizeof(math_t),
                                           count * sizeof(math_t),
                                           2 * (count + 1) * sizeof(math_t),
                                           count * sizeof(nk_u32_t),
                                           count * sizeof(nk_u32_t),
                                           count * sizeof(nk_u32_t),
                                           count * sizeof(nk_u32_t),
                                           count * sizeof(nk_u32_t),
                                           count * sizeof(nk_u32_t),
                                           count * sizeof(nk_u32_t),
                                           count * sizeof(nk_u32_t),
                                           2 * (count + 1) * sizeof(nk_u8_t),
                                           cells * sizeof(nk_u8_t)};
        std::array<u64_t, 20> offsets {};
        u64_t total = 0;
        for (std::size_t slice = 0; slice != bytes.size(); ++slice)
            offsets[slice] = total, total += round_up_to_multiple(bytes[slice], u64_t {nk_default_alignment_k});
        if (!std::in_range<std::size_t>(total)) return status_code_t::overflow_k;
        byte_t* const slice = reinterpret_cast<byte_t*>(
            arena.allocate(static_cast<std::size_t>(total), nk_default_alignment_k));
        if (!slice) return status_code_t::out_of_memory_k;
        unpacked_ = at_<scalar_t>(slice, offsets[0]), row_levels_ = at_<math_t>(slice, offsets[1]);
        column_levels_ = at_<math_t>(slice, offsets[2]), moved_ = at_<math_t>(slice, offsets[3]);
        row_features_ = at_<math_t>(slice, offsets[4]), column_features_ = at_<math_t>(slice, offsets[5]);
        similarities_ = at_<math_t>(slice, offsets[6]), path_similarities_ = at_<math_t>(slice, offsets[7]);
        median_values_ = at_<math_t>(slice, offsets[8]), values_ = at_<math_t>(slice, offsets[9]);
        band_begins_ = at_<nk_u32_t>(slice, offsets[10]), band_ends_ = at_<nk_u32_t>(slice, offsets[11]);
        path_rows_ = at_<nk_u32_t>(slice, offsets[12]), path_columns_ = at_<nk_u32_t>(slice, offsets[13]);
        kept_rows_ = at_<nk_u32_t>(slice, offsets[14]), kept_columns_ = at_<nk_u32_t>(slice, offsets[15]);
        fit_rows_ = at_<nk_u32_t>(slice, offsets[16]), fit_columns_ = at_<nk_u32_t>(slice, offsets[17]);
        matched_ = at_<nk_u8_t>(slice, offsets[18]), steps_ = at_<nk_u8_t>(slice, offsets[19]);
        scalar_t const largest = scalar_t::finite_max();
        record_(kit_t::cast(&largest, scalar_t::dtype(), &largest_coordinate_, math_dtype_k, 1, nullptr));
        features_stride_ = static_cast<std::size_t>(count);
        return status_code_t::success_k;
    }

    /** The distance between the chains of @p first and @p second, which must be canonical, at the
     *  distance scale @p scale . */
    math_t distance(void const* first, void const* second, superposition_scale_t<math_t> scale) noexcept {
        rows_ = widen_(first, row_levels_), columns_ = widen_(second, column_levels_);
        for (std::size_t cell = 0; cell != 3 * rows_; ++cell)
            if (std::isnan(row_levels_[cell])) return row_levels_[cell];
        for (std::size_t cell = 0; cell != 3 * columns_; ++cell)
            if (std::isnan(column_levels_[cell])) return column_levels_[cell];
        if (!rows_ || !columns_) return rows_ == columns_ ? 0 : 1;
        math_t const length = (static_cast<math_t>(rows_) + static_cast<math_t>(columns_)) / 2;
        scale_ = scale(length), inverse_scale_squared_ = 1 / (scale_ * scale_), best_ = 0;
        path_count_ = kept_count_ = 0, kept_rotation_ = {1, 0, 0, 0, 1, 0, 0, 0, 1}, kept_shift_ = {0, 0, 0};

        // Halve both chains together until the shorter fits 64 points, each level after its parent
        std::array<std::size_t, 32> level_rows {rows_}, level_columns {columns_}, row_offsets {}, column_offsets {};
        std::size_t levels = 0;
        while (min_of(level_rows[levels], level_columns[levels]) > coarse_points_k) {
            row_offsets[levels + 1] = row_offsets[levels] + level_rows[levels];
            column_offsets[levels + 1] = column_offsets[levels] + level_columns[levels];
            level_rows[levels + 1] = halve_(row_levels_ + 3 * row_offsets[levels], level_rows[levels],
                                            row_levels_ + 3 * row_offsets[levels + 1]);
            level_columns[levels + 1] = halve_(column_levels_ + 3 * column_offsets[levels], level_columns[levels],
                                               column_levels_ + 3 * column_offsets[levels + 1]);
            ++levels;
        }
        enter_(row_offsets[levels], column_offsets[levels], level_rows[levels], level_columns[levels]);
        seed_();
        while (levels--) {
            enter_(row_offsets[levels], column_offsets[levels], level_rows[levels], level_columns[levels]);
            upsampled_bands_();
            rotation_ = kept_rotation_, shift_ = kept_shift_, best_ = 0, kept_count_ = 0;
            refine_(1);
        }
        polish_();
        return 1 - best_ / length;
    }

    /** The point count of @p pack . */
    static std::size_t points(void const* pack) noexcept {
        return static_cast<std::size_t>(cloud_pose<scalar_t>(pack).points);
    }

    /** The first NumKong failure of any pair, if any. */
    nk_status_t failure() const noexcept { return failure_; }

  private:
    static constexpr nk_dtype_t math_dtype_k = std::is_same_v<math_t, nk_f32_t> ? nk_f32_k : nk_f64_k;
    static constexpr std::size_t coarse_points_k = 64;
    static constexpr std::size_t band_k = 32;

    /** Cells a row of the similarities and steps holds: the coarsest level's shorter side fits
     *  64 points, and a finer row spans its band. */
    static constexpr std::size_t cells_per_point_k = max_of(coarse_points_k, 2 * band_k + 1);
    static constexpr std::array<int, 4> proper_flips_k {0, 3, 5, 6};

    scalar_t* unpacked_ = nullptr;
    math_t *row_levels_ = nullptr, *column_levels_ = nullptr, *moved_ = nullptr;
    math_t *row_features_ = nullptr, *column_features_ = nullptr, *similarities_ = nullptr;
    math_t *path_similarities_ = nullptr, *median_values_ = nullptr, *values_ = nullptr;
    nk_u32_t *band_begins_ = nullptr, *band_ends_ = nullptr, *path_rows_ = nullptr, *path_columns_ = nullptr;
    nk_u32_t *kept_rows_ = nullptr, *kept_columns_ = nullptr, *fit_rows_ = nullptr, *fit_columns_ = nullptr;
    nk_u8_t *matched_ = nullptr, *steps_ = nullptr;
    std::size_t features_stride_ = 0, cells_per_row_ = 0;
    math_t largest_coordinate_ = 0;
    nk_status_t failure_ = nk_success_k;

    math_t const *row_points_ = nullptr, *column_points_ = nullptr;
    std::size_t rows_ = 0, columns_ = 0, path_count_ = 0, kept_count_ = 0;
    std::array<math_t, 9> rotation_ {}, kept_rotation_ {};
    std::array<math_t, 3> shift_ {}, kept_shift_ {};
    std::array<math_t, 5> feature_weights_ {};
    math_t scale_ = 1, inverse_scale_squared_ = 1, best_ = 0;

    /** The buffer at @p offset bytes into the round's @p slice . */
    template <typename value_type_>
    static value_type_* at_(byte_t* slice, u64_t offset) noexcept {
        return advance_bytes<value_type_>(slice, offset);
    }

    /**
     *  @brief Restores @p pack 's cloud into @p points in its principal frame, as the shape kinds
     *      see it, and returns its count, zero with the failure recorded when NumKong refuses.
     *
     *  A restored coordinate past the storage type's range is a packed one rounded on its way back,
     *  so it takes the largest finite value, within one storage step of the cloud's own.
     */
    nk_size_t widen_(void const* pack, math_t* points) noexcept {
        cloud_pose_t<scalar_t> const& pose = cloud_pose<scalar_t>(pack);
        nk_size_t const count = pose.points;
        if (!count) return 0;
        kit_t::unpack(pack, reinterpret_cast<typename scalar_t::raw_t*>(unpacked_));
        nk_status_t const widened = kit_t::cast(unpacked_, scalar_t::dtype(), moved_, math_dtype_k, 3 * count, nullptr);
        record_(widened);
        if (widened != nk_success_k) return 0;
        math_t const x = pose.frame[0], y = pose.frame[1], z = pose.frame[2], w = pose.frame[3];
        std::array<math_t, 9> const axes {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
                                          2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                                          2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)};
        for (nk_size_t cell = 0; cell != 3 * count; ++cell)
            if (std::isinf(moved_[cell])) moved_[cell] = std::copysign(largest_coordinate_, moved_[cell]);
        for (nk_size_t point = 0; point != count; ++point) {
            math_t const* restored = moved_ + 3 * point;
            for (int axis = 0; axis != 3; ++axis)
                points[3 * point + axis] = axes[axis * 3] * (restored[0] - pose.centroid[0]) +
                                           axes[axis * 3 + 1] * (restored[1] - pose.centroid[1]) +
                                           axes[axis * 3 + 2] * (restored[2] - pose.centroid[2]);
        }
        return count;
    }

    void record_(nk_status_t status) noexcept {
        if (failure_ == nk_success_k) failure_ = status;
    }

    void enter_(std::size_t row_offset, std::size_t column_offset, std::size_t rows, std::size_t columns) noexcept {
        row_points_ = row_levels_ + 3 * row_offset, column_points_ = column_levels_ + 3 * column_offset;
        rows_ = rows, columns_ = columns;
    }

    /** Halves @p count points into the centroids of consecutive pairs, a lone last point kept. */
    static std::size_t halve_(math_t const* points, std::size_t count, math_t* halved) noexcept {
        std::size_t const halves = (count + 1) / 2;
        for (std::size_t index = 0; index != halves; ++index) {
            std::size_t const first = 2 * index, second = first + 1 < count ? first + 1 : first;
            for (int axis = 0; axis != 3; ++axis)
                halved[3 * index + axis] = (points[3 * first + axis] + points[3 * second + axis]) / 2;
        }
        return halves;
    }

    void full_bands_() noexcept {
        for (std::size_t row = 0; row != rows_; ++row)
            band_begins_[row] = 0, band_ends_[row] = static_cast<nk_u32_t>(columns_);
        cells_per_row_ = columns_;
    }

    /** The similarity cell of @p row and @p column , which must lie in the row's band. */
    math_t& similarity_(std::size_t row, std::size_t column) noexcept {
        return similarities_[row * cells_per_row_ + column - band_begins_[row]];
    }

    /** Aligns the level over the similarities its bands hold, keeping the path. */
    void align_() noexcept {
        path_count_ = superposition_alignment(similarities_, rows_, columns_, cells_per_row_, band_begins_, band_ends_,
                                              values_, matched_, steps_, path_rows_, path_columns_);
    }

    /** Aligns by 1 / (1 + d² / d0²) between the row points and the moved column points. */
    void align_moved_() noexcept {
        for (std::size_t column = 0; column != columns_; ++column) {
            math_t const* point = column_points_ + 3 * column;
            for (int axis = 0; axis != 3; ++axis)
                moved_[3 * column + axis] = rotation_[axis * 3] * point[0] + rotation_[axis * 3 + 1] * point[1] +
                                            rotation_[axis * 3 + 2] * point[2] + shift_[axis];
        }
        for (std::size_t row = 0; row != rows_; ++row) {
            math_t const* point = row_points_ + 3 * row;
            for (std::size_t column = band_begins_[row]; column != band_ends_[row]; ++column) {
                math_t const* moved = moved_ + 3 * column;
                math_t const delta_x = point[0] - moved[0], delta_y = point[1] - moved[1];
                math_t const delta_z = point[2] - moved[2];
                similarity_(row, column) = 1 / (1 + (delta_x * delta_x + delta_y * delta_y + delta_z * delta_z) *
                                                        inverse_scale_squared_);
            }
        }
        align_();
    }

    /** Scores the path under the fit as Σ 1 / (1 + d² / d0²), keeping each pair's term. */
    math_t path_score_() noexcept {
        math_t sum = 0;
        for (std::size_t index = 0; index != path_count_; ++index) {
            math_t const *row = row_points_ + 3 * path_rows_[index],
                         *column = column_points_ + 3 * path_columns_[index];
            math_t distance_squared = 0;
            for (int axis = 0; axis != 3; ++axis) {
                math_t const delta = row[axis] -
                                     (rotation_[axis * 3] * column[0] + rotation_[axis * 3 + 1] * column[1] +
                                      rotation_[axis * 3 + 2] * column[2] + shift_[axis]);
                distance_squared += delta * delta;
            }
            math_t const similarity = 1 / (1 + distance_squared * inverse_scale_squared_);
            path_similarities_[index] = similarity, sum += similarity;
        }
        return sum;
    }

    /** Fits the column chain onto the row chain over @p count pairs of @p pair_rows and
     *  @p pair_columns . */
    void fit_pairs_(nk_u32_t const* pair_rows, nk_u32_t const* pair_columns, std::size_t count) noexcept {
        std::array<nk_f64_t, 9> rotation {};
        std::array<nk_f64_t, 3> shift {};
        nk_f64_t rmsd = 0;
        nk_status_t const fitted = kit_t::superposition(column_points_, columns_, row_points_, rows_, pair_columns,
                                                        pair_rows, count, rotation.data(), shift.data(), &rmsd,
                                                        nullptr);
        record_(fitted);
        if (fitted != nk_success_k) return;
        for (std::size_t cell = 0; cell != 9; ++cell) rotation_[cell] = static_cast<math_t>(rotation[cell]);
        for (std::size_t axis = 0; axis != 3; ++axis) shift_[axis] = static_cast<math_t>(shift[axis]);
    }

    /** Fits over the path pairs above @p threshold , or over all of them when fewer than 3 are. */
    void fit_(math_t threshold) noexcept {
        if (!path_count_) return;
        std::size_t kept = 0;
        for (std::size_t index = 0; index != path_count_; ++index) kept += path_similarities_[index] > threshold;
        bool const every = kept < 3;
        kept = 0;
        for (std::size_t index = 0; index != path_count_; ++index)
            if (every || path_similarities_[index] > threshold)
                fit_rows_[kept] = path_rows_[index], fit_columns_[kept] = path_columns_[index], ++kept;
        fit_pairs_(fit_rows_, fit_columns_, kept);
    }

    void keep_(math_t score) noexcept {
        if (!(score > best_)) return;
        best_ = score, kept_count_ = path_count_, kept_rotation_ = rotation_, kept_shift_ = shift_;
        for (std::size_t index = 0; index != path_count_; ++index)
            kept_rows_[index] = path_rows_[index], kept_columns_[index] = path_columns_[index];
    }

    /** Runs @p rounds from the fit: align, score, refit on pairs closer than d0, score again,
     *  keeping the best; returns the best score of these rounds. */
    math_t refine_(int rounds) noexcept {
        math_t best = 0;
        for (int round = 0; round != rounds; ++round) {
            align_moved_();
            math_t const aligned = path_score_();
            keep_(aligned);
            fit_(math_t(0.5));
            math_t const refit = path_score_();
            keep_(refit);
            best = max_of(best, max_of(aligned, refit));
        }
        return best;
    }

    void flip_(int flip) noexcept {
        rotation_ = {(flip & 1) ? math_t(-1) : math_t(1), 0, 0, 0, (flip & 2) ? math_t(-1) : math_t(1), 0, 0, 0,
                     (flip & 4) ? math_t(-1) : math_t(1)};
        shift_ = {0, 0, 0};
    }

    /** The signed volume of the tetrahedron of the 4 consecutive points from @p first . */
    static math_t signed_volume_(math_t const* first) noexcept {
        std::array<math_t, 9> edges;
        for (int edge = 0; edge != 3; ++edge)
            for (int axis = 0; axis != 3; ++axis) edges[edge * 3 + axis] = first[3 * (edge + 1) + axis] - first[axis];
        return (edges[0] * (edges[4] * edges[8] - edges[5] * edges[7]) -
                edges[1] * (edges[3] * edges[8] - edges[5] * edges[6]) +
                edges[2] * (edges[3] * edges[7] - edges[4] * edges[6])) /
               6;
    }

    /** Five rotation-free features of every point: the distances 2, 3 and 4 further along the
     *  chain, or back from its end, the signed volume of 4 consecutive points, and how many
     *  neighbours lie within 10. */
    void features_(math_t const* points, std::size_t count, math_t* features) const noexcept {
        // The longest step between neighbours bounds how fast the chain can come back within 10
        math_t longest_step = 0;
        for (std::size_t index = 0; index + 1 < count; ++index) {
            math_t const *point = points + 3 * index, delta_x = point[3] - point[0], delta_y = point[4] - point[1];
            math_t const delta_z = point[5] - point[2];
            longest_step = max_of(longest_step, std::sqrt(delta_x * delta_x + delta_y * delta_y + delta_z * delta_z));
        }
        longest_step *= math_t(1.00001);
        for (std::size_t index = 0; index != count; ++index) {
            math_t const* point = points + 3 * index;
            for (std::size_t offset = 2; offset != 5; ++offset) {
                std::size_t const partner = index + offset < count ? index + offset
                                            : index >= offset      ? index - offset
                                                                   : index;
                math_t const *other = points + 3 * partner, delta_x = other[0] - point[0],
                             delta_y = other[1] - point[1], delta_z = other[2] - point[2];
                features[(offset - 2) * features_stride_ + index] = std::sqrt(delta_x * delta_x + delta_y * delta_y +
                                                                              delta_z * delta_z);
            }
            features[3 * features_stride_ + index] =
                count >= 4 ? signed_volume_(points + 3 * (index + 3 < count ? index : count - 4)) : 0;
            std::size_t neighbours = 0;
            for (std::size_t other = 0; other < count;) {
                math_t const delta_x = points[3 * other] - point[0], delta_y = points[3 * other + 1] - point[1];
                math_t const delta_z = points[3 * other + 2] - point[2];
                math_t const squared = delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
                if (squared < 100) {
                    neighbours += other != index, ++other;
                    continue;
                }
                // Later points stay past 10 while the distance left exceeds their steps, and a
                // rounding margin keeps the count exactly the full scan's
                math_t const distance = std::sqrt(squared);
                math_t const slack = distance - 10 - math_t(1e-3) - distance * math_t(1e-5);
                math_t const skippable = longest_step > 0 && slack > 0 ? slack / longest_step : 0;
                other += 1 + (skippable < static_cast<math_t>(count) ? static_cast<std::size_t>(skippable) : count);
            }
            features[4 * features_stride_ + index] = static_cast<math_t>(neighbours);
        }
    }

    /** The feature similarity of @p row and @p column , by the inverse pooled variances. */
    math_t feature_similarity_(std::size_t row, std::size_t column) const noexcept {
        math_t exponent = 0;
        for (std::size_t feature = 0; feature != 5; ++feature) {
            math_t const delta = row_features_[feature * features_stride_ + row] -
                                 column_features_[feature * features_stride_ + column];
            exponent += feature_weights_[feature] * delta * delta;
        }
        return std::exp(-exponent);
    }

    /** The lower median of the path's feature similarities, kept as its pairs' similarities. */
    math_t path_feature_median_() noexcept {
        for (std::size_t index = 0; index != path_count_; ++index)
            path_similarities_[index] = median_values_[index] = feature_similarity_(path_rows_[index],
                                                                                    path_columns_[index]);
        if (!path_count_) return 0;
        std::size_t low = 0, high = path_count_ - 1, wanted = (path_count_ - 1) / 2;
        while (low < high) {
            std::size_t const middle = (low + high) / 2;
            math_t const pivot = median_values_[middle];
            median_values_[middle] = median_values_[high], median_values_[high] = pivot;
            std::size_t store = low;
            for (std::size_t index = low; index != high; ++index)
                if (median_values_[index] < pivot) std::swap(median_values_[index], median_values_[store++]);
            median_values_[high] = median_values_[store], median_values_[store] = pivot;
            if (wanted == store) break;
            if (wanted < store) high = store - 1;
            else low = store + 1;
        }
        return median_values_[wanted];
    }

    /** Weighs each feature by the inverse of its variance pooled over both chains, or by 1 where
     *  that variance vanishes or its inverse overflows. */
    void feature_weights_from_variances_() noexcept {
        for (std::size_t feature = 0; feature != 5; ++feature) {
            math_t pooled = 0;
            std::array<math_t const*, 2> const sides {row_features_ + feature * features_stride_,
                                                      column_features_ + feature * features_stride_};
            std::array<std::size_t, 2> const counts {rows_, columns_};
            for (std::size_t side = 0; side != 2; ++side) {
                math_t sum = 0, deviations = 0;
                for (std::size_t index = 0; index != counts[side]; ++index) sum += sides[side][index];
                math_t const mean = sum / static_cast<math_t>(counts[side]);
                for (std::size_t index = 0; index != counts[side]; ++index)
                    deviations += (sides[side][index] - mean) * (sides[side][index] - mean);
                pooled += deviations / static_cast<math_t>(counts[side]) / 2;
            }
            math_t const inverse = pooled > 0 ? 1 / pooled : 1;
            feature_weights_[feature] = std::isinf(inverse) ? 1 : inverse;
        }
    }

    /** At the coarsest level: the local-feature path's fit and the 4 proper flips each take one
     *  round, and the best two take two more. */
    void seed_() noexcept {
        features_(row_points_, rows_, row_features_);
        features_(column_points_, columns_, column_features_);
        feature_weights_from_variances_();
        full_bands_();
        for (std::size_t row = 0; row != rows_; ++row)
            for (std::size_t column = 0; column != columns_; ++column)
                similarity_(row, column) = feature_similarity_(row, column);
        align_();
        math_t const median = path_feature_median_();
        flip_(0);
        fit_(median);
        std::array<std::array<math_t, 9>, 5> rotations;
        std::array<std::array<math_t, 3>, 5> shifts;
        std::array<math_t, 5> scores;
        for (std::size_t seed = 0; seed != 5; ++seed) {
            if (seed) flip_(proper_flips_k[seed - 1]);
            scores[seed] = refine_(1), rotations[seed] = rotation_, shifts[seed] = shift_;
        }
        std::size_t first = 0, second = 1;
        if (scores[second] > scores[first]) first = 1, second = 0;
        for (std::size_t seed = 2; seed != 5; ++seed)
            if (scores[seed] > scores[first]) second = first, first = seed;
            else if (scores[seed] > scores[second]) second = seed;
        for (std::size_t survivor : {first, second})
            rotation_ = rotations[survivor], shift_ = shifts[survivor], refine_(2);
    }

    /** Bands each row ±32 around the kept path of the level above, rows between kept pairs on the
     *  line joining them. */
    void upsampled_bands_() noexcept {
        nk_u32_t* centers = band_begins_;
        nk_u32_t const unset = (std::numeric_limits<nk_u32_t>::max)();
        for (std::size_t row = 0; row != rows_; ++row) centers[row] = unset;
        for (std::size_t index = 0; index != kept_count_; ++index) {
            std::size_t const row = 2 * std::size_t {kept_rows_[index]},
                              column = 2 * std::size_t {kept_columns_[index]};
            for (std::size_t half = 0; half != 2; ++half)
                if (row + half < rows_)
                    centers[row + half] = static_cast<nk_u32_t>(column + half < columns_ ? column + half
                                                                                         : columns_ - 1);
        }
        std::size_t anchor = rows_;
        for (std::size_t row = 0; row != rows_ && anchor == rows_; ++row)
            if (centers[row] != unset) anchor = row;
        if (anchor == rows_)
            for (std::size_t row = 0; row != rows_; ++row)
                centers[row] = static_cast<nk_u32_t>(u64_t {row} * columns_ / rows_);
        else {
            for (std::size_t row = 0; row != anchor; ++row)
                centers[row] = centers[anchor] > anchor - row ? static_cast<nk_u32_t>(centers[anchor] - (anchor - row))
                                                              : 0;
            std::size_t last = anchor;
            for (std::size_t row = anchor + 1; row != rows_; ++row) {
                if (centers[row] == unset) continue;
                u64_t const run = row - last;
                for (std::size_t between = last + 1; between != row; ++between) {
                    u64_t const offset = between - last;
                    centers[between] = static_cast<nk_u32_t>(
                        (u64_t {centers[last]} * (run - offset) + u64_t {centers[row]} * offset) / run);
                }
                last = row;
            }
            for (std::size_t row = last + 1; row != rows_; ++row) {
                std::size_t const center = centers[last] + (row - last);
                centers[row] = static_cast<nk_u32_t>(center < columns_ ? center : columns_ - 1);
            }
        }
        for (std::size_t row = 0; row != rows_; ++row) {
            std::size_t const center = centers[row];
            band_begins_[row] = static_cast<nk_u32_t>(center > band_k ? center - band_k : 0);
            band_ends_[row] = static_cast<nk_u32_t>(center + band_k + 1 < columns_ ? center + band_k + 1 : columns_);
        }
        cells_per_row_ = min_of(2 * band_k + 1, columns_);
    }

    /** Fits the @p count path pairs from @p first , then refits on the path's pairs above
     *  @p threshold up to 20 times while the score rises, keeping the best. */
    void refit_fragment_(std::size_t first, std::size_t count, math_t threshold) noexcept {
        fit_pairs_(path_rows_ + first, path_columns_ + first, count);
        math_t previous = 0;
        for (int iteration = 0; iteration != 20; ++iteration) {
            math_t const score = path_score_();
            if (!(score > previous)) return;
            previous = score, best_ = max_of(best_, score);
            fit_(threshold);
        }
    }

    /** Polishes the kept path's superposition as the TM-score program does: fits fragments of it,
     *  halving from the whole path to an eighth of it or 8 pairs, each moved by half its length,
     *  then refits each on the pairs within d0 clamped to [4.5, 8] until the score stops rising. */
    void polish_() noexcept {
        std::size_t const count = kept_count_;
        if (count < 3) return;
        for (std::size_t index = 0; index != count; ++index)
            path_rows_[index] = kept_rows_[index], path_columns_[index] = kept_columns_[index];
        path_count_ = count;
        math_t const cutoff = scale_ < math_t(4.5) ? math_t(4.5) : scale_ > math_t(8) ? math_t(8) : scale_;
        math_t const threshold = 1 / (1 + cutoff * cutoff * inverse_scale_squared_);
        std::size_t const shortest = count / 8 > 8 ? count / 8 : 8;
        for (std::size_t fragment = count; fragment >= shortest || fragment == count; fragment /= 2) {
            std::size_t const step = fragment / 2 ? fragment / 2 : 1;
            for (std::size_t start = 0; start + fragment <= count; start += step)
                refit_fragment_(count - start - fragment, fragment, threshold);
        }
    }
};

#pragma endregion Superposition

#pragma region Metric

/** One stored cloud's pack as a batched round reads a query: the pack the kernels take, none for a
 *  value holding other than one cloud, and its points, which size the workspace. */
struct pack_view_t {
    void const* pack = nullptr;
    std::size_t points = 0;
};

/**
 *  @brief The shape kind @p kernel_ over one quad of candidates: @c reset views the query pack,
 *      @c push stages up to a quad and then refuses, and @c drain scores what staged.
 *
 *  A viewed pack stays valid until the drain that closes its quad, as the metric concept
 *  promises; a @b [points,3] cloud is packed into @c round_arena_, which every drain rewinds.
 *  Only the kernels of @p kernel_ are named, so a metric of one kind compiles none of the others;
 *  the superposition kind requires its distance scale @p scale_ .
 */
template <typename kit_type_, nk_kernel_kind_t kernel_, typename allocator_type_ = forkunion_allocator_t,
          superposition_scale_t<typename kit_type_::distance_t> scale_ = nullptr>
    requires(kernel_ != nk_kernel_superposition_k || scale_ != nullptr)
class shapes_metric {
  public:
    using kit_t = kit_type_;
    using scalar_t = typename kit_t::scalar_t;
    using distance_t = typename kit_t::distance_t;
    using allocator_t = allocator_type_;
    using is_transparent = void;

    /** The flat form a batched round hands @ref reset for each stored value: its one pack. */
    using query_view_t = pack_view_t;
    template <typename value_allocator_type_>
    static query_view_t query_view(shapes_packed_matrix<scalar_t, value_allocator_type_> const& value) noexcept {
        return {value.size() == 1 ? value[0] : nullptr, value.max_points()};
    }

  private:

    /** The query packs of the last @c reset, one or a batch. */
    growing_buffer<void const*, allocator_t> queries_;

    /** The quad's candidate packs in push order. */
    quad<void const*> staged_packs_;

    /** How many of @c staged_packs_ this quad filled. */
    std::size_t staged_count_ = 0;

    /** The most points in the query or any candidate since @c reset, which sizes the workspace. */
    std::size_t widest_points_ = 0;

    /** The packs of staged clouds and the kernels' workspace, rewound by every drain. */
    growing_arena<allocator_t> round_arena_;

    /** How the last @ref reset or @ref drain fared. */
    status_t last_status_ = status_code_t::success_k;

  public:
    explicit shapes_metric(allocator_t const& allocator) noexcept : queries_(allocator), round_arena_(allocator) {}
    shapes_metric(shapes_metric const&) = delete;
    shapes_metric& operator=(shapes_metric const&) = delete;
    shapes_metric(shapes_metric&&) noexcept = default;
    shapes_metric& operator=(shapes_metric&&) noexcept = default;

    /** How the last @ref reset or @ref drain fared, the only place a failure surfaces, since the
     *  scoring verbs answer nothing by contract. */
    status_t status() const noexcept { return last_status_; }

    /** Opens a quad for @p query, which must hold exactly one cloud. */
    template <typename query_allocator_type_>
    void reset(shapes_packed_matrix<scalar_t, query_allocator_type_> const& query) noexcept {
        query_view_t const view = query_view(query);
        open_batch_(std::span<query_view_t const> {&view, 1});
    }

    /** Opens rounds scoring every query of @p queries at once, each holding exactly one cloud, so
     *  each @ref drain writes @b [queries,candidates]. */
    template <typename query_allocator_type_>
    void reset(std::span<shapes_packed_matrix<scalar_t, query_allocator_type_> const> queries) noexcept {
        open_batch_(queries);
    }

    /** Opens rounds scoring every pack of @p queries at once, as the span of stored values does. */
    void reset(std::span<query_view_t const> queries) noexcept { open_batch_(queries); }

    /** Stages one candidate's pack, or refuses once the quad is full. */
    template <typename value_allocator_type_>
    basic::metric_staging_t push(shapes_packed_matrix<scalar_t, value_allocator_type_> const& candidate) noexcept {
        if (staged_count_ == staged_packs_.size()) return basic::metric_staging_t::refused_k;
        staged_packs_[staged_count_++] = candidate[0];
        widest_points_ = max_of(widest_points_, candidate.max_points());
        return basic::metric_staging_t::staged_k;
    }

    /** Packs a @b [points,3] @p cloud into the arena and stages it, or refuses once the quad is
     *  full. A pack that fails leaves the quad failed, as @ref status reports. */
    basic::metric_staging_t push(nk::matrix_view<scalar_t> cloud) noexcept {
        if (staged_count_ == staged_packs_.size()) return basic::metric_staging_t::refused_k;
        std::size_t const points = cloud.extent(0);
        nk_size_t pack_bytes = 0;
        if (nk_status_t const sized = kit_t::pack_size(points, &pack_bytes); sized != nk_success_k)
            return last_status_ = status_of(sized), basic::metric_staging_t::refused_k;
        void* const pack = round_arena_.allocate(pack_bytes, nk_default_alignment_k);
        if (!pack) return last_status_ = status_code_t::out_of_memory_k, basic::metric_staging_t::refused_k;
        if (status_t const packed = status_of(kit_t::pack(cloud.raw_values_data(), points, pack)); failed(packed))
            last_status_ = packed;
        staged_packs_[staged_count_++] = pack;
        widest_points_ = max_of(widest_points_, points);
        return basic::metric_staging_t::staged_k;
    }

    /**
     *  @brief Scores the quad within @p radius into @p distances and closes it.
     *
     *  A failed quad reports the largest finite distance, so full candidates reject it and unfilled
     *  ones admit it last; @ref status is the only signal.
     *
     *  @param[out] distances One slot per staged candidate, in push order, for every query,
     *      query-major.
     *  @param[in] radius Chamfer and Hausdorff distances up to it are exact; past it, any value
     *      past it. The transport and ordered kinds ignore it and evaluate every candidate.
     */
    void drain(std::span<distance_t> distances, distance_t radius) noexcept {
        if (succeeded(last_status_) && staged_count_) last_status_ = score_(distances.data(), radius);
        if (failed(last_status_))
            for (distance_t& distance : distances) distance = (std::numeric_limits<distance_t>::max)();
        staged_count_ = 0, round_arena_.clear();
    }

  private:

    /** Gathers the pack of every query @p queries holds. */
    template <typename query_type_>
    void open_batch_(std::span<query_type_ const> queries) noexcept {
        staged_count_ = 0, round_arena_.clear(), queries_.clear(), widest_points_ = 0;
        last_status_ = queries_.reserve(queries.size());
        for (std::size_t query = 0; succeeded(last_status_) && query != queries.size(); ++query)
            add_query_(queries[query]);
    }

    /** Files the one cloud of @p query in the batch's table, within its reservation. */
    template <typename query_allocator_type_>
    void add_query_(shapes_packed_matrix<scalar_t, query_allocator_type_> const& query) noexcept {
        add_query_(query_view(query));
    }
    void add_query_(query_view_t query) noexcept {
        if (!query.pack) last_status_ = status_code_t::shape_mismatch_k;
        else {
            queries_.push_back_reserved(query.pack);
            widest_points_ = max_of(widest_points_, query.points);
        }
    }

    /** Scores every query against the quad into @p results , @b [queries,candidates], by pairs. */
    status_t score_(distance_t* results, distance_t radius) noexcept
        requires(kernel_ != nk_kernel_superposition_k)
    {
        shapes_pair<kit_t, kernel_> pair;
        if (status_t const opened = pair.open(round_arena_, widest_points_); failed(opened)) return opened;
        for (std::size_t query = 0; query != queries_.size(); ++query)
            for (std::size_t candidate = 0; candidate != staged_count_; ++candidate)
                *results++ = pair.distance(queries_[query], staged_packs_[candidate], radius);
        return status_code_t::success_k;
    }

    /**
     *  @brief Scores every query against the quad into @p results, @b [queries,candidates], by the
     *      superposition schedule in the round arena.
     *
     *  Each pair is canonical, the chain with fewer points first and then the smaller pack bytes,
     *  so the distance is symmetric bit for bit.
     */
    status_t score_(distance_t* results, distance_t) noexcept
        requires(kernel_ == nk_kernel_superposition_k)
    {
        superposition_pair<kit_t> pair;
        std::size_t const count = staged_count_;
        std::size_t widest = 0;
        for (std::size_t query = 0; query != queries_.size(); ++query)
            widest = max_of(widest, pair.points(queries_[query]));
        for (std::size_t candidate = 0; candidate != count; ++candidate)
            widest = max_of(widest, pair.points(staged_packs_[candidate]));
        if (pair.failure() != nk_success_k) return status_of(pair.failure());
        if (status_t const opened = pair.open(round_arena_, widest); failed(opened)) return opened;
        for (std::size_t query = 0; query != queries_.size(); ++query)
            for (std::size_t candidate = 0; candidate != count; ++candidate) {
                void const *first = queries_[query], *second = staged_packs_[candidate];
                std::size_t const first_points = pair.points(first), second_points = pair.points(second);
                nk_size_t pack_bytes = 0;
                nk_status_t const sized = first_points == second_points ? kit_t::pack_size(first_points, &pack_bytes)
                                                                        : nk_success_k;
                if (sized != nk_success_k) return status_of(sized);
                bool const swapped = second_points < first_points ||
                                     (first_points == second_points && std::memcmp(second, first, pack_bytes) < 0);
                results[query * count + candidate] = pair.distance(swapped ? second : first, swapped ? first : second,
                                                                   scale_);
            }
        return status_of(pair.failure());
    }
};

#pragma endregion Metric

} // namespace unum::usearch::shapes
