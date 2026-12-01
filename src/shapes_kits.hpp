/**
 *  @file src/shapes_kits.hpp
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief The kit the shapes kernels score with on a GPU class, and the device code each vendor's
 *      class unit embeds for it.
 *
 *  The class units, the device kernel units and the tests name the same kits and device code
 *  through it, so none of them restates a ladder pick.
 */
#pragma once

#include <cstddef> // `std::size_t`

#include <usearch_features.h> // `shapes_metric_compiled` - generated from `cmake/usearch_features.cmake`

#include <numkong/capabilities.h> // `nk_kernel_chamfers_packed_k` & kin - the walk families
#include <numkong/types.h>        // `nk_dtype_t`

#include "usearch/shapes/ram_metric.hpp" // `shapes_ladder`

#include "classes.hpp" // `gpu_class_t`, `numkong_capabilities_of`

/** The kit packs of @p scalar_type_ score with on a GPU of @p gpu_class_, its ladder's pick at the
 *  class's NumKong mask; the vendor's metric header supplies the rungs. */
template <typename scalar_type_, gpu_class_t gpu_class_>
using shapes_vram_kit = typename us::shapes::shapes_ladder<scalar_type_, numkong_capabilities_of(gpu_class_)>::kit_t;

/** The kit ordered chains of @p scalar_type_ superpose with at the scale @p scale_type_ on a GPU of
 *  @p gpu_class_ , its ladder's pick at the class's NumKong mask. */
template <typename scalar_type_, gpu_class_t gpu_class_, typename scale_type_>
using superposition_vram_kit =
    typename us::shapes::superposition_ladder<scalar_type_, numkong_capabilities_of(gpu_class_), scale_type_>::kit_t;

/** The kernel kinds the walk families of the shapes metrics walk by, in the order of their
 *  metrics' C values, as a class's bundle table keeps them: Chamfer's, serving Hausdorff too,
 *  then Gromov-Wasserstein's, Wasserstein-Procrustes', Warping-Procrustes' and superposition's. */
inline constexpr util::u32_t shapes_families_k[] = {nk_kernel_chamfers_packed_k, nk_kernel_gromovwassersteins_packed_k,
                                                    nk_kernel_wassersteinprocrustes_packed_k,
                                                    nk_kernel_warpingprocrustes_packed_k, nk_kernel_superposition_k};

/** Whether the build keeps a metric of the walk family walking by @p family . */
constexpr bool shapes_family_kept(util::u32_t family) noexcept {
    if (family == nk_kernel_chamfers_packed_k)
        return shapes_metric_compiled(usearch_shapes_metric_chamfer_k) ||
               shapes_metric_compiled(usearch_shapes_metric_hausdorff_k);
    if (family == nk_kernel_gromovwassersteins_packed_k)
        return shapes_metric_compiled(usearch_shapes_metric_gromov_wasserstein_k);
    if (family == nk_kernel_warpingprocrustes_packed_k)
        return shapes_metric_compiled(usearch_shapes_metric_warping_procrustes_k);
    if (family == nk_kernel_superposition_k)
        return shapes_metric_compiled(usearch_shapes_metric_protein_superposition_k) ||
               shapes_metric_compiled(usearch_shapes_metric_rna_superposition_k);
    return family == nk_kernel_wassersteinprocrustes_packed_k &&
           shapes_metric_compiled(usearch_shapes_metric_wasserstein_procrustes_k);
}

/** The kept walk families a class's bundle table lists before the one walking by @p family . */
constexpr std::size_t shapes_family_rank(util::u32_t family) noexcept {
    std::size_t rank = 0;
    for (util::u32_t const listed : shapes_families_k) {
        if (listed == family) break;
        rank += shapes_family_kept(listed);
    }
    return rank;
}

/** One class's shapes kits over one dtype as the fatbin of the walk family walking by the kernel
 *  kind @p family_ : the walks of its one rung and the kernels loading its values, defined in its
 *  class unit, @c src/shapes/vram_variants_nvidia.cpp for the floor or a monoversioned build's one
 *  class, beside the bytes it embeds. */
template <gpu_class_t gpu_class_, nk_dtype_t dtype_, util::u32_t family_>
struct shapes_nvidia_fatbin {
    inline static constexpr util::u32_t rungs_k[] = {family_};
    static util::bytes_view_t bytes() noexcept;
};

/** One class's shapes kits over one dtype as the code object of the walk family walking by the
 *  kernel kind @p family_ : the walks of its one rung and the kernels loading its values, defined
 *  in its class unit, @c src/shapes/vram_variants_amd.hip, beside the bytes it embeds. */
template <gpu_class_t gpu_class_, nk_dtype_t dtype_, util::u32_t family_>
struct shapes_amd_code_object {
    inline static constexpr nk_capability_t capability_k = numkong_capabilities_of(gpu_class_);
    inline static constexpr util::u32_t rungs_k[] = {family_};
    static util::bytes_view_t bytes() noexcept;
};
