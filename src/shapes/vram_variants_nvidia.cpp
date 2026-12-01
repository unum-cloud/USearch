/**
 *  @file src/shapes/vram_variants_nvidia.cpp
 *  @author Ash Vardanian
 *  @date October 15, 2026
 *  @brief The NVIDIA unit of the shapes kits: all four kinds need nothing past the Ampere floor,
 *      so one unit serves every NVIDIA class, compiled as the Ampere floor or as a monoversioned
 *      build's one class.
 *
 *  Clang compiles it host-only, where its tables instantiate the faces of the kept kinds and name
 *  each family's fatbin per dtype, linked in beside it; NVCC compiles the
 *  @c vram_kernels_nvidia_<family>_<dtype>.cu of every kept family device-only into those fatbins,
 *  the nearest family's as @c vram_kernels_nvidia_<dtype>.cu .
 */
#include <bit> // `std::popcount` - the kept widths per family

#include "shapes_specializations.cuh"
#include "usearch/shapes/vram_nvidia_metric.cuh"

/** The bounds of every kept family's fatbins over the widths @c USEARCH_SHAPES_DTYPES keeps, linked
 *  in as raw bytes from the table CMake writes for the class this unit compiles as; the other
 *  classes' tables stay unreferenced. */
extern "C" util::byte_t const* const shapes_nvidia_ampere_bundles[];
extern "C" util::byte_t const* const shapes_nvidia_ada_bundles[];
extern "C" util::byte_t const* const shapes_nvidia_hopper_bundles[];
extern "C" util::byte_t const* const shapes_nvidia_blackwell_bundles[];
extern "C" util::byte_t const* const shapes_nvidia_blackwellrtx_bundles[];
template <gpu_class_t gpu_class_>
util::byte_t const* const* shapes_bundles() noexcept {
    if constexpr (gpu_class_ == gpu_class_t::nvidia_ada_k) return shapes_nvidia_ada_bundles;
    else if constexpr (gpu_class_ == gpu_class_t::nvidia_hopper_k) return shapes_nvidia_hopper_bundles;
    else if constexpr (gpu_class_ == gpu_class_t::nvidia_blackwell_k) return shapes_nvidia_blackwell_bundles;
    else if constexpr (gpu_class_ == gpu_class_t::nvidia_blackwellrtx_k) return shapes_nvidia_blackwellrtx_bundles;
    else return shapes_nvidia_ampere_bundles;
}

/** A family's fatbin over @p dtype_ : its pair of bounds in the table, which holds the kept
 *  families alone in the order of their metrics, the kept f16 then f32 bundle of each. */
template <gpu_class_t gpu_class_, nk_dtype_t dtype_, util::u32_t family_>
util::bytes_view_t shapes_nvidia_fatbin<gpu_class_, dtype_, family_>::bytes() noexcept {
    util::byte_t const* const* const bounds = shapes_bundles<gpu_class_>();
    std::size_t const widths = std::popcount(shapes_dtypes_compiled_k);
    std::size_t const bundle = widths * shapes_family_rank(family_) +
                               (dtype_ == nk_f32_k && shapes_dtype_compiled(usearch_scalar_f16_k));
    return {bounds[2 * bundle], bounds[2 * bundle + 1]};
}

/*  Instantiated outright, since a Release build inlines every call here and the suite's shards
 *  call them too. */
template struct shapes_nvidia_fatbin<cuda_class_k, nk_f16_k, nk_kernel_chamfers_packed_k>;
template struct shapes_nvidia_fatbin<cuda_class_k, nk_f16_k, nk_kernel_gromovwassersteins_packed_k>;
template struct shapes_nvidia_fatbin<cuda_class_k, nk_f16_k, nk_kernel_wassersteinprocrustes_packed_k>;
template struct shapes_nvidia_fatbin<cuda_class_k, nk_f32_k, nk_kernel_chamfers_packed_k>;
template struct shapes_nvidia_fatbin<cuda_class_k, nk_f32_k, nk_kernel_gromovwassersteins_packed_k>;
template struct shapes_nvidia_fatbin<cuda_class_k, nk_f32_k, nk_kernel_wassersteinprocrustes_packed_k>;
template struct shapes_nvidia_fatbin<cuda_class_k, nk_f16_k, nk_kernel_warpingprocrustes_packed_k>;
template struct shapes_nvidia_fatbin<cuda_class_k, nk_f32_k, nk_kernel_warpingprocrustes_packed_k>;
template struct shapes_nvidia_fatbin<cuda_class_k, nk_f16_k, nk_kernel_superposition_k>;
template struct shapes_nvidia_fatbin<cuda_class_k, nk_f32_k, nk_kernel_superposition_k>;
template struct basic_class_tables<shapes_traits_t, vendored_residency_t::vram_nvidia_k, cuda_class_k>;
