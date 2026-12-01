/**
 *  @file src/shapes/vram_variants_amd.hip
 *  @author Ash Vardanian
 *  @date November 16, 2026
 *  @brief The AMD unit of the shapes kits: every kind needs nothing past each class's wavefront and
 *      scans, so one unit serves every AMD class, compiled once per class it is kept for, under that
 *      class's ceiling.
 *
 *  HIP-Clang compiles it host-only, where its tables instantiate the faces of the kept kinds and
 *  name each family's code object per dtype, linked in beside it; HIP-Clang compiles the
 *  @c vram_kernels_amd_<family>_<dtype>.hip of every kept family device-only into those code
 *  objects, once per class, the nearest family's as @c vram_kernels_amd_<dtype>.hip .
 */
#include <bit> // `std::popcount` - the kept widths per family

#include "shapes_specializations.cuh"
#include "usearch/shapes/vram_amd_metric.hip"

/** The bounds of every kept family's code objects over the widths @c USEARCH_SHAPES_DTYPES keeps,
 *  linked in as raw bytes from the table CMake writes for the class this unit compiles as; the
 *  other classes' tables stay unreferenced. */
extern "C" util::byte_t const* const shapes_amd_cdna3_bundles[];
extern "C" util::byte_t const* const shapes_amd_cdna4_bundles[];
extern "C" util::byte_t const* const shapes_amd_cdna5_bundles[];
template <gpu_class_t gpu_class_>
util::byte_t const* const* shapes_bundles() noexcept {
    if constexpr (gpu_class_ == gpu_class_t::amd_cdna5_k) return shapes_amd_cdna5_bundles;
    else if constexpr (gpu_class_ == gpu_class_t::amd_cdna4_k) return shapes_amd_cdna4_bundles;
    else return shapes_amd_cdna3_bundles;
}

/** A family's code object over @p dtype_ : its pair of bounds in the table, which holds the kept
 *  families alone in the order of their metrics, the kept f16 then f32 bundle of each. */
template <gpu_class_t gpu_class_, nk_dtype_t dtype_, util::u32_t family_>
util::bytes_view_t shapes_amd_code_object<gpu_class_, dtype_, family_>::bytes() noexcept {
    util::byte_t const* const* const bounds = shapes_bundles<gpu_class_>();
    std::size_t const widths = std::popcount(shapes_dtypes_compiled_k);
    std::size_t const bundle = widths * shapes_family_rank(family_) +
                               (dtype_ == nk_f32_k && shapes_dtype_compiled(usearch_scalar_f16_k));
    return {bounds[2 * bundle], bounds[2 * bundle + 1]};
}

/*  Instantiated outright, since a Release build inlines every call here and the suite's shards
 *  call them too. */
template struct shapes_amd_code_object<hip_class_k, nk_f16_k, nk_kernel_chamfers_packed_k>;
template struct shapes_amd_code_object<hip_class_k, nk_f16_k, nk_kernel_gromovwassersteins_packed_k>;
template struct shapes_amd_code_object<hip_class_k, nk_f16_k, nk_kernel_wassersteinprocrustes_packed_k>;
template struct shapes_amd_code_object<hip_class_k, nk_f32_k, nk_kernel_chamfers_packed_k>;
template struct shapes_amd_code_object<hip_class_k, nk_f32_k, nk_kernel_gromovwassersteins_packed_k>;
template struct shapes_amd_code_object<hip_class_k, nk_f32_k, nk_kernel_wassersteinprocrustes_packed_k>;
template struct shapes_amd_code_object<hip_class_k, nk_f16_k, nk_kernel_warpingprocrustes_packed_k>;
template struct shapes_amd_code_object<hip_class_k, nk_f32_k, nk_kernel_warpingprocrustes_packed_k>;
template struct shapes_amd_code_object<hip_class_k, nk_f16_k, nk_kernel_superposition_k>;
template struct shapes_amd_code_object<hip_class_k, nk_f32_k, nk_kernel_superposition_k>;
template struct basic_class_tables<shapes_traits_t, vendored_residency_t::vram_amd_k, hip_class_k>;
