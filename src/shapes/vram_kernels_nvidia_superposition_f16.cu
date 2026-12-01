/**
 *  @file src/shapes/vram_kernels_nvidia_superposition_f16.cu
 *  @author Ash Vardanian
 *  @date December 1, 2026
 *  @brief The f16 protein and RNA superposition kernels of one NVIDIA class, each kind only where
 *      the build keeps it.
 */
#include "usearch/shapes/vram_nvidia_metric.cuh" // `shapes::cuda_instantiate_family`, the superposition kits
#include "shapes_kits.hpp"                       // `superposition_vram_kit`
#include "classes.hpp"                           // `cuda_class_k`

/** Instantiates the kernels of the superposition kind @p metric_ at @p scale_type_ , if the build keeps it. */
template <usearch_shapes_metric_t metric_, typename scale_type_>
__device__ void cuda_instantiate_kept() noexcept {
    if constexpr (shapes_metric_compiled(metric_))
        us::shapes::cuda_instantiate_family<superposition_vram_kit<nk::f16_t, cuda_class_k, scale_type_>, util::u32_t,
                                            nk_kernel_superposition_k>();
}

template __device__ void
cuda_instantiate_kept<usearch_shapes_metric_protein_superposition_k, us::shapes::protein_superposition_scale_t>();
template __device__ void
cuda_instantiate_kept<usearch_shapes_metric_rna_superposition_k, us::shapes::rna_superposition_scale_t>();
