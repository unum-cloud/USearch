/**
 *  @file src/shapes/vram_kernels_nvidia_f32.cu
 *  @author Ash Vardanian
 *  @date October 15, 2026
 *  @brief The f32 Chamfer and Hausdorff kernels at the Ampere floor, or the one class of a
 *      monoversioned build.
 *
 *  NVCC compiles it device-only into the family's f32 fatbin, which @c vram_variants_nvidia.cpp
 *  finds linked in beside its variants.
 */
#include "usearch/shapes/vram_nvidia_metric.cuh" // `shapes::cuda_instantiate_family`, the NVIDIA rungs
#include "shapes_kits.hpp"                       // `shapes_vram_kit`
#include "classes.hpp"                           // `cuda_class_k`

template __device__ void us::shapes::cuda_instantiate_family<shapes_vram_kit<nk::f32_t, cuda_class_k>, util::u32_t,
                                                             nk_kernel_chamfers_packed_k>();
