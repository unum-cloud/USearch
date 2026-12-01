/**
 *  @file src/shapes/vram_kernels_nvidia_f16.cu
 *  @author Ash Vardanian
 *  @date October 15, 2026
 *  @brief The f16 Chamfer and Hausdorff kernels of one NVIDIA class, under that class's ceiling.
 *
 *  NVCC compiles it device-only once per class, with the class's codes and class target, into the
 *  class's f16 fatbin of the family: the Ampere floor or a monoversioned build's one class, which
 *  @c vram_variants_nvidia.cpp finds linked in beside its variants, and a multiversioned build's
 *  datacenter Blackwell, which @c vram_variants_nvidia_blackwell.cpp finds.
 */
#include "usearch/shapes/vram_nvidia_metric.cuh" // `shapes::cuda_instantiate_family`, the NVIDIA rungs
#include "shapes_kits.hpp"                       // `shapes_vram_kit`
#include "classes.hpp"                           // `cuda_class_k`

template __device__ void us::shapes::cuda_instantiate_family<shapes_vram_kit<nk::f16_t, cuda_class_k>, util::u32_t,
                                                             nk_kernel_chamfers_packed_k>();
