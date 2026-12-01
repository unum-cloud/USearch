/**
 *  @file src/shapes/vram_kernels_nvidia_wasserstein_procrustes_f16.cu
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief The f16 Wasserstein-Procrustes kernels of one NVIDIA class, under its ceiling.
 *
 *  NVCC compiles it device-only once per class into the class's f16 Wasserstein-Procrustes fatbin:
 *  the family's walks and the kernels loading values beside them, so an index walking by
 *  Wasserstein-Procrustes loads no other family's fatbin.
 */
#include "usearch/shapes/vram_nvidia_metric.cuh" // `shapes::cuda_instantiate_family`, the NVIDIA rungs
#include "shapes_kits.hpp"                       // `shapes_vram_kit`
#include "classes.hpp"                           // `cuda_class_k`

template __device__ void us::shapes::cuda_instantiate_family<shapes_vram_kit<nk::f16_t, cuda_class_k>, util::u32_t,
                                                             nk_kernel_wassersteinprocrustes_packed_k>();
