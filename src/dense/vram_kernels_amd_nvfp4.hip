/**
 *  @file src/dense/vram_kernels_amd_nvfp4.hip
 *  @author Ash Vardanian
 *  @date December 9, 2026
 *  @brief The nvfp4 kernels of one AMD class, under that class's ceiling.
 *
 *  HIP-Clang compiles it device-only once per class, with the class's processors and NumKong
 *  target, into the class's nvfp4 code object, which @c vram_variants_amd_<class>.hip finds
 *  linked in beside its variants.
 */
#include "classes.hpp"                      // `hip_class_capabilities_k`
#include "usearch/dense/vram_amd_index.hip" // `dense::amd_instantiate`

template void us::dense::amd_instantiate<hip_class_capabilities_k, nk_nvfp4_k>();
