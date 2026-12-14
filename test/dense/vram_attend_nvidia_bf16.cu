/**
 *  @file test/dense/vram_attend_nvidia_bf16.cu
 *  @author Ash Vardanian
 *  @date December 8, 2026
 *  @brief The NVIDIA suite's bf16 fatbin, compiled by NVCC device-only: every bf16 kernel of the
 *      class the suite runs, and its attends over @c dense_vram_attend_sink_t and
 *      @c dense_vram_final_ranks_sink_t.
 *
 *  An attend's sink spells itself into the kernel's name, so the library's class fatbins hold none
 *  over a test's sink; @c vram_nvidia.cpp loads this one for its bf16 attend cell.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "classes.hpp"                         // `cuda_class_capabilities_k`
#include "usearch/dense/vram_nvidia_index.cuh" // `dense::cuda_instantiate`

#include "vram_attend_sink.cuh"

template __device__ void
us::dense::cuda_instantiate<cuda_class_capabilities_k, nk_bf16_k, us::test::dense::dense_vram_attend_sink_t,
                            us::test::dense::dense_vram_final_ranks_sink_t>();
