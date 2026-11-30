/**
 *  @file src/probe_kernels_nvidia.cu
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief The one empty kernel each NVIDIA class's probe holds, so the device listing asks the
 *      driver whether a class runs without reading any modality's fatbin.
 *
 *  NVCC compiles it device-only, once per kept class with that class's codes.
 */

extern "C" __global__ void usearch_probe_kernel() {}
