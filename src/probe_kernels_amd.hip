/**
 *  @file src/probe_kernels_amd.hip
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief The one empty kernel each AMD class's probe holds, so the device listing asks the
 *      driver whether a class runs without reading any modality's code object.
 *
 *  HIP-Clang compiles it device-only, once per kept class with that class's processors.
 */

extern "C" __global__ void usearch_probe_kernel() {}
