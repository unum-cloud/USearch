/**
 *  @file test/dense/vram_kernels_amd.hip
 *  @author Ash Vardanian
 *  @date October 16, 2026
 *  @brief The AMD suite's device entry: the bf16 attend cell's kernels, its attends over the test
 *      sinks, and the sequence cells' pairs kernel, compiled by HIP-Clang device-only into the
 *      suite's own code object.
 *
 *  HIP-Clang refuses a kernel's address in device code, so @c amd_instantiate takes it from a host
 *  function, which only this device-only pass compiles; @c vram_amd.hip, compiled host-only, never
 *  names them.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build
#include "vram_amd.hip"
#include "sequence/vram_kernels_amd.hip"

namespace unum::usearch::dense {

template void amd_instantiate<dense_amd_capabilities_k, nk_bf16_k, test::dense::dense_vram_attend_sink_t,
                              test::dense::dense_vram_final_ranks_sink_t>();

} // namespace unum::usearch::dense
