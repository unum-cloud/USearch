/**
 *  @file test/sequence/vram_kernels_nvidia.cu
 *  @author Ash Vardanian
 *  @date November 18, 2026
 *  @brief The NVIDIA suite's device entry: the kernel scoring alignment candidate pairs with the
 *      single scorer twice and the paired scorer once, compiled by NVCC device-only into the
 *      suite's own fatbin.
 *
 *  @c vram_index.cpp, compiled host-only, finds the kernel by its unmangled name.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build
#include "usearch/sequence/vram_nvidia_metric.cuh"

namespace unum::usearch::sequence {

/** A warp per task @c t: lays out sequence @c 3t of @p tape, sequence @c i spanning @c offsets[i]
 *  to @c offsets[i+1], as a query under @p costs in its own @p span_bytes of @p spans, the last
 *  @p scratch_bytes of which it scores in, then scores it against sequences @c 3t+1 and @c 3t+2
 *  under @c radii[2t] and @c radii[2t+1], into @c distances[6t] onwards: the single scorer's two,
 *  the paired one's, then the sketch distances from sketch @c 3t of @p sketches to sketches @c 3t+1
 *  and @c 3t+2, each @p sketch_bytes long. */
extern "C" __global__ void alignment_pairs_kernel(byte_t const* costs, byte_t const* tape, u32_t const* offsets,
                                                  u32_t const* radii, byte_t* spans, u32_t span_bytes,
                                                  u32_t scratch_bytes, u32_t* distances, byte_t const* sketches,
                                                  u32_t sketch_bytes) {
    constexpr u32_t rows_k = vram_alignment_rows_k[std::size(vram_alignment_rows_k) - 1];
    u32_t const task = blockIdx.x, lane = threadIdx.x;
    auto const entry = [&](u32_t sequence) noexcept {
        return vram_bytes_view_u32_t {tape + offsets[sequence], offsets[sequence + 1] - offsets[sequence]};
    };
    byte_t* const span = spans + std::size_t {task} * span_bytes;
    vram_bytes_span_u32_t const scratch {span + span_bytes - scratch_bytes, scratch_bytes};
    cuda_alignment_query_t const query = cuda_alignment_prepare_ampere(costs, entry(3 * task), span, lane);
    u32_t const first_radius = radii[2 * task], second_radius = radii[2 * task + 1];
    u32_t const first = cuda_alignment_score_ampere<rows_k>(query, entry(3 * task + 1), first_radius, scratch, lane);
    u32_t const second = cuda_alignment_score_ampere<rows_k>(query, entry(3 * task + 2), second_radius, scratch, lane);
    basic::vram_distance_pair<u32_t> const paired = cuda_alignment_score_pair_ampere<rows_k>(
        query, entry(3 * task + 1), entry(3 * task + 2), first_radius, second_radius, scratch, lane);
    if (lane) return;
    distances[6 * task] = first, distances[6 * task + 1] = second;
    distances[6 * task + 2] = paired.first, distances[6 * task + 3] = paired.second;
    byte_t const* const query_sketch = sketches + std::size_t {3 * task} * sketch_bytes;
    distances[6 * task + 4] = cuda_smooth_distance_ampere(query_sketch, query_sketch + sketch_bytes, sketch_bytes);
    distances[6 * task + 5] = cuda_smooth_distance_ampere(query_sketch, query_sketch + 2 * sketch_bytes, sketch_bytes);
}

} // namespace unum::usearch::sequence
