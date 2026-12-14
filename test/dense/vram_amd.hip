/**
 *  @file test/dense/vram_amd.hip
 *  @author Ash Vardanian
 *  @date October 11, 2026
 *  @brief The AMD suite's entry for the one VRAM runner: selects the device, then runs the dense
 *      rung cases and the sequence, shapes and geospatial cases.
 *
 *  Compiled host-only by HIP-Clang into the cells' index types; @c vram_kernels_amd.hip includes it
 *  and compiles the cells' kernels device-only into the suite's own code object.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build
#include <fmt/format.h>

#include <usearch_features.h> // `sequence_metrics_compiled_k` & kin - the members a build keeps

#include <dense/verb_shapes.hpp>      // `a_dense_shard_searcher` & kin - the shapes the cells assert
#include <dense/vram_attend_sink.cuh> // `dense_vram_attend_sink_t` & kin - the sinks the attend cells fold into

#include "usearch/dense/vram_amd_index.hip"

#include "vram_index.cuh"
#include "vram_indexes.cuh"

namespace unum::usearch::dense {
using test::dense::dense_amd_capabilities_k;
} // namespace unum::usearch::dense

namespace unum::usearch::test::dense {

using shapes_cell_t = vram_cell<gpu_vendor_t::amd_k, nk_bf16_k, nk_kernel_dot_k>;
static_assert(a_dense_shard_searcher<typename shapes_cell_t::index_t> &&
                  a_dense_shard_multiplier<typename shapes_cell_t::index_t> &&
                  a_dense_shard_attender<typename shapes_cell_t::index_t, dense_vram_attend_sink_t> &&
                  a_dense_shard_writer<typename shapes_cell_t::index_t>,
              "The AMD shard takes every dense verb in the shape every residency shares");
static_assert(a_writable_sharded_dense_index<typename shapes_cell_t::indexes_t>,
              "The AMD tower takes every sharded verb in the shape every residency shares");

extern "C" byte_t const test_vram_amd_bundle_start[], test_vram_amd_bundle_end[];

/** The suite's code object, bf16's kernels and its attends over the test sinks. */
struct dense_amd_attend_code_object_t {
    inline static constexpr nk_capability_t capability_k = dense_amd_capabilities_k;
    static bytes_view_t bytes() noexcept { return {test_vram_amd_bundle_start, test_vram_amd_bundle_end}; }
};

/** @ref dense_expect_vram_attend through the suite's code object, its sink's records copied back
 *  after every walk. */
void test_dense_vram_attend(u64_t seed, hip_executor_t& executor) {
    using index_t = vram_amd_index<nk_bf16_k, dense_amd_attend_code_object_t, fu::standard_yield_t, dummy_cache_hints_t,
                                   counting_hip_allocator_t, counting_hip_allocator_t, hip_device_allocator_t>;
    hip_executor_t::stream_t& stream = executor.stream(0);
    hip_api_t const& api = gpu_drivers().hip;
    auto make_index = [&](allocation_ledger_t& ledger, nk_kernel_kind_t kernel, typename index_t::geometry_t geometry) {
        counting_hip_allocator_t const allocator {ledger, stream.handle.api(), test::gpu_drivers().extensions.hip,
                                                  static_cast<int>(stream.ordinal)};
        return std::unique_ptr<index_t>(new (std::nothrow) index_t(kernel, geometry, allocator, allocator));
    };
    typename index_t::traversal_context_t context {hip_device_allocator_t {stream}};
    hip_device_arena_t arena {stream};
    byte_t* const records = arena.template allocate<byte_t>(dense_attend_records_bytes_k);
    if (!expect_true(records != nullptr)) return;
    auto sink_of = [&](u32_t sated_after, std::size_t heads_count = dense_attend_heads_k) {
        return dense_vram_attend_sink_t {records, static_cast<u32_t>(heads_count), dense_attend_clustered_nodes_k,
                                         sated_after};
    };
    auto copy = [&](void* target, void const* source, std::size_t bytes) noexcept {
        return api.copy(target, source, bytes, hip_copy_default_k) == hip_success_k;
    };
    auto final_ranks_sink_of = [&](u32_t final_ranks) {
        return dense_vram_final_ranks_sink_t {sink_of(0), final_ranks};
    };
    dense_expect_vram_attend<index_t>(make_index, context, records, sink_of, copy, seed, final_ranks_sink_of);
}

void run_vram_amd_cases(gpu_device_t const& device) {
    int const ordinal = static_cast<int>(device.vendor_ordinal);
    hip_api_t const& api = gpu_drivers().hip;
    if (!expect_true(hip_set_device(api, ordinal) == hip_success_k, "ROCm device #{} does not answer", ordinal)) return;
    fmt::println("- ROCm: device #{} {}, gfx {}.{}, {}-lane waves, {} compute units, {} MiB", ordinal, device.name,
                 device.architecture_major, device.architecture_minor, device.warp_lanes, device.compute_units,
                 device.memory_bytes >> 20);
    auto [executor, spawn_status] = spawn_harness_executor<hip_executor_t>(std::span<int const> {&ordinal, 1});
    if (!expect_true(succeeded(spawn_status), "ROCm device #{} opens no stream", ordinal)) return;
    run_vram_indexes_cases(executor);
    u64_t const seed = test_run.settings.seed;
    run_test_case("test_dense_vram_attend(rocm)", test_dense_vram_attend, seed, executor);
    // Cells link against kept members' GPU kits; among shapes, only Chamfer and Hausdorff have any.
    if constexpr (sequence_metrics_compiled_k != 0) test::sequence::run_sequence_vram_cases<hip_executor_t>(device);
    if constexpr (shapes_metric_compiled(usearch_shapes_metric_chamfer_k) ||
                  shapes_metric_compiled(usearch_shapes_metric_hausdorff_k))
        test::shapes::run_shapes_vram_cases<hip_executor_t>(device);
    if constexpr (geospatial_relations_compiled_k != 0)
        test::geospatial::run_geospatial_vram_cases<hip_executor_t>(device);
}

static bool const vram_amd_registered = (registered_suites({gpu_vendor_t::amd_k, &run_vram_amd_cases}), true);

} // namespace unum::usearch::test::dense
