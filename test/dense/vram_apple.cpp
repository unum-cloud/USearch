/**
 *  @file test/dense/vram_apple.cpp
 *  @author Ash Vardanian
 *  @date October 11, 2026
 *  @brief The Apple suite's entry for the one VRAM runner: selects the device, then runs the dense
 *      rung cases and the attend case over the Apple index and the basic modalities' cases.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <fmt/format.h> // `fmt::println` - what a case measured

#include <usearch_features.h> // `sequence_metrics_compiled_k` & kin - the members a build keeps

#include "vram_index.cuh"   // `dense_expect_vram_attend` - one shard's scenarios
#include "vram_indexes.cuh" // `run_vram_indexes_cases` - the sharded scenarios
#include "verb_shapes.hpp"  // `a_dense_shard_searcher` - the verbs' shapes

namespace unum::usearch::test::dense {

using apple_bf16_cell_t = vram_cell<gpu_vendor_t::apple_k, nk_bf16_k, nk_kernel_dot_k>;
static_assert(a_dense_shard_searcher<apple_bf16_cell_t::index_t>,
              "Apple searches in the latency and batch shapes every residency shares");
static_assert(a_dense_shard_multiplier<apple_bf16_cell_t::index_t>,
              "Apple multiplies in the latency and batch shapes every residency shares");
static_assert(a_dense_shard_attender<apple_bf16_cell_t::index_t, dense_metal_attend_sink_t>,
              "Apple attends in the latency and batch shapes every residency shares");
static_assert(a_dense_shard_writer<apple_bf16_cell_t::index_t>,
              "Apple inserts one row or a batch in the shapes every writing residency shares");
static_assert(a_writable_sharded_dense_index<apple_bf16_cell_t::indexes_t>,
              "The Apple tower reads and writes in the order every sharded residency shares");

/** @ref dense_expect_vram_attend through @ref dense_metal_attend_sink_t, whose records the host
 *  reads in place. */
void test_dense_vram_attend(u64_t seed, metal_executor_t& executor) {
    using cell_t = vram_cell<gpu_vendor_t::apple_k, nk_bf16_k, nk_kernel_dot_k>;
    using index_t = typename cell_t::index_t;
    metal_executor_t::stream_t const& stream = executor.stream(0);
    auto make_index = [&](allocation_ledger_t& ledger, nk_kernel_kind_t kernel, typename index_t::geometry_t geometry) {
        counting_metal_allocator_t const allocator {
            ledger,
            metal_unified_allocator_t {*stream.handle.context(), static_cast<int>(stream.ordinal), *stream.kernels}};
        return std::unique_ptr<index_t>(new (std::nothrow) index_t(kernel, geometry, allocator, allocator));
    };
    typename index_t::traversal_context_t context = cell_t {stream}.context();
    metal_buffer_t const records = metal_allocate(*stream.handle.context(), dense_attend_records_bytes_k);
    if (!expect_true(static_cast<bool>(records))) return;
    auto sink_of = [&](u32_t sated_after, std::size_t heads_count = dense_attend_heads_k) {
        return dense_metal_attend_sink_t {&records, static_cast<u32_t>(heads_count), dense_attend_clustered_nodes_k,
                                          sated_after};
    };
    auto copy = [](void* target, void const* source, std::size_t bytes) noexcept {
        std::memcpy(target, source, bytes);
        return true;
    };
    auto final_ranks_sink_of = [&](u32_t final_ranks, std::size_t heads_count = dense_attend_heads_k) {
        return dense_metal_final_ranks_sink_t {sink_of(0, heads_count), final_ranks};
    };
    dense_expect_vram_attend<index_t>(make_index, context, records.host, sink_of, copy, seed, final_ranks_sink_of);
}

void run_vram_apple_cases(gpu_device_t const& device) {
    int const ordinal = static_cast<int>(device.vendor_ordinal);
    fmt::println("- Metal: device #{} {}, Apple{} family, {} compute units, {} MiB", ordinal, device.name,
                 device.architecture_major, device.compute_units, device.memory_bytes >> 20);
    auto [executor, spawn_status] = spawn_harness_executor<metal_executor_t>(std::span<int const> {&ordinal, 1});
    if (!expect_true(succeeded(spawn_status), "Metal device #{} opens no queue", ordinal)) return;
    run_vram_indexes_cases(executor);
    run_test_case("test_dense_vram_attend(metal)", test_dense_vram_attend, test_run.settings.seed, executor);
    // Cells link against kept members' GPU kits.
    if constexpr (sequence_metrics_compiled_k != 0) test::sequence::run_sequence_vram_cases<metal_executor_t>(device);
    if constexpr (shapes_metrics_compiled_k != 0) test::shapes::run_shapes_vram_cases<metal_executor_t>(device);
    if constexpr (geospatial_relations_compiled_k != 0)
        test::geospatial::run_geospatial_vram_cases<metal_executor_t>(device);
}

static bool const vram_apple_registered = (registered_suites({gpu_vendor_t::apple_k, &run_vram_apple_cases}), true);

} // namespace unum::usearch::test::dense
