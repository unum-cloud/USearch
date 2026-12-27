/**
 *  @file test/dense/vram_nvidia.cpp
 *  @author Ash Vardanian
 *  @date July 22, 2026
 *  @brief The NVIDIA suite's entry for the one VRAM runner: selects the device, then runs the dense
 *      rung cases and every modality's VRAM cases.
 *
 *  Clang compiles it host-only into the cells' index types, whose kernels the library builds into
 *  its class fatbins, but for the attend cells', which the suite's own fatbins hold.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build
#include <fmt/format.h> // `fmt::println` - printed reports

#include <usearch_features.h> // `sequence_metrics_compiled_k` & kin - the members a build keeps

#include <dense/verb_shapes.hpp>      // `a_dense_shard_searcher` & kin - the shapes the cells assert
#include <dense/vram_attend_sink.cuh> // `dense_vram_attend_sink_t` & kin - the sinks the attend cells fold into

#include "usearch/dense/vram_nvidia_index.cuh" // `vram_nvidia_index` - the index under test

#include "vram_index.cuh"   // `dense_expect_vram_attend` - one shard's scenarios
#include "vram_indexes.cuh" // `run_vram_indexes_cases` - the sharded scenarios

namespace unum::usearch::dense {

using test::dense::counting_cuda_allocator_t;

template struct vram_nvidia_index<nk_bf16_k, dense_nvidia_fatbin<cuda_class_k, nk_bf16_k>, fu::standard_yield_t,
                                  dummy_cache_hints_t, counting_cuda_allocator_t, counting_cuda_allocator_t,
                                  cuda_device_allocator_t>;
template struct vram_nvidia_indexes<uuid128_t, nk_bf16_k, dense_nvidia_fatbin<cuda_class_k, nk_bf16_k>>;

using shapes_index_t = vram_nvidia_index<nk_bf16_k, dense_nvidia_fatbin<cuda_class_k, nk_bf16_k>, fu::standard_yield_t>;
using shapes_indexes_t = vram_nvidia_indexes<uuid128_t, nk_bf16_k, dense_nvidia_fatbin<cuda_class_k, nk_bf16_k>>;
static_assert(test::dense::a_dense_shard_searcher<shapes_index_t> &&
                  test::dense::a_dense_shard_multiplier<shapes_index_t> &&
                  test::dense::a_dense_shard_attender<shapes_index_t, test::dense::dense_vram_attend_sink_t> &&
                  test::dense::a_dense_shard_writer<shapes_index_t>,
              "The NVIDIA shard takes every dense verb in the shape every residency shares");
static_assert(a_writable_sharded_dense_index<shapes_indexes_t>,
              "The NVIDIA tower takes every sharded verb in the shape every residency shares");

} // namespace unum::usearch::dense

namespace unum::usearch::test::dense {

extern "C" byte_t const test_vram_attend_bf16_bundle_start[], test_vram_attend_bf16_bundle_end[];

/** The suite's bf16 fatbin, its attends over the test sinks. */
struct dense_nvidia_attend_fatbin_t {
    inline static constexpr nk_capability_t capability_k = cuda_class_capabilities_k;
    static bytes_view_t bytes() noexcept {
        return {test_vram_attend_bf16_bundle_start, test_vram_attend_bf16_bundle_end};
    }
};

/** @ref dense_expect_vram_attend through the suite's fatbin, its sink's records copied back after
 *  every walk. */
void test_dense_vram_attend(u64_t seed, cuda_executor_t& executor) {
    using index_t =
        vram_nvidia_index<nk_bf16_k, dense_nvidia_attend_fatbin_t, fu::standard_yield_t, dummy_cache_hints_t,
                          counting_cuda_allocator_t, counting_cuda_allocator_t, cuda_device_allocator_t>;
    cuda_executor_t::stream_t& stream = executor.stream(0);
    cuda_api_t const& api = test::gpu_drivers().cuda;
    auto make_index = [&](allocation_ledger_t& ledger, nk_kernel_kind_t kernel, typename index_t::geometry_t geometry) {
        counting_cuda_allocator_t const allocator {ledger, stream.handle.api(), test::gpu_drivers().extensions.cuda,
                                                   static_cast<int>(stream.ordinal)};
        return std::unique_ptr<index_t>(new (std::nothrow) index_t(kernel, geometry, allocator, allocator));
    };
    typename index_t::traversal_context_t context {cuda_device_allocator_t {stream}};
    cuda_device_arena_t arena {stream};
    byte_t* const records = arena.template allocate<byte_t>(dense_attend_records_bytes_k);
    if (!expect_true(records != nullptr)) return;
    auto sink_of = [&](u32_t sated_after, std::size_t heads_count = dense_attend_heads_k) {
        return dense_vram_attend_sink_t {records, static_cast<u32_t>(heads_count), dense_attend_clustered_nodes_k,
                                         sated_after};
    };
    auto copy = [&](void* target, void const* source, std::size_t bytes) noexcept {
        return cuda_copy(api, target, source, bytes) == cuda_success_k;
    };
    auto final_ranks_sink_of = [&](u32_t final_ranks, std::size_t heads_count = dense_attend_heads_k) {
        return dense_vram_final_ranks_sink_t {sink_of(0, heads_count), final_ranks};
    };
    dense_expect_vram_attend<index_t>(make_index, context, records, sink_of, copy, seed, final_ranks_sink_of);
}

/** A loaded driver table opens no device until something names one, and then only that one, so a
 *  process holds no memory on the devices it never uses. */
void test_cuda_lazy_contexts(int ordinal) {
    cuda_api_t api = cuda_api_t::load();
    if (!expect_true(static_cast<bool>(api), "The CUDA driver reloads")) return;
    expect_equal(cuda_set_device(api, ordinal), cuda_error_invalid_device_k);
    expect_equal(api.retain_device(-1), cuda_error_invalid_device_k);
    if (!expect_equal(api.retain_device(ordinal), cuda_success_k)) return;
    expect_equal(api.retain_device(ordinal), cuda_success_k);
    expect_equal(cuda_set_device(api, ordinal), cuda_success_k);
    for (std::size_t other = 0; other != gpu_devices_capacity_k; ++other)
        expect_true((cuda_primary_context(api, other) != nullptr) == (other == static_cast<std::size_t>(ordinal)),
                    "Only device #{} opens, not #{}", ordinal, other);
    // Gives back this table's retain, leaving the harness's own.
    int device = 0;
    expect_equal(api.get_device(&device, ordinal), cuda_success_k);
    expect_equal(api.release_primary_context(device), cuda_success_k);
}

void run_vram_nvidia_cases(gpu_device_t const& device) {
    int const ordinal = static_cast<int>(device.vendor_ordinal);
    cuda_api_t& api = test::gpu_drivers().cuda;
    if (!expect_true(api.retain_device(ordinal) == cuda_success_k && cuda_set_device(api, ordinal) == cuda_success_k,
                     "CUDA device #{} does not answer", ordinal))
        return;
    fmt::println("- CUDA: {} sm_{}{} #{}, {} SMs, {} MiB", device.name, device.architecture_major,
                 device.architecture_minor, ordinal, device.compute_units, device.memory_bytes >> 20);
    run_test_case("test_cuda_lazy_contexts", test_cuda_lazy_contexts, ordinal);
    auto [executor, spawn_status] = spawn_harness_executor<cuda_executor_t>(std::span<int const> {&ordinal, 1});
    if (!expect_true(succeeded(spawn_status), "CUDA device #{} opens no stream", ordinal)) return;
    if (dense_nvidia_runs(device)) {
        run_vram_indexes_cases(executor);
        u64_t const seed = test_run.settings.seed;
        run_test_case("test_dense_vram_attend(cuda)", test_dense_vram_attend, seed, executor);
    }
    else
        run_test_case("run_vram_indexes_cases(gpu_vendor_t::nvidia_k)",
                      [] { return case_result_t::skipped(needs_dense_nvidia_class_k); });
    // Cells link against kept members' GPU kits.
    if constexpr (sequence_metrics_compiled_k != 0) test::sequence::run_sequence_vram_cases<cuda_executor_t>(device);
    if constexpr (shapes_metrics_compiled_k != 0) test::shapes::run_shapes_vram_cases<cuda_executor_t>(device);
    if constexpr (geospatial_relations_compiled_k != 0)
        test::geospatial::run_geospatial_vram_cases<cuda_executor_t>(device);
}

static bool const vram_nvidia_registered = (registered_suites({gpu_vendor_t::nvidia_k, &run_vram_nvidia_cases}), true);

} // namespace unum::usearch::test::dense
