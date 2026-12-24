/**
 *  @file test/dense/ram_nvfp4.cpp
 *  @author Ash Vardanian
 *  @date December 9, 2026
 *  @brief The nvfp4 cells of the CPU-resident dense residency: the metric, the shared suites and
 *      the block-scaled checks.
 *
 *  CMake compiles the unit only when @c USEARCH_DENSE_DTYPES keeps nvfp4, and the unit registers
 *  itself with the runner, which names no dtype.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build
#include "ram_index.hpp"
#include "ram_indexes.hpp"
#include "ram_metric.hpp"

namespace unum::usearch::test::dense {

static void run_ram_nvfp4_cases(gpu_device_t const&) {
    u64_t const seed = test_run.settings.seed;
    run_test_case("test_ram_metric<nk::nvfp4_t>", test_ram_metric<nk::nvfp4_t>);
    run_test_case("test_ram_index_configuration<nk_nvfp4_k, nk_kernel_angular_k>",
                  test_ram_index_configuration<nk_nvfp4_k, nk_kernel_angular_k>, seed);
    run_test_case("test_ram_indexes_configuration<nk_nvfp4_k, nk_kernel_angular_k>",
                  test_ram_indexes_configuration<nk_nvfp4_k, nk_kernel_angular_k>, seed);
    run_test_case("test_dense_nvfp4", test_dense_nvfp4<ram_indexes_for<nk_nvfp4_k, cpu_class_t::serial_k>>, seed);
    run_test_case("test_ram_scan_configuration<nk_nvfp4_k, nk_kernel_dot_k, cpu_class_t::intel_sapphire_k>",
                  test_ram_scan_configuration<nk_nvfp4_k, nk_kernel_dot_k, cpu_class_t::intel_sapphire_k>, seed);
}

static bool const ram_nvfp4_registered = (registered_suites({gpu_vendor_t::unknown_k, &run_ram_nvfp4_cases}), true);

} // namespace unum::usearch::test::dense
