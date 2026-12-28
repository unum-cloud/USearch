/**
 *  @file test/dense/ram_nvfp4.cpp
 *  @author Ash Vardanian
 *  @date December 9, 2026
 *  @brief The nvfp4 cells of the CPU-resident dense residency: the cases every dtype runs,
 *      and the block-scaled checks.
 *
 *  CMake compiles the unit only when @c USEARCH_DENSE_DTYPES keeps nvfp4, and the unit registers
 *  itself with the runner, which names no dtype.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build
#include "ram_indexes.hpp"

namespace unum::usearch::test::dense {

static void run_ram_nvfp4_cases(gpu_device_t const&) {
    run_ram_dtype_cases<nk::nvfp4_t>();
    run_test_case("test_dense_nvfp4", test_dense_nvfp4<ram_indexes_for<nk_nvfp4_k, cpu_class_t::serial_k>>,
                  test_run.settings.seed);
    run_ram_scan_case<nk_nvfp4_k, nk_kernel_dot_k, cpu_class_t::intel_sapphire_k>(); // AMX
}

static bool const ram_nvfp4_registered = (registered_suites({gpu_vendor_t::unknown_k, &run_ram_nvfp4_cases}), true);

} // namespace unum::usearch::test::dense
