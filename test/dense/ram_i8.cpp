/**
 *  @file test/dense/ram_i8.cpp
 *  @author Ash Vardanian
 *  @date July 23, 2026
 *  @brief The i8 cells of the CPU-resident dense residency: the cases every dtype runs, and
 *      the kits that finalize i8 from row sums.
 *
 *  CMake compiles the unit only when @c USEARCH_DENSE_DTYPES keeps i8, and the unit registers
 *  itself with the runner, which names no dtype.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build
#include "ram_indexes.hpp"

namespace unum::usearch::test::dense {

static void run_ram_i8_cases(gpu_device_t const&) {
    run_ram_dtype_cases<nk::i8_t>();
    run_ram_indexes_case<nk_i8_k, nk_kernel_dot_k, cpu_class_t::intel_icelake_k>(); // saves the row sums as norms
    run_ram_scan_case<nk_i8_k, nk_kernel_dot_k, cpu_class_t::apple_m2_k>();
    run_ram_scan_case<nk_i8_k, nk_kernel_dot_k, cpu_class_t::intel_icelake_k>();
    run_ram_scan_case<nk_i8_k, nk_kernel_dot_k, cpu_class_t::loongson_3a6000_k>();
}

static bool const ram_i8_registered = (registered_suites({gpu_vendor_t::unknown_k, &run_ram_i8_cases}), true);

} // namespace unum::usearch::test::dense
