/**
 *  @file test/dense/ram_u8.cpp
 *  @author Ash Vardanian
 *  @date July 23, 2026
 *  @brief The u8 cells of the CPU-resident dense residency: the cases every dtype runs, and
 *      the single-index suite over AMX tiles.
 *
 *  CMake compiles the unit only when @c USEARCH_DENSE_DTYPES keeps u8, and the unit registers
 *  itself with the runner, which names no dtype.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build
#include "ram_indexes.hpp"

namespace unum::usearch::test::dense {

static void run_ram_u8_cases(gpu_device_t const&) {
    run_ram_dtype_cases<nk::u8_t>();
    run_ram_index_case<nk_u8_k, nk_kernel_euclidean_k, cpu_class_t::intel_sapphire_k>(); // AMX
}

static bool const ram_u8_registered = (registered_suites({gpu_vendor_t::unknown_k, &run_ram_u8_cases}), true);

} // namespace unum::usearch::test::dense
