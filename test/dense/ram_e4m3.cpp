/**
 *  @file test/dense/ram_e4m3.cpp
 *  @author Ash Vardanian
 *  @date July 23, 2026
 *  @brief The e4m3 cells of the CPU-resident dense residency: the cases every dtype runs.
 *
 *  CMake compiles the unit only when @c USEARCH_DENSE_DTYPES keeps e4m3, and the unit registers
 *  itself with the runner, which names no dtype.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build
#include "ram_indexes.hpp"

namespace unum::usearch::test::dense {

static void run_ram_e4m3_cases(gpu_device_t const&) { run_ram_dtype_cases<nk::e4m3_t>(); }

static bool const ram_e4m3_registered = (registered_suites({gpu_vendor_t::unknown_k, &run_ram_e4m3_cases}), true);

} // namespace unum::usearch::test::dense
