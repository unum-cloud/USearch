/**
 *  @file test/dense/ram_u1.cpp
 *  @author Ash Vardanian
 *  @date July 23, 2026
 *  @brief The u1 cells of the CPU-resident dense residency: the cases every dtype runs.
 *
 *  CMake compiles the unit only when @c USEARCH_DENSE_DTYPES keeps u1, and the unit registers
 *  itself with the runner, which names no dtype.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build
#include "ram_indexes.hpp"

namespace unum::usearch::test::dense {

static void run_ram_u1_cases(gpu_device_t const&) { run_ram_dtype_cases<nk::u1x8_t>(); }

static bool const ram_u1_registered = (registered_suites({gpu_vendor_t::unknown_k, &run_ram_u1_cases}), true);

} // namespace unum::usearch::test::dense
