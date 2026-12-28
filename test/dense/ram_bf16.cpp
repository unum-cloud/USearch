/**
 *  @file test/dense/ram_bf16.cpp
 *  @author Ash Vardanian
 *  @date July 23, 2026
 *  @brief The bf16 cells of the CPU-resident dense residency: the cases every dtype runs,
 *      attention, and the SME, AMX and MMA scans.
 *
 *  CMake compiles the unit only when @c USEARCH_DENSE_DTYPES keeps bf16, and the unit registers
 *  itself with the runner, which names no dtype.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build
#include "ram_indexes.hpp"

namespace unum::usearch::test::dense {

static void run_ram_bf16_cases(gpu_device_t const&) {
    run_ram_dtype_cases<nk::bf16_t>();
    run_ram_index_case<nk_bf16_k, nk_kernel_dot_k>(); // attention by a dtype wide enough to tell its keys apart
    run_ram_scan_case<nk_bf16_k, nk_kernel_angular_k, cpu_class_t::intel_icelake_k>();
    run_ram_scan_case<nk_bf16_k, nk_kernel_angular_k, cpu_class_t::apple_m4_k>();       // SME
    run_ram_scan_case<nk_bf16_k, nk_kernel_angular_k, cpu_class_t::intel_sapphire_k>(); // AMX
    run_ram_scan_case<nk_bf16_k, nk_kernel_angular_k, cpu_class_t::ibm_power10_k>();    // MMA
}

static bool const ram_bf16_registered = (registered_suites({gpu_vendor_t::unknown_k, &run_ram_bf16_cases}), true);

} // namespace unum::usearch::test::dense
