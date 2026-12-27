/**
 *  @file test/dense/vram_indexes.cpp
 *  @author Ash Vardanian
 *  @date September 1, 2026
 *  @brief Sharded and arena tests over bf16 and nvfp4, and exact scans over every dense dtype.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <string> // `std::string` - the cases' vendor labels

#include <usearch_features.h> // `dense_dtype_compiled` - the dtypes a build keeps

#include "vram_indexes.cuh" // `test_vram_scan_configuration`, `test_vram_maxsim_configuration` - the cases

using namespace unum::usearch;
namespace util = unum::usearch::utilities;

template <typename executor_type_>
void test::dense::run_vram_indexes_cases(executor_type_& executor) {
    util::u64_t const seed = test_run.settings.seed;
    char const* const vendor = constant_of(executor_type_::vendor_k);
    run_test_case(fmt::format("test_vram_indexes_configuration<nk_bf16_k, nk_kernel_angular_k>({})", vendor).c_str(),
                  test_vram_indexes_configuration<nk_bf16_k, nk_kernel_angular_k, executor_type_>, seed, executor);
    run_test_case(fmt::format("test_vram_arena_configuration<nk_bf16_k, nk_kernel_angular_k>({})", vendor).c_str(),
                  test_vram_arena_configuration<nk_bf16_k, nk_kernel_angular_k, executor_type_>, seed, executor);
    run_test_case(fmt::format("test_dense_vram_late_heals({})", vendor).c_str(),
                  test_dense_vram_late_heals<executor_type_>, seed, executor);
    if constexpr (dense_dtype_compiled(usearch_scalar_bf16_k)) {
        run_test_case(fmt::format("test_vram_scan_configuration<nk_bf16_k, nk_kernel_dot_k>({})", vendor).c_str(),
                      test_vram_scan_configuration<nk_bf16_k, executor_type_>, seed, executor);
        run_test_case(fmt::format("test_vram_maxsim_configuration<nk_bf16_k, nk_kernel_dot_k>({})", vendor).c_str(),
                      test_vram_maxsim_configuration<nk_bf16_k, executor_type_>, seed, executor);
    }
    if constexpr (dense_dtype_compiled(usearch_scalar_f16_k))
        run_test_case(fmt::format("test_vram_scan_configuration<nk_f16_k, nk_kernel_dot_k>({})", vendor).c_str(),
                      test_vram_scan_configuration<nk_f16_k, executor_type_>, seed, executor);
    if constexpr (dense_dtype_compiled(usearch_scalar_e5m2_k))
        run_test_case(fmt::format("test_vram_scan_configuration<nk_e5m2_k, nk_kernel_dot_k>({})", vendor).c_str(),
                      test_vram_scan_configuration<nk_e5m2_k, executor_type_>, seed, executor);
    if constexpr (dense_dtype_compiled(usearch_scalar_e4m3_k))
        run_test_case(fmt::format("test_vram_scan_configuration<nk_e4m3_k, nk_kernel_dot_k>({})", vendor).c_str(),
                      test_vram_scan_configuration<nk_e4m3_k, executor_type_>, seed, executor);
    if constexpr (dense_dtype_compiled(usearch_scalar_e3m2_k))
        run_test_case(fmt::format("test_vram_scan_configuration<nk_e3m2_k, nk_kernel_dot_k>({})", vendor).c_str(),
                      test_vram_scan_configuration<nk_e3m2_k, executor_type_>, seed, executor);
    if constexpr (dense_dtype_compiled(usearch_scalar_e2m3_k))
        run_test_case(fmt::format("test_vram_scan_configuration<nk_e2m3_k, nk_kernel_dot_k>({})", vendor).c_str(),
                      test_vram_scan_configuration<nk_e2m3_k, executor_type_>, seed, executor);
    if constexpr (dense_dtype_compiled(usearch_scalar_nvfp4_k))
        run_test_case(fmt::format("test_vram_scan_configuration<nk_nvfp4_k, nk_kernel_dot_k>({})", vendor).c_str(),
                      test_vram_scan_configuration<nk_nvfp4_k, executor_type_>, seed, executor);
    if constexpr (dense_dtype_compiled(usearch_scalar_i8_k)) {
        run_test_case(fmt::format("test_vram_scan_configuration<nk_i8_k, nk_kernel_dot_k>({})", vendor).c_str(),
                      test_vram_scan_configuration<nk_i8_k, executor_type_>, seed, executor);
        run_test_case(fmt::format("test_vram_maxsim_configuration<nk_i8_k, nk_kernel_dot_k>({})", vendor).c_str(),
                      test_vram_maxsim_configuration<nk_i8_k, executor_type_>, seed, executor);
    }
    if constexpr (dense_dtype_compiled(usearch_scalar_i4x2_k))
        run_test_case(fmt::format("test_vram_scan_configuration<nk_i4_k, nk_kernel_dot_k>({})", vendor).c_str(),
                      test_vram_scan_configuration<nk_i4_k, executor_type_>, seed, executor);
    if constexpr (dense_dtype_compiled(usearch_scalar_u8_k))
        run_test_case(fmt::format("test_vram_scan_configuration<nk_u8_k, nk_kernel_dot_k>({})", vendor).c_str(),
                      test_vram_scan_configuration<nk_u8_k, executor_type_>, seed, executor);
    if constexpr (dense_dtype_compiled(usearch_scalar_u4x2_k))
        run_test_case(fmt::format("test_vram_scan_configuration<nk_u4_k, nk_kernel_dot_k>({})", vendor).c_str(),
                      test_vram_scan_configuration<nk_u4_k, executor_type_>, seed, executor);
    if constexpr (dense_dtype_compiled(usearch_scalar_u1x8_k))
        run_test_case(fmt::format("test_vram_scan_configuration<nk_u1_k, nk_kernel_dot_k>({})", vendor).c_str(),
                      test_vram_scan_configuration<nk_u1_k, executor_type_>, seed, executor);
    if constexpr (dense_dtype_compiled(usearch_scalar_nvfp4_k)) {
        using nvfp4_indexes_t =
            typename vram_cell<executor_type_::vendor_k, nk_nvfp4_k, nk_kernel_angular_k>::indexes_t;
        run_test_case(fmt::format("test_dense_nvfp4({})", vendor).c_str(),
                      test_dense_nvfp4<nvfp4_indexes_t, executor_type_>, seed, executor);
        run_test_case(
            fmt::format("test_vram_indexes_configuration<nk_nvfp4_k, nk_kernel_angular_k>({})", vendor).c_str(),
            test_vram_indexes_configuration<nk_nvfp4_k, nk_kernel_angular_k, executor_type_>, seed, executor);
    }
}

#if USEARCH_ARCH_CUDA_
template void test::dense::run_vram_indexes_cases<util::cuda_executor_t>(util::cuda_executor_t&);
#endif
#if USEARCH_ARCH_ROCM_
template void test::dense::run_vram_indexes_cases<util::hip_executor_t>(util::hip_executor_t&);
#endif
#if USEARCH_ARCH_METAL_
template void test::dense::run_vram_indexes_cases<util::metal_executor_t>(util::metal_executor_t&);
#endif
