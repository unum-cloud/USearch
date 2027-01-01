/**
 *  @file src/dense_kits.hpp
 *  @author Ash Vardanian
 *  @date August 14, 2026
 *  @brief What the dense GPU variants run on: the storage dtypes this build compiles, the value
 *      lookup a walk calls, and each GPU class's device code per dtype.
 *
 *  The class units, the device kernel units, the tests and the benchmark name the same types
 *  through it, so none of them restates a dtype list or a fatbin.
 */
#pragma once

#include <cstddef> // `std::size_t`
#include <cstdint> // `std::uint64_t` - the mask of kept dtypes

#include <array>       // `std::array` - a list's dtypes
#include <span>        // `std::span` - the bounds of a class's device code
#include <type_traits> // `std::conditional_t` - a dtype kept or dropped
#include <utility>     // `std::to_underlying` - a C dtype compared as stored

#include <usearch_features.h> // `dense_dtypes_compiled_k` - generated from `cmake/usearch_features.cmake`

#include <numkong/types.h> // `nk_dtype_t`

#include "usearch/dense_index.h"       // `usearch_dtype_t`
#include "usearch/utilities/types.hpp" // `uuid128_t`, `bytes_view_t`
#include "usearch/dense/types.hpp"     // `dense::quads_ladder` & kin - the CPU kit picks

#include "classes.hpp" // `gpu_class_t`, `numkong_capabilities_of`

#pragma region Type Lists

/** The C dtype vocabulary beside NumKong's - independent enumerations, so both crossings read
 *  one table. */
struct dtype_pair_t {
    usearch_dtype_t usearch_dtype;
    nk_dtype_t nk_dtype;
};

inline constexpr dtype_pair_t dtype_pairs_k[] = {
    {usearch_dtype_f64_k, nk_f64_k},   {usearch_dtype_f32_k, nk_f32_k},   {usearch_dtype_bf16_k, nk_bf16_k},
    {usearch_dtype_f16_k, nk_f16_k},   {usearch_dtype_e5m2_k, nk_e5m2_k}, {usearch_dtype_e4m3_k, nk_e4m3_k},
    {usearch_dtype_e3m2_k, nk_e3m2_k}, {usearch_dtype_e2m3_k, nk_e2m3_k}, {usearch_dtype_i8_k, nk_i8_k},
    {usearch_dtype_i4x2_k, nk_i4_k},   {usearch_dtype_i32_k, nk_i32_k},   {usearch_dtype_u8_k, nk_u8_k},
    {usearch_dtype_u4x2_k, nk_u4_k},   {usearch_dtype_u1x8_k, nk_u1_k},   {usearch_dtype_nvfp4_k, nk_nvfp4_k},
};

constexpr nk_dtype_t nk_dtype_of(usearch_dtype_t const& dtype) noexcept {
    for (dtype_pair_t const& pair : dtype_pairs_k)
        if (std::to_underlying(pair.usearch_dtype) == util::stored_enum_value(dtype)) return pair.nk_dtype;
    return nk_dtype_unknown_k;
}

constexpr usearch_dtype_t usearch_dtype_of(nk_dtype_t dtype) noexcept {
    for (dtype_pair_t const& pair : dtype_pairs_k)
        if (pair.nk_dtype == dtype) return pair.usearch_dtype;
    return usearch_dtype_unknown_k;
}

/** Storage dtypes in ladder order, the one list every dense class unit folds its variants over. */
template <nk_dtype_t... dtypes_>
struct dtype_list {
    static constexpr std::size_t size_k = sizeof...(dtypes_);
    static constexpr std::array<nk_dtype_t, sizeof...(dtypes_)> dtypes_k {dtypes_...};

    /** The index of @p dtype in the list, or @c size_k when it is absent. */
    static constexpr std::size_t index_of(nk_dtype_t dtype) noexcept {
        std::size_t position = 0;
        while (position != size_k && dtypes_k[position] != dtype) ++position;
        return position;
    }
};

/** The dtypes of @p list_type_ whose C dtype @p mask_ sets, in the list's order, after
 *  @p kept_type_. */
template <std::uint64_t mask_, typename list_type_, typename kept_type_ = dtype_list<>>
struct kept_dtypes;
template <std::uint64_t mask_, nk_dtype_t... kept_>
struct kept_dtypes<mask_, dtype_list<>, dtype_list<kept_...>> {
    using type = dtype_list<kept_...>;
};
template <std::uint64_t mask_, nk_dtype_t next_, nk_dtype_t... rest_, nk_dtype_t... kept_>
struct kept_dtypes<mask_, dtype_list<next_, rest_...>, dtype_list<kept_...>> {
    using type = typename kept_dtypes<mask_, dtype_list<rest_...>,
                                      std::conditional_t<member_compiled(mask_, usearch_dtype_of(next_)),
                                                         dtype_list<kept_..., next_>, dtype_list<kept_...>>>::type;
};

/** Every dense storage dtype, in the order of the variants and of each GPU class's bundles. */
using dense_ladder_dtypes_t = dtype_list<nk_bf16_k, nk_u1_k, nk_i8_k, nk_e4m3_k, nk_f16_k, nk_u8_k, nk_e5m2_k, nk_i4_k,
                                         nk_u4_k, nk_e3m2_k, nk_e2m3_k, nk_nvfp4_k>;

/** The dense storage dtypes this build compiles variants for. */
using dense_dtypes_t = typename kept_dtypes<dense_dtypes_compiled_k, dense_ladder_dtypes_t>::type;

#pragma endregion Type Lists

#pragma region Kits

/** The kits one CPU class runs a dtype on, each the pick of its own ladder under the class's
 *  NumKong mask; @c ram_metric.hpp supplies the rungs. */
template <nk_dtype_t dtype_, cpu_class_t cpu_class_>
using quads_kit_of =
    typename us::dense::quads_ladder<typename nk::type_for<dtype_>::type, numkong_capabilities_of(cpu_class_)>::kit_t;
template <nk_dtype_t dtype_, cpu_class_t cpu_class_>
using tiles_kit_of =
    typename us::dense::tiles_ladder<typename nk::type_for<dtype_>::type, numkong_capabilities_of(cpu_class_)>::kit_t;
template <cpu_class_t cpu_class_>
using elementwise_kit_of = typename us::dense::elementwise_ladder<numkong_capabilities_of(cpu_class_)>::kit_t;
template <nk_dtype_t dtype_, cpu_class_t cpu_class_>
using narrowing_kit_of = typename us::dense::narrowing_ladder<typename nk::type_for<dtype_>::type,
                                                              numkong_capabilities_of(cpu_class_)>::kit_t;
template <cpu_class_t cpu_class_>
using visits_kit_of = typename us::dense::visits_hash_set_ladder<numkong_capabilities_of(cpu_class_)>::kit_t;

/** The start and end of every dtype's device code one GPU class unit embeds, in pairs in
 *  @c dense_dtypes_t order, as the table CMake writes for the class, which each VRAM class unit
 *  specializes for its own class. */
template <gpu_class_t gpu_class_>
std::span<util::byte_t const* const> bundle_bounds() noexcept;

/** The device code of one GPU class and dtype, between the bounds of the dtype's position. */
template <gpu_class_t gpu_class_, nk_dtype_t dtype_>
inline static util::bytes_view_t bundled_code() noexcept {
    std::span<util::byte_t const* const> const bounds = bundle_bounds<gpu_class_>();
    std::size_t const position = dense_dtypes_t::index_of(dtype_);
    return util::bytes_view_t {bounds[2 * position], bounds[2 * position + 1]};
}

/** One NVIDIA class's fatbin of one dtype's kernels. */
template <gpu_class_t gpu_class_, nk_dtype_t dtype_>
struct dense_nvidia_fatbin {
    inline static constexpr nk_capability_t capability_k = numkong_capabilities_of(gpu_class_);
    static util::bytes_view_t bytes() noexcept { return bundled_code<gpu_class_, dtype_>(); }
};

/** One AMD class's code object of one dtype's kernels, an offload bundle of its listed
 *  processors. */
template <gpu_class_t gpu_class_, nk_dtype_t dtype_>
struct dense_amd_code_object {
    inline static constexpr nk_capability_t capability_k = numkong_capabilities_of(gpu_class_);
    static util::bytes_view_t bytes() noexcept { return bundled_code<gpu_class_, dtype_>(); }
};

#pragma endregion Kits
