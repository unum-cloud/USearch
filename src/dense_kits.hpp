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

#include <array>       // `std::array` - a scored batch's keys and rows, a list's dtypes
#include <bit>         // `std::bit_cast` - the C key struct & `uuid128_t` share sixteen bytes
#include <span>        // `std::span` - a scored batch, the bounds of a class's device code
#include <type_traits> // `std::conditional_t` - a dtype kept or dropped

#include <usearch_features.h> // `dense_dtypes_compiled_k` - generated from `cmake/usearch_features.cmake`

#include <numkong/types.h>    // `nk_dtype_t`
#include <numkong/vector.hpp> // `nk::vector_view` - the rows a value lookup resolves

#include "usearch/dense_index.h"       // `usearch_value_lookup_t`
#include "usearch/utilities/types.hpp" // `uuid128_t`, `bytes_view_t`
#include "usearch/dense/types.hpp"     // `dense::quads_ladder` & kin - the CPU kit picks

#include "classes.hpp" // `gpu_class_t`, `numkong_capabilities_of`

#pragma region Type Lists

/** The C scalar vocabulary beside NumKong's - independent enumerations, so both crossings read
 *  one table. */
struct scalar_dtype_pair_t {
    usearch_scalar_t scalar;
    nk_dtype_t dtype;
};
inline constexpr scalar_dtype_pair_t scalar_dtype_pairs_k[] = {
    {usearch_scalar_f64_k, nk_f64_k},   {usearch_scalar_f32_k, nk_f32_k},   {usearch_scalar_bf16_k, nk_bf16_k},
    {usearch_scalar_f16_k, nk_f16_k},   {usearch_scalar_e5m2_k, nk_e5m2_k}, {usearch_scalar_e4m3_k, nk_e4m3_k},
    {usearch_scalar_e3m2_k, nk_e3m2_k}, {usearch_scalar_e2m3_k, nk_e2m3_k}, {usearch_scalar_i8_k, nk_i8_k},
    {usearch_scalar_i4x2_k, nk_i4_k},   {usearch_scalar_i32_k, nk_i32_k},   {usearch_scalar_u8_k, nk_u8_k},
    {usearch_scalar_u4x2_k, nk_u4_k},   {usearch_scalar_u1x8_k, nk_u1_k},
};

constexpr nk_dtype_t nk_dtype_of(usearch_scalar_t scalar) noexcept {
    for (scalar_dtype_pair_t const& pair : scalar_dtype_pairs_k)
        if (pair.scalar == scalar) return pair.dtype;
    return nk_dtype_unknown_k;
}

constexpr usearch_scalar_t usearch_scalar_of(nk_dtype_t dtype) noexcept {
    for (scalar_dtype_pair_t const& pair : scalar_dtype_pairs_k)
        if (pair.dtype == dtype) return pair.scalar;
    return usearch_scalar_unknown_k;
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

/** The dtypes of @p list_type_ whose C scalar @p mask_ sets, in the list's order, after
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
                                      std::conditional_t<member_compiled(mask_, usearch_scalar_of(next_)),
                                                         dtype_list<kept_..., next_>, dtype_list<kept_...>>>::type;
};

/** Every dense storage dtype, in the order of the variants and of each GPU class's bundles. */
using dense_ladder_dtypes_t = dtype_list<nk_bf16_k, nk_u1_k, nk_i8_k, nk_e4m3_k, nk_f16_k, nk_u8_k, nk_e5m2_k, nk_i4_k,
                                         nk_u4_k, nk_e3m2_k, nk_e2m3_k>;

/** The dense storage dtypes this build compiles variants for. */
using dense_dtypes_t = typename kept_dtypes<dense_dtypes_compiled_k, dense_ladder_dtypes_t>::type;

#pragma endregion Type Lists

#pragma region Kits

/** The C value lookup lifted onto the index's key vocabulary: one callback per scored batch, at
 *  the batch's static extent, a NULL row answering an empty view that refuses the call. A GPU walk
 *  takes it as bytes and calls it one key at a time on the device. */
struct value_lookup_t {
    usearch_value_lookup_t callback;
    void* callback_state;
    usearch_scalar_t scalar;
    std::size_t dimensions;

    template <typename scalar_type_, std::size_t extent_>
    void operator()(std::span<util::uuid128_t const, extent_> keys,
                    std::span<nk::vector_view<scalar_type_>, extent_> rows) const noexcept {
        std::array<usearch_key_t, extent_> batch;
        std::array<void const*, extent_> found;
        for (std::size_t lane = 0; lane != extent_; ++lane) batch[lane] = std::bit_cast<usearch_key_t>(keys[lane]);
        callback(callback_state, batch.data(), extent_, scalar, dimensions, found.data());
        for (std::size_t lane = 0; lane != extent_; ++lane)
            rows[lane] = found[lane]
                             ? nk::vector_view<scalar_type_> {static_cast<scalar_type_ const*>(found[lane]), dimensions}
                             : nk::vector_view<scalar_type_> {};
    }
};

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
using rmscast_kit_of =
    typename us::dense::rmscast_ladder<typename nk::type_for<dtype_>::type, numkong_capabilities_of(cpu_class_)>::kit_t;
template <cpu_class_t cpu_class_>
using visits_kit_of = typename us::dense::visits_hash_set_ladder<numkong_capabilities_of(cpu_class_)>::kit_t;

#pragma endregion Kits
