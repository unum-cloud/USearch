/**
 *  @file test/dense/ram_metric.hpp
 *  @author Ash Vardanian
 *  @date April 21, 2026
 *  @brief Smoke tests for the 1-to-1, 1-to-4, and tiled kernels of @c dense/ram_metric.hpp against
 *      @c distance_reference, summed in @c f64.
 *
 *  Every dtype the library stores runs at the serial floor and at every rung a CPU class ships.
 *  USearch's @c distance and @c distances entry points route a kit (per scalar + capability)
 *  through a single trampoline, the metric a runtime argument of its epilogue. The test:
 *
 *  1. Walks every stored dtype in shrinking dynamic range and every @b (kernel,dtype,capability)
 *     tuple inside @c test_ram_metric. The concept @c dense::a_quads_supported_kernel gates each
 *     call, so combinations not yet adapted compile to no-ops and new kits light up their cells.
 *  2. For each supported tuple and three dimensions, computes @c distance_reference from the
 *     values the vectors hold, then calls @c distance (1-to-1) and @c distances (1-to-4) and
 *     compares with a relative tolerance.
 *  3. For tuples with packed dots, @c check_tiles packs one tile of queries plus a ragged tail,
 *     streams stored rows against the pack, finalizes the raw dots through the quads kit, and
 *     compares every cell against @c distance, skipping where the machine lacks the engine.
 *  4. Each check counts into the run, so a dtype unit's case reports every tuple that strayed.
 *
 *  The input vectors are populated with cyclic values from {0..7} - representable exactly in every
 *  stored dtype (BF16..E2M1, i8/u8, i4/u4) - at four different cyclic rotations so the four
 *  candidates differ from the query and from each other.
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring> // `std::memcpy` - the dot lanes a finalizer takes

#include <array>
#include <limits>
#include <string_view>

#include <fmt/format.h>

#include <numkong/vector.hpp>

#include "usearch/dense/ram_metric.hpp"

#include "harness.hpp"

namespace unum::usearch::test::dense {
using namespace unum::usearch::dense;

/** A ragged tail, a whole number of registers, and a long odd row. */
constexpr std::array<std::size_t, 3> dimensions_to_test = {7, 64, 257};

/** True iff a tile engine is compiled for this tuple. The tiles ladder always names a
 *  kit - @c no_tiles_kit_t at minimum - so the gate is its @c has_tiles_k verdict, never
 *  the alias's existence. */
template <nk_kernel_kind_t kernel_, typename scalar_, nk_capability_t caps_>
concept a_tiles_supported_kernel = a_quads_supported_kernel<kernel_, scalar_, caps_> &&
                                   tiles_ladder<scalar_, caps_>::has_tiles_k;

/** Populates the input @p vec with small scalars - universally representable in any stored datatype
 *  from BF16 to E2M1 nibble-sized floats, but at a different cyclic rotation. */
template <typename scalar_>
static void fill_cyclic(nk::vector_span<scalar_> vec, std::size_t rotation) noexcept {
    constexpr std::array<unsigned, 8> universally_representable_values = {0, 1, 2, 3, 4, 5, 6, 7};
    for (std::size_t dimension_index = 0; dimension_index < vec.size(); ++dimension_index)
        vec[dimension_index] = make_scalar<scalar_>(
            universally_representable_values[(dimension_index + rotation) % universally_representable_values.size()]);
}

/** @ref fill_cyclic for a block-scaled @p scalar_, whose row has no element of its own: the same
 *  values drawn in @c f32 and cast whole into its codes and scales through a NumKong view. */
template <typename scalar_>
    requires nk::a_block_scaled_dtype<scalar_>
static void fill_cyclic(nk::vector_span<scalar_> vec, std::size_t rotation) noexcept {
    nk::vector<nk::f32_t> values = make_vector<nk::f32_t>(vec.size());
    fill_cyclic(values.span(), rotation);
    auto planar = vec.ref();
    expect_true(elementwise_ladder<nk_cap_any_k>::kit_t::cast(values.data(), nk_f32_k, &planar, scalar_::dtype(),
                                                              vec.size(), nullptr) == nk_success_k);
}

/** The family a kernel's distances compare in: Hamming counts bits exactly, every other kernel
 *  finalizes in floats. */
template <nk_kernel_kind_t kernel_>
constexpr comparison_family_t dense_comparison_family() noexcept {
    return kernel_ == nk_kernel_hamming_k ? comparison_family_t::exact_k : comparison_family_t::approximate_k;
}

/** The distance USearch reports between two vectors, summed in @c f64 from the values they hold:
 *  dot as <tt>1 - inner</tt>, angular as <tt>1 - cos</tt> floored at 0, euclidean rooted, hamming as
 *  the differing bits, and jaccard as one minus the shared share of the set bits. */
template <nk_kernel_kind_t kernel_, typename scalar_>
static f32_t distance_reference(nk::vector_view<scalar_> first_vector,
                                nk::vector_view<scalar_> second_vector) noexcept {
    f64_t inner = 0, first_sumsq = 0, second_sumsq = 0, squared_gap = 0, differing = 0, shared = 0, either = 0;
    for (std::size_t dimension = 0; dimension != first_vector.size(); ++dimension) {
        f64_t const first = widened_value<scalar_>(first_vector[dimension]);
        f64_t const second = widened_value<scalar_>(second_vector[dimension]);
        inner += first * second, first_sumsq += first * first, second_sumsq += second * second;
        squared_gap += (first - second) * (first - second), differing += first != second;
        shared += first != 0 && second != 0, either += first != 0 || second != 0;
    }
    if constexpr (kernel_ == nk_kernel_dot_k) return static_cast<f32_t>(1 - inner);
    else if constexpr (kernel_ == nk_kernel_angular_k) {
        if (first_sumsq == 0 && second_sumsq == 0) return 0;
        if (inner == 0) return 1;
        return static_cast<f32_t>(max_of<f64_t>(0, 1 - inner / std::sqrt(first_sumsq * second_sumsq)));
    }
    else if constexpr (kernel_ == nk_kernel_euclidean_k) return static_cast<f32_t>(std::sqrt(squared_gap));
    else if constexpr (kernel_ == nk_kernel_hamming_k) return static_cast<f32_t>(differing);
    else if constexpr (kernel_ == nk_kernel_jaccard_k) return either != 0 ? static_cast<f32_t>(1 - shared / either) : 0;
}

/** @ref distance_reference for a block-scaled @p scalar_, over both rows decoded whole into
 *  @c f32 through NumKong's own planar references. */
template <nk_kernel_kind_t kernel_, typename scalar_>
    requires nk::a_block_scaled_dtype<scalar_>
static f32_t distance_reference(nk::vector_view<scalar_> first_vector,
                                nk::vector_view<scalar_> second_vector) noexcept {
    using cast_kit_t = typename elementwise_ladder<nk_cap_any_k>::kit_t;
    std::size_t const dimensions = first_vector.size();
    nk::vector<nk::f32_t> first = make_vector<nk::f32_t>(dimensions), second = make_vector<nk::f32_t>(dimensions);
    auto const first_planar = first_vector.cref(), second_planar = second_vector.cref();
    expect_true(cast_kit_t::cast(&first_planar, scalar_::dtype(), first.data(), nk_f32_k, dimensions, nullptr) ==
                nk_success_k);
    expect_true(cast_kit_t::cast(&second_planar, scalar_::dtype(), second.data(), nk_f32_k, dimensions, nullptr) ==
                nk_success_k);
    return distance_reference<kernel_>(first.view(), second.view());
}

/** @c 1 - dot of @p dot_type_ 's boundary dots, each against the dot widened to @c f64 first. */
template <std::integral dot_type_>
static void check_dot_finalizer_boundaries() noexcept {
    using limits_t = std::numeric_limits<dot_type_>;
    for (dot_type_ const dot :
         {(limits_t::min)(), static_cast<dot_type_>((limits_t::min)() + 1), dot_type_ {0}, dot_type_ {1}, dot_type_ {2},
          dot_type_ {16'777'217}, static_cast<dot_type_>(-16'777'217), (limits_t::max)()})
        expect_equal(inner_product_distance(dot), static_cast<f32_t>(1.0 - static_cast<f64_t>(dot)), "dot {}", dot);
    if constexpr (!limits_t::is_signed)
        expect_equal(inner_product_distance(dot_type_ {2'147'515'650}), -2'147'515'648.0f);
}

/** No-op sibling for kits of floating or single-bit dots, which cannot pass the signed range. */
template <nk_kernel_kind_t kernel_, typename quads_kit_type_>
static void check_large_self_product() noexcept {}

/** A row of the scalar's widest component, its minimum when signed, sized so its self-dot or
 *  squared norm first passes the signed 32-bit range: the squared norm stays exact, and the row
 *  scores one-to-one and one-to-four as the reference does, against itself when unsigned. */
template <nk_kernel_kind_t kernel_, a_quads_kit quads_kit_type_>
    requires(nk::is_integral_dtype<typename quads_kit_type_::scalar_t::dot_output_t>() &&
             quads_kit_type_::scalar_t::bits_per_dimension() > 1)
static void check_large_self_product() noexcept {
    using scalar_t = typename quads_kit_type_::scalar_t;
    constexpr unsigned bits_k = scalar_t::bits_per_dimension();
    constexpr u64_t widest_k = scalar_t::is_signed() ? u64_t {1} << (bits_k - 1) : (u64_t {1} << bits_k) - 1;
    constexpr u64_t dimensions_k = static_cast<u64_t>((std::numeric_limits<i32_t>::max)()) / (widest_k * widest_k) + 1;
    check_dot_finalizer_boundaries<typename scalar_t::dot_output_t::raw_t>();

    f64_t const widest = scalar_t::is_signed() ? -static_cast<f64_t>(widest_k) : static_cast<f64_t>(widest_k);
    auto const fill = [&](nk::vector_span<scalar_t> components, f64_t last) noexcept {
        for (std::size_t dimension = 0; dimension != dimensions_k; ++dimension) {
            f64_t const value = dimension + 1 == dimensions_k ? last : widest;
            if constexpr (nk::dimensions_per_value<scalar_t>() > 1) components[dimension] = static_cast<i8_t>(value);
            else components[dimension] = narrowed_value<scalar_t>(value);
        }
    };
    nk::vector<scalar_t> row = make_vector<scalar_t>(dimensions_k), partner = make_vector<scalar_t>(dimensions_k);
    fill(row.span(), widest);
    // A signed row's self-dot wraps as NumKong defines, so it meets a partner one component short,
    // whose dot with it stays in range while the row's squared norm passes it.
    fill(partner.span(), scalar_t::is_signed() ? 0.0 : widest);
    auto const row_view = row.view(), partner_view = partner.view();
    auto const row_norms = norms<quads_kit_type_>(row_view), partner_norms = norms<quads_kit_type_>(partner_view);
    expect_equal(static_cast<u64_t>(row_norms.sumsq), dimensions_k * widest_k * widest_k);
    f32_t const reference = distance_reference<kernel_>(row_view, partner_view);
    error_stats_t errors;
    errors.add(distance<quads_kit_type_>(kernel_, row_view, row_norms, partner_view, partner_norms), reference);
    for (f32_t const measured :
         distances<quads_kit_type_>(kernel_, partner_view, partner_norms, {row_view, row_view, row_view, row_view},
                                    {row_norms, row_norms, row_norms, row_norms}))
        errors.add(measured, reference);
    expect_errors("distances past the signed range", dense_comparison_family<kernel_>(), comparison_verdict_t::assert_k,
                  errors, 0);
}

/** No-op overload picked when the (kernel, scalar, caps) tuple isn't wired up - lets the caller
 *  enumerate the full capability list without if-constexpr gates inline. */
template <nk_kernel_kind_t kernel_, typename scalar_, nk_capability_t caps_>
static void check_quads(std::size_t /*dim*/) noexcept {}

/** Runs one (kernel, scalar, caps, dim) check - returns the number of mismatches across both the
 *  1-to-1 and 1-to-4 paths. Body instantiates only for adapted tuples. */
template <nk_kernel_kind_t kernel_, typename scalar_, nk_capability_t caps_>
    requires a_quads_supported_kernel<kernel_, scalar_, caps_>
static void check_quads(std::size_t dim) noexcept {
    // With a single capability bit requested, exactly one cascade row can match, so the
    // winner is either that tier or the serial fallback. Anything else means a row names
    // a kit from another backend - numerically indistinguishable, hence the static check.
    static_assert(quads_ladder<scalar_, caps_>::kit_t::capability_k == caps_ ||
                      quads_ladder<scalar_, caps_>::kit_t::capability_k == nk_cap_serial_k,
                  "Capability cascade selected a tier that was never requested");
    using quads_kit_t = typename quads_ladder<scalar_, caps_>::kit_t;

    nk::vector<scalar_> query = make_vector<scalar_>(dim);
    nk::vector<scalar_> first_candidate = make_vector<scalar_>(dim);
    nk::vector<scalar_> second_candidate = make_vector<scalar_>(dim);
    nk::vector<scalar_> third_candidate = make_vector<scalar_>(dim);
    nk::vector<scalar_> fourth_candidate = make_vector<scalar_>(dim);
    fill_cyclic(query.span(), 0);
    fill_cyclic(first_candidate.span(), 1);
    fill_cyclic(second_candidate.span(), 2);
    fill_cyclic(third_candidate.span(), 3);
    fill_cyclic(fourth_candidate.span(), 4);

    auto query_view = query.view();
    auto first_candidate_view = first_candidate.view();
    auto second_candidate_view = second_candidate.view();
    auto third_candidate_view = third_candidate.view();
    auto fourth_candidate_view = fourth_candidate.view();

    auto query_norms = norms<quads_kit_t>(query_view);
    auto first_candidate_norms = norms<quads_kit_t>(first_candidate_view);
    auto second_candidate_norms = norms<quads_kit_t>(second_candidate_view);
    auto third_candidate_norms = norms<quads_kit_t>(third_candidate_view);
    auto fourth_candidate_norms = norms<quads_kit_t>(fourth_candidate_view);

    f32_t const first_reference = distance_reference<kernel_>(query_view, first_candidate_view);
    f32_t const second_reference = distance_reference<kernel_>(query_view, second_candidate_view);
    f32_t const third_reference = distance_reference<kernel_>(query_view, third_candidate_view);
    f32_t const fourth_reference = distance_reference<kernel_>(query_view, fourth_candidate_view);

    f32_t const first_measured = distance<quads_kit_t>(kernel_, query_view, query_norms,
                                                       first_candidate_view, //
                                                       first_candidate_norms);
    f32_t const second_measured = distance<quads_kit_t>(kernel_, query_view, query_norms,
                                                        second_candidate_view, //
                                                        second_candidate_norms);
    f32_t const third_measured = distance<quads_kit_t>(kernel_, query_view, query_norms,
                                                       third_candidate_view, //
                                                       third_candidate_norms);
    f32_t const fourth_measured = distance<quads_kit_t>(kernel_, query_view, query_norms,
                                                        fourth_candidate_view, //
                                                        fourth_candidate_norms);

    error_stats_t single_errors, quad_errors;
    single_errors.add(first_measured, first_reference);
    single_errors.add(second_measured, second_reference);
    single_errors.add(third_measured, third_reference);
    single_errors.add(fourth_measured, fourth_reference);

    auto distances_array = distances<quads_kit_t>(
        kernel_, query_view, query_norms,
        {first_candidate_view, second_candidate_view, third_candidate_view, fourth_candidate_view},
        {first_candidate_norms, second_candidate_norms, third_candidate_norms, fourth_candidate_norms});
    quad_errors.add(distances_array[0], first_reference);
    quad_errors.add(distances_array[1], second_reference);
    quad_errors.add(distances_array[2], third_reference);
    quad_errors.add(distances_array[3], fourth_reference);
    expect_errors("one-to-one distances", dense_comparison_family<kernel_>(), comparison_verdict_t::assert_k,
                  single_errors, 0);
    expect_errors("one-to-four distances", dense_comparison_family<kernel_>(), comparison_verdict_t::assert_k,
                  quad_errors, 0);
    // The widest rows cross the signed range at their own size, so one requested size runs them.
    if (dim == dimensions_to_test.front()) check_large_self_product<kernel_, quads_kit_t>();
}

/** No-op sibling picked when no tile engine exists for the tuple. */
template <nk_kernel_kind_t kernel_, typename scalar_, nk_capability_t caps_>
static void check_tiles() noexcept {}

/** A tiles kit against the 4-way path as the oracle: one tile of queries plus a ragged tail packs
 *  once, stored rows stream against the pack where they lie, and every raw dot, finalized by the
 *  quads kit under the runtime metric, must match the 1-to-1 distance. Skips silently when the
 *  machine lacks the engine at runtime. */
template <nk_kernel_kind_t kernel_, typename scalar_, nk_capability_t caps_>
    requires a_tiles_supported_kernel<kernel_, scalar_, caps_>
static void check_tiles() noexcept {
    nk_capability_t available = 0;
    if (nk_capabilities_enabled_cpu(&available) != nk_success_k || (available & caps_) != caps_) return;
    if (nk_configure_thread_cpu(available) != nk_success_k) return;

    using tiles_kit_t = typename tiles_ladder<scalar_, caps_>::kit_t;
    using quads_kit_t = typename quads_ladder<scalar_, caps_>::kit_t;
    using dot_output_t = typename scalar_::dot_output_t;
    constexpr std::size_t queries_k = tiles_kit_t::tile_columns_k + 3, rows_k = 37;

    error_stats_t tile_errors;
    // Ragged depths reach the packed kernels' partial loads, as the quads checks do.
    for (std::size_t const requested : dimensions_to_test) {
        std::size_t const dimensions = round_up_to_multiple<std::size_t>(requested,
                                                                         nk::dimensions_per_value<scalar_>());
        std::size_t stride = packed_bytes(scalar_::dtype(), dimensions);
        // Block-scaled rows reach the packed products in place only at whole blocks a stride.
        if constexpr (nk::a_block_scaled_dtype<scalar_>)
            stride = round_up_to_multiple(stride, nk::block_scaled_matrix_view<scalar_>::block_bytes);
        nk::vector<nk::u8_t> bytes = make_vector<nk::u8_t>((queries_k + rows_k) * stride);
        nk::matrix_span<scalar_> const storage {reinterpret_cast<nk::byte_t*>(bytes.data()),
                                                rows_shape_of<scalar_>(queries_k + rows_k, stride, dimensions)};
        for (std::size_t row = 0; row != queries_k + rows_k; ++row) fill_cyclic(storage.row(row).as_vector(), row);
        nk::matrix_view<scalar_> const queries = storage[nk::range(std::size_t {0}, queries_k), nk::slice];
        nk::matrix_view<scalar_> const rows = storage[nk::range(queries_k, queries_k + rows_k), nk::slice];
        nk::vector<typename scalar_::squared_norm_t> query_sumsqs = make_vector<typename scalar_::squared_norm_t>(
            queries_k);
        for (std::size_t query = 0; query != queries_k; ++query)
            query_sumsqs[query] = norms<quads_kit_t>(queries.row(query).as_vector()).sumsq;

        nk_workspace_t pack {};
        expect_true(tiles_kit_t::pack_size(queries_k, dimensions, &pack) == nk_success_k);
        nk::vector<nk::u8_t> packed = make_vector<nk::u8_t>(pack.device.fastest_bytes);
        nk::matrix<dot_output_t> dots = make_matrix<dot_output_t>(rows_k, queries_k);
        if constexpr (nk::a_block_scaled_dtype<scalar_>) {
            nk::matrix<typename scalar_::scale_t> scales = make_matrix<typename scalar_::scale_t>(
                max_of(queries_k, rows_k), stride / nk::block_scaled_matrix_view<scalar_>::block_bytes);
            nk::block_scaled_matrix_view<scalar_> const scaled_queries = scaled_rows(queries, scales.span());
            expect_true(tiles_kit_t::pack(&scaled_queries.cref(), queries_k, dimensions, stride, packed.data(), 0,
                                          queries_k, nullptr) == nk_success_k);
            nk::block_scaled_matrix_view<scalar_> const scaled_stored = scaled_rows(rows, scales.span());
            expect_true(tiles_kit_t::dots_packed(&scaled_stored.cref(), packed.data(), dots.raw_values_data(), rows_k,
                                                 queries_k, dimensions, stride, queries_k * sizeof(dot_output_t),
                                                 nullptr, 0, nullptr) == nk_success_k);
        }
        else {
            expect_true(tiles_kit_t::pack(queries.raw_values_data(), queries_k, dimensions, stride, packed.data(), 0,
                                          queries_k, nullptr) == nk_success_k);
            expect_true(tiles_kit_t::dots_packed(rows.raw_values_data(), packed.data(), dots.raw_values_data(), rows_k,
                                                 queries_k, dimensions, stride, queries_k * sizeof(dot_output_t),
                                                 nullptr, 0, nullptr) == nk_success_k);
        }

        for (std::size_t row = 0; row != rows_k; ++row) {
            auto const row_vector = rows.row(row).as_vector();
            auto const row_norms = norms<quads_kit_t>(row_vector);
            std::span<dot_output_t const> const row_dots = to_span(dots.row(row).as_vector());
            for (std::size_t first = 0; first < queries_k; first += 4) {
                std::size_t const lanes = min_of<std::size_t>(4, queries_k - first);
                typename quads_kit_t::finalized_vec_t lane_dots {}, lane_sumsqs {};
                std::memcpy(&lane_dots, row_dots.subspan(first, lanes).data(), lanes * sizeof(dot_output_t));
                std::memcpy(&lane_sumsqs, to_span(query_sumsqs).subspan(first, lanes).data(),
                            lanes * sizeof(typename scalar_::squared_norm_t));
                std::array<f32_t, 4> const tiled = convert_to_distances<quads_kit_t>(kernel_, lane_dots,
                                                                                     row_norms.sumsq, lane_sumsqs);
                for (std::size_t lane = 0; lane != lanes; ++lane) {
                    auto const query_vector = queries.row(first + lane).as_vector();
                    tile_errors.add(tiled[lane], distance<quads_kit_t>(kernel_, row_vector, row_norms, query_vector,
                                                                       norms<quads_kit_t>(query_vector)));
                }
            }
        }
    }
    expect_errors("tiled distances", dense_comparison_family<kernel_>(), comparison_verdict_t::assert_k, tile_errors,
                  0);
}

template <nk_kernel_kind_t kernel_, typename scalar_>
static void check_kernel() noexcept {
    for (std::size_t const requested : dimensions_to_test) {
        // Packed dtypes hold whole bytes of dimensions, so a ragged request rounds up a byte.
        std::size_t const dim = round_up_to_multiple<std::size_t>(requested, nk::dimensions_per_value<scalar_>());
        // Every rung a CPU class ships, newest silicon first: x86, then Arm, each by generation,
        // then WebAssembly, then the serial floor.
        check_quads<kernel_, scalar_, nk_cap_diamond_k>(dim);
        check_quads<kernel_, scalar_, nk_cap_sierra_k>(dim);
        check_quads<kernel_, scalar_, nk_cap_genoa_k>(dim);
        check_quads<kernel_, scalar_, nk_cap_alder_k>(dim);
        check_quads<kernel_, scalar_, nk_cap_icelake_k>(dim);
        check_quads<kernel_, scalar_, nk_cap_skylake_k>(dim);
        check_quads<kernel_, scalar_, nk_cap_haswell_k>(dim);
        check_quads<kernel_, scalar_, nk_cap_neonfp8_k>(dim);
        check_quads<kernel_, scalar_, nk_cap_neonbfdot_k>(dim);
        check_quads<kernel_, scalar_, nk_cap_neonfhm_k>(dim);
        check_quads<kernel_, scalar_, nk_cap_neonsdot_k>(dim);
        check_quads<kernel_, scalar_, nk_cap_neon_k>(dim);
        check_quads<kernel_, scalar_, nk_cap_v128relaxed_k>(dim);
        check_quads<kernel_, scalar_, nk_cap_serial_k>(dim);
    }
    check_tiles<kernel_, scalar_, nk_cap_graniteamx_k>();
    check_tiles<kernel_, scalar_, nk_cap_sapphireamx_k>();
    check_tiles<kernel_, scalar_, nk_cap_smebi32_k>();
    check_tiles<kernel_, scalar_, nk_cap_sme_k>();
    check_tiles<kernel_, scalar_, nk_cap_powermma_k>();
    check_tiles<kernel_, scalar_, nk_cap_diamond_k>();
    check_tiles<kernel_, scalar_, nk_cap_sierra_k>();
    check_tiles<kernel_, scalar_, nk_cap_genoa_k>();
    check_tiles<kernel_, scalar_, nk_cap_alder_k>();
    check_tiles<kernel_, scalar_, nk_cap_icelake_k>();
    check_tiles<kernel_, scalar_, nk_cap_skylake_k>();
    check_tiles<kernel_, scalar_, nk_cap_haswell_k>();
    check_tiles<kernel_, scalar_, nk_cap_neonfp8_k>();
    check_tiles<kernel_, scalar_, nk_cap_neonbfdot_k>();
    check_tiles<kernel_, scalar_, nk_cap_neonfhm_k>();
    check_tiles<kernel_, scalar_, nk_cap_neonsdot_k>();
    check_tiles<kernel_, scalar_, nk_cap_neon_k>();
    check_tiles<kernel_, scalar_, nk_cap_v128relaxed_k>();
    check_tiles<kernel_, scalar_, nk_cap_v128_k>();
    check_tiles<kernel_, scalar_, nk_cap_powervsx_k>();
    check_tiles<kernel_, scalar_, nk_cap_loongsonasx_k>();
    check_tiles<kernel_, scalar_, nk_cap_rvv_k>();
}

/** Every kernel of the stored @p scalar_ at every rung, against @c distance_reference. */
template <typename scalar_>
static void test_ram_metric() noexcept {
    check_kernel<nk_kernel_dot_k, scalar_>();
    check_kernel<nk_kernel_angular_k, scalar_>();
    check_kernel<nk_kernel_euclidean_k, scalar_>();
}

/** Binary inputs run dot/hamming/jaccard instead of dot/angular/euclidean. */
template <>
[[maybe_unused]] void test_ram_metric<nk::u1x8_t>() noexcept {
    check_kernel<nk_kernel_dot_k, nk::u1x8_t>();
    check_kernel<nk_kernel_hamming_k, nk::u1x8_t>();
    check_kernel<nk_kernel_jaccard_k, nk::u1x8_t>();
}

} // namespace unum::usearch::test::dense
