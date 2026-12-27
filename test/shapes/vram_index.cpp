/**
 *  @file test/shapes/vram_index.cpp
 *  @author Ash Vardanian
 *  @date October 15, 2026
 *  @brief The shapes VRAM cell on an NVIDIA, AMD or Apple GPU: Chamfer, Hausdorff and both
 *      transports beside the RAM index on the same clouds, and every kind at its range's edges.
 *
 *  Each cell is judged by recall against the serial ranking, and every distance it reports by the
 *  serial kernels' error bound, but a transport's on collinear layouts, which may settle elsewhere
 *  and need only be finite. Every kind also scores NaN and infinite queries as NaN, and on f32
 *  keeps a distance past the largest finite f32 finite.
 *
 *  Collections hold 10 to 60 points a cloud: random points; coincident points, which pack to one
 *  point and tie every pair at zero; collinear points, whose packs degenerate on two axes; and
 *  molecule-like clouds, eight jittered prototypes, one in four mirrored, so neighbors cluster by
 *  prototype. Shapes insert as packs in three batches whose tapes start an alignment line past
 *  their own first byte, as an Arrow slice's do, so the later batches walk graphs whose reverse
 *  links earlier batches merged.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cmath>   // `std::sqrt`, `std::fmin`, `std::fmax`, `std::fabs`, `std::isfinite` - the bounds
#include <cstring> // `std::memcpy` - coincident points, prototypes and each query's exact row

#include <algorithm> // `std::nth_element` - the oracle's nearest
#include <array>     // `std::array` - the prototypes' point counts, one cloud a pack takes
#include <limits>    // `std::numeric_limits` - the node-ID type's sentinel
#include <span>      // `std::span` - a cloud's coordinates
#include <string>    // `std::string` - the cases' labels
#include <vector>    // `std::vector` - the tape and its offsets

#include <usearch_features.h> // `shapes_dtype_compiled` - the widths the class units define bundles for

#include "usearch/shapes_index.h"       // `usearch_shapes_init_vram` - the C verbs over the same index
#include "usearch/shapes/ram_index.hpp" // `ram_index` - the index on CPUs
#if USEARCH_ARCH_CUDA_
#include "usearch/shapes/vram_nvidia_metric.cuh" // `shapes_ladder` - the NVIDIA kits
#endif
#if USEARCH_ARCH_ROCM_
#include "usearch/shapes/vram_amd_metric.hip" // `shapes_ladder` - the AMD kits
#endif
#if USEARCH_ARCH_METAL_
#include "usearch/shapes/vram_apple_index.hpp" // `vram_apple_index` - the index on Apple GPUs
#endif

#include "harness.hpp"     // `run_test_case`, `expect_equal` - the cases & their checks
#include "classes.hpp"     // `gpu_class_t`, `gpu_class_compiled` - the classes the build carries kits for
#include "shapes_kits.hpp" // `shapes_vram_kit`, `shapes_nvidia_fatbin`, `shapes_amd_code_object` - what a build compiles

namespace unum::usearch::test::shapes {
using namespace unum::usearch::shapes;

#if USEARCH_ARCH_CUDA_ || USEARCH_ARCH_ROCM_ || USEARCH_ARCH_METAL_

/** How a collection draws its clouds, as the file's docblock describes. */
enum class cloud_kind_t { random_k, coincident_k, collinear_k, molecular_k };

/** The fewest and the most points a drawn cloud holds. */
constexpr std::size_t shapes_min_points_k = 10, shapes_max_points_k = 60;

/** Draws a cloud of @p kind into every row of @p clouds, @b [clouds,points·3] interleaved
 *  coordinates from the row's start in rows @c shapes_max_points_k points wide, and its point count
 *  into @p points. */
static void generate_clouds(cloud_kind_t kind, u64_t seed, nk::matrix_span<f64_t> clouds,
                            std::span<std::size_t> points) {
    constexpr std::size_t prototypes_k = 8, jittered_points_k = 4;
    split_mix_generator_t random_generator {seed};
    uniform_between<f64_t> const centered {-1, 1};
    uniform_below<u32_t> const points_distribution {shapes_max_points_k - shapes_min_points_k + 1};
    uniform_below<u32_t> const prototype_distribution {prototypes_k};
    uniform_below<u32_t> const mirror_distribution {4};
    nk::matrix<f64_t> prototypes = make_matrix<f64_t>(prototypes_k, shapes_max_points_k * 3);
    std::array<std::size_t, prototypes_k> prototype_points;
    for (std::size_t prototype = 0; prototype != prototypes_k; ++prototype) {
        prototype_points[prototype] = shapes_min_points_k + points_distribution(random_generator);
        for (std::size_t coordinate = 0; coordinate != prototype_points[prototype] * 3; ++coordinate)
            prototypes[prototype, coordinate] = 2 * centered(random_generator);
    }
    for (std::size_t entry = 0; entry != clouds.extent(0); ++entry) {
        f64_t* const cloud = clouds.row(entry).data();
        std::size_t const drawn_points = shapes_min_points_k + points_distribution(random_generator);
        std::array<f64_t, 3> const origin {centered(random_generator), centered(random_generator),
                                           centered(random_generator)};
        std::array<f64_t, 3> const direction {centered(random_generator), centered(random_generator),
                                              centered(random_generator)};
        points[entry] = drawn_points;
        switch (kind) {
        case cloud_kind_t::random_k:
            for (std::size_t coordinate = 0; coordinate != drawn_points * 3; ++coordinate)
                cloud[coordinate] = 4 * centered(random_generator);
            break;
        case cloud_kind_t::coincident_k:
            for (std::size_t point = 0; point != drawn_points; ++point)
                std::memcpy(cloud + point * 3, origin.data(), sizeof(origin));
            break;
        case cloud_kind_t::collinear_k:
            for (std::size_t point = 0; point != drawn_points; ++point) {
                f64_t const step = 4 * centered(random_generator);
                for (std::size_t axis = 0; axis != 3; ++axis)
                    cloud[point * 3 + axis] = origin[axis] + step * direction[axis];
            }
            break;
        case cloud_kind_t::molecular_k: {
            std::size_t const prototype = prototype_distribution(random_generator);
            points[entry] = prototype_points[prototype];
            std::memcpy(cloud, prototypes.row(prototype).data(), points[entry] * 3 * sizeof(f64_t));
            uniform_below<u32_t> const point_distribution {static_cast<u32_t>(points[entry])};
            for (std::size_t jitter = 0; jitter != jittered_points_k; ++jitter)
                for (std::size_t axis = 0, point = point_distribution(random_generator); axis != 3; ++axis)
                    cloud[point * 3 + axis] += 0.15 * centered(random_generator);
            f64_t const mirror = mirror_distribution(random_generator) == 0 ? -1 : 1;
            for (std::size_t point = 0; point != points[entry]; ++point) {
                cloud[point * 3] *= mirror;
                for (std::size_t axis = 0; axis != 3; ++axis) cloud[point * 3 + axis] += 4 * origin[axis];
            }
            break;
        }
        }
    }
}

/** How far a serial distance under @p kernel between packs of @p scalar_type_ points, @p points of
 *  them in all, may lie from the exact @p distance by the kernels' error bound: relative to it for
 *  Chamfer and Hausdorff, and for the transports through the root of the bound on
 *  Wasserstein-Procrustes' squared distance or Gromov-Wasserstein's loss, relative to the square of
 *  @p radii , the sum of the clouds' largest radii. */
template <typename scalar_type_>
static f64_t shapes_error_bound(nk_kernel_kind_t kernel, std::size_t points, f64_t radii, f64_t distance) {
    constexpr nk_dtype_t dtype_k = scalar_type_::dtype();
    if (kernel == nk_kernel_chamfers_packed_k) return nk_chamfers_error_bound(dtype_k, points).relative * distance;
    if (kernel == nk_kernel_hausdorffs_packed_k) return nk_hausdorffs_error_bound(dtype_k).relative * distance;
    // Wasserstein-Procrustes reports the root of its squared distance, Gromov-Wasserstein half the
    // root of its loss, and both parts of their records scale with the square of the radii.
    bool const gromov = kernel == nk_kernel_gromovwassersteins_packed_k;
    f64_t const root_scale = gromov ? 0.5 : 1.0;
    nk_error_bound_t const bound = gromov ? nk_gromovwassersteins_error_bound(dtype_k, points)
                                          : nk_wassersteinprocrustes_error_bound(dtype_k, points);
    f64_t const squared = (bound.magnitude + bound.absolute) * radii * radii;
    return root_scale * std::fmin(std::sqrt(squared), root_scale * squared / distance);
}

#if USEARCH_ARCH_CUDA_

/** What the NVIDIA collections build on: the executor, the face's storage and the contexts carved
 *  from the executor's run. */
struct nvidia_cells_t {
    using executor_t = cuda_executor_t;
    using traversal_context_t = cuda_scratch_t::traversal_context_t;

    static cuda_virtual_memory_allocator<byte_t> storage(executor_t& executor, int device) noexcept {
        return cuda_virtual_memory_allocator<byte_t> {executor.stream(0).handle.api(),
                                                      test::gpu_drivers().extensions.cuda, device};
    }
    static cuda_arena_allocator_t arena(executor_t& executor) noexcept {
        return cuda_arena_allocator_t {executor.stream(0).memory.arena, executor.stream(0)};
    }
    static cuda_api_t const& api() noexcept { return test::gpu_drivers().cuda; }
    inline static constexpr gpu_vendor_t vendor_k = gpu_vendor_t::nvidia_k;
    inline static constexpr char runtime_k[] = "CUDA";
};
using cell_vendor_t = nvidia_cells_t;

#elif USEARCH_ARCH_ROCM_

/** What the AMD collections build on: the executor, the face's storage and the contexts carved from
 *  the executor's run. */
struct amd_cells_t {
    using executor_t = hip_executor_t;
    using traversal_context_t = hip_scratch_t::traversal_context_t;

    static hip_virtual_memory_allocator<byte_t> storage(executor_t& executor, int device) noexcept {
        return hip_virtual_memory_allocator<byte_t> {executor.stream(0).handle.api(),
                                                     test::gpu_drivers().extensions.hip, device};
    }
    static hip_arena_allocator_t arena(executor_t& executor) noexcept {
        return hip_arena_allocator_t {executor.stream(0).memory.arena, executor.stream(0)};
    }
    static hip_api_t const& api() noexcept { return test::gpu_drivers().hip; }
    inline static constexpr gpu_vendor_t vendor_k = gpu_vendor_t::amd_k;
    inline static constexpr char runtime_k[] = "ROCm";
};
using cell_vendor_t = amd_cells_t;

#else

/** What the Apple collections build on: the executor, the face's storage and the contexts over its
 *  stream. */
struct apple_cells_t {
    using executor_t = metal_executor_t;

    static metal_unified_allocator_t storage(executor_t& executor, int) noexcept {
        return metal_unified_allocator_t {*executor.stream(0).handle.context(),
                                          static_cast<int>(executor.stream(0).ordinal), *executor.stream(0).kernels};
    }
    static metal_unified_allocator_t arena(executor_t& executor) noexcept {
        return metal_unified_allocator_t {executor.stream(0)};
    }
};
using cell_vendor_t = apple_cells_t;

#endif

/** Scores the packs @p first and @p second under @p kernel by the serial kit into @p distance ,
 *  sizing @p workspace for it; superposition, which no kit function scores, answers unsupported. */
template <typename scalar_type_>
static nk_status_t score_serially(nk_kernel_kind_t kernel, void const* first, void const* second,
                                  std::vector<byte_t, nk::aligned_allocator<byte_t>>& workspace,
                                  typename shapes_ladder<scalar_type_, nk_cap_serial_k>::kit_t::distance_t& distance) {
    using kit_t = typename shapes_ladder<scalar_type_, nk_cap_serial_k>::kit_t;
    constexpr std::size_t points_k = shapes_max_points_k, stride_k = sizeof(distance);
    auto const infinity = std::numeric_limits<typename kit_t::distance_t>::infinity();
    if (kernel == nk_kernel_hausdorffs_packed_k)
        return kit_t::hausdorffs(&first, 1, &second, 1, points_k, points_k, &distance, stride_k, nullptr, &infinity,
                                 nullptr);
    auto const sized_by = [&](auto workspace_of) {
        nk_workspace_t needs {};
        nk_status_t const sized = workspace_of(points_k, points_k, &needs, nullptr);
        if (sized == nk_success_k) workspace.resize(needs.device.fastest_bytes);
        return sized;
    };
    auto const scored_by = [&](auto score, nk_status_t sized) {
        return sized != nk_success_k ? sized
                                     : score(&first, 1, &second, 1, points_k, points_k, &distance, stride_k, nullptr,
                                             workspace.data(), workspace.size(), nullptr);
    };
    switch (kernel) {
    case nk_kernel_chamfers_packed_k:
        if (nk_status_t const sized = sized_by(kit_t::chamfers_workspace); sized != nk_success_k) return sized;
        return kit_t::chamfers(&first, 1, &second, 1, points_k, points_k, &distance, stride_k, nullptr, &infinity,
                               workspace.data(), workspace.size(), nullptr);
    case nk_kernel_wassersteinprocrustes_packed_k:
        return scored_by(kit_t::wassersteinprocrustes, sized_by(kit_t::wassersteinprocrustes_workspace));
    case nk_kernel_gromovwassersteins_packed_k:
        return scored_by(kit_t::gromovwassersteins, sized_by(kit_t::gromovwassersteins_workspace));
    case nk_kernel_warpingprocrustes_packed_k:
        return scored_by(kit_t::warpingprocrustes, sized_by(kit_t::warpingprocrustes_workspace));
    default: return nk_unsupported_k;
    }
}

/**
 *  @brief One collection of @p count clouds of @p kind and as many held-out queries of
 *      @p scalar_type_ as it holds, @c recall_samples_k at most, built on the GPU in the face
 *      @p vram_index_type_, and in RAM under the kits of @p kernel alike.
 *
 *  Every match the GPU reports must hold the pair's serial distance within the kernels' error
 *  bound, ascending, zero for a transport between coincident clouds, but a transport's on collinear
 *  clouds, whose tied sign flips may settle in another local optimum, need only be finite. Recall
 *  at ten counts the matches the serial distances rank among the ten nearest, and the GPU's must
 *  reach the RAM index's at the same breadth, give or take a twentieth. A walk past what a slice's
 *  32 bits address is refused.
 */
template <typename scalar_type_, typename vram_index_type_>
static void test_shapes_vram_collection(u64_t seed, cell_vendor_t::executor_t& executor, nk_kernel_kind_t kernel,
                                        cloud_kind_t kind, std::size_t count) {
    using vram_index_t = vram_index_type_;
    checks_held_t const held;
    using kit_t = typename shapes_ladder<scalar_type_, nk_cap_cpus_k>::kit_t;
    using serial_kit_t = typename shapes_ladder<scalar_type_, nk_cap_serial_k>::kit_t;
    using ram_index_t = ram_index<kit_t>;
    using value_t = typename ram_index_t::value_t;
    using distance_t = typename kit_t::distance_t;
    constexpr std::size_t wanted_k = 10, expansion_k = 64, batches_k = 3;
    bool const transport = kernel == nk_kernel_wassersteinprocrustes_packed_k ||
                           kernel == nk_kernel_gromovwassersteins_packed_k;
    bool const judges_distances = !transport || kind != cloud_kind_t::collinear_k;

    std::size_t const queries_count = min_of(count, recall_samples_k);
    std::size_t const clouds_count = count + queries_count;
    nk::matrix<f64_t> clouds = make_matrix<f64_t>(clouds_count, shapes_max_points_k * 3);
    nk::matrix<scalar_type_> stored = make_matrix<scalar_type_>(clouds_count, shapes_max_points_k * 3);
    nk::vector<std::size_t> points = make_vector<std::size_t>(clouds_count);
    std::vector<std::size_t> offsets {nk_default_alignment_k};
    generate_clouds(kind, seed, clouds.span(), to_writable_span(points));
    for (std::size_t entry = 0; entry != clouds_count; ++entry) {
        for (std::size_t coordinate = 0; coordinate != points[entry] * 3; ++coordinate)
            stored[entry, coordinate] = narrowed_value<scalar_type_>(clouds[entry, coordinate]);
        nk_workspace_t pack {};
        if (!expect_true(serial_kit_t::pack_size(points[entry], &pack) == nk_success_k)) return;
        offsets.push_back(offsets.back() + pack.device.fastest_bytes);
    }
    auto stored_cloud = [&](std::size_t entry) noexcept {
        return to_span(stored.view().row(entry).as_vector()).first(points[entry] * 3);
    };
    std::vector<byte_t, nk::aligned_allocator<byte_t>> tape(offsets.back());
    nk::vector<f64_t> radii = make_vector<f64_t>(clouds_count);
    for (std::size_t entry = 0; entry != clouds_count; ++entry) {
        expect_true(
            serial_kit_t::pack(reinterpret_cast<typename scalar_type_::raw_t const*>(stored_cloud(entry).data()),
                               points[entry], tape.data() + offsets[entry], nullptr) == nk_success_k);
        distance_t radius = 0;
        nk_size_t packed_points = 0;
        if (!expect_true(serial_kit_t::packed_shape(tape.data() + offsets[entry], &packed_points, nullptr, nullptr,
                                                    nullptr, nullptr, &radius, nullptr) == nk_success_k))
            return;
        radii[entry] = radius;
    }

    std::vector<byte_t, nk::aligned_allocator<byte_t>> workspace;

    // The serial distances of every query to every stored cloud, over the packs the GPU stores, and
    // the `wanted_k`-th of each query's, which bounds a match.
    nk::matrix<distance_t> exact = make_matrix<distance_t>(queries_count, count);
    nk::vector<distance_t> ranked = make_vector<distance_t>(count);
    nk::vector<distance_t> reaches = make_vector<distance_t>(queries_count);
    for (std::size_t query = 0; query != queries_count; ++query) {
        for (std::size_t entry = 0; entry != count; ++entry) {
            nk_status_t const status = score_serially<scalar_type_>(kernel, tape.data() + offsets[count + query],
                                                                    tape.data() + offsets[entry], workspace,
                                                                    exact[query, entry]);
            if (!expect_true(status == nk_success_k && std::isfinite(exact[query, entry]))) return;
        }
        std::span<distance_t> const nearest = to_writable_span(ranked);
        std::memcpy(nearest.data(), exact.view().row(query).data(), count * sizeof(distance_t));
        std::nth_element(nearest.begin(), nearest.begin() + (wanted_k - 1), nearest.end());
        reaches[query] = nearest[wanted_k - 1];
    }

    ram_index_t ram_index;
    typename ram_index_t::traversal_context_t ram_context {seed};
    typename value_t::allocator_type const value_allocator {ram_index.get_allocator()};
    std::size_t ram_matched = 0;
    // The RAM reference ranks under the cell's kind, which each metric type pins.
    auto rank_on_ram = [&]<typename metric_type_>(metric_type_ metric) noexcept {
        expect_true(bool(ram_index.reserve(count)));
        for (std::size_t entry = 0; entry != count; ++entry) {
            std::array const cloud {stored_cloud(entry)};
            auto [value, pack_status] = value_t::make(cloud, value_allocator, serial_kit_t::pack_size,
                                                      serial_kit_t::pack);
            if (!expect_true(succeeded(pack_status))) return false;
            uuid128_t const key = uuid_of(entry);
            expect_equal(ram_index
                             .insert({&value, 1}, {&key, 1}, metric, {}, ram_context,
                                     us::basic::keep_diverse_t {connectivity_32_k}, {expansion_k})
                             .status,
                         status_code_t::success_k);
        }
        for (std::size_t query = 0; query != queries_count; ++query) {
            std::array const cloud {stored_cloud(count + query)};
            auto const [value, pack_status] = value_t::make(cloud, value_allocator, serial_kit_t::pack_size,
                                                            serial_kit_t::pack);
            if (!expect_true(succeeded(pack_status))) return false;
            expect_equal(ram_index.search(value, {expansion_k}, metric, ram_context).status, status_code_t::success_k);
            std::size_t const found_count = min_of(wanted_k, ram_context.results.size());
            for (std::size_t rank = 0; rank != found_count; ++rank)
                ram_matched += exact[query, ram_context.results[rank].node_id] <= reaches[query];
        }
        return true;
    };
    bool const ram_ranked =
        kernel == nk_kernel_hausdorffs_packed_k
            ? rank_on_ram(shapes_metric<kit_t, nk_kernel_hausdorffs_packed_k> {forkunion_allocator_t {}})
        : kernel == nk_kernel_wassersteinprocrustes_packed_k
            ? rank_on_ram(shapes_metric<kit_t, nk_kernel_wassersteinprocrustes_packed_k> {forkunion_allocator_t {}})
        : kernel == nk_kernel_gromovwassersteins_packed_k
            ? rank_on_ram(shapes_metric<kit_t, nk_kernel_gromovwassersteins_packed_k> {forkunion_allocator_t {}})
            : rank_on_ram(shapes_metric<kit_t, nk_kernel_chamfers_packed_k> {forkunion_allocator_t {}});
    if (!ram_ranked) return;

    int const device = static_cast<int>(executor.stream(0).ordinal);
    vram_index_t vram_index {kernel, cell_vendor_t::storage(executor, device)};
    expect_equal(vram_index.reserve({count, connectivity_32_k, offsets[count] - offsets[0]}).status,
                 status_code_t::success_k);
    typename vram_index_t::insert_config_t const insert_config {expansion_k};
    nk::vector<uuid128_t> keys = make_vector<uuid128_t>(count);
    for (std::size_t entry = 0; entry != count; ++entry) keys[entry] = uuid_of(entry);
    for (std::size_t batch = 0; batch != batches_k && held(); ++batch) {
        std::size_t const first = count * batch / batches_k, bound = count * (batch + 1) / batches_k;
        std::span<std::size_t const> const batch_offsets {offsets.data() + first, bound - first + 1};
        expect_equal(reserve_scratch(executor.stream(0),
                                     vram_index.traversal_memory_usage(
                                         tape_view<byte_t const> {tape.data(), batch_offsets}, insert_config)),
                     status_code_t::success_k);
        typename vram_index_t::traversal_context_t context {cell_vendor_t::arena(executor)};
        auto const [inserted, status] = vram_index.insert({keys.data() + first, bound - first},
                                                          {tape.data(), batch_offsets}, context, insert_config);
        expect_equal(status, status_code_t::success_k);
        expect_equal(inserted.first_id, first);
        expect_equal(inserted.new_size, bound);
    }
    expect_equal(vram_index.size(), count);

    using vram_distance_t = typename vram_index_t::distance_t;
    nk::matrix<u32_t> ids = make_matrix<u32_t>(queries_count, wanted_k);
    nk::matrix<vram_distance_t> distances = make_matrix<vram_distance_t>(queries_count, wanted_k);
    std::span<std::size_t const> const query_offsets {offsets.data() + count, queries_count + 1};
    typename vram_index_t::search_config_t const search_config {expansion_k, wanted_k};
    expect_equal(
        reserve_scratch(executor.stream(0), vram_index.traversal_memory_usage(
                                                tape_view<byte_t const> {tape.data(), query_offsets}, search_config)),
        status_code_t::success_k);
    typename vram_index_t::traversal_context_t context {cell_vendor_t::arena(executor)};
    if (held())
        expect_equal(
            vram_index.search({tape.data(), query_offsets}, ids.span(), distances.span(), search_config, context)
                .status,
            status_code_t::success_k);
    if (held())
        expect_equal(
            vram_index.search({tape.data(), query_offsets}, ids.span(), distances.span(), {1u << 27, wanted_k}, context)
                .status,
            status_code_t::overflow_k);
    std::size_t vram_matched = 0, judged = 0, beyond_bound = 0;
    f64_t worst_overshoot = 0, worst_reported = 0, worst_serial = 0;
    for (std::size_t query = 0; query != queries_count && held(); ++query) {
        std::size_t found_count = 0;
        vram_distance_t previous = 0;
        for (std::size_t rank = 0; rank != wanted_k; ++rank) {
            u32_t const id = ids[query, rank];
            if (id == (std::numeric_limits<u32_t>::max)()) break;
            vram_distance_t const distance = distances[query, rank];
            expect_true(found_count == 0 || previous <= distance);
            previous = distance, ++found_count;
            if (!expect_true(id < count)) continue;
            distance_t const serial = exact[query, id];
            vram_matched += serial <= reaches[query];
            expect_true(std::isfinite(distance));
            if (!judges_distances) continue;
            // A walk keeps each distance in its kit's type without its last bit beside a 32-bit
            // ID, as `vram_scored_node` packs it: a rounding and an ulp past the serial kernels'.
            f64_t const bound = 2 * shapes_error_bound<scalar_type_>(kernel, points[count + query] + points[id],
                                                                     radii[count + query] + radii[id], serial) +
                                1.5 * std::numeric_limits<vram_distance_t>::epsilon() * serial;
            f64_t const error = std::fabs(distance - serial);
            f64_t const overshoot = error == 0 ? 0 : error / bound;
            ++judged, beyond_bound += !(overshoot <= 1);
            if (overshoot > worst_overshoot)
                worst_overshoot = overshoot, worst_reported = distance, worst_serial = serial;
        }
        expect_equal(found_count, wanted_k);
    }
    f64_t const ram_recall = static_cast<f64_t>(ram_matched) / (queries_count * wanted_k);
    f64_t const vram_recall = static_cast<f64_t>(vram_matched) / (queries_count * wanted_k);
    if (vram_recall + recall_margin_k < ram_recall)
        fmt::print(stderr, "  recall at ten on {} clouds: {:.3f} on the GPU, {:.3f} in RAM\n", count, vram_recall,
                   ram_recall);
    expect_true(vram_recall + recall_margin_k >= ram_recall);
    expect_true(beyond_bound == 0,
                "{} of {} GPU distances lie past the bound of the serial ones, up to {:.3g} times it: {} for {}",
                beyond_bound, judged, worst_overshoot, worst_reported, worst_serial);
}

/**
 *  @brief The @p kernel over packs of @p scalar_type_ at the edges of their range, on the
 *      face @p vram_index_type_ over a few molecule-like clouds.
 *
 *  A query with a NaN or an infinite coordinate must report NaN for every match. On f32, the index
 *  also holds a box whose corners lie near the largest finite f32, which a singleton at its center
 *  lies a finite distance from past that f32 in f64: the walk must report it in f64, finite and
 *  past that f32, as the serial kernels score it. Gathered into an empty index, every stored cloud
 *  must find a finite match there. A cloud whose Gromov-Wasserstein scratch passes what a warp's 32
 *  bits address must be refused.
 */
template <typename scalar_type_, typename vram_index_type_>
static void test_shapes_vram_extremes(u64_t seed, cell_vendor_t::executor_t& executor, nk_kernel_kind_t kernel) {
    using vram_index_t = vram_index_type_;
    checks_held_t const held;
    using serial_kit_t = typename shapes_ladder<scalar_type_, nk_cap_serial_k>::kit_t;
    using distance_t = typename serial_kit_t::distance_t;
    constexpr bool box_k = std::is_same_v<scalar_type_, nk::f32_t>;
    constexpr std::size_t drawn_k = 16, expansion_k = 64;
    constexpr f64_t largest_k = (std::numeric_limits<f32_t>::max)();
    constexpr f64_t poisons_k[] = {std::numeric_limits<f64_t>::quiet_NaN(), std::numeric_limits<f64_t>::infinity(),
                                   -std::numeric_limits<f64_t>::infinity()};
    constexpr std::size_t poisoned_k = std::size(poisons_k);

    // The drawn clouds and the box are stored; the queries are the last drawn cloud with its first
    // coordinate poisoned each way, then the box's center.
    constexpr std::size_t count = drawn_k + box_k, queries_count = poisoned_k + box_k;
    std::size_t const clouds_count = count + queries_count;
    nk::matrix<f64_t> drawn = make_matrix<f64_t>(drawn_k + 1, shapes_max_points_k * 3);
    nk::vector<std::size_t> drawn_points = make_vector<std::size_t>(drawn_k + 1);
    generate_clouds(cloud_kind_t::molecular_k, seed, drawn.span(), to_writable_span(drawn_points));
    nk::matrix<f64_t> clouds = make_matrix<f64_t>(clouds_count, shapes_max_points_k * 3);
    nk::vector<std::size_t> points = make_vector<std::size_t>(clouds_count);
    auto copy_drawn = [&](std::size_t entry, std::size_t from) noexcept {
        points[entry] = drawn_points[from];
        std::memcpy(clouds.row(entry).data(), drawn.row(from).data(), points[entry] * 3 * sizeof(f64_t));
    };
    for (std::size_t entry = 0; entry != drawn_k; ++entry) copy_drawn(entry, entry);
    for (std::size_t poison = 0; poison != poisoned_k; ++poison) {
        copy_drawn(count + poison, drawn_k);
        clouds[count + poison, 0] = poisons_k[poison];
    }
    if constexpr (box_k) {
        points[drawn_k] = 8, points[clouds_count - 1] = 1;
        for (std::size_t corner = 0; corner != 8; ++corner)
            for (std::size_t axis = 0; axis != 3; ++axis)
                clouds[drawn_k, corner * 3 + axis] = ((corner >> axis) & 1 ? -1 : 1) * (0.95 - 0.05 * axis) * largest_k;
        for (std::size_t axis = 0; axis != 3; ++axis) clouds[clouds_count - 1, axis] = 0;
    }

    std::vector<std::size_t> offsets {nk_default_alignment_k};
    for (std::size_t entry = 0; entry != clouds_count; ++entry) {
        nk_workspace_t pack {};
        if (!expect_true(serial_kit_t::pack_size(points[entry], &pack) == nk_success_k)) return;
        offsets.push_back(offsets.back() + pack.device.fastest_bytes);
    }
    std::vector<byte_t, nk::aligned_allocator<byte_t>> tape(offsets.back());
    nk::vector<scalar_type_> stored = make_vector<scalar_type_>(shapes_max_points_k * 3);
    for (std::size_t entry = 0; entry != clouds_count; ++entry) {
        for (std::size_t coordinate = 0; coordinate != points[entry] * 3; ++coordinate)
            stored[coordinate] = narrowed_value<scalar_type_>(clouds[entry, coordinate]);
        expect_true(serial_kit_t::pack(reinterpret_cast<typename scalar_type_::raw_t const*>(stored.data()),
                                       points[entry], tape.data() + offsets[entry], nullptr) == nk_success_k);
    }

    int const device = static_cast<int>(executor.stream(0).ordinal);
    vram_index_t vram_index {kernel, cell_vendor_t::storage(executor, device)};
    expect_equal(vram_index.reserve({count, connectivity_32_k, offsets[count] - offsets[0]}).status,
                 status_code_t::success_k);
    typename vram_index_t::insert_config_t const insert_config {expansion_k};
    std::span<std::size_t const> const stored_offsets {offsets.data(), count + 1};
    expect_equal(
        reserve_scratch(executor.stream(0), vram_index.traversal_memory_usage(
                                                tape_view<byte_t const> {tape.data(), stored_offsets}, insert_config)),
        status_code_t::success_k);
    nk::vector<uuid128_t> keys = make_vector<uuid128_t>(count);
    for (std::size_t entry = 0; entry != count; ++entry) keys[entry] = uuid_of(entry);
    {
        typename vram_index_t::traversal_context_t context {cell_vendor_t::arena(executor)};
        expect_equal(
            vram_index.insert({keys.data(), count}, {tape.data(), stored_offsets}, context, insert_config).status,
            status_code_t::success_k);
    }
    if (!held()) return;

    using vram_distance_t = typename vram_index_t::distance_t;
    nk::matrix<u32_t> ids = make_matrix<u32_t>(queries_count, count);
    nk::matrix<vram_distance_t> distances = make_matrix<vram_distance_t>(queries_count, count);
    std::span<std::size_t const> const query_offsets {offsets.data() + count, queries_count + 1};
    typename vram_index_t::search_config_t const search_config {expansion_k, count};
    expect_equal(
        reserve_scratch(executor.stream(0), vram_index.traversal_memory_usage(
                                                tape_view<byte_t const> {tape.data(), query_offsets}, search_config)),
        status_code_t::success_k);
    typename vram_index_t::traversal_context_t context {cell_vendor_t::arena(executor)};
    expect_equal(
        vram_index.search({tape.data(), query_offsets}, ids.span(), distances.span(), search_config, context).status,
        status_code_t::success_k);
    for (std::size_t query = 0; query != queries_count && held(); ++query) {
        bool const poisoned = query < poisoned_k;
        std::size_t found_count = 0, unexpected = 0;
        vram_distance_t box_distance = 0, first_unexpected = 0;
        for (std::size_t rank = 0; rank != count; ++rank) {
            u32_t const id = ids[query, rank];
            if (id == (std::numeric_limits<u32_t>::max)()) break;
            vram_distance_t const distance = distances[query, rank];
            bool const expected = poisoned ? std::isnan(distance) : std::isfinite(distance);
            if (!expected && !unexpected++) first_unexpected = distance;
            ++found_count;
            if (id == drawn_k) box_distance = distance;
        }
        expect_true(found_count != 0);
        expect_true(unexpected == 0, "{} of {} distances from the query #{} are {}, the first {}", unexpected,
                    found_count, query, poisoned ? "not NaN" : "not finite", first_unexpected);
        if (poisoned) continue;
        // The box's f64 distance passes the largest finite f32 and stays finite, where a
        // superposition's never passes one.
        if (kernel != nk_kernel_superposition_k) {
            std::vector<byte_t, nk::aligned_allocator<byte_t>> workspace;
            distance_t serial = 0;
            nk_status_t const scored = score_serially<scalar_type_>(kernel, tape.data() + offsets[clouds_count - 1],
                                                                    tape.data() + offsets[drawn_k], workspace, serial);
            expect_true(scored == nk_success_k && std::isfinite(serial) && serial > largest_k,
                        "the box lies {} from its center serially", serial);
        }
        expect_true(box_distance != 0, "the walk reports no distance to the box");
        expect_true(kernel == nk_kernel_superposition_k || box_distance > largest_k,
                    "the walk reports the box {} away, short of the largest finite f32", box_distance);
    }

    // A gather into an empty index raises its longest stored cloud past the one it held, which its
    // round must size every walker's scratch by.
    if (!held()) return;
    vram_index_t gathered {kernel, cell_vendor_t::storage(executor, device)};
    expect_equal(gathered.reserve({count, connectivity_32_k, offsets[count] - offsets[0]}).status,
                 status_code_t::success_k);
    expect_equal(reserve_scratch(executor.stream(0),
                                 vram_index.traversal_memory_usage(typename vram_index_t::refine_config_t {}, count)),
                 status_code_t::success_k);
    vram_index_t* const sources[] = {&vram_index};
    vram_index_t* const targets[] = {&gathered};
    expect_equal(gathered.reshard(sources, targets, {}, context).status, status_code_t::success_k);
    expect_equal(gathered.size(), count);
    nk::matrix<u32_t> nearest_ids = make_matrix<u32_t>(count, 1);
    nk::matrix<vram_distance_t> nearest_distances = make_matrix<vram_distance_t>(count, 1);
    expect_equal(gathered
                     .search({tape.data(), stored_offsets}, nearest_ids.span(), nearest_distances.span(),
                             {expansion_k, 1}, context)
                     .status,
                 status_code_t::success_k);
    std::size_t unfound = 0;
    for (std::size_t query = 0; query != count; ++query)
        unfound += nearest_ids[query, 0] == (std::numeric_limits<u32_t>::max)() ||
                   !std::isfinite(nearest_distances[query, 0]);
    expect_true(unfound == 0, "{} of {} stored clouds find no finite match once gathered", unfound, count);

    if (kernel != nk_kernel_gromovwassersteins_packed_k || !held()) return;
    constexpr std::size_t vast_points_k = 12000;
    nk_workspace_t vast_pack {};
    if (!expect_true(serial_kit_t::pack_size(vast_points_k, &vast_pack) == nk_success_k)) return;
    std::size_t const vast_bytes = vast_pack.device.fastest_bytes;
    nk::vector<scalar_type_> vast = make_vector<scalar_type_>(vast_points_k * 3);
    for (std::size_t coordinate = 0; coordinate != vast_points_k * 3; ++coordinate)
        vast[coordinate] = narrowed_value<scalar_type_>(static_cast<f64_t>(coordinate % 97) / 8);
    std::size_t const vast_offsets[] = {nk_default_alignment_k, nk_default_alignment_k + vast_bytes};
    std::vector<byte_t, nk::aligned_allocator<byte_t>> vast_tape(vast_offsets[1]);
    expect_true(serial_kit_t::pack(reinterpret_cast<typename scalar_type_::raw_t const*>(vast.data()), vast_points_k,
                                   vast_tape.data() + vast_offsets[0], nullptr) == nk_success_k);
    vram_index_t vast_index {kernel, cell_vendor_t::storage(executor, device)};
    expect_equal(vast_index.reserve({1, connectivity_32_k, vast_bytes}).status, status_code_t::success_k);
    uuid128_t const vast_key = uuid_of(0);
    typename vram_index_t::traversal_context_t vast_context {cell_vendor_t::arena(executor)};
    expect_equal(vast_index
                     .insert({&vast_key, 1}, {vast_tape.data(), std::span<std::size_t const> {vast_offsets}},
                             vast_context, insert_config)
                     .status,
                 status_code_t::overflow_k);
}

/** Every kind's kernel, by the constant naming it, at the edges of the range. */
struct shapes_kernel_label_t {
    nk_kernel_kind_t kernel;
    char const* label;
};
static constexpr shapes_kernel_label_t extreme_kernels_k[] = {
    {nk_kernel_chamfers_packed_k, "nk_kernel_chamfers_packed_k"},
    {nk_kernel_hausdorffs_packed_k, "nk_kernel_hausdorffs_packed_k"},
    {nk_kernel_wassersteinprocrustes_packed_k, "nk_kernel_wassersteinprocrustes_packed_k"},
    {nk_kernel_gromovwassersteins_packed_k, "nk_kernel_gromovwassersteins_packed_k"},
    {nk_kernel_warpingprocrustes_packed_k, "nk_kernel_warpingprocrustes_packed_k"},
    {nk_kernel_superposition_k, "nk_kernel_superposition_k"}};

#endif // USEARCH_ARCH_CUDA_ || USEARCH_ARCH_METAL_
#if USEARCH_ARCH_CUDA_

/** The NVIDIA face over packs of @p scalar_type_ under the @p kit_type_ of @p gpu_class_, on
 *  the fatbin of the walk family walking by @p family_ . */
template <typename kit_type_, typename scalar_type_, gpu_class_t gpu_class_, u32_t family_>
using shapes_face_t =
    vram_nvidia_index<kit_type_, u32_t, shapes_nvidia_fatbin<gpu_class_, scalar_type_::dtype(), family_>>;

#elif USEARCH_ARCH_ROCM_

/** The AMD face over packs of @p scalar_type_ under the @p kit_type_ of @p gpu_class_, on the code
 *  object of the walk family walking by @p family_ . */
template <typename kit_type_, typename scalar_type_, gpu_class_t gpu_class_, u32_t family_>
using shapes_face_t =
    vram_amd_index<kit_type_, u32_t, shapes_amd_code_object<gpu_class_, scalar_type_::dtype(), family_>>;

#endif
#if USEARCH_ARCH_CUDA_ || USEARCH_ARCH_ROCM_

/** The NVIDIA class whose unit builds F32 packs and every kept family's faces: the Ampere floor,
 *  or a monoversioned build's one class; a multiversioned Blackwell class builds the nearest
 *  family's F16 faces alone. */
constexpr gpu_class_t cuda_f32_class_k = gpu_class_compiled(gpu_class_t::nvidia_ampere_k) ? gpu_class_t::nvidia_ampere_k
                                                                                          : cuda_class_k;

/** The AMD class whose unit builds F32 packs: CDNA3 where the build keeps it, else its class. */
constexpr gpu_class_t hip_f32_class_k = gpu_class_compiled(gpu_class_t::amd_cdna3_k) ? gpu_class_t::amd_cdna3_k
                                                                                     : hip_class_k;

/** Hands @p check the face over packs of @p scalar_type_ under the kits of @p gpu_class_ walking by
 *  @p family_ , superposition's once per kept distance scale, or skips where the build compiles
 *  none: a kept family's on NVIDIA's and AMD's F32 classes, and the nearest family's on any. */
template <typename scalar_type_, gpu_class_t gpu_class_, u32_t family_, typename check_type_>
static case_result_t on_shapes_face(check_type_& check) {
    if constexpr (!shapes_family_kept(family_) || (family_ != nk_kernel_chamfers_packed_k &&
                                                   gpu_class_ != cuda_f32_class_k && gpu_class_ != hip_f32_class_k))
        return case_result_t::skipped("built without the metric in USEARCH_SHAPES_METRICS");
    else {
        auto const visit = [&]<typename kit_type_>(std::type_identity<kit_type_>) {
            check(std::type_identity<shapes_face_t<kit_type_, scalar_type_, gpu_class_, family_>> {});
        };
        if constexpr (family_ != nk_kernel_superposition_k)
            visit(std::type_identity<shapes_vram_kit<scalar_type_, gpu_class_>> {});
        else {
            if constexpr (shapes_metric_compiled(usearch_shapes_metric_protein_superposition_k))
                visit(std::type_identity<
                      superposition_vram_kit<scalar_type_, gpu_class_, protein_superposition_scale_t>> {});
            if constexpr (shapes_metric_compiled(usearch_shapes_metric_rna_superposition_k))
                visit(
                    std::type_identity<superposition_vram_kit<scalar_type_, gpu_class_, rna_superposition_scale_t>> {});
        }
        return {};
    }
}

/** Hands @p check the face walking by the family of @p kernel , as @ref on_shapes_face does. */
template <typename scalar_type_, gpu_class_t gpu_class_, typename check_type_>
static case_result_t on_shapes_family(nk_kernel_kind_t kernel, check_type_&& check) {
    u32_t const family = shapes_family_of(kernel);
    if (family == nk_kernel_gromovwassersteins_packed_k)
        return on_shapes_face<scalar_type_, gpu_class_, nk_kernel_gromovwassersteins_packed_k>(check);
    if (family == nk_kernel_wassersteinprocrustes_packed_k)
        return on_shapes_face<scalar_type_, gpu_class_, nk_kernel_wassersteinprocrustes_packed_k>(check);
    if (family == nk_kernel_warpingprocrustes_packed_k)
        return on_shapes_face<scalar_type_, gpu_class_, nk_kernel_warpingprocrustes_packed_k>(check);
    if (family == nk_kernel_superposition_k)
        return on_shapes_face<scalar_type_, gpu_class_, nk_kernel_superposition_k>(check);
    return on_shapes_face<scalar_type_, gpu_class_, nk_kernel_chamfers_packed_k>(check);
}

/** The collection of @p kind clouds under @p kernel on the face of its walk family, as
 *  @ref test_shapes_vram_collection checks it. */
template <typename scalar_type_, gpu_class_t gpu_class_>
static case_result_t test_shapes_vram_family(u64_t seed, cell_vendor_t::executor_t& executor, nk_kernel_kind_t kernel,
                                             cloud_kind_t kind, std::size_t count) {
    return on_shapes_family<scalar_type_, gpu_class_>(kernel, [&]<typename face_type_>(std::type_identity<face_type_>) {
        test_shapes_vram_collection<scalar_type_, face_type_>(seed, executor, kernel, kind, count);
    });
}

/** The @p kernel at the edges of the range on the face of its walk family, as
 *  @ref test_shapes_vram_extremes checks it. */
template <typename scalar_type_, gpu_class_t gpu_class_>
static case_result_t test_shapes_vram_family_extremes(u64_t seed, cell_vendor_t::executor_t& executor,
                                                      nk_kernel_kind_t kernel) {
    return on_shapes_family<scalar_type_, gpu_class_>(kernel, [&]<typename face_type_>(std::type_identity<face_type_>) {
        test_shapes_vram_extremes<scalar_type_, face_type_>(seed, executor, kernel);
    });
}

/** Growing a context's arena, or lending it to a launch's scratch, leaves stamps in the visited
 *  sets, so the next walks must start from epoch zero over a zeroed arena. */
static void test_shapes_vram_arena_epochs(cell_vendor_t::executor_t& executor) {
    expect_equal(reserve_scratch(executor.stream(0), std::size_t {1} << 20), status_code_t::success_k);
    cell_vendor_t::traversal_context_t context {cell_vendor_t::arena(executor)};
    auto const expect_epoch = [&](u32_t expected_epoch) {
        auto const [epoch, status] = context.take_epochs(8, 256, 64);
        expect_true(succeeded(status));
        expect_equal(epoch, expected_epoch);
    };
    expect_true(succeeded(context.reserve_arena(4096)));
    expect_epoch(0u);
    expect_epoch(8u);
    expect_true(succeeded(context.reserve_arena(8192)));
    expect_epoch(0u);
    expect_true(succeeded(context.reserve_arena_scratch(4096)));
    expect_epoch(0u);
}

/** Every collection under the kits of @p gpu_class_: the F16 ones and, where the class builds F32
 *  packs, the F32 ones, then every kind at the edges of the range. Only NVIDIA's and AMD's F32
 *  classes walk kinds but Chamfer and Hausdorff, the transports over fewer clouds, as their serial
 *  references are slow. */
template <gpu_class_t gpu_class_>
static void run_shapes_vram_class_cases(cell_vendor_t::executor_t& executor, char const* gpu_class) {
    constexpr nk_kernel_kind_t chamfer_k = nk_kernel_chamfers_packed_k, hausdorff_k = nk_kernel_hausdorffs_packed_k;
    constexpr nk_kernel_kind_t procrustes_k = nk_kernel_wassersteinprocrustes_packed_k;
    constexpr nk_kernel_kind_t gromov_k = nk_kernel_gromovwassersteins_packed_k;
    constexpr bool transports_k = gpu_class_ == cuda_f32_class_k || gpu_class_ == hip_f32_class_k;
    struct cell_t {
        char const* name;
        char const* label;
        nk_kernel_kind_t kernel;
        cloud_kind_t kind;
        std::size_t count;
    };
    cell_t const f16_cells[] = {
        {"random", "nk_kernel_chamfers_packed_k, cloud_kind_t::random_k", chamfer_k, cloud_kind_t::random_k, 1024},
        {"coincident", "nk_kernel_hausdorffs_packed_k, cloud_kind_t::coincident_k", hausdorff_k,
         cloud_kind_t::coincident_k, 256},
        {"collinear", "nk_kernel_chamfers_packed_k, cloud_kind_t::collinear_k", chamfer_k, cloud_kind_t::collinear_k,
         1024},
        {"molecular", "nk_kernel_hausdorffs_packed_k, cloud_kind_t::molecular_k", hausdorff_k,
         cloud_kind_t::molecular_k, 1024},
        {"procrustes", "nk_kernel_wassersteinprocrustes_packed_k, cloud_kind_t::molecular_k", procrustes_k,
         cloud_kind_t::molecular_k, 24},
        {"gromov", "nk_kernel_gromovwassersteins_packed_k, cloud_kind_t::molecular_k", gromov_k,
         cloud_kind_t::molecular_k, 24},
        {"procrustes-coincident", "nk_kernel_wassersteinprocrustes_packed_k, cloud_kind_t::coincident_k", procrustes_k,
         cloud_kind_t::coincident_k, 32},
        {"gromov-coincident", "nk_kernel_gromovwassersteins_packed_k, cloud_kind_t::coincident_k", gromov_k,
         cloud_kind_t::coincident_k, 32},
        {"procrustes-collinear", "nk_kernel_wassersteinprocrustes_packed_k, cloud_kind_t::collinear_k", procrustes_k,
         cloud_kind_t::collinear_k, 32},
        {"gromov-collinear", "nk_kernel_gromovwassersteins_packed_k, cloud_kind_t::collinear_k", gromov_k,
         cloud_kind_t::collinear_k, 32}};
    cell_t const f32_cells[] = {
        {"f32", "nk_kernel_chamfers_packed_k, cloud_kind_t::molecular_k", chamfer_k, cloud_kind_t::molecular_k, 1024},
        {"f32-procrustes", "nk_kernel_wassersteinprocrustes_packed_k, cloud_kind_t::molecular_k", procrustes_k,
         cloud_kind_t::molecular_k, 16},
        {"f32-gromov", "nk_kernel_gromovwassersteins_packed_k, cloud_kind_t::molecular_k", gromov_k,
         cloud_kind_t::molecular_k, 16}};
    u64_t const seed = test_run.settings.seed;
    // A width `USEARCH_SHAPES_DTYPES` leaves out has no bundle to link against.
    if constexpr (shapes_dtype_compiled(usearch_scalar_f16_k))
        for (cell_t const& cell : f16_cells)
            if (transports_k || cell.kernel == chamfer_k || cell.kernel == hausdorff_k)
                run_test_case(
                    fmt::format("test_shapes_vram_collection<nk::f16_t>({}, {})", gpu_class, cell.label).c_str(),
                    test_shapes_vram_family<nk::f16_t, gpu_class_>, stream_key(seed, cell.name), executor, cell.kernel,
                    cell.kind, cell.count);
    if constexpr (shapes_dtype_compiled(usearch_scalar_f32_k) &&
                  (gpu_class_ == cuda_f32_class_k || gpu_class_ == hip_f32_class_k))
        for (cell_t const& cell : f32_cells)
            if (transports_k || cell.kernel == chamfer_k)
                run_test_case(
                    fmt::format("test_shapes_vram_collection<nk::f32_t>({}, {})", gpu_class, cell.label).c_str(),
                    test_shapes_vram_family<nk::f32_t, gpu_class_>, stream_key(seed, cell.name), executor, cell.kernel,
                    cell.kind, cell.count);
    for (auto const& [kernel, label] : extreme_kernels_k) {
        if (!transports_k && shapes_family_of(kernel) != chamfer_k) continue;
        if constexpr (shapes_dtype_compiled(usearch_scalar_f16_k))
            run_test_case(fmt::format("test_shapes_vram_extremes<nk::f16_t>({}, {})", gpu_class, label).c_str(),
                          test_shapes_vram_family_extremes<nk::f16_t, gpu_class_>, stream_key(seed, "extremes"),
                          executor, kernel);
        if constexpr (transports_k && shapes_dtype_compiled(usearch_scalar_f32_k))
            run_test_case(fmt::format("test_shapes_vram_extremes<nk::f32_t>({}, {})", gpu_class, label).c_str(),
                          test_shapes_vram_family_extremes<nk::f32_t, gpu_class_>, stream_key(seed, "extremes"),
                          executor, kernel);
    }
}

/** Every class the device runs, as the dispatch ladder would admit it: the floor on any NVIDIA
 *  GPU, and datacenter Blackwell's packed kits on one; the CDNA3 floor on a 64-lane AMD GPU. */
template <>
void run_shapes_vram_cases<cell_vendor_t::executor_t>(gpu_device_t const& device) {
    if (device.vendor != cell_vendor_t::vendor_k) return;
    int const ordinal = static_cast<int>(device.vendor_ordinal);
    auto [executor,
          spawn_status] = spawn_harness_executor<cell_vendor_t::executor_t>(std::span<int const> {&ordinal, 1});
    if (!expect_true(succeeded(spawn_status), "{} device #{} opens no stream", cell_vendor_t::runtime_k, ordinal))
        return;
    run_test_case("test_shapes_vram_arena_epochs", test_shapes_vram_arena_epochs, executor);
#if USEARCH_ARCH_CUDA_
    // A build without the Ampere floor is monoversioned, and compiles its one class's kits alone.
    if constexpr (gpu_class_compiled(gpu_class_t::nvidia_ampere_k))
        run_shapes_vram_class_cases<gpu_class_t::nvidia_ampere_k>(executor, "gpu_class_t::nvidia_ampere_k");
    else run_shapes_vram_class_cases<cuda_class_k>(executor, "cuda_class_k");
    // A build that keeps no Blackwell class compiles no Blackwell shapes kits to link against.
    if constexpr (gpu_class_compiled(gpu_class_t::nvidia_blackwell_k))
        if (listed_class(device) == usearch_gpu_class_nvidia_blackwell_k)
            run_shapes_vram_class_cases<gpu_class_t::nvidia_blackwell_k>(executor, "gpu_class_t::nvidia_blackwell_k");
#else
    // The AMD cells run the CDNA3 class's kits over 64-lane wavefronts, which CDNA3 and CDNA4 run.
    if (device.warp_lanes != 64)
        return run_test_case("run_shapes_vram_cases(gpu_vendor_t::amd_k)",
                             [] { return case_result_t::skipped(needs_64_lane_waves_k); });
    // A build that keeps no CDNA3 class compiles no CDNA3 shapes kits to link against.
    if constexpr (gpu_class_compiled(gpu_class_t::amd_cdna3_k))
        run_shapes_vram_class_cases<gpu_class_t::amd_cdna3_k>(executor, "gpu_class_t::amd_cdna3_k");
    else
        run_test_case("run_shapes_vram_cases(gpu_vendor_t::amd_k)",
                      [] { return case_result_t::skipped(built_without_cdna3_k); });
#endif
}

#elif USEARCH_ARCH_METAL_

/** Hands @p check the Apple face over F16 packs walking by the family of @p kernel , or skips where
 *  the build leaves that family out. */
template <typename check_type_>
static case_result_t on_shapes_family(nk_kernel_kind_t kernel, check_type_&& check) {
    u32_t const family = shapes_family_of(kernel);
    if (!shapes_family_kept(family))
        return case_result_t::skipped("built without the metric in USEARCH_SHAPES_METRICS");
    if (family == nk_kernel_gromovwassersteins_packed_k)
        check(std::type_identity<vram_apple_index<nk::f16_t, u32_t, nk_kernel_gromovwassersteins_packed_k>> {});
    else if (family == nk_kernel_wassersteinprocrustes_packed_k)
        check(std::type_identity<vram_apple_index<nk::f16_t, u32_t, nk_kernel_wassersteinprocrustes_packed_k>> {});
    else if (family == nk_kernel_warpingprocrustes_packed_k)
        check(std::type_identity<vram_apple_index<nk::f16_t, u32_t, nk_kernel_warpingprocrustes_packed_k>> {});
    else if (family == nk_kernel_superposition_k) {
        if constexpr (shapes_metric_compiled(usearch_shapes_metric_protein_superposition_k))
            check(std::type_identity<vram_apple_index<nk::f16_t, u32_t, nk_kernel_superposition_k,
                                                      protein_superposition_scale<f32_t>>> {});
        if constexpr (shapes_metric_compiled(usearch_shapes_metric_rna_superposition_k))
            check(std::type_identity<
                  vram_apple_index<nk::f16_t, u32_t, nk_kernel_superposition_k, rna_superposition_scale<f32_t>>> {});
    }
    else check(std::type_identity<vram_apple_index<nk::f16_t, u32_t, nk_kernel_chamfers_packed_k>> {});
    return {};
}

/** The Apple cells: the F16 collections and every kind at the edges of the F16 range the NVIDIA
 *  floor checks, on the same clouds, judged the same, and the refusal of F32 clouds, which no
 *  Metal kernel scores to the F32 contract. */
template <>
void run_shapes_vram_cases<metal_executor_t>(gpu_device_t const& device) {
    if (device.vendor != gpu_vendor_t::apple_k) return;
    int const ordinal = static_cast<int>(device.vendor_ordinal);
    auto [executor, spawn_status] = spawn_harness_executor<metal_executor_t>(std::span<int const> {&ordinal, 1});
    if (!expect_true(succeeded(spawn_status), "Metal device #{} opens no stream", ordinal)) return;
    constexpr nk_kernel_kind_t chamfer_k = nk_kernel_chamfers_packed_k, hausdorff_k = nk_kernel_hausdorffs_packed_k;
    constexpr nk_kernel_kind_t procrustes_k = nk_kernel_wassersteinprocrustes_packed_k;
    constexpr nk_kernel_kind_t gromov_k = nk_kernel_gromovwassersteins_packed_k;
    struct cell_t {
        char const* name;
        char const* label;
        nk_kernel_kind_t kernel;
        cloud_kind_t kind;
        std::size_t count;
    };
    cell_t const cells[] = {
        {"random", "nk_kernel_chamfers_packed_k, cloud_kind_t::random_k", chamfer_k, cloud_kind_t::random_k, 1024},
        {"coincident", "nk_kernel_hausdorffs_packed_k, cloud_kind_t::coincident_k", hausdorff_k,
         cloud_kind_t::coincident_k, 256},
        {"collinear", "nk_kernel_chamfers_packed_k, cloud_kind_t::collinear_k", chamfer_k, cloud_kind_t::collinear_k,
         1024},
        {"molecular", "nk_kernel_hausdorffs_packed_k, cloud_kind_t::molecular_k", hausdorff_k,
         cloud_kind_t::molecular_k, 1024},
        {"procrustes", "nk_kernel_wassersteinprocrustes_packed_k, cloud_kind_t::molecular_k", procrustes_k,
         cloud_kind_t::molecular_k, 24},
        {"gromov", "nk_kernel_gromovwassersteins_packed_k, cloud_kind_t::molecular_k", gromov_k,
         cloud_kind_t::molecular_k, 24},
        {"procrustes-coincident", "nk_kernel_wassersteinprocrustes_packed_k, cloud_kind_t::coincident_k", procrustes_k,
         cloud_kind_t::coincident_k, 32},
        {"gromov-coincident", "nk_kernel_gromovwassersteins_packed_k, cloud_kind_t::coincident_k", gromov_k,
         cloud_kind_t::coincident_k, 32},
        {"procrustes-collinear", "nk_kernel_wassersteinprocrustes_packed_k, cloud_kind_t::collinear_k", procrustes_k,
         cloud_kind_t::collinear_k, 32},
        {"gromov-collinear", "nk_kernel_gromovwassersteins_packed_k, cloud_kind_t::collinear_k", gromov_k,
         cloud_kind_t::collinear_k, 32}};
    u64_t const seed = test_run.settings.seed;
    if constexpr (shapes_dtype_compiled(usearch_scalar_f16_k)) {
        for (cell_t const& cell : cells)
            run_test_case(
                fmt::format("test_shapes_vram_collection<nk::f16_t>(gpu_vendor_t::apple_k, {})", cell.label).c_str(),
                [&] {
                    return on_shapes_family(cell.kernel, [&]<typename face_type_>(std::type_identity<face_type_>) {
                        test_shapes_vram_collection<nk::f16_t, face_type_>(stream_key(seed, cell.name), executor,
                                                                           cell.kernel, cell.kind, cell.count);
                    });
                });
        for (auto const& [kernel, label] : extreme_kernels_k) {
            run_test_case(fmt::format("test_shapes_vram_extremes<nk::f16_t>(gpu_vendor_t::apple_k, {})", label).c_str(),
                          [&] {
                              return on_shapes_family(kernel, [&]<typename face_type_>(std::type_identity<face_type_>) {
                                  test_shapes_vram_extremes<nk::f16_t, face_type_>(stream_key(seed, "extremes"),
                                                                                   executor, kernel);
                              });
                          });
        }
    }
    // Only a kept f32 reaches the Metal precision rule rather than the selection's refusal
    if constexpr (!shapes_dtype_compiled(usearch_scalar_f32_k)) return;
    // The C interface names devices by their place in the listing, which `device` belongs to.
    std::int32_t const devices[] = {static_cast<std::int32_t>(&device - test::gpu_devices().data())};
    run_test_case("usearch_shapes_init_vram", [&] {
        usearch_outcome_t outcome {};
        usearch_shapes_index_t index = nullptr;
        usearch_shapes_init_vram_t init {};
        init.index = &index;
        init.outcome = &outcome;
        // A kept metric, so the refusal is the f32 precision rule and not an omitted kind.
        std::uint64_t const compiled = usearch_shapes_metrics_compiled();
        init.metric = kept_in(compiled, usearch_shapes_metric_chamfer_k)     ? usearch_shapes_metric_chamfer_k
                      : kept_in(compiled, usearch_shapes_metric_hausdorff_k) ? usearch_shapes_metric_hausdorff_k
                      : kept_in(compiled, usearch_shapes_metric_gromov_wasserstein_k)
                          ? usearch_shapes_metric_gromov_wasserstein_k
                          : usearch_shapes_metric_wasserstein_procrustes_k;
        init.quantization = usearch_scalar_f32_k;
        init.vram = {devices, 1};
        usearch_shapes_init_vram(&init);
        expect_status(outcome, usearch_status_unsupported_k);
        expect_true(!index);
        usearch_shapes_free(index);
    });
}

#endif // USEARCH_ARCH_CUDA_ || USEARCH_ARCH_ROCM_

} // namespace unum::usearch::test::shapes
