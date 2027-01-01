/**
 *  @file include/usearch/dense/ram_metric.hpp
 *  @author Ash Vardanian
 *  @date April 21, 2026
 *  @brief Compile-time-dispatched 1-to-1, 1-to-4, and 16×16 tiled distance kernels backed by
 *      NumKong.
 *
 *  This header is the hot inner loop of @c ram_index - everything called per
 *  graph-traversal step, per query, per candidate. Its job is to turn NumKong's stateful
 *  ISA-specific dot-product primitives into clean @c distance and @c distances entry
 *  points that callers can reach without naming an ISA, a state type, or a vector width.
 *
 *  @section File Organization
 *
 *  @b Norms - @c vector_norms holds per-vector @c sum (DPBUSD compensation) and @c sumsq
 *  (L2 norm, used by angular/euclidean). @c norms<kit> dispatches to NumKong's
 *  @c nk_reduce_moments_* family at construction-time of the index.
 *
 *  @b Kits - one struct per @c (scalar,capability), e.g. @c bf16_genoa_quads_kit_t, bundling
 *  every piece of the inner-product engine - NumKong state type, operand vec type, finalized
 *  vec type, load/update/finalize function pointers, step-dimensions count - plus the
 *  @c *_from_dot throughs each derived metric finalizes with. The metric is a runtime value
 *  that reaches only @c convert_to_distances, so one kit serves every metric of its scalar.
 *  The shape is uniform - the @c a_quads_kit concept enforces it.
 *
 *  @b Ladders - one @c quads_ladder<scalar,caps> per supported scalar. A linear list of kits fed to
 *  @c highest_kit picks the first one this build compiled whose @c capability_k the caps admit,
 *  else falls back to serial. A kit the build leaves out is @c uncompiled_kit_t in the @c \#else of
 *  its @c NUMKONG_TARGET_* guard.
 *  Unsupported scalars simply have no specialization. Adding an ISA tier is one row and one stub.
 *  @c src/ climbs every ladder once per dtype and CPU class and hands each dense engine the kits
 *  they pick, so no engine derives a pick from a capability mask.
 *
 *  @b Trampoline - @c invoke_scores_<fan_out,kit> is the one place the load, update, finalize,
 *  through, prefetch, demote choreography lives, run by @c invoke_under_target_ under the kit's
 *  target, so its kernels inline with no flags on the unit. It reads everything it needs, like
 *  @c scalar_t, @c step_vec_t and @c reduce_accumulators, off the kit. Lane fan-out is a loop over
 *  the compile-time count, so one body serves both @b 1-to-1 and @b 1-to-4, and NumKong's finalize
 *  reads four initialized accumulators even when only lane 0 is returned.
 *
 *  @b Entry-points - free function templates @c distance<kit> and @c distances<kit>, taking the
 *  quads kit an engine was handed and the metric as their first argument. Call sites read
 *  @c distance<quads_kit_t>(nk_kernel_angular_k,...) - no per-spec method, no per-spec class.
 *
 *  @b Tiles - a second engine axis over the same capability bitmask, for scans rather than walks.
 *  Each @c tiles_ladder<scalar,caps> names a packed-dots kit - @c no_tiles_kit_t where NumKong
 *  packs none for the scalar - and its @c has_tiles_k verdict gates the tiled scan. A tiles kit,
 *  like @c bf16_sapphireamx_tiles_kit_t or @c i8_icelake_tiles_kit_t, packs a batch of queries into
 *  its tier's operand layout once and streams stored rows against the pack where they lie,
 *  answering raw dots; the quads kit of the same scalar finalizes them under the runtime metric, so
 *  tiled and 4-way scans score exactly like the walk. A kit also bounds its scan: a thread's share
 *  of queries rounds up to @c tile_columns_k, one pack holds at most @c pack_columns_k queries, and
 *  one call streams at most @c stream_rows_k rows against it - enough rows to reuse the pack, few
 *  enough that the pack and the dots it answers stay in the core's cache.
 *
 *  @section Design Goals & Decisions
 *
 *  1. @b Avoid-call-overhead. The variants build NumKong header-only, so every capability kernel
 *     and kit inlines into the variant, and no call crosses into the shared library.
 *
 *  2. @b Amortize-arithmetic-reductions. Both Euclidean (L2) and Angular (Cos) distances
 *  can be inferred from the inner product if the norms are known. This means @b 2-by-D
 *  arithmetic operations per distance computation instead of @b 6-by-D on the hot path,
 *  by precomputing and storing one extra norm value per vector.
 *
 *  3. @b Amortize-memory-loads-and-mini-float-upcasting. When computing an angular distance
 *  between a query vector and M neighbors of a graph node, we might be upcasting
 *  mini-floats to Float32 @b 2-by-M times. Storing Float32 in the index kills the value
 *  proposition of memory reductions. Pre-upcasting M vectors at once washes the
 *  register file. So we expose @b 1-to-4 distances - the query half of the binary
 *  operation is loaded and upcast four times less frequently, shrinking the total
 *  loads & upcasts to @b M+M/4. This also paves the way for cache-friendly streaming
 *  loads, keeping L1/L2 reserved for graph-traversal data structures while the vectors
 *  themselves only go as high as the L3 / cross-core LLC.
 *
 *  4. @b Amortize-horizontal-reductions. On low-dimensional vectors (64D Matryoshka or
 *  128D GQA), the most expensive part of inner-products on x86 is the final horizontal
 *  reduction of accumulators. The 1-to-4 path lets us amortize each reduction with
 *  cross-register shuffles.
 *
 *  @section Assumptions & Limitations
 *
 *  Designed for the most common fast-path use cases of USearch templates, where a distance
 *  fits in @c f32_t with acceptable precision loss. It @b does-not apply to:
 *
 *  - indexing arbitrary non-equidimensional entries like variable-length strings,
 *  - Haversine, Vincenty, or other geospatial metrics not built around inner products,
 *  - multi-vector entry descriptors produced by late-interaction ColBERT-like models.
 *
 *  Some NumKong kernels need both the L2 norm and the row-sum of the vector - both live
 *  side-by-side in @c vector_norms, which the index stores once per vector at insert time.
 */
#pragma once

#include <cassert> // `assert` - the status every kit call must succeed with
#include <cmath>   // `std::sqrt`, `std::log`, `std::cos` - the projection's Box-Muller draws
#include <cstring> // `std::memcpy` - rows that already hold the target scalar move as bytes

#include <array>       // `std::array` - a fan-out's lanes and an elementwise tile
#include <limits>      // `std::numeric_limits` - the unit-RMS cast's epsilon
#include <numbers>     // `std::numbers::pi` - the projection's Box-Muller angle
#include <span>        // `std::span` - the tile an elementwise loop raises in place
#include <type_traits> // `std::is_same_v` - which scalar a kit takes
#include <utility>     // `std::forward` - the trampolines' arguments

#include <numkong/numkong.h>
#include <numkong/types.hpp>
#include <numkong/vector.hpp>

#include "usearch/utilities/types.hpp"
#include "usearch/utilities/ram_tables.hpp"
#include "usearch/utilities/sample.hpp" // `uniform_unit_f64` - the projection's draws
#include "usearch/dense/types.hpp"

namespace unum::usearch::dense {

/** Whether @p kit_ finalizes the bit metrics, hamming & jaccard, instead of angular & euclidean. */
template <typename kit_>
concept a_bits_kit = requires {
    kit_::hamming_from_dot;
    kit_::jaccard_from_dot;
};

/** Compile-time concept for every @c quads_kit_t: the inner-product engine, and the throughs of
 *  either the numeric metrics or the bit ones. The trampoline takes only a kit, so substitution
 *  errors show at the call site as a one-line constraint-not-satisfied. */
template <typename kit_>
concept a_quads_kit = requires {
    typename kit_::scalar_t;
    typename kit_::accumulator_t;
    typename kit_::step_vec_t;
    typename kit_::finalized_vec_t;
    kit_::init_accumulator;
    kit_::update_accumulator;
    kit_::load_step;
    kit_::load_tail;
    kit_::reduce_accumulators;
    kit_::compute_norms;
    { kit_::step_dimensions } -> std::convertible_to<std::size_t>;
} && (a_bits_kit<kit_> || requires {
                          kit_::angular_from_dot;
                          kit_::euclidean_from_dot;
                      });

/** A tier's packed dots for one scalar: the tile metadata the scan's loops read, and the size,
 *  pack and product entries NumKong exports for that tier. */
template <typename kit_>
concept a_tiles_kit = nk::a_dtype<typename kit_::scalar_t> && requires {
    { kit_::capability_k } -> std::convertible_to<nk_capability_t>;
    { kit_::tile_columns_k } -> std::convertible_to<std::size_t>;
    { kit_::pack_columns_k } -> std::convertible_to<std::size_t>;
    { kit_::stream_rows_k } -> std::convertible_to<std::size_t>;
    kit_::pack_size;
    kit_::pack;
    kit_::dots_packed;
};

/** bf16 inner-product distance kit - serial reference. */
struct bf16_serial_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk::bf16_t;
    using accumulator_t = nk_dot_state_bf16x8_serial_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_bf16x8_serial;
    static constexpr auto update_accumulator = nk_dot_update_bf16x8_serial;
    static constexpr auto load_step = nk_load_b128_serial_;
    static constexpr auto load_tail = nk_partial_load_b16x8_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_bf16x8_serial;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_serial_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_serial_;
    static constexpr auto compute_norms = nk_reduce_moments_bf16_serial;
    static constexpr std::size_t step_dimensions = 8;
};

#if NUMKONG_TARGET_HASWELL

/** bf16 inner-product distance kit - Intel Haswell AVX2. */
struct bf16_haswell_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::bf16_t;
    using accumulator_t = nk_dot_state_bf16x16_haswell_t;
    using step_vec_t = nk_b256_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_bf16x16_haswell;
    static constexpr auto update_accumulator = nk_dot_update_bf16x16_haswell;
    static constexpr auto load_step = nk_load_b256_haswell_;
    static constexpr auto load_tail = nk_partial_load_b16x16_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_bf16x16_haswell;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_bf16_haswell;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using bf16_haswell_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE

/** bf16 inner-product distance kit - Intel Skylake-X AVX-512 Foundation. */
struct bf16_skylake_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::bf16_t;
    using accumulator_t = nk_dot_state_bf16x32_skylake_t;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_bf16x32_skylake;
    static constexpr auto update_accumulator = nk_dot_update_bf16x32_skylake;
    static constexpr auto load_step = nk_load_b512_skylake_;
    static constexpr auto load_tail = nk_partial_load_b16x32_skylake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_bf16x32_skylake;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_bf16_skylake;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using bf16_skylake_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_GENOA

/** bf16 inner-product distance kit - AMD Genoa AVX-512 + VNNI BF16. */
struct bf16_genoa_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_genoa_k;
    using scalar_t = nk::bf16_t;
    using accumulator_t = nk_dot_state_bf16x32_genoa_t;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_bf16x32_genoa;
    static constexpr auto update_accumulator = nk_dot_update_bf16x32_genoa;
    static constexpr auto load_step = nk_load_b512_skylake_;
    static constexpr auto load_tail = nk_partial_load_b16x32_skylake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_bf16x32_genoa;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_bf16_genoa;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using bf16_genoa_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_NEON

/** bf16 inner-product distance kit - Arm NEON. */
struct bf16_neon_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    using scalar_t = nk::bf16_t;
    using accumulator_t = nk_dot_state_bf16x8_neon_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_bf16x8_neon;
    static constexpr auto update_accumulator = nk_dot_update_bf16x8_neon;
    static constexpr auto load_step = nk_load_b128_neon_;
    static constexpr auto load_tail = nk_partial_load_b16x8_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_bf16x8_neon;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_bf16_neon;
    static constexpr std::size_t step_dimensions = 8;
};
#else
using bf16_neon_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONBFDOT

/** bf16 inner-product distance kit - Arm BFDOT. */
struct bf16_neonbfdot_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonbfdot_k;
    using scalar_t = nk::bf16_t;
    using accumulator_t = nk_dot_state_bf16x8_neonbfdot_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_bf16x8_neonbfdot;
    static constexpr auto update_accumulator = nk_dot_update_bf16x8_neonbfdot;
    static constexpr auto load_step = nk_load_b128_neon_;
    static constexpr auto load_tail = nk_partial_load_b16x8_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_bf16x8_neonbfdot;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_bf16_neonbfdot;
    static constexpr std::size_t step_dimensions = 8;
};
#else
using bf16_neonbfdot_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONBFDOT

#if NUMKONG_TARGET_V128

/** bf16 inner-product distance kit - WebAssembly SIMD128. */
struct bf16_v128_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128_k;
    using scalar_t = nk::bf16_t;
    using accumulator_t = nk_dot_state_bf16x8_v128_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_bf16x8_v128;
    static constexpr auto update_accumulator = nk_dot_update_bf16x8_v128;
    static constexpr auto load_step = nk_load_b128_v128_;
    static constexpr auto load_tail = nk_partial_load_b16x8_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_bf16x8_v128;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_v128_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_v128_;
    static constexpr auto compute_norms = nk_reduce_moments_bf16_v128;
    static constexpr std::size_t step_dimensions = 8;
};
#else
using bf16_v128_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128

#if NUMKONG_TARGET_V128RELAXED && NUMKONG_TARGET_V128

/** bf16 inner-product distance kit - WebAssembly relaxed SIMD. */
struct bf16_v128relaxed_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::bf16_t;
    using accumulator_t = nk_dot_state_bf16x8_v128relaxed_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_bf16x8_v128relaxed;
    static constexpr auto update_accumulator = nk_dot_update_bf16x8_v128relaxed;
    static constexpr auto load_step = nk_load_b128_v128_;
    static constexpr auto load_tail = nk_partial_load_b16x8_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_bf16x8_v128relaxed;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_v128_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_v128_;
    static constexpr auto compute_norms = nk_reduce_moments_bf16_v128;
    static constexpr std::size_t step_dimensions = 8;
};
#else
using bf16_v128relaxed_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_POWERVSX

/** bf16 inner-product distance kit - IBM POWER VSX. NumKong has no bf16 moments
 *  kernel for this tier, so the norms come from the serial one. */
struct bf16_powervsx_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    using scalar_t = nk::bf16_t;
    using accumulator_t = nk_dot_state_bf16x8_powervsx_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_bf16x8_powervsx;
    static constexpr auto update_accumulator = nk_dot_update_bf16x8_powervsx;
    static constexpr auto load_step = nk_load_b128_powervsx_;
    static constexpr auto load_tail = nk_partial_load_b16x8_powervsx_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_bf16x8_powervsx;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_powervsx_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_powervsx_;
    static constexpr auto compute_norms = nk_reduce_moments_bf16_serial;
    static constexpr std::size_t step_dimensions = 8;
};
#else
using bf16_powervsx_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_POWERVSX

/** f16 inner-product distance kit - serial reference. */
struct f16_serial_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk::f16_t;
    using accumulator_t = nk_dot_state_f16x8_serial_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_f16x8_serial;
    static constexpr auto update_accumulator = nk_dot_update_f16x8_serial;
    static constexpr auto load_step = nk_load_b128_serial_;
    static constexpr auto load_tail = nk_partial_load_b16x8_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_f16x8_serial;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_serial_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_serial_;
    static constexpr auto compute_norms = nk_reduce_moments_f16_serial;
    static constexpr std::size_t step_dimensions = 8;
};

#if NUMKONG_TARGET_HASWELL

/**
 *  @brief f16 inner-product distance kit - Intel Haswell AVX2 + F16C.
 *
 *  There is no native f16 accumulator at this tier, so the loaders widen each step to
 *  f32 up front and the generic through-f32 accumulator does the arithmetic. That makes
 *  @c step_vec_t twice as wide as the eight f16 it holds - the trampoline addresses off
 *  @c scalar_t, so the narrower source stride is handled correctly.
 */
struct f16_haswell_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::f16_t;
    using accumulator_t = nk_dot_state_through_f32_haswell_t_;
    using step_vec_t = nk_b256_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_through_f32_haswell_;
    static constexpr auto update_accumulator = nk_dot_update_through_f32_haswell_;
    static constexpr auto load_step = nk_load_f16x8_to_f32x8_haswell_;
    static constexpr auto load_tail = nk_partial_load_f16x8_to_f32x8_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_through_f32_haswell_;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_f16_haswell;
    static constexpr std::size_t step_dimensions = 8;
};
#else
using f16_haswell_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE

/** f16 inner-product distance kit - Intel Skylake-X AVX-512, widening on load. */
struct f16_skylake_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::f16_t;
    using accumulator_t = nk_dot_state_through_f32_skylake_t_;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_through_f32_skylake_;
    static constexpr auto update_accumulator = nk_dot_update_through_f32_skylake_;
    static constexpr auto load_step = nk_load_f16x16_to_f32x16_skylake_;
    static constexpr auto load_tail = nk_partial_load_f16x16_to_f32x16_skylake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_through_f32_skylake_;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_f16_skylake;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using f16_skylake_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_NEON

/** f16 inner-product distance kit - Arm NEON. */
struct f16_neon_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    using scalar_t = nk::f16_t;
    using accumulator_t = nk_dot_state_f16x8_neon_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_f16x8_neon;
    static constexpr auto update_accumulator = nk_dot_update_f16x8_neon;
    static constexpr auto load_step = nk_load_b128_neon_;
    static constexpr auto load_tail = nk_partial_load_b16x8_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_f16x8_neon;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_f16_neon;
    static constexpr std::size_t step_dimensions = 8;
};
#else
using f16_neon_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONFHM && NUMKONG_TARGET_NEON

/** f16 inner-product distance kit - Arm FP16 FML, with the norms of the NEON f16 moments kernel. */
struct f16_neonfhm_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfhm_k;
    using scalar_t = nk::f16_t;
    using accumulator_t = nk_dot_state_f16x8_neonfhm_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_f16x8_neonfhm;
    static constexpr auto update_accumulator = nk_dot_update_f16x8_neonfhm;
    static constexpr auto load_step = nk_load_b128_neon_;
    static constexpr auto load_tail = nk_partial_load_b16x8_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_f16x8_neonfhm;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_f16_neon;
    static constexpr std::size_t step_dimensions = 8;
};
#else
using f16_neonfhm_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_V128RELAXED

/** f16 inner-product distance kit - WebAssembly relaxed SIMD, widening on load.
 *  Four dimensions per step, since the widened f32 quad fills the 128-bit vec. */
struct f16_v128relaxed_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::f16_t;
    using accumulator_t = nk_dot_state_through_f32x4_v128relaxed_t_;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_through_f32x4_v128relaxed_;
    static constexpr auto update_accumulator = nk_dot_update_through_f32x4_v128relaxed_;
    static constexpr auto load_step = nk_load_f16x4_to_f32x4_v128relaxed_;
    static constexpr auto load_tail = nk_partial_load_f16x4_to_f32x4_v128relaxed_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_through_f32x4_v128relaxed_;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_v128_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_v128_;
    static constexpr auto compute_norms = nk_reduce_moments_f16_v128relaxed;
    static constexpr std::size_t step_dimensions = 4;
};
#else
using f16_v128relaxed_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_POWERVSX

/** f16 inner-product distance kit - IBM POWER VSX. NumKong has no f16 moments
 *  kernel for this tier, so the norms come from the serial one. */
struct f16_powervsx_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    using scalar_t = nk::f16_t;
    using accumulator_t = nk_dot_state_f16x8_powervsx_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_f16x8_powervsx;
    static constexpr auto update_accumulator = nk_dot_update_f16x8_powervsx;
    static constexpr auto load_step = nk_load_b128_powervsx_;
    static constexpr auto load_tail = nk_partial_load_b16x8_powervsx_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_f16x8_powervsx;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_powervsx_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_powervsx_;
    static constexpr auto compute_norms = nk_reduce_moments_f16_serial;
    static constexpr std::size_t step_dimensions = 8;
};
#else
using f16_powervsx_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_POWERVSX

/** e5m2 inner-product distance kit - serial reference. */
struct e5m2_serial_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk::e5m2_t;
    using accumulator_t = nk_dot_state_e5m2x16_serial_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e5m2x16_serial;
    static constexpr auto update_accumulator = nk_dot_update_e5m2x16_serial;
    static constexpr auto load_step = nk_load_b128_serial_;
    static constexpr auto load_tail = nk_partial_load_b8x16_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e5m2x16_serial;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_serial_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_serial_;
    static constexpr auto compute_norms = nk_reduce_moments_e5m2_serial;
    static constexpr std::size_t step_dimensions = 16;
};

#if NUMKONG_TARGET_HASWELL

/**
 *  @brief e5m2 inner-product distance kit - Intel Haswell AVX2.
 *
 *  The step loads raw bytes and the specialised update widens them internally, so this
 *  pairs a byte-batched update with the generic through-f32 accumulator.
 */
struct e5m2_haswell_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::e5m2_t;
    using accumulator_t = nk_dot_state_through_f32_haswell_t_;
    using step_vec_t = nk_b256_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_through_f32_haswell_;
    static constexpr auto update_accumulator = nk_dot_update_e5m2x32_haswell_;
    static constexpr auto load_step = nk_load_b256_haswell_;
    static constexpr auto load_tail = nk_partial_load_b8x32_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_through_f32_haswell_;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_e5m2_haswell;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using e5m2_haswell_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE

/** e5m2 inner-product distance kit - Intel Skylake-X AVX-512, widening in the update. */
struct e5m2_skylake_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::e5m2_t;
    using accumulator_t = nk_dot_state_through_f32_skylake_t_;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_through_f32_skylake_;
    static constexpr auto update_accumulator = nk_dot_update_e5m2x64_skylake_;
    static constexpr auto load_step = nk_load_b512_skylake_;
    static constexpr auto load_tail = nk_partial_load_b8x64_skylake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_through_f32_skylake_;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_e5m2_skylake;
    static constexpr std::size_t step_dimensions = 64;
};
#else
using e5m2_skylake_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_DIAMOND && NUMKONG_TARGET_SKYLAKE

/** e5m2 inner-product distance kit - Intel Diamond Rapids AVX10.2. The loaders
 *  widen each step to f16 with a native FP8 convert, so the dot rides the FP16
 *  accumulator. NumKong has no e5m2 moments kernel for this tier, so the norms
 *  come from the AVX-512 one. */
struct e5m2_diamond_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_diamond_k;
    using scalar_t = nk::e5m2_t;
    using accumulator_t = nk_dot_state_through_f16_diamond_t_;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_through_f16_diamond_;
    static constexpr auto update_accumulator = nk_dot_update_through_f16_diamond_;
    static constexpr auto load_step = nk_load_e5m2x32_to_f16x32_diamond_;
    static constexpr auto load_tail = nk_partial_load_e5m2x32_to_f16x32_diamond_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_through_f16_diamond_;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_e5m2_skylake;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using e5m2_diamond_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_DIAMOND

#if NUMKONG_TARGET_GENOA

/** e5m2 inner-product distance kit - AMD Genoa AVX-512 + VNNI BF16. The loaders
 *  widen each step to bf16 so the dot rides the BF16 accumulator. */
struct e5m2_genoa_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_genoa_k;
    using scalar_t = nk::e5m2_t;
    using accumulator_t = nk_dot_state_through_bf16_genoa_t_;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_through_bf16_genoa_;
    static constexpr auto update_accumulator = nk_dot_update_through_bf16_genoa_;
    static constexpr auto load_step = nk_load_e5m2x32_to_bf16x32_icelake_;
    static constexpr auto load_tail = nk_partial_load_e5m2x32_to_bf16x32_icelake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_through_bf16_genoa_;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_e5m2_genoa;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using e5m2_genoa_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_NEONFHM

/** e5m2 inner-product distance kit - Arm FP16 FML. */
struct e5m2_neonfhm_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfhm_k;
    using scalar_t = nk::e5m2_t;
    using accumulator_t = nk_dot_state_e5m2x16_neonfhm_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e5m2x16_neonfhm;
    static constexpr auto update_accumulator = nk_dot_update_e5m2x16_neonfhm;
    static constexpr auto load_step = nk_load_b128_neon_;
    static constexpr auto load_tail = nk_partial_load_b8x16_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e5m2x16_neonfhm;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_e5m2_neonfhm;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using e5m2_neonfhm_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_NEONFP8 && NUMKONG_TARGET_NEON

/** e5m2 inner-product distance kit - Arm FP8 DOT, with the norms of the NEON moments kernel. */
struct e5m2_neonfp8_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfp8_k;
    using scalar_t = nk::e5m2_t;
    using accumulator_t = nk_dot_state_e5m2x16_neonfp8_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e5m2x16_neonfp8;
    static constexpr auto update_accumulator = nk_dot_update_e5m2x16_neonfp8;
    static constexpr auto load_step = nk_load_b128_neon_;
    static constexpr auto load_tail = nk_partial_load_b8x16_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e5m2x16_neonfp8;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_e5m2_neon;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using e5m2_neonfp8_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONFP8

#if NUMKONG_TARGET_V128RELAXED

/** e5m2 inner-product distance kit - WebAssembly relaxed SIMD, widening on load.
 *  Four dimensions per step, since the widened f32 quad fills the 128-bit vec. */
struct e5m2_v128relaxed_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::e5m2_t;
    using accumulator_t = nk_dot_state_e5m2x4_v128relaxed_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_through_f32x4_v128relaxed_;
    static constexpr auto update_accumulator = nk_dot_update_through_f32x4_v128relaxed_;
    static constexpr auto load_step = nk_load_e5m2x4_to_f32x4_v128_;
    static constexpr auto load_tail = nk_partial_load_e5m2x4_to_f32x4_v128_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_through_f32x4_v128relaxed_;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_v128_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_v128_;
    static constexpr auto compute_norms = nk_reduce_moments_e5m2_v128relaxed;
    static constexpr std::size_t step_dimensions = 4;
};
#else
using e5m2_v128relaxed_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

/** e4m3 inner-product distance kit - serial reference. */
struct e4m3_serial_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk::e4m3_t;
    using accumulator_t = nk_dot_state_e4m3x16_serial_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e4m3x16_serial;
    static constexpr auto update_accumulator = nk_dot_update_e4m3x16_serial;
    static constexpr auto load_step = nk_load_b128_serial_;
    static constexpr auto load_tail = nk_partial_load_b8x16_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e4m3x16_serial;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_serial_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_serial_;
    static constexpr auto compute_norms = nk_reduce_moments_e4m3_serial;
    static constexpr std::size_t step_dimensions = 16;
};

#if NUMKONG_TARGET_HASWELL

/** e4m3 inner-product distance kit - Intel Haswell AVX2, widening in the update. */
struct e4m3_haswell_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::e4m3_t;
    using accumulator_t = nk_dot_state_through_f32_haswell_t_;
    using step_vec_t = nk_b256_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_through_f32_haswell_;
    static constexpr auto update_accumulator = nk_dot_update_e4m3x32_haswell_;
    static constexpr auto load_step = nk_load_b256_haswell_;
    static constexpr auto load_tail = nk_partial_load_b8x32_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_through_f32_haswell_;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_e4m3_haswell;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using e4m3_haswell_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE

/** e4m3 inner-product distance kit - Intel Skylake-X AVX-512, widening on load. */
struct e4m3_skylake_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::e4m3_t;
    using accumulator_t = nk_dot_state_through_f32_skylake_t_;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_through_f32_skylake_;
    static constexpr auto update_accumulator = nk_dot_update_through_f32_skylake_;
    static constexpr auto load_step = nk_load_e4m3x16_to_f32x16_skylake_;
    static constexpr auto load_tail = nk_partial_load_e4m3x16_to_f32x16_skylake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_through_f32_skylake_;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_e4m3_skylake;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using e4m3_skylake_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_DIAMOND && NUMKONG_TARGET_SKYLAKE

/** e4m3 inner-product distance kit - Intel Diamond Rapids AVX10.2. The loaders
 *  widen each step to f16 with a native FP8 convert, so the dot rides the FP16
 *  accumulator. NumKong has no e4m3 moments kernel for this tier, so the norms
 *  come from the AVX-512 one. */
struct e4m3_diamond_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_diamond_k;
    using scalar_t = nk::e4m3_t;
    using accumulator_t = nk_dot_state_through_f16_diamond_t_;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_through_f16_diamond_;
    static constexpr auto update_accumulator = nk_dot_update_through_f16_diamond_;
    static constexpr auto load_step = nk_load_e4m3x32_to_f16x32_diamond_;
    static constexpr auto load_tail = nk_partial_load_e4m3x32_to_f16x32_diamond_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_through_f16_diamond_;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_e4m3_skylake;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using e4m3_diamond_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_DIAMOND

#if NUMKONG_TARGET_GENOA

/** e4m3 inner-product distance kit - AMD Genoa AVX-512 + VNNI BF16. The loaders
 *  widen each step to bf16 so the dot rides the BF16 accumulator. */
struct e4m3_genoa_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_genoa_k;
    using scalar_t = nk::e4m3_t;
    using accumulator_t = nk_dot_state_through_bf16_genoa_t_;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_through_bf16_genoa_;
    static constexpr auto update_accumulator = nk_dot_update_through_bf16_genoa_;
    static constexpr auto load_step = nk_load_e4m3x32_to_bf16x32_icelake_;
    static constexpr auto load_tail = nk_partial_load_e4m3x32_to_bf16x32_icelake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_through_bf16_genoa_;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_e4m3_genoa;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using e4m3_genoa_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_NEONFHM

/** e4m3 inner-product distance kit - Arm FP16 FML. */
struct e4m3_neonfhm_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfhm_k;
    using scalar_t = nk::e4m3_t;
    using accumulator_t = nk_dot_state_e4m3x16_neonfhm_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e4m3x16_neonfhm;
    static constexpr auto update_accumulator = nk_dot_update_e4m3x16_neonfhm;
    static constexpr auto load_step = nk_load_b128_neon_;
    static constexpr auto load_tail = nk_partial_load_b8x16_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e4m3x16_neonfhm;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_e4m3_neonfhm;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using e4m3_neonfhm_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_NEONFP8 && NUMKONG_TARGET_NEON

/** e4m3 inner-product distance kit - Arm FP8 DOT, with the norms of the NEON moments kernel. */
struct e4m3_neonfp8_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfp8_k;
    using scalar_t = nk::e4m3_t;
    using accumulator_t = nk_dot_state_e4m3x16_neonfp8_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e4m3x16_neonfp8;
    static constexpr auto update_accumulator = nk_dot_update_e4m3x16_neonfp8;
    static constexpr auto load_step = nk_load_b128_neon_;
    static constexpr auto load_tail = nk_partial_load_b8x16_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e4m3x16_neonfp8;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_e4m3_neon;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using e4m3_neonfp8_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONFP8

#if NUMKONG_TARGET_V128RELAXED

/** e4m3 inner-product distance kit - WebAssembly relaxed SIMD, widening on load.
 *  Four dimensions per step, since the widened f32 quad fills the 128-bit vec. */
struct e4m3_v128relaxed_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::e4m3_t;
    using accumulator_t = nk_dot_state_e4m3x4_v128relaxed_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_through_f32x4_v128relaxed_;
    static constexpr auto update_accumulator = nk_dot_update_through_f32x4_v128relaxed_;
    static constexpr auto load_step = nk_load_e4m3x4_to_f32x4_v128relaxed_;
    static constexpr auto load_tail = nk_partial_load_e4m3x4_to_f32x4_v128relaxed_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_through_f32x4_v128relaxed_;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_v128_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_v128_;
    static constexpr auto compute_norms = nk_reduce_moments_e4m3_v128relaxed;
    static constexpr std::size_t step_dimensions = 4;
};
#else
using e4m3_v128relaxed_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

/**
 *  @brief e3m2 inner-product distance kit - serial reference.
 *
 *  The six significant bits occupy a whole byte in memory, so the step vec is sized by
 *  @c step_dimensions bytes rather than by the format's bit budget - the tail loader is
 *  @c b8 wide, exactly as for @c i8 and @c u8.
 */
struct e3m2_serial_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk::e3m2_t;
    using accumulator_t = nk_dot_state_e3m2x16_serial_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e3m2x16_serial;
    static constexpr auto update_accumulator = nk_dot_update_e3m2x16_serial;
    static constexpr auto load_step = nk_load_b128_serial_;
    static constexpr auto load_tail = nk_partial_load_b8x16_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e3m2x16_serial;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_serial_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_serial_;
    static constexpr auto compute_norms = nk_reduce_moments_e3m2_serial;
    static constexpr std::size_t step_dimensions = 16;
};

#if NUMKONG_TARGET_HASWELL

/** e3m2 inner-product distance kit - Intel Haswell AVX2. */
struct e3m2_haswell_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::e3m2_t;
    using accumulator_t = nk_dot_state_e3m2x32_haswell_t;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e3m2x32_haswell;
    static constexpr auto update_accumulator = nk_dot_update_e3m2x32_haswell;
    static constexpr auto load_step = nk_load_e3m2x32_to_i16x32_haswell_;
    static constexpr auto load_tail = nk_partial_load_e3m2x32_to_i16x32_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e3m2x32_haswell;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_e3m2_haswell;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using e3m2_haswell_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE

/** e3m2 inner-product distance kit - Intel Skylake-X AVX-512 Foundation. */
struct e3m2_skylake_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::e3m2_t;
    using accumulator_t = nk_dot_state_e3m2x32_skylake_t;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e3m2x32_skylake;
    static constexpr auto update_accumulator = nk_dot_update_e3m2x32_skylake;
    static constexpr auto load_step = nk_load_e3m2x32_to_i16x32_skylake_;
    static constexpr auto load_tail = nk_partial_load_e3m2x32_to_i16x32_skylake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e3m2x32_skylake;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_e3m2_skylake;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using e3m2_skylake_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_NEONSDOT && NUMKONG_TARGET_NEON

/** e3m2 inner-product distance kit - Arm SDOT, with the norms of the NEON moments kernel. */
struct e3m2_neonsdot_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonsdot_k;
    using scalar_t = nk::e3m2_t;
    using accumulator_t = nk_dot_state_e3m2x16_neonsdot_t;
    using step_vec_t = nk_b256_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e3m2x16_neonsdot;
    static constexpr auto update_accumulator = nk_dot_update_e3m2x16_neonsdot;
    static constexpr auto load_step = nk_load_e3m2x16_to_i16x16_neon_;
    static constexpr auto load_tail = nk_partial_load_e3m2x16_to_i16x16_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e3m2x16_neonsdot;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_e3m2_neon;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using e3m2_neonsdot_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONSDOT

#if NUMKONG_TARGET_NEONFP8 && NUMKONG_TARGET_NEON

/** e3m2 inner-product distance kit - Arm FP8 DOT, with the norms of the NEON moments kernel. */
struct e3m2_neonfp8_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfp8_k;
    using scalar_t = nk::e3m2_t;
    using accumulator_t = nk_dot_state_e3m2x16_neonfp8_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e3m2x16_neonfp8;
    static constexpr auto update_accumulator = nk_dot_update_e3m2x16_neonfp8;
    static constexpr auto load_step = nk_load_b128_neon_;
    static constexpr auto load_tail = nk_partial_load_b8x16_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e3m2x16_neonfp8;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_e3m2_neon;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using e3m2_neonfp8_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONFP8

#if NUMKONG_TARGET_V128RELAXED

/** e3m2 inner-product distance kit - WebAssembly relaxed SIMD. */
struct e3m2_v128relaxed_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::e3m2_t;
    using accumulator_t = nk_dot_state_e3m2x16_v128relaxed_t;
    using step_vec_t = nk_b256_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e3m2x16_v128relaxed;
    static constexpr auto update_accumulator = nk_dot_update_e3m2x16_v128relaxed;
    static constexpr auto load_step = nk_load_e3m2x16_to_i16x16_v128relaxed_;
    static constexpr auto load_tail = nk_partial_load_e3m2x16_to_i16x16_v128relaxed_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e3m2x16_v128relaxed;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_v128_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_v128_;
    static constexpr auto compute_norms = nk_reduce_moments_e3m2_v128relaxed;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using e3m2_v128relaxed_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

/** e2m3 inner-product distance kit - serial reference. One element per byte. */
struct e2m3_serial_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk::e2m3_t;
    using accumulator_t = nk_dot_state_e2m3x16_serial_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e2m3x16_serial;
    static constexpr auto update_accumulator = nk_dot_update_e2m3x16_serial;
    static constexpr auto load_step = nk_load_b128_serial_;
    static constexpr auto load_tail = nk_partial_load_b8x16_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e2m3x16_serial;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_serial_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_serial_;
    static constexpr auto compute_norms = nk_reduce_moments_e2m3_serial;
    static constexpr std::size_t step_dimensions = 16;
};

#if NUMKONG_TARGET_HASWELL

/** e2m3 inner-product distance kit - Intel Haswell AVX2. */
struct e2m3_haswell_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::e2m3_t;
    using accumulator_t = nk_dot_state_e2m3x32_haswell_t;
    using step_vec_t = nk_b256_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e2m3x32_haswell;
    static constexpr auto update_accumulator = nk_dot_update_e2m3x32_haswell;
    static constexpr auto load_step = nk_load_b256_haswell_;
    static constexpr auto load_tail = nk_partial_load_b8x32_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e2m3x32_haswell;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_e2m3_haswell;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using e2m3_haswell_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE

/** e2m3 inner-product distance kit - Intel Skylake-X AVX-512 Foundation. */
struct e2m3_skylake_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::e2m3_t;
    using accumulator_t = nk_dot_state_e2m3x64_skylake_t;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e2m3x64_skylake;
    static constexpr auto update_accumulator = nk_dot_update_e2m3x64_skylake;
    static constexpr auto load_step = nk_load_b512_skylake_;
    static constexpr auto load_tail = nk_partial_load_b8x64_skylake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e2m3x64_skylake;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_e2m3_skylake;
    static constexpr std::size_t step_dimensions = 64;
};
#else
using e2m3_skylake_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_ALDER

/** e2m3 inner-product distance kit - Intel Alder Lake AVX-VNNI. */
struct e2m3_alder_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_alder_k;
    using scalar_t = nk::e2m3_t;
    using accumulator_t = nk_dot_state_e2m3x32_alder_t;
    using step_vec_t = nk_b256_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e2m3x32_alder;
    static constexpr auto update_accumulator = nk_dot_update_e2m3x32_alder;
    static constexpr auto load_step = nk_load_b256_haswell_;
    static constexpr auto load_tail = nk_partial_load_b8x32_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e2m3x32_alder;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_e2m3_alder;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using e2m3_alder_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ALDER

#if NUMKONG_TARGET_SIERRA

/** e2m3 inner-product distance kit - Intel Sierra Forest AVX-VNNI. */
struct e2m3_sierra_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sierra_k;
    using scalar_t = nk::e2m3_t;
    using accumulator_t = nk_dot_state_e2m3x32_sierra_t;
    using step_vec_t = nk_b256_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e2m3x32_sierra;
    static constexpr auto update_accumulator = nk_dot_update_e2m3x32_sierra;
    static constexpr auto load_step = nk_load_b256_haswell_;
    static constexpr auto load_tail = nk_partial_load_b8x32_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e2m3x32_sierra;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_e2m3_sierra;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using e2m3_sierra_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SIERRA

#if NUMKONG_TARGET_NEONSDOT

/** e2m3 inner-product distance kit - Arm SDOT. */
struct e2m3_neonsdot_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonsdot_k;
    using scalar_t = nk::e2m3_t;
    using accumulator_t = nk_dot_state_e2m3x16_neonsdot_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e2m3x16_neonsdot;
    static constexpr auto update_accumulator = nk_dot_update_e2m3x16_neonsdot;
    static constexpr auto load_step = nk_load_e2m3x16_to_i8x16_neonsdot_;
    static constexpr auto load_tail = nk_partial_load_e2m3x16_to_i8x16_neonsdot_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e2m3x16_neonsdot;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_e2m3_neonsdot;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using e2m3_neonsdot_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONSDOT

#if NUMKONG_TARGET_NEONFP8 && NUMKONG_TARGET_NEONSDOT

/** e2m3 inner-product distance kit - Arm FP8 DOT. */
struct e2m3_neonfp8_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfp8_k;
    using scalar_t = nk::e2m3_t;
    using accumulator_t = nk_dot_state_e2m3x16_neonfp8_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e2m3x16_neonfp8;
    static constexpr auto update_accumulator = nk_dot_update_e2m3x16_neonfp8;
    static constexpr auto load_step = nk_load_b128_neon_;
    static constexpr auto load_tail = nk_partial_load_b8x16_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e2m3x16_neonfp8;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_e2m3_neonsdot;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using e2m3_neonfp8_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONFP8

#if NUMKONG_TARGET_V128RELAXED

/** e2m3 inner-product distance kit - WebAssembly relaxed SIMD. */
struct e2m3_v128relaxed_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::e2m3_t;
    using accumulator_t = nk_dot_state_e2m3x16_v128relaxed_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_e2m3x16_v128relaxed;
    static constexpr auto update_accumulator = nk_dot_update_e2m3x16_v128relaxed;
    static constexpr auto load_step = nk_load_b128_v128_;
    static constexpr auto load_tail = nk_partial_load_b8x16_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_e2m3x16_v128relaxed;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_v128_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_v128_;
    static constexpr auto compute_norms = nk_reduce_moments_e2m3_v128relaxed;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using e2m3_v128relaxed_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

/** nvfp4 inner-product distance kit - serial reference. */
struct nvfp4_serial_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk::nvfp4_t;
    using accumulator_t = nk_dot_state_nvfp4x128_serial_t;
    using step_vec_t = nk_dot_operand_nvfp4x128_serial_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_nvfp4x128_serial;
    static constexpr auto update_accumulator = nk_dot_update_nvfp4x128_serial;
    static constexpr auto load_step = nk_load_nvfp4x128_serial_;
    static constexpr auto load_tail = nk_partial_load_nvfp4x128_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_nvfp4x128_serial;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_serial_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_serial_;
    static constexpr auto compute_norms = nk_reduce_moments_nvfp4_serial;
    static constexpr std::size_t step_dimensions = 128;
};

#if NUMKONG_TARGET_NEON

/** nvfp4 inner-product distance kit on Arm NEON: codes doubled into i8 and widened by SMULL. */
struct nvfp4_neon_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    using scalar_t = nk::nvfp4_t;
    using accumulator_t = nk_dot_state_nvfp4x128_neon_t;
    using step_vec_t = nk_dot_operand_nvfp4x128_neon_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_nvfp4x128_neon;
    static constexpr auto update_accumulator = nk_dot_update_nvfp4x128_neon;
    static constexpr auto load_step = nk_load_nvfp4x128_neon_;
    static constexpr auto load_tail = nk_partial_load_nvfp4x128_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_nvfp4x128_neon;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_nvfp4_neon;
    static constexpr std::size_t step_dimensions = 128;
};
#else
using nvfp4_neon_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONSDOT && NUMKONG_TARGET_NEON

/** nvfp4 inner-product distance kit on Arm NEON SDOT: i8 codes at twice their value, f32 blocks. */
struct nvfp4_neonsdot_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonsdot_k;
    using scalar_t = nk::nvfp4_t;
    using accumulator_t = nk_dot_state_nvfp4x128_neon_t;
    using step_vec_t = nk_dot_operand_nvfp4x128_neon_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_nvfp4x128_neon;
    static constexpr auto update_accumulator = nk_dot_update_nvfp4x128_neonsdot;
    static constexpr auto load_step = nk_load_nvfp4x128_neon_;
    static constexpr auto load_tail = nk_partial_load_nvfp4x128_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_nvfp4x128_neon;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_nvfp4_neonsdot;
    static constexpr std::size_t step_dimensions = 128;
};
#else
using nvfp4_neonsdot_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONSDOT

#if NUMKONG_TARGET_HASWELL

/** nvfp4 inner-product distance kit on Haswell, multiplying codes in AVX2. */
struct nvfp4_haswell_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::nvfp4_t;
    using accumulator_t = nk_dot_state_nvfp4x128_haswell_t;
    using step_vec_t = nk_dot_operand_nvfp4x128_haswell_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_nvfp4x128_haswell;
    static constexpr auto update_accumulator = nk_dot_update_nvfp4x128_haswell;
    static constexpr auto load_step = nk_load_nvfp4x128_haswell_;
    static constexpr auto load_tail = nk_partial_load_nvfp4x128_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_nvfp4x128_haswell;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_nvfp4_haswell;
    static constexpr std::size_t step_dimensions = 128;
};
#else
using nvfp4_haswell_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SIERRA && NUMKONG_TARGET_HASWELL

/** nvfp4 inner-product distance kit on Sierra Forest, multiplying codes in AVX-VNNI-INT8. */
struct nvfp4_sierra_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sierra_k;
    using scalar_t = nk::nvfp4_t;
    using accumulator_t = nk_dot_state_nvfp4x128_haswell_t;
    using step_vec_t = nk_dot_operand_nvfp4x128_haswell_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_nvfp4x128_haswell;
    static constexpr auto update_accumulator = nk_dot_update_nvfp4x128_sierra;
    static constexpr auto load_step = nk_load_nvfp4x128_haswell_;
    static constexpr auto load_tail = nk_partial_load_nvfp4x128_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_nvfp4x128_haswell;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_nvfp4_sierra;
    static constexpr std::size_t step_dimensions = 128;
};
#else
using nvfp4_sierra_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SIERRA

#if NUMKONG_TARGET_SKYLAKE

/** nvfp4 inner-product distance kit on Skylake-X, multiplying codes in AVX-512 Foundation. */
struct nvfp4_skylake_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::nvfp4_t;
    using accumulator_t = nk_dot_state_nvfp4x128_skylake_t;
    using step_vec_t = nk_dot_operand_nvfp4x128_skylake_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_nvfp4x128_skylake;
    static constexpr auto update_accumulator = nk_dot_update_nvfp4x128_skylake;
    static constexpr auto load_step = nk_load_nvfp4x128_skylake_;
    static constexpr auto load_tail = nk_partial_load_nvfp4x128_skylake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_nvfp4x128_skylake;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_nvfp4_skylake;
    static constexpr std::size_t step_dimensions = 128;
};
#else
using nvfp4_skylake_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_ICELAKE && NUMKONG_TARGET_SKYLAKE

/** nvfp4 inner-product distance kit on Ice Lake, multiplying codes through VNNI VPDPBUSD. */
struct nvfp4_icelake_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_icelake_k;
    using scalar_t = nk::nvfp4_t;
    using accumulator_t = nk_dot_state_nvfp4x128_skylake_t;
    using step_vec_t = nk_dot_operand_nvfp4x128_skylake_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_nvfp4x128_skylake;
    static constexpr auto update_accumulator = nk_dot_update_nvfp4x128_icelake;
    static constexpr auto load_step = nk_load_nvfp4x128_skylake_;
    static constexpr auto load_tail = nk_partial_load_nvfp4x128_skylake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_nvfp4x128_skylake;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_nvfp4_icelake;
    static constexpr std::size_t step_dimensions = 128;
};
#else
using nvfp4_icelake_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_DIAMOND && NUMKONG_TARGET_SKYLAKE

/** nvfp4 inner-product distance kit on Diamond Rapids, multiplying through AVX10.2 VPDPBSSD. */
struct nvfp4_diamond_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_diamond_k;
    using scalar_t = nk::nvfp4_t;
    using accumulator_t = nk_dot_state_nvfp4x128_skylake_t;
    using step_vec_t = nk_dot_operand_nvfp4x128_skylake_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_nvfp4x128_skylake;
    static constexpr auto update_accumulator = nk_dot_update_nvfp4x128_diamond;
    static constexpr auto load_step = nk_load_nvfp4x128_skylake_;
    static constexpr auto load_tail = nk_partial_load_nvfp4x128_skylake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_nvfp4x128_skylake;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_nvfp4_diamond;
    static constexpr std::size_t step_dimensions = 128;
};
#else
using nvfp4_diamond_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_DIAMOND

#if NUMKONG_TARGET_V128RELAXED

/** nvfp4 inner-product distance kit - WebAssembly relaxed SIMD. */
struct nvfp4_v128relaxed_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::nvfp4_t;
    using accumulator_t = nk_dot_state_nvfp4x128_v128relaxed_t;
    using step_vec_t = nk_dot_operand_nvfp4x128_v128relaxed_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_nvfp4x128_v128relaxed;
    static constexpr auto update_accumulator = nk_dot_update_nvfp4x128_v128relaxed;
    static constexpr auto load_step = nk_load_nvfp4x128_v128relaxed_;
    static constexpr auto load_tail = nk_partial_load_nvfp4x128_v128relaxed_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_nvfp4x128_v128relaxed;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_v128_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_v128_;
    static constexpr auto compute_norms = nk_reduce_moments_nvfp4_v128relaxed;
    static constexpr std::size_t step_dimensions = 128;
};
#else
using nvfp4_v128relaxed_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_POWERVSX

/** nvfp4 inner-product distance kit - IBM POWER VSX. */
struct nvfp4_powervsx_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    using scalar_t = nk::nvfp4_t;
    using accumulator_t = nk_dot_state_nvfp4x128_powervsx_t;
    using step_vec_t = nk_dot_operand_nvfp4x128_powervsx_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_nvfp4x128_powervsx;
    static constexpr auto update_accumulator = nk_dot_update_nvfp4x128_powervsx;
    static constexpr auto load_step = nk_load_nvfp4x128_powervsx_;
    static constexpr auto load_tail = nk_partial_load_nvfp4x128_powervsx_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_nvfp4x128_powervsx;
    static constexpr auto angular_from_dot = nk_angular_through_f32_from_dot_powervsx_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_f32_from_dot_powervsx_;
    static constexpr auto compute_norms = nk_reduce_moments_nvfp4_powervsx;
    static constexpr std::size_t step_dimensions = 128;
};
#else
using nvfp4_powervsx_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_POWERVSX

/** i8 inner-product distance kit - serial reference. */
struct i8_serial_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk::i8_t;
    using accumulator_t = nk_dot_state_i8x16_serial_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_i8x16_serial;
    static constexpr auto update_accumulator = nk_dot_update_i8x16_serial;
    static constexpr auto load_step = nk_load_b128_serial_;
    static constexpr auto load_tail = nk_partial_load_b8x16_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_i8x16_serial;
    static constexpr auto angular_from_dot = nk_angular_through_i32_from_dot_serial_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_i32_from_dot_serial_;
    static constexpr auto compute_norms = nk_reduce_moments_i8_serial;
    static constexpr std::size_t step_dimensions = 16;
};

#if NUMKONG_TARGET_HASWELL

/** i8 inner-product distance kit - Intel Haswell AVX2. */
struct i8_haswell_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::i8_t;
    using accumulator_t = nk_dot_state_i8x16_haswell_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_i8x16_haswell;
    static constexpr auto update_accumulator = nk_dot_update_i8x16_haswell;
    static constexpr auto load_step = nk_load_b128_haswell_;
    static constexpr auto load_tail = nk_partial_load_b8x16_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_i8x16_haswell;
    static constexpr auto angular_from_dot = nk_angular_through_i32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_i32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_i8_haswell;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using i8_haswell_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_ICELAKE

/** i8 inner-product distance kit - Intel Ice Lake AVX-512 + VNNI VPDPBUSD compensation. */
struct i8_icelake_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_icelake_k;
    using scalar_t = nk::i8_t;
    using accumulator_t = nk_dot_state_i8x64_icelake_t;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_i8x64_icelake;
    static constexpr auto update_accumulator = nk_dot_update_i8x64_icelake;
    static constexpr auto load_step = nk_load_b512_skylake_;
    static constexpr auto load_tail = nk_partial_load_b8x64_skylake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_i8x64_icelake;
    static constexpr auto angular_from_dot = nk_angular_through_i32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_i32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_i8_icelake;
    static constexpr std::size_t step_dimensions = 64;
};
#else
using i8_icelake_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_ALDER && NUMKONG_TARGET_HASWELL

/** i8 inner-product distance kit - Intel Alder Lake AVX-VNNI. NumKong has no
 *  signed-i8 moments kernel for this tier, so the norms come from the AVX2 one,
 *  which Alder Lake also implements. */
struct i8_alder_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_alder_k;
    using scalar_t = nk::i8_t;
    using accumulator_t = nk_dot_state_i8x32_alder_t;
    using step_vec_t = nk_b256_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_i8x32_alder;
    static constexpr auto update_accumulator = nk_dot_update_i8x32_alder;
    static constexpr auto load_step = nk_load_b256_haswell_;
    static constexpr auto load_tail = nk_partial_load_b8x32_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_i8x32_alder;
    static constexpr auto angular_from_dot = nk_angular_through_i32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_i32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_i8_haswell;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using i8_alder_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ALDER

#if NUMKONG_TARGET_SIERRA

/** i8 inner-product distance kit - Intel Sierra Forest AVX-VNNI. */
struct i8_sierra_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sierra_k;
    using scalar_t = nk::i8_t;
    using accumulator_t = nk_dot_state_i8x32_sierra_t;
    using step_vec_t = nk_b256_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_i8x32_sierra;
    static constexpr auto update_accumulator = nk_dot_update_i8x32_sierra;
    static constexpr auto load_step = nk_load_b256_haswell_;
    static constexpr auto load_tail = nk_partial_load_b8x32_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_i8x32_sierra;
    static constexpr auto angular_from_dot = nk_angular_through_i32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_i32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_i8_sierra;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using i8_sierra_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SIERRA

#if NUMKONG_TARGET_NEONSDOT

/** i8 inner-product distance kit - Arm SDOT. */
struct i8_neonsdot_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonsdot_k;
    using scalar_t = nk::i8_t;
    using accumulator_t = nk_dot_state_i8x16_neonsdot_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_i8x16_neonsdot;
    static constexpr auto update_accumulator = nk_dot_update_i8x16_neonsdot;
    static constexpr auto load_step = nk_load_b128_neon_;
    static constexpr auto load_tail = nk_partial_load_b8x16_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_i8x16_neonsdot;
    static constexpr auto angular_from_dot = nk_angular_through_i32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_i32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_i8_neonsdot;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using i8_neonsdot_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONSDOT

#if NUMKONG_TARGET_V128

/** i8 inner-product distance kit - WebAssembly SIMD128. */
struct i8_v128_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128_k;
    using scalar_t = nk::i8_t;
    using accumulator_t = nk_dot_state_i8x16_v128_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_i8x16_v128;
    static constexpr auto update_accumulator = nk_dot_update_i8x16_v128;
    static constexpr auto load_step = nk_load_b128_v128_;
    static constexpr auto load_tail = nk_partial_load_b8x16_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_i8x16_v128;
    static constexpr auto angular_from_dot = nk_angular_through_i32_from_dot_v128_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_i32_from_dot_v128_;
    static constexpr auto compute_norms = nk_reduce_moments_i8_v128;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using i8_v128_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128

#if NUMKONG_TARGET_V128RELAXED && NUMKONG_TARGET_V128

/** i8 inner-product distance kit - WebAssembly relaxed SIMD. */
struct i8_v128relaxed_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::i8_t;
    using accumulator_t = nk_dot_state_i8x16_v128relaxed_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_i8x16_v128relaxed;
    static constexpr auto update_accumulator = nk_dot_update_i8x16_v128relaxed;
    static constexpr auto load_step = nk_load_b128_v128_;
    static constexpr auto load_tail = nk_partial_load_b8x16_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_i8x16_v128relaxed;
    static constexpr auto angular_from_dot = nk_angular_through_i32_from_dot_v128_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_i32_from_dot_v128_;
    static constexpr auto compute_norms = nk_reduce_moments_i8_v128;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using i8_v128relaxed_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_POWERVSX

/** i8 inner-product distance kit - IBM POWER VSX. */
struct i8_powervsx_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    using scalar_t = nk::i8_t;
    using accumulator_t = nk_dot_state_i8x16_powervsx_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_i8x16_powervsx;
    static constexpr auto update_accumulator = nk_dot_update_i8x16_powervsx;
    static constexpr auto load_step = nk_load_b128_powervsx_;
    static constexpr auto load_tail = nk_partial_load_b8x16_powervsx_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_i8x16_powervsx;
    static constexpr auto angular_from_dot = nk_angular_through_i32_from_dot_powervsx_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_i32_from_dot_powervsx_;
    static constexpr auto compute_norms = nk_reduce_moments_i8_serial;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using i8_powervsx_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_POWERVSX

/** i4x2 inner-product distance kit - serial reference. */
struct i4x2_serial_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk::i4x2_t;
    using accumulator_t = nk_dot_state_i4x16_serial_t;
    using step_vec_t = nk_b64_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_i4x16_serial;
    static constexpr auto update_accumulator = nk_dot_update_i4x16_serial;
    static constexpr auto load_step = nk_load_b64_serial_;
    static constexpr auto load_tail = nk_partial_load_b4x16_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_i4x16_serial;
    static constexpr auto angular_from_dot = nk_angular_through_i32_from_dot_serial_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_i32_from_dot_serial_;
    static constexpr auto compute_norms = nk_reduce_moments_i4_serial;
    static constexpr std::size_t step_dimensions = 16;
};

#if NUMKONG_TARGET_HASWELL

/** i4x2 inner-product distance kit - Haswell AVX2. */
struct i4x2_haswell_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::i4x2_t;
    using accumulator_t = nk_dot_state_i4x32_haswell_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_i4x32_haswell;
    static constexpr auto update_accumulator = nk_dot_update_i4x32_haswell;
    static constexpr auto load_step = nk_load_b128_haswell_;
    static constexpr auto load_tail = nk_partial_load_b4x32_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_i4x32_haswell;
    static constexpr auto angular_from_dot = nk_angular_through_i32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_i32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_i4_haswell;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using i4x2_haswell_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_ICELAKE && NUMKONG_TARGET_SKYLAKE

/** i4 inner-product distance kit - Ice Lake VNNI. */
struct i4x2_icelake_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_icelake_k;
    using scalar_t = nk::i4x2_t;
    using accumulator_t = nk_dot_state_i4x128_icelake_t;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_i4x128_icelake;
    static constexpr auto update_accumulator = nk_dot_update_i4x128_icelake;
    static constexpr auto load_step = nk_load_b512_skylake_;
    static constexpr auto load_tail = nk_partial_load_b4x128_skylake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_i4x128_icelake;
    static constexpr auto angular_from_dot = nk_angular_through_i32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_i32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_i4_skylake;
    static constexpr std::size_t step_dimensions = 128;
};
#else
using i4x2_icelake_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_NEONSDOT

/** i4 inner-product distance kit - Arm SDOT. */
struct i4x2_neonsdot_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonsdot_k;
    using scalar_t = nk::i4x2_t;
    using accumulator_t = nk_dot_state_i4x32_neonsdot_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_i4x32_neonsdot;
    static constexpr auto update_accumulator = nk_dot_update_i4x32_neonsdot;
    static constexpr auto load_step = nk_load_b128_neon_;
    static constexpr auto load_tail = nk_partial_load_b4x32_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_i4x32_neonsdot;
    static constexpr auto angular_from_dot = nk_angular_through_i32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_i32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_i4_neonsdot;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using i4x2_neonsdot_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONSDOT

#if NUMKONG_TARGET_V128RELAXED

/** i4x2 inner-product distance kit - WebAssembly relaxed SIMD. NumKong has no
 *  4-bit moments kernel for this tier, so the norms come from the serial one. */
struct i4x2_v128relaxed_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::i4x2_t;
    using accumulator_t = nk_dot_state_i4x32_v128relaxed_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_i4x32_v128relaxed;
    static constexpr auto update_accumulator = nk_dot_update_i4x32_v128relaxed;
    static constexpr auto load_step = nk_load_b128_v128_;
    static constexpr auto load_tail = nk_partial_load_b4x32_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_i4x32_v128relaxed;
    static constexpr auto angular_from_dot = nk_angular_through_i32_from_dot_v128_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_i32_from_dot_v128_;
    static constexpr auto compute_norms = nk_reduce_moments_i4_serial;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using i4x2_v128relaxed_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

/** u8 inner-product distance kit - serial reference. */
struct u8_serial_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk::u8_t;
    using accumulator_t = nk_dot_state_u8x16_serial_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u8x16_serial;
    static constexpr auto update_accumulator = nk_dot_update_u8x16_serial;
    static constexpr auto load_step = nk_load_b128_serial_;
    static constexpr auto load_tail = nk_partial_load_b8x16_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u8x16_serial;
    static constexpr auto angular_from_dot = nk_angular_through_u32_from_dot_serial_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_u32_from_dot_serial_;
    static constexpr auto compute_norms = nk_reduce_moments_u8_serial;
    static constexpr std::size_t step_dimensions = 16;
};

#if NUMKONG_TARGET_HASWELL

/** u8 inner-product distance kit - Haswell AVX2. */
struct u8_haswell_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::u8_t;
    using accumulator_t = nk_dot_state_u8x16_haswell_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u8x16_haswell;
    static constexpr auto update_accumulator = nk_dot_update_u8x16_haswell;
    static constexpr auto load_step = nk_load_b128_haswell_;
    static constexpr auto load_tail = nk_partial_load_b8x16_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u8x16_haswell;
    static constexpr auto angular_from_dot = nk_angular_through_u32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_u32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_u8_haswell;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using u8_haswell_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_ICELAKE

/** u8 inner-product distance kit - Intel Ice Lake AVX-512 + VNNI VPDPBUSD. */
struct u8_icelake_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_icelake_k;
    using scalar_t = nk::u8_t;
    using accumulator_t = nk_dot_state_u8x64_icelake_t;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u8x64_icelake;
    static constexpr auto update_accumulator = nk_dot_update_u8x64_icelake;
    static constexpr auto load_step = nk_load_b512_skylake_;
    static constexpr auto load_tail = nk_partial_load_b8x64_skylake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u8x64_icelake;
    static constexpr auto angular_from_dot = nk_angular_through_u32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_u32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_u8_icelake;
    static constexpr std::size_t step_dimensions = 64;
};
#else
using u8_icelake_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_ALDER

/** u8 inner-product distance kit - Intel Alder Lake AVX-VNNI. */
struct u8_alder_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_alder_k;
    using scalar_t = nk::u8_t;
    using accumulator_t = nk_dot_state_u8x32_alder_t;
    using step_vec_t = nk_b256_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u8x32_alder;
    static constexpr auto update_accumulator = nk_dot_update_u8x32_alder;
    static constexpr auto load_step = nk_load_b256_haswell_;
    static constexpr auto load_tail = nk_partial_load_b8x32_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u8x32_alder;
    static constexpr auto angular_from_dot = nk_angular_through_u32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_u32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_u8_alder;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using u8_alder_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ALDER

#if NUMKONG_TARGET_SIERRA

/** u8 inner-product distance kit - Intel Sierra Forest AVX-VNNI. */
struct u8_sierra_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sierra_k;
    using scalar_t = nk::u8_t;
    using accumulator_t = nk_dot_state_u8x32_sierra_t;
    using step_vec_t = nk_b256_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u8x32_sierra;
    static constexpr auto update_accumulator = nk_dot_update_u8x32_sierra;
    static constexpr auto load_step = nk_load_b256_haswell_;
    static constexpr auto load_tail = nk_partial_load_b8x32_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u8x32_sierra;
    static constexpr auto angular_from_dot = nk_angular_through_u32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_u32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_u8_sierra;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using u8_sierra_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SIERRA

#if NUMKONG_TARGET_NEONSDOT

/** u8 inner-product distance kit - Arm UDOT. */
struct u8_neonsdot_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonsdot_k;
    using scalar_t = nk::u8_t;
    using accumulator_t = nk_dot_state_u8x16_neonsdot_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u8x16_neonsdot;
    static constexpr auto update_accumulator = nk_dot_update_u8x16_neonsdot;
    static constexpr auto load_step = nk_load_b128_neon_;
    static constexpr auto load_tail = nk_partial_load_b8x16_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u8x16_neonsdot;
    static constexpr auto angular_from_dot = nk_angular_through_u32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_u32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_u8_neonsdot;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using u8_neonsdot_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONSDOT

#if NUMKONG_TARGET_V128

/** u8 inner-product distance kit - WebAssembly SIMD128. */
struct u8_v128_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128_k;
    using scalar_t = nk::u8_t;
    using accumulator_t = nk_dot_state_u8x16_v128_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u8x16_v128;
    static constexpr auto update_accumulator = nk_dot_update_u8x16_v128;
    static constexpr auto load_step = nk_load_b128_v128_;
    static constexpr auto load_tail = nk_partial_load_b8x16_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u8x16_v128;
    static constexpr auto angular_from_dot = nk_angular_through_u32_from_dot_v128_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_u32_from_dot_v128_;
    static constexpr auto compute_norms = nk_reduce_moments_u8_v128;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using u8_v128_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128

#if NUMKONG_TARGET_V128RELAXED && NUMKONG_TARGET_V128

/** u8 inner-product distance kit - WebAssembly relaxed SIMD. */
struct u8_v128relaxed_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::u8_t;
    using accumulator_t = nk_dot_state_u8x16_v128relaxed_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u8x16_v128relaxed;
    static constexpr auto update_accumulator = nk_dot_update_u8x16_v128relaxed;
    static constexpr auto load_step = nk_load_b128_v128_;
    static constexpr auto load_tail = nk_partial_load_b8x16_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u8x16_v128relaxed;
    static constexpr auto angular_from_dot = nk_angular_through_u32_from_dot_v128_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_u32_from_dot_v128_;
    static constexpr auto compute_norms = nk_reduce_moments_u8_v128;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using u8_v128relaxed_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_POWERVSX

/** u8 inner-product distance kit - IBM POWER VSX. */
struct u8_powervsx_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    using scalar_t = nk::u8_t;
    using accumulator_t = nk_dot_state_u8x16_powervsx_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u8x16_powervsx;
    static constexpr auto update_accumulator = nk_dot_update_u8x16_powervsx;
    static constexpr auto load_step = nk_load_b128_powervsx_;
    static constexpr auto load_tail = nk_partial_load_b8x16_powervsx_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u8x16_powervsx;
    static constexpr auto angular_from_dot = nk_angular_through_u32_from_dot_powervsx_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_u32_from_dot_powervsx_;
    static constexpr auto compute_norms = nk_reduce_moments_u8_serial;
    static constexpr std::size_t step_dimensions = 16;
};
#else
using u8_powervsx_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_POWERVSX

/** u4x2 inner-product distance kit - serial reference. Two unsigned nibbles per
 *  byte, so a step of 16 dimensions rides in a 64-bit vec. The dot lanes end in
 *  @c i32 like every other integral kit, even though @c dot_output_t is unsigned. */
struct u4x2_serial_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk::u4x2_t;
    using accumulator_t = nk_dot_state_u4x16_serial_t;
    using step_vec_t = nk_b64_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u4x16_serial;
    static constexpr auto update_accumulator = nk_dot_update_u4x16_serial;
    static constexpr auto load_step = nk_load_b64_serial_;
    static constexpr auto load_tail = nk_partial_load_b4x16_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u4x16_serial;
    static constexpr auto angular_from_dot = nk_angular_through_u32_from_dot_serial_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_u32_from_dot_serial_;
    static constexpr auto compute_norms = nk_reduce_moments_u4_serial;
    static constexpr std::size_t step_dimensions = 16;
};

#if NUMKONG_TARGET_HASWELL

/** u4x2 inner-product distance kit - Intel Haswell AVX2. */
struct u4x2_haswell_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::u4x2_t;
    using accumulator_t = nk_dot_state_u4x32_haswell_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u4x32_haswell;
    static constexpr auto update_accumulator = nk_dot_update_u4x32_haswell;
    static constexpr auto load_step = nk_load_b128_haswell_;
    static constexpr auto load_tail = nk_partial_load_b4x32_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u4x32_haswell;
    static constexpr auto angular_from_dot = nk_angular_through_u32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_u32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_u4_haswell;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using u4x2_haswell_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_ICELAKE && NUMKONG_TARGET_SKYLAKE

/** u4x2 inner-product distance kit - Ice Lake VNNI. */
struct u4x2_icelake_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_icelake_k;
    using scalar_t = nk::u4x2_t;
    using accumulator_t = nk_dot_state_u4x128_icelake_t;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u4x128_icelake;
    static constexpr auto update_accumulator = nk_dot_update_u4x128_icelake;
    static constexpr auto load_step = nk_load_b512_skylake_;
    static constexpr auto load_tail = nk_partial_load_b4x128_skylake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u4x128_icelake;
    static constexpr auto angular_from_dot = nk_angular_through_u32_from_dot_haswell_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_u32_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_u4_skylake;
    static constexpr std::size_t step_dimensions = 128;
};
#else
using u4x2_icelake_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_NEONSDOT

/** u4x2 inner-product distance kit - Arm UDOT. */
struct u4x2_neonsdot_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonsdot_k;
    using scalar_t = nk::u4x2_t;
    using accumulator_t = nk_dot_state_u4x32_neonsdot_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u4x32_neonsdot;
    static constexpr auto update_accumulator = nk_dot_update_u4x32_neonsdot;
    static constexpr auto load_step = nk_load_b128_neon_;
    static constexpr auto load_tail = nk_partial_load_b4x32_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u4x32_neonsdot;
    static constexpr auto angular_from_dot = nk_angular_through_u32_from_dot_neon_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_u32_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_u4_neonsdot;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using u4x2_neonsdot_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONSDOT

#if NUMKONG_TARGET_V128RELAXED

/** u4x2 inner-product distance kit - WebAssembly relaxed SIMD. */
struct u4x2_v128relaxed_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::u4x2_t;
    using accumulator_t = nk_dot_state_u4x32_v128relaxed_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u4x32_v128relaxed;
    static constexpr auto update_accumulator = nk_dot_update_u4x32_v128relaxed;
    static constexpr auto load_step = nk_load_b128_v128_;
    static constexpr auto load_tail = nk_partial_load_b4x32_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u4x32_v128relaxed;
    static constexpr auto angular_from_dot = nk_angular_through_u32_from_dot_v128_;
    static constexpr auto euclidean_from_dot = nk_euclidean_through_u32_from_dot_v128_;
    static constexpr auto compute_norms = nk_reduce_moments_u4_serial;
    static constexpr std::size_t step_dimensions = 32;
};
#else
using u4x2_v128relaxed_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

/** u1x8 inner-product distance kit - serial reference (binary AND-popcount). */
struct u1x8_serial_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    using scalar_t = nk::u1x8_t;
    using accumulator_t = nk_dot_state_u1x128_serial_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u1x128_serial;
    static constexpr auto update_accumulator = nk_dot_update_u1x128_serial;
    static constexpr auto load_step = nk_load_b128_serial_;
    static constexpr auto load_tail = nk_partial_load_b1x128_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u1x128_serial;
    static constexpr auto hamming_from_dot = nk_hamming_u32x4_from_dot_serial_;
    static constexpr auto jaccard_from_dot = nk_jaccard_f32x4_from_dot_serial_;
    static constexpr auto compute_norms = nk_reduce_moments_u1_serial;
    static constexpr std::size_t step_dimensions = 128;
};

#if NUMKONG_TARGET_HASWELL

/** u1x8 inner-product distance kit - Intel Haswell AVX2 + POPCNT. */
struct u1x8_haswell_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::u1x8_t;
    using accumulator_t = nk_dot_state_u1x128_haswell_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u1x128_haswell;
    static constexpr auto update_accumulator = nk_dot_update_u1x128_haswell;
    static constexpr auto load_step = nk_load_b128_haswell_;
    static constexpr auto load_tail = nk_partial_load_b1x128_haswell_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u1x128_haswell;
    static constexpr auto hamming_from_dot = nk_hamming_u32x4_from_dot_haswell_;
    static constexpr auto jaccard_from_dot = nk_jaccard_f32x4_from_dot_haswell_;
    static constexpr auto compute_norms = nk_reduce_moments_u1_haswell;
    static constexpr std::size_t step_dimensions = 128;
};
#else
using u1x8_haswell_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_ICELAKE && NUMKONG_TARGET_SKYLAKE

/** u1x8 inner-product distance kit - Intel Ice Lake AVX-512 + VPOPCNTQ. */
struct u1x8_icelake_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_icelake_k;
    using scalar_t = nk::u1x8_t;
    using accumulator_t = nk_dot_state_u1x512_icelake_t;
    using step_vec_t = nk_b512_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u1x512_icelake;
    static constexpr auto update_accumulator = nk_dot_update_u1x512_icelake;
    static constexpr auto load_step = nk_load_b512_skylake_;
    static constexpr auto load_tail = nk_partial_load_b1x512_skylake_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u1x512_icelake;
    static constexpr auto hamming_from_dot = nk_hamming_u32x4_from_dot_icelake_;
    static constexpr auto jaccard_from_dot = nk_jaccard_f32x4_from_dot_icelake_;
    static constexpr auto compute_norms = nk_reduce_moments_u1_skylake;
    static constexpr std::size_t step_dimensions = 512;
};
#else
using u1x8_icelake_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_NEON

/** u1x8 inner-product distance kit - Arm NEON (binary AND-popcount). */
struct u1x8_neon_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    using scalar_t = nk::u1x8_t;
    using accumulator_t = nk_dot_state_u1x128_neon_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u1x128_neon;
    static constexpr auto update_accumulator = nk_dot_update_u1x128_neon;
    static constexpr auto load_step = nk_load_b128_neon_;
    static constexpr auto load_tail = nk_partial_load_b1x128_neon_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u1x128_neon;
    static constexpr auto hamming_from_dot = nk_hamming_u32x4_from_dot_neon_;
    static constexpr auto jaccard_from_dot = nk_jaccard_f32x4_from_dot_neon_;
    static constexpr auto compute_norms = nk_reduce_moments_u1_neon;
    static constexpr std::size_t step_dimensions = 128;
};
#else
using u1x8_neon_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_V128

/** u1x8 inner-product distance kit - WebAssembly SIMD128. NumKong has no
 *  binary moments kernel for this tier, so the norms come from the serial one. */
struct u1x8_v128_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128_k;
    using scalar_t = nk::u1x8_t;
    using accumulator_t = nk_dot_state_u1x128_v128_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u1x128_v128;
    static constexpr auto update_accumulator = nk_dot_update_u1x128_v128;
    static constexpr auto load_step = nk_load_b128_v128_;
    static constexpr auto load_tail = nk_partial_load_b1x128_serial_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u1x128_v128;
    static constexpr auto hamming_from_dot = nk_hamming_u32x4_from_dot_v128_;
    static constexpr auto jaccard_from_dot = nk_jaccard_f32x4_from_dot_v128_;
    static constexpr auto compute_norms = nk_reduce_moments_u1_serial;
    static constexpr std::size_t step_dimensions = 128;
};
#else
using u1x8_v128_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128

#if NUMKONG_TARGET_POWERVSX

/** u1x8 inner-product distance kit - IBM POWER VSX. NumKong has no binary moments
 *  kernel for this tier, so the norms come from the serial one. */
struct u1x8_powervsx_quads_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    using scalar_t = nk::u1x8_t;
    using accumulator_t = nk_dot_state_u1x128_powervsx_t;
    using step_vec_t = nk_b128_vec_t;
    using finalized_vec_t = nk_b128_vec_t;
    static constexpr auto init_accumulator = nk_dot_init_u1x128_powervsx;
    static constexpr auto update_accumulator = nk_dot_update_u1x128_powervsx;
    static constexpr auto load_step = nk_load_b128_powervsx_;
    static constexpr auto load_tail = nk_partial_load_b1x128_powervsx_;
    static constexpr auto reduce_accumulators = nk_dot_finalize_u1x128_powervsx;
    static constexpr auto hamming_from_dot = nk_hamming_u32x4_from_dot_powervsx_;
    static constexpr auto jaccard_from_dot = nk_jaccard_f32x4_from_dot_powervsx_;
    static constexpr auto compute_norms = nk_reduce_moments_u1_serial;
    static constexpr std::size_t step_dimensions = 128;
};
#else
using u1x8_powervsx_quads_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_POWERVSX

#if NUMKONG_TARGET_SKYLAKE
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx512f"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx512f")
#endif

/**
 *  @brief The group scan for u32 slots on AVX-512 units: one 512-bit load compares sixteen slots
 *      against the element and against the empty sentinel, so a probe touches cache lines rather
 *      than slots.
 *
 *  Placement is group-ordered: an element may sit @b before its exact hashed slot inside its
 *  starting group, and every reader replicates that order, so a group holding any empty lane ends
 *  the walk. Groups are 16-aligned and the capacity is a power of two, so once it reaches 16 no
 *  load straddles the table's end; smaller tables take the serial walk. The scan holds its own
 *  ISA, so any unit compiles it whatever flags that unit was given.
 */
struct u32_skylake_visits_hash_set_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;

    template <typename hasher_type_>
    static inline u32_t* locate_slot(u32_t* slots, std::size_t capacity, hasher_type_ const& hasher,
                                     u32_t element) noexcept {
        if (capacity < 16) return serial_visits_hash_set_kit_t::locate_slot(slots, capacity, hasher, element);
        __m512i const key_u32x16 = _mm512_set1_epi32(static_cast<int>(element));
        __m512i const empty_u32x16 = _mm512_set1_epi32(static_cast<int>(unused_hash_slot_value<u32_t>()));
        std::size_t group = (hasher(element) & (capacity - 1)) & ~std::size_t {15};
        while (true) {
            __m512i const slots_u32x16 = _mm512_loadu_si512(slots + group);
            __mmask16 const key_mask_m16 = _mm512_cmpeq_epi32_mask(slots_u32x16, key_u32x16);
            if (key_mask_m16) return slots + group + std::countr_zero(static_cast<unsigned>(key_mask_m16));
            __mmask16 const empty_mask_m16 = _mm512_cmpeq_epi32_mask(slots_u32x16, empty_u32x16);
            if (empty_mask_m16) return slots + group + std::countr_zero(static_cast<unsigned>(empty_mask_m16));
            group = (group + 16) & (capacity - 1);
        }
    }
};

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#else
using u32_skylake_visits_hash_set_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

/** The visited set's kit for one capability ceiling: the Skylake group scan where the class
 *  holds AVX-512, else the dependency-free core's serial walk, which as the floor states no
 *  capability. */
template <nk_capability_t caps_>
struct visits_hash_set_ladder {
    using kit_t = typename highest_kit<   //
        caps_,                            //
        serial_visits_hash_set_kit_t,     //
        u32_skylake_visits_hash_set_kit_t //
        >::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct quads_ladder<nk::bf16_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        bf16_serial_quads_kit_t,        //
        bf16_genoa_quads_kit_t,         //
        bf16_skylake_quads_kit_t,       //
        bf16_haswell_quads_kit_t,       //
        bf16_neonbfdot_quads_kit_t,     //
        bf16_neon_quads_kit_t,          //
        bf16_v128relaxed_quads_kit_t,   //
        bf16_v128_quads_kit_t,          //
        bf16_powervsx_quads_kit_t       //
        >::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct quads_ladder<nk::f16_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        f16_serial_quads_kit_t,         //
        f16_skylake_quads_kit_t,        //
        f16_haswell_quads_kit_t,        //
        f16_neonfhm_quads_kit_t,        //
        f16_neon_quads_kit_t,           //
        f16_v128relaxed_quads_kit_t,    //
        f16_powervsx_quads_kit_t        //
        >::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct quads_ladder<nk::e5m2_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        e5m2_serial_quads_kit_t,        //
        e5m2_diamond_quads_kit_t,       //
        e5m2_genoa_quads_kit_t,         //
        e5m2_skylake_quads_kit_t,       //
        e5m2_haswell_quads_kit_t,       //
        e5m2_neonfp8_quads_kit_t,       //
        e5m2_neonfhm_quads_kit_t,       //
        e5m2_v128relaxed_quads_kit_t    //
        >::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct quads_ladder<nk::e4m3_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        e4m3_serial_quads_kit_t,        //
        e4m3_diamond_quads_kit_t,       //
        e4m3_genoa_quads_kit_t,         //
        e4m3_skylake_quads_kit_t,       //
        e4m3_haswell_quads_kit_t,       //
        e4m3_neonfp8_quads_kit_t,       //
        e4m3_neonfhm_quads_kit_t,       //
        e4m3_v128relaxed_quads_kit_t    //
        >::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct quads_ladder<nk::e3m2_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        e3m2_serial_quads_kit_t,        //
        e3m2_skylake_quads_kit_t,       //
        e3m2_haswell_quads_kit_t,       //
        e3m2_neonfp8_quads_kit_t,       //
        e3m2_neonsdot_quads_kit_t,      //
        e3m2_v128relaxed_quads_kit_t    //
        >::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct quads_ladder<nk::e2m3_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        e2m3_serial_quads_kit_t,        //
        e2m3_skylake_quads_kit_t,       //
        e2m3_sierra_quads_kit_t,        //
        e2m3_alder_quads_kit_t,         //
        e2m3_haswell_quads_kit_t,       //
        e2m3_neonfp8_quads_kit_t,       //
        e2m3_neonsdot_quads_kit_t,      //
        e2m3_v128relaxed_quads_kit_t    //
        >::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct quads_ladder<nk::nvfp4_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        nvfp4_serial_quads_kit_t,       //
        nvfp4_diamond_quads_kit_t,      //
        nvfp4_icelake_quads_kit_t,      //
        nvfp4_sierra_quads_kit_t,       //
        nvfp4_skylake_quads_kit_t,      //
        nvfp4_haswell_quads_kit_t,      //
        nvfp4_neonsdot_quads_kit_t,     //
        nvfp4_neon_quads_kit_t,         //
        nvfp4_v128relaxed_quads_kit_t,  //
        nvfp4_powervsx_quads_kit_t      //
        >::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct quads_ladder<nk::i8_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        i8_serial_quads_kit_t,          //
        i8_icelake_quads_kit_t,         //
        i8_sierra_quads_kit_t,          //
        i8_alder_quads_kit_t,           //
        i8_haswell_quads_kit_t,         //
        i8_neonsdot_quads_kit_t,        //
        i8_v128relaxed_quads_kit_t,     //
        i8_v128_quads_kit_t,            //
        i8_powervsx_quads_kit_t         //
        >::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct quads_ladder<nk::i4x2_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        i4x2_serial_quads_kit_t,        //
        i4x2_icelake_quads_kit_t,       //
        i4x2_haswell_quads_kit_t,       //
        i4x2_neonsdot_quads_kit_t,      //
        i4x2_v128relaxed_quads_kit_t    //
        >::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct quads_ladder<nk::u8_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        u8_serial_quads_kit_t,          //
        u8_icelake_quads_kit_t,         //
        u8_sierra_quads_kit_t,          //
        u8_alder_quads_kit_t,           //
        u8_haswell_quads_kit_t,         //
        u8_neonsdot_quads_kit_t,        //
        u8_v128relaxed_quads_kit_t,     //
        u8_v128_quads_kit_t,            //
        u8_powervsx_quads_kit_t         //
        >::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct quads_ladder<nk::u4x2_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        u4x2_serial_quads_kit_t,        //
        u4x2_icelake_quads_kit_t,       //
        u4x2_haswell_quads_kit_t,       //
        u4x2_neonsdot_quads_kit_t,      //
        u4x2_v128relaxed_quads_kit_t    //
        >::type;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct quads_ladder<nk::u1x8_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        u1x8_serial_quads_kit_t,        //
        u1x8_icelake_quads_kit_t,       //
        u1x8_haswell_quads_kit_t,       //
        u1x8_neon_quads_kit_t,          //
        u1x8_v128_quads_kit_t,          //
        u1x8_powervsx_quads_kit_t       //
        >::type;
};

/** Casts rows between dtypes, with the kernels every CPU runs. */
struct serial_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    static constexpr auto cast = nk_cast_serial;
};

#if NUMKONG_TARGET_HASWELL
struct haswell_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    static constexpr auto cast = nk_cast_haswell;
};
#else
using haswell_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE

/** Skylake's casts. */
struct skylake_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    static constexpr auto cast = nk_cast_skylake;
};
#else
using skylake_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_ICELAKE

/** Icelake's casts. */
struct icelake_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_icelake_k;
    static constexpr auto cast = nk_cast_icelake;
};
#else
using icelake_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_SAPPHIRE

/** Sapphire's half-precision casts. */
struct sapphire_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sapphire_k;
    static constexpr auto cast = nk_cast_sapphire;
};
#else
using sapphire_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SAPPHIRE

#if NUMKONG_TARGET_NEON
struct neon_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    static constexpr auto cast = nk_cast_neon;
};
#else
using neon_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_RVV
struct rvv_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    static constexpr auto cast = nk_cast_rvv;
};
#else
using rvv_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_V128RELAXED
struct v128relaxed_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    static constexpr auto cast = nk_cast_v128relaxed;
};
#else
using v128relaxed_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_POWERVSX

/** POWER's casts. */
struct powervsx_elementwise_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    static constexpr auto cast = nk_cast_powervsx;
};
#else
using powervsx_elementwise_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_POWERVSX

/** The casting kit for one capability ceiling. Reading order is the priority order. */
template <nk_capability_t caps_>
struct elementwise_ladder {
    using kit_t = typename highest_kit< //
        caps_,                          //
        serial_elementwise_kit_t,       //
        sapphire_elementwise_kit_t,     //
        icelake_elementwise_kit_t,      //
        skylake_elementwise_kit_t,      //
        haswell_elementwise_kit_t,      //
        neon_elementwise_kit_t,         //
        rvv_elementwise_kit_t,          //
        v128relaxed_elementwise_kit_t,  //
        powervsx_elementwise_kit_t      //
        >::type;
};

/** The empty narrowing kit: the scalar needs none, or keeps f32's exponent range as bf16
 *  does, so rows cast plainly. */
struct no_narrowing_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
};

/** The kit narrowing f32 rows into @p scalar_type_: an RMS-cast for narrow floats, whose exponents
 *  leave outliers room, a scale to the largest magnitude for integers, which would clip them, and
 *  the sign for bits; @c no_narrowing_kit_t for a scalar without one. */
template <typename scalar_type_, nk_capability_t caps_>
struct narrowing_ladder {
    using kit_t = no_narrowing_kit_t;
};

struct f16_serial_rmscast_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    static constexpr auto narrow = nk_each_rmscast_f16_serial;
};
struct e4m3_serial_rmscast_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    static constexpr auto narrow = nk_each_rmscast_e4m3_serial;
};
struct e5m2_serial_rmscast_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    static constexpr auto narrow = nk_each_rmscast_e5m2_serial;
};
struct e2m3_serial_rmscast_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    static constexpr auto narrow = nk_each_rmscast_e2m3_serial;
};
struct e3m2_serial_rmscast_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    static constexpr auto narrow = nk_each_rmscast_e3m2_serial;
};
struct nvfp4_serial_rmscast_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    static constexpr auto narrow = nk_each_rmscast_nvfp4_serial;
};

/** Sets the bits of values above zero, the one thing a bit metric reads. */
struct u1_serial_sign_cast_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    static nk_status_t narrow(nk_f32_t const* x, nk_f32_t const*, nk_u1x8_t* y, nk_size_t rows, nk_size_t,
                              nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride, nk_f32_t,
                              nk_stream_t) noexcept {
        for (nk_size_t row = 0; row != rows; ++row) {
            nk_f32_t const* const from = advance_bytes<nk_f32_t>(x, row * x_stride);
            nk_u1x8_t* const to = advance_bytes<nk_u1x8_t>(y, row * y_stride);
            std::memset(to, 0, packed_bytes(nk_u1_k, columns));
            for (nk_size_t column = 0; column != columns; ++column) to[column / 8] |= (from[column] > 0) << column % 8;
        }
        return nk_success_k;
    }
};

#if NUMKONG_TARGET_HASWELL
struct e4m3_haswell_rmscast_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    static constexpr auto narrow = nk_each_rmscast_e4m3_haswell;
};
#else
using e4m3_haswell_rmscast_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
struct e4m3_skylake_rmscast_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    static constexpr auto narrow = nk_each_rmscast_e4m3_skylake;
};
#else
using e4m3_skylake_rmscast_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_NEON
struct f16_neon_rmscast_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    static constexpr auto narrow = nk_each_rmscast_f16_neon;
};
struct e4m3_neon_rmscast_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    static constexpr auto narrow = nk_each_rmscast_e4m3_neon;
};
#else
using f16_neon_rmscast_kit_t = uncompiled_kit_t;
using e4m3_neon_rmscast_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEON

/** Casts the row of @p from_dtype at @p from into the stored @p target through
 *  @p elementwise_kit_type_: a block-scaled target as its planar reference, any other as its
 *  values. Refuses a width that ends mid storage value. */
template <typename elementwise_kit_type_, nk::a_dtype scalar_type_>
nk_status_t cast_into(void const* from, nk_dtype_t from_dtype, nk::vector_span<scalar_type_> target) noexcept {
    std::size_t const dimensions = target.size();
    if (dimensions % nk_dimensions_per_value(from_dtype)) return nk_unexpected_dimensions_k;
    // Every block-scaled reference opens with these two pointers
    nk_nvfp4_cref_t const from_planar {
        static_cast<nk_e2m1x2_t const*>(from),
        advance_bytes<nk_ue4m3_t>(from, scales_offset(from_dtype, dimensions)),
    };
    if (nk_dtype_is_block_scaled(from_dtype)) from = &from_planar;
    if constexpr (nk::a_block_scaled_dtype<scalar_type_>) {
        typename scalar_type_::ref_t planar = target.ref();
        return elementwise_kit_type_::cast(from, from_dtype, &planar, scalar_type_::dtype(), dimensions, nullptr);
    }
    else
        return elementwise_kit_type_::cast(from, from_dtype, target.data(), scalar_type_::dtype(), dimensions, nullptr);
}

/** Casts the stored @p source into the row of @p to_dtype at @p to, mirroring @ref cast_into. */
template <typename elementwise_kit_type_, nk::a_dtype scalar_type_>
nk_status_t cast_from(nk::vector_view<scalar_type_> source, void* to, nk_dtype_t to_dtype) noexcept {
    std::size_t const dimensions = source.size();
    if (dimensions % nk_dimensions_per_value(to_dtype)) return nk_unexpected_dimensions_k;
    nk_nvfp4_ref_t to_planar {
        static_cast<nk_e2m1x2_t*>(to),
        advance_bytes<nk_ue4m3_t>(to, scales_offset(to_dtype, dimensions)),
    };
    if (nk_dtype_is_block_scaled(to_dtype)) to = &to_planar;
    if constexpr (nk::a_block_scaled_dtype<scalar_type_>) {
        typename scalar_type_::cref_t const planar = source.cref();
        return elementwise_kit_type_::cast(&planar, scalar_type_::dtype(), to, to_dtype, dimensions, nullptr);
    }
    else return elementwise_kit_type_::cast(source.data(), scalar_type_::dtype(), to, to_dtype, dimensions, nullptr);
}

/** Narrows f32 rows into the integer @p scalar_type_ with each row's largest magnitude at the
 *  type's top, as an angular index is blind to magnitude and integers hold no fraction; unsigned
 *  types scale by the largest positive value, so negatives saturate at zero. A row of zeros stays
 *  zeros. NumKong RMS-casts into integers only from integer dots, so each rung composes its own
 *  reduction, scale and cast through a stack block, whose even length keeps 4-bit offsets whole. */
template <typename scalar_type_, auto minmax_, auto scale_, auto cast_>
nk_status_t absmax_cast_f32_to_integer(nk_f32_t const* x, nk_f32_t const*, typename scalar_type_::raw_t* y,
                                       nk_size_t rows, nk_size_t, nk_size_t columns, nk_size_t x_stride,
                                       nk_size_t y_stride, nk_f32_t, nk_stream_t) noexcept {
    constexpr nk_f32_t top_k = [] {
        if constexpr (scalar_type_::bits_per_dimension() == 8) return nk_f32_t(scalar_type_::finite_max().raw_);
        else return nk_f32_t(scalar_type_::component_max().raw_);
    }();
    constexpr nk_size_t block_k = 256;
    nk_f32_t scaled[block_k];
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const* const from = advance_bytes<nk_f32_t>(x, row * x_stride);
        byte_t* const to = advance_bytes<byte_t>(y, row * y_stride);
        nk_f32_t min_value = 0, max_value = 0;
        nk_size_t min_index = 0, max_index = 0;
        nk_status_t status = minmax_(from, columns, sizeof(nk_f32_t), &min_value, &min_index, &max_value, &max_index,
                                     nullptr);
        if (status != nk_success_k) return status;
        // An all-NaN or infinite row has no finite magnitude to spread, so it narrows to zeros
        nk_f32_t const infinity = std::numeric_limits<nk_f32_t>::infinity();
        nk_f32_t const largest = scalar_type_::is_signed() && -min_value > max_value ? -min_value : max_value;
        bool const spread = largest > 0 && largest < infinity;
        // Under about 3.7e-37 the reciprocal overflows, so such rows first rise by 2^64
        nk_f32_t const lift = spread && !(top_k / largest < infinity) ? 0x1p64f : 1.0f;
        nk_f32_t const alpha = spread ? top_k / (largest * lift) : 0.0f;
        nk_f32_t const beta = 0;
        for (nk_size_t first = 0; first < columns; first += block_k) {
            nk_size_t const count = columns - first < block_k ? columns - first : block_k;
            nk_f32_t const* source = from + first;
            if (lift != 1.0f) {
                if ((status = scale_(source, count, &lift, &beta, scaled, nullptr)) != nk_success_k) return status;
                source = scaled;
            }
            if ((status = scale_(source, count, &alpha, &beta, scaled, nullptr)) != nk_success_k ||
                (status = cast_(scaled, nk_f32_k, to + first * scalar_type_::bits_per_dimension() / 8,
                                scalar_type_::dtype(), count, nullptr)) != nk_success_k)
                return status;
        }
    }
    return nk_success_k;
}

template <typename scalar_type_>
struct integer_serial_absmax_cast_kit {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
    static constexpr auto narrow =
        absmax_cast_f32_to_integer<scalar_type_, nk_reduce_minmax_f32_serial, nk_each_scale_f32_serial, nk_cast_serial>;
};

#if NUMKONG_TARGET_HASWELL
template <typename scalar_type_>
struct integer_haswell_absmax_cast_kit {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    static constexpr auto narrow = absmax_cast_f32_to_integer<scalar_type_, nk_reduce_minmax_f32_haswell,
                                                              nk_each_scale_f32_haswell, nk_cast_haswell>;
};
#else
template <typename scalar_type_>
using integer_haswell_absmax_cast_kit = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
template <typename scalar_type_>
struct integer_skylake_absmax_cast_kit {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    static constexpr auto narrow = absmax_cast_f32_to_integer<scalar_type_, nk_reduce_minmax_f32_skylake,
                                                              nk_each_scale_f32_skylake, nk_cast_skylake>;
};
#else
template <typename scalar_type_>
using integer_skylake_absmax_cast_kit = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_NEON
template <typename scalar_type_>
struct integer_neon_absmax_cast_kit {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    static constexpr auto narrow =
        absmax_cast_f32_to_integer<scalar_type_, nk_reduce_minmax_f32_neon, nk_each_scale_f32_neon, nk_cast_neon>;
};
#else
template <typename scalar_type_>
using integer_neon_absmax_cast_kit = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_RVV
template <typename scalar_type_>
struct integer_rvv_absmax_cast_kit {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    static constexpr auto narrow =
        absmax_cast_f32_to_integer<scalar_type_, nk_reduce_minmax_f32_rvv, nk_each_scale_f32_rvv, nk_cast_rvv>;
};
#else
template <typename scalar_type_>
using integer_rvv_absmax_cast_kit = uncompiled_kit_t;
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_V128RELAXED
template <typename scalar_type_>
struct integer_v128relaxed_absmax_cast_kit {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    static constexpr auto narrow = absmax_cast_f32_to_integer<scalar_type_, nk_reduce_minmax_f32_v128relaxed,
                                                              nk_each_scale_f32_v128relaxed, nk_cast_v128relaxed>;
};
#else
template <typename scalar_type_>
using integer_v128relaxed_absmax_cast_kit = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

template <nk_capability_t caps_>
struct narrowing_ladder<nk::f16_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        f16_serial_rmscast_kit_t,       //
        f16_neon_rmscast_kit_t          //
        >::type;
};

template <nk_capability_t caps_>
struct narrowing_ladder<nk::e4m3_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        e4m3_serial_rmscast_kit_t,      //
        e4m3_skylake_rmscast_kit_t,     //
        e4m3_haswell_rmscast_kit_t,     //
        e4m3_neon_rmscast_kit_t         //
        >::type;
};

/** The rungs an angular index climbs to narrow into an integer scalar, from the serial one. */
template <typename scalar_type_, nk_capability_t caps_>
using integer_absmax_cast_kit = typename highest_kit< //
    caps_,                                            //
    integer_serial_absmax_cast_kit<scalar_type_>,     //
    integer_skylake_absmax_cast_kit<scalar_type_>,    //
    integer_haswell_absmax_cast_kit<scalar_type_>,    //
    integer_neon_absmax_cast_kit<scalar_type_>,       //
    integer_rvv_absmax_cast_kit<scalar_type_>,        //
    integer_v128relaxed_absmax_cast_kit<scalar_type_> //
    >::type;

template <typename scalar_type_, nk_capability_t caps_>
    requires(std::is_same_v<scalar_type_, nk::i8_t> || std::is_same_v<scalar_type_, nk::u8_t> ||
             std::is_same_v<scalar_type_, nk::i4x2_t> || std::is_same_v<scalar_type_, nk::u4x2_t>)
struct narrowing_ladder<scalar_type_, caps_> {
    using kit_t = integer_absmax_cast_kit<scalar_type_, caps_>;
};

template <nk_capability_t caps_>
struct narrowing_ladder<nk::e5m2_t, caps_> {
    using kit_t = e5m2_serial_rmscast_kit_t;
};

template <nk_capability_t caps_>
struct narrowing_ladder<nk::e2m3_t, caps_> {
    using kit_t = e2m3_serial_rmscast_kit_t;
};

template <nk_capability_t caps_>
struct narrowing_ladder<nk::e3m2_t, caps_> {
    using kit_t = e3m2_serial_rmscast_kit_t;
};

template <nk_capability_t caps_>
struct narrowing_ladder<nk::nvfp4_t, caps_> {
    using kit_t = nvfp4_serial_rmscast_kit_t;
};

template <nk_capability_t caps_>
struct narrowing_ladder<nk::u1x8_t, caps_> {
    using kit_t = u1_serial_sign_cast_kit_t;
};

/** Narrows the f32 @p row of @p dimensions into @p target through @p narrowing_kit_type_: a plain
 *  row as its values, a block-scaled one as its reference, strided alike by its code bytes. */
template <typename narrowing_kit_type_, nk::a_dtype scalar_type_>
nk_status_t narrow_f32_row(f32_t const* row, nk::vector_span<scalar_type_> target, std::size_t dimensions) noexcept {
    std::size_t const target_stride = scales_offset(scalar_type_::dtype(), dimensions);
    if constexpr (nk::a_block_scaled_dtype<scalar_type_>) {
        typename scalar_type_::ref_t const planar = target.ref();
        return narrowing_kit_type_::narrow(row, nullptr, &planar, 1, 1, dimensions, dimensions * sizeof(f32_t),
                                           target_stride, (std::numeric_limits<f32_t>::min)(), nullptr);
    }
    else
        return narrowing_kit_type_::narrow(row, nullptr, target.raw_values_data(), 1, 1, dimensions,
                                           dimensions * sizeof(f32_t), target_stride,
                                           (std::numeric_limits<f32_t>::min)(), nullptr);
}

/** Writes row @p row of @p source into @p target in @p scalar_type_: a byte move when the scalars
 *  agree, else a narrowing where @ref narrows_through_f32 lets the scale go and the scalar has a
 *  kit, else a cast. The kits read only @c f32, so other dtypes widen into @p widened first. */
template <typename elementwise_kit_type_, typename narrowing_kit_type_, nk::a_dtype scalar_type_>
void import_row(rows_view_t source, std::size_t row, nk_kernel_kind_t kernel, nk::vector_span<scalar_type_> target,
                nk::vector_span<f32_t> widened) noexcept {
    byte_t const* const from = source.row(row);
    std::size_t const columns = source.columns;
    assert(target.size() == columns && "An import targets the row's columns, never a padded chunk row");
    if (source.dtype == scalar_type_::dtype()) {
        std::memcpy(target.byte_data(), from, packed_bytes(source.dtype, columns));
        return;
    }
    [[maybe_unused]] nk_status_t status = nk_success_k;
    if constexpr (!std::is_same_v<narrowing_kit_type_, no_narrowing_kit_t>)
        if (narrows_through_f32(kernel, source.dtype)) {
            f32_t const* wide = reinterpret_cast<f32_t const*>(from);
            if (source.dtype != nk_f32_k) {
                nk::vector_span<nk::f32_t> const wide_row {reinterpret_cast<nk::f32_t*>(widened.data()), columns};
                status = cast_into<elementwise_kit_type_>(from, source.dtype, wide_row);
                wide = widened.data();
            }
            status = narrow_f32_row<narrowing_kit_type_>(wide, target, columns);
            assert(status == nk_success_k && "Every kit narrows from f32");
            return;
        }
    status = cast_into<elementwise_kit_type_>(from, source.dtype, target);
    assert(status == nk_success_k && "Every kit casts every dtype pair");
}

/** Rows @b [first,first+count) of @p source in @p scalar_type_: viewed when they already are,
 *  else imported through @ref import_row into the leading rows of @p staging. */
template <typename elementwise_kit_type_, typename narrowing_kit_type_, nk::a_dtype scalar_type_>
nk::matrix_view<scalar_type_> import_rows(rows_view_t source, std::size_t first, std::size_t count,
                                          nk_kernel_kind_t kernel, nk::matrix_span<scalar_type_> staging,
                                          nk::vector_span<f32_t> widened) noexcept {
    if (source.template holds<scalar_type_>()) return source.slice(first, count).template as<scalar_type_>();
    for (std::size_t row = 0; row != count; ++row)
        import_row<elementwise_kit_type_, narrowing_kit_type_>(source, first + row, kernel,
                                                               staging.row(row).as_vector(), widened);
    return staging[nk::range(0, count), nk::slice];
}

/** Writes the stored row at @p native, one row of @p scalar_type_, as row @p row of @p target in
 *  its scalar: a byte move when they agree, else a cast. */
template <typename elementwise_kit_type_, nk::a_dtype scalar_type_>
void export_row(void const* native, rows_span_t target, std::size_t row) noexcept {
    if (target.dtype == scalar_type_::dtype()) {
        std::memcpy(target.row(row), native, packed_bytes(target.dtype, target.columns));
        return;
    }
    nk::vector_view<scalar_type_> const source {static_cast<nk::byte_t const*>(native), target.columns,
                                                sizeof(scalar_type_)};
    [[maybe_unused]] nk_status_t const status = cast_from<elementwise_kit_type_>(source, target.row(row), target.dtype);
    assert(status == nk_success_k && "Every kit casts every plain dtype pair");
}

#pragma float_control(precise, on, push)

/**
 *  @brief Projects one entry's values to three coordinates through a dense Gaussian matrix no one
 *      stores: coordinates[c] = Σ_d values[d] · G[d][c] / sqrt(dimensions).
 *
 *  G[d][c], with n = 3d + c, is the Box-Muller cosine sqrt(−2 ln u₁) · cos(2π u₂) in f64. Its u₁ is
 *  @c uniform_unit_f64 of @c splitmix64_at (seed, 2n), which a @c splitmix64_t from the seed draws
 *  in that order, and u₂ the same at 2n + 1. The sums run in f64, d ascending then c, each adding
 *  (value · sqrt(−2 ln u₁)) · cos(2π u₂); each divides by sqrt(dimensions) in f64 and rounds to f32
 *  once. Values of no dimensions project to the origin.
 */
inline void sample_projection(std::span<f32_t const> values, u64_t seed, std::span<f32_t, 3> coordinates) noexcept {
#pragma clang fp contract(off)
    splitmix64_t random {seed};
    std::array<f64_t, 3> sums {0, 0, 0};
    for (f64_t const value : values)
        for (std::size_t column = 0; column != 3; ++column) {
            f64_t const radius = std::sqrt(-2.0 * std::log(uniform_unit_f64(random())));
            f64_t const angle = 2.0 * std::numbers::pi * uniform_unit_f64(random());
            sums[column] += value * radius * std::cos(angle);
        }
    f64_t const root = std::sqrt(static_cast<f64_t>(values.size()));
    for (std::size_t column = 0; column != 3; ++column)
        coordinates[column] = values.empty() ? 0.0f : static_cast<f32_t>(sums[column] / root);
}

#pragma float_control(pop)

/** Block-scaled @p rows as NumKong's packed products take them: codes read in place, and each
 *  row's scales copied into @p scales, whose rows sit the code stride divided by the format's
 *  block bytes apart. */
template <nk::a_block_scaled_dtype scalar_type_>
nk::block_scaled_matrix_view<scalar_type_> scaled_rows(
    nk::matrix_view<scalar_type_> rows, nk::matrix_span<typename scalar_type_::scale_t> scales) noexcept {
    using view_t = nk::block_scaled_matrix_view<scalar_type_>;
    std::size_t const stride = static_cast<std::size_t>(rows.stride_bytes(0));
    std::size_t const blocks = rows.extent(1) / view_t::block_size, codes_bytes = blocks * view_t::block_bytes;
    assert(stride % view_t::block_bytes == 0 && "Rows reach the packed products in place at whole blocks a stride");
    assert(static_cast<std::size_t>(scales.stride_bytes(0)) * view_t::block_bytes == stride &&
           rows.extent(0) <= scales.extent(0) && "The scales table strides as the codes do");
    for (std::size_t row = 0; row != rows.extent(0); ++row)
        std::memcpy(&scales[row, 0], rows.row(row).byte_data() + codes_bytes, blocks);
    return {{reinterpret_cast<typename scalar_type_::element_t::raw_t const*>(rows.byte_data()),
             reinterpret_cast<typename scalar_type_::scale_t::raw_t const*>(scales.data())},
            rows.extent(0),
            rows.extent(1),
            stride};
}

/** One finalize read two ways: the native dots, and the distances derived from them. */
template <typename dot_output_type_, std::size_t fan_out_ = quad_lanes_k>
struct scores_result {

    /** Native dot products in kernel lane order, before any distance conversion. */
    std::array<dot_output_type_, fan_out_> dots;

    /** The distances derived from @c dots, lane for lane. */
    std::array<f32_t, fan_out_> distances;
};

/** Whether @p kit_ 's finalize subtracts the candidates' row sums - the DPBUSD compensation - so
 *  even a dot reads the stored norms. Detected on the raw function pointer, so kits keep
 *  @c reduce_accumulators as a direct @c nk_* alias rather than a wrapper. */
template <a_quads_kit kit_>
inline constexpr bool quads_compensated = std::is_invocable_v<                                 //
    decltype(kit_::reduce_accumulators),                                                       //
    typename kit_::accumulator_t const*, typename kit_::accumulator_t const*,                  //
    typename kit_::accumulator_t const*, typename kit_::accumulator_t const*,                  //
    std::size_t, typename kit_::scalar_t::dot_output_t, typename kit_::finalized_vec_t const*, //
    typename kit_::finalized_vec_t*>;

/** Whether @p kit_ finalizes @p kernel: dot, and the metrics its throughs derive from it. */
template <a_quads_kit kit_>
constexpr bool kernel_supported(nk_kernel_kind_t kernel) noexcept {
    if constexpr (a_bits_kit<kit_>)
        return kernel == nk_kernel_dot_k || kernel == nk_kernel_hamming_k || kernel == nk_kernel_jaccard_k;
    else return kernel == nk_kernel_dot_k || kernel == nk_kernel_angular_k || kernel == nk_kernel_euclidean_k;
}

/** Whether a quads kit covers @p scalar_ under @p caps_ - the ladders specialize only the scalars
 *  they adapt. */
template <typename scalar_, nk_capability_t caps_>
concept a_quads_adapted_scalar = requires { typename quads_ladder<scalar_, caps_>::kit_t; };

/** Whether that kit's epilogue also finalizes @p kernel_. */
template <nk_kernel_kind_t kernel_, typename scalar_, nk_capability_t caps_>
concept a_quads_supported_kernel = a_quads_adapted_scalar<scalar_, caps_> &&
                                   kernel_supported<typename quads_ladder<scalar_, caps_>::kit_t>(kernel_);

/** Widens the four lanes an epilogue wrote as @p lane_type_ into distances. */
template <typename lane_type_, typename finalized_vec_type_>
[[gnu::always_inline]] inline quad<f32_t> distances_of_(finalized_vec_type_ const& lanes) noexcept {
    static_assert(sizeof(finalized_vec_type_) == quad_lanes_k * sizeof(lane_type_), "An epilogue writes four lanes");
    quad<lane_type_> const& typed = *reinterpret_cast<quad<lane_type_> const*>(&lanes);
    return {static_cast<f32_t>(typed[0]), static_cast<f32_t>(typed[1]), static_cast<f32_t>(typed[2]),
            static_cast<f32_t>(typed[3])};
}

/*  Each loop runs under its kit's target, so the kit's inline kernels inline into it; the units
 *  themselves compile at the floor. */
#pragma region Targeted Entries

/** Runs @p loop_type_ for a serial kit, at the floor every CPU runs. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_serial_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if NUMKONG_TARGET_HASWELL
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2")
#endif

/** Runs @p loop_type_ for Haswell kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_haswell_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,f16c,fma,bmi,bmi2"))), \
                             apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "f16c", "fma", "bmi", "bmi2")
#endif

/** Runs @p loop_type_ for Skylake kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_skylake_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_ICELAKE
#if defined(__clang__)
#pragma clang attribute push(                                                                                        \
    __attribute__((                                                                                                  \
        target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512vnni,avx512vbmi,avx512vpopcntdq,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512vnni", "avx512vbmi", \
                   "avx512vpopcntdq", "f16c", "fma", "bmi", "bmi2")
#endif

/** Runs @p loop_type_ for Ice Lake kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_icelake_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_GENOA
#if defined(__clang__)
#pragma clang attribute push(                                                                        \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512bf16,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512bf16", "f16c", "fma", "bmi", "bmi2")
#endif

/** Runs @p loop_type_ for Genoa kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_genoa_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_DIAMOND
#if defined(__clang__) && __clang_major__ >= 22
#pragma clang attribute push(                                                                                \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512fp16,avx10.2,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__clang__)
#pragma clang attribute push(                                                                                    \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512fp16,avx10.2-512,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512fp16", "avx10.2", "f16c", "fma", \
                   "bmi", "bmi2")
#endif

/** Runs @p loop_type_ for Diamond Rapids kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_diamond_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_DIAMOND

#if NUMKONG_TARGET_ALDER
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2,avxvnni"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2", "avxvnni")
#endif

/** Runs @p loop_type_ for Alder Lake kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_alder_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_ALDER

#if NUMKONG_TARGET_SIERRA
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2,avxvnni,avxvnniint8"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2", "avxvnni", "avxvnniint8")
#endif

/** Runs @p loop_type_ for Sierra Forest kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_sierra_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_SIERRA

#if NUMKONG_TARGET_SAPPHIRE
#if defined(__clang__)
#pragma clang attribute push(                                                                        \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512fp16,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512fp16", "f16c", "fma", "bmi", "bmi2")
#endif

/** Runs @p loop_type_ for Sapphire Rapids kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_sapphire_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_SAPPHIRE

#if NUMKONG_TARGET_NEON
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8-a+simd"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8-a+simd")
#endif

/** Runs @p loop_type_ for NEON kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_neon_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONBFDOT
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+bf16"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+bf16")
#endif

/** Runs @p loop_type_ for NEON BFDOT kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_neonbfdot_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_NEONBFDOT

#if NUMKONG_TARGET_NEONSDOT
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+dotprod"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+dotprod")
#endif

/** Runs @p loop_type_ for NEON SDOT kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_neonsdot_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_NEONSDOT

#if NUMKONG_TARGET_NEONFHM
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+fp16+fp16fml"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+fp16+fp16fml")
#endif

/** Runs @p loop_type_ for NEON FHM kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_neonfhm_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_NEONFP8
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8-a+simd+fp8dot4"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8-a+simd+fp8dot4")
#endif

/** Runs @p loop_type_ for NEON FP8 kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_neonfp8_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_NEONFP8

#if NUMKONG_TARGET_V128
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("simd128"))), apply_to = function)
#endif

/** Runs @p loop_type_ for SIMD128 kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_v128_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#endif
#endif // NUMKONG_TARGET_V128

#if NUMKONG_TARGET_V128RELAXED
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#endif

/** Runs @p loop_type_ for Relaxed SIMD kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_v128relaxed_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#endif
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_POWERVSX
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("power9-vector"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("power9-vector")
#endif

/** Runs @p loop_type_ for POWER VSX kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_powervsx_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_POWERVSX

#if NUMKONG_TARGET_RVV
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#endif

/** Runs @p loop_type_ for RVV kits, under their target so their kernels inline. */
template <typename loop_type_, a_quads_kit kit_, typename... arguments_types_>
    requires(kit_::capability_k == nk_cap_rvv_k)
auto invoke_under_target_(arguments_types_&&... arguments) noexcept {
    return loop_type_::template invoke<kit_>(std::forward<arguments_types_>(arguments)...);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_RVV

#pragma endregion Targeted Entries

/** Per-lane @c 1 - dot of four native dots, each through @ref inner_product_distance. */
template <a_quads_kit kit_>
[[gnu::always_inline]] inline quad<f32_t> inner_product_distance_(typename kit_::finalized_vec_t const& dots) noexcept {
    using raw_t = typename kit_::scalar_t::dot_output_t::raw_t;
    static_assert(sizeof(dots) == sizeof(quad<raw_t>), "Every dense kit finalizes four 32-bit dots");
    quad<raw_t> const lanes = std::bit_cast<quad<raw_t>>(dots);
    return {inner_product_distance(lanes[0]), inner_product_distance(lanes[1]), inner_product_distance(lanes[2]),
            inner_product_distance(lanes[3])};
}

/**
 *  @brief The metric's epilogue over one finalize: four @p dots, the query's squared norm and the
 *      candidates' @p sumsqs become four distances under the runtime @p kernel.
 *
 *  The one place the metric reaches, so one kit serves them all; a walk takes the same branch every
 *  quad. Each through writes its own lane type, Hamming @c u32 and the rest @c f32, and the dot
 *  takes its four lanes straight from the dots.
 */
template <a_quads_kit kit_>
[[gnu::always_inline]] inline quad<f32_t> convert_to_distances(nk_kernel_kind_t kernel,
                                                               typename kit_::finalized_vec_t const& dots,
                                                               typename kit_::scalar_t::squared_norm_t query_sumsq,
                                                               typename kit_::finalized_vec_t const& sumsqs) noexcept {
    alignas(16) typename kit_::finalized_vec_t distances;
    if constexpr (a_bits_kit<kit_>) switch (kernel) {
        case nk_kernel_hamming_k:
            kit_::hamming_from_dot(&dots, query_sumsq, &sumsqs, &distances);
            return distances_of_<nk_u32_t>(distances);
        case nk_kernel_jaccard_k:
            kit_::jaccard_from_dot(&dots, query_sumsq, &sumsqs, &distances);
            return distances_of_<nk_f32_t>(distances);
        default: break;
        }
    else switch (kernel) {
        case nk_kernel_angular_k:
            kit_::angular_from_dot(&dots, query_sumsq, &sumsqs, &distances);
            return distances_of_<nk_f32_t>(distances);
        case nk_kernel_euclidean_k:
            kit_::euclidean_from_dot(&dots, query_sumsq, &sumsqs, &distances);
            return distances_of_<nk_f32_t>(distances);
        default: break;
        }
    return inner_product_distance_<kit_>(dots);
}

/**
 *  @brief The only place the load, update, finalize, through, prefetch, demote choreography lives.
 *
 *  Lane fan-out is a loop over the compile-time @p fan_out_, so one body serves both @b 1-to-1 and
 *  @b 1-to-4. NumKong's finalize reads all four accumulators, so all four start initialized.
 */
template <std::size_t fan_out_, a_quads_kit kit_, typename prefetcher_type_>
[[gnu::always_inline]] inline scores_result<typename kit_::scalar_t::dot_output_t, fan_out_> invoke_scores_( //
    nk_kernel_kind_t kernel,                                                                                 //
    nk::vector_view<typename kit_::scalar_t> query,                                                          //
    vector_norms<typename kit_::scalar_t> query_norms,                                                       //
    std::array<nk::vector_view<typename kit_::scalar_t>, fan_out_> candidates,                               //
    std::array<vector_norms<typename kit_::scalar_t>, fan_out_> candidates_norms,                            //
    [[maybe_unused]] std::array<nk::vector_view<typename kit_::scalar_t>, fan_out_> next_candidates,         //
    [[maybe_unused]] prefetcher_type_ const& prefetcher) noexcept {

    static_assert(fan_out_ == 1 || fan_out_ == quad_lanes_k,
                  "The finalizer scores one candidate or a full quad of lanes, nothing in between");
    using scalar_t = typename kit_::scalar_t;
    using accumulator_t = typename kit_::accumulator_t;
    using step_vec_t = typename kit_::step_vec_t;
    using dot_output_t = typename scalar_t::dot_output_t;
    constexpr std::size_t dims_per_value = nk::dimensions_per_value<scalar_t>();

    // Always allocate & initialize all 4 state slots. The 4-way shape of NumKong's
    // `reduce_accumulators` is the deliberate ABI - one batch primitive per kernel, no
    // scalar variants - and its caller contract is that every slot it reads is initialized,
    // even when the 1-to-1 instantiation only extracts lane 0. Three zero-stores buy a
    // well-defined finalize on every path.
    alignas(64) accumulator_t accumulators[quad_lanes_k];
    for (accumulator_t& accumulator : accumulators) kit_::init_accumulator(&accumulator);

    std::size_t const total_dimensions = query.size();
    std::size_t const tail_dimensions = total_dimensions % kit_::step_dimensions;
    std::size_t passed_dimensions = 0;

    alignas(64) step_vec_t query_step_vec, candidate_step_vec;
    for (; passed_dimensions + kit_::step_dimensions <= total_dimensions; passed_dimensions += kit_::step_dimensions) {
        if constexpr (nk::a_block_scaled_dtype<scalar_t>)
            kit_::load_step(query.cref(passed_dimensions), &query_step_vec);
        else kit_::load_step(query.raw_values_data() + passed_dimensions / dims_per_value, &query_step_vec);
        for (std::size_t lane = 0; lane != fan_out_; ++lane) {
            if constexpr (nk::a_block_scaled_dtype<scalar_t>)
                kit_::load_step(candidates[lane].cref(passed_dimensions), &candidate_step_vec);
            else
                kit_::load_step(candidates[lane].raw_values_data() + passed_dimensions / dims_per_value,
                                &candidate_step_vec);
            kit_::update_accumulator(&accumulators[lane], query_step_vec, candidate_step_vec, passed_dimensions,
                                     kit_::step_dimensions);
        }

        // One prefetch per line of the next quad, at the depth this quad has reached.
        if constexpr (prefetcher_type_::prefetches_k) {
            std::size_t const value_offset = passed_dimensions / dims_per_value;
            bool const line_starts = value_offset * sizeof(scalar_t) % default_alignment_k == 0;
            for (std::size_t lane = 0; line_starts && lane != fan_out_; ++lane)
                prefetcher.prefetch(next_candidates[lane].data() + value_offset, default_alignment_k);
        }
    }

    if (tail_dimensions) {
        if constexpr (nk::a_block_scaled_dtype<scalar_t>)
            kit_::load_tail(query.cref(passed_dimensions), &query_step_vec, tail_dimensions);
        else
            kit_::load_tail(query.raw_values_data() + passed_dimensions / dims_per_value, &query_step_vec,
                            tail_dimensions);
        for (std::size_t lane = 0; lane != fan_out_; ++lane) {
            if constexpr (nk::a_block_scaled_dtype<scalar_t>)
                kit_::load_tail(candidates[lane].cref(passed_dimensions), &candidate_step_vec, tail_dimensions);
            else
                kit_::load_tail(candidates[lane].raw_values_data() + passed_dimensions / dims_per_value,
                                &candidate_step_vec, tail_dimensions);
            kit_::update_accumulator(&accumulators[lane], query_step_vec, candidate_step_vec, passed_dimensions,
                                     tail_dimensions);
        }
    }

    // u8/i8 finalize takes 8 args (DPBUSD bias correction); float-path takes 6.
    using finalized_vec_t = typename kit_::finalized_vec_t;
    alignas(64) finalized_vec_t dot_products_vec;
    if constexpr (quads_compensated<kit_>) {
        quad<typename dot_output_t::raw_t> sums {};
        for (std::size_t lane = 0; lane != fan_out_; ++lane) sums[lane] = candidates_norms[lane].sum;
        finalized_vec_t const candidate_sums = std::bit_cast<finalized_vec_t>(sums);
        kit_::reduce_accumulators(&accumulators[0], &accumulators[1], &accumulators[2], &accumulators[3],
                                  total_dimensions, query_norms.sum, &candidate_sums, &dot_products_vec);
    }
    else {
        kit_::reduce_accumulators(&accumulators[0], &accumulators[1], &accumulators[2], &accumulators[3],
                                  total_dimensions, &dot_products_vec);
    }

    // Now infer the metric's distance from the inner product, in vec form.
    quad<typename scalar_t::squared_norm_t::raw_t> sumsqs {};
    for (std::size_t lane = 0; lane != fan_out_; ++lane) sumsqs[lane] = candidates_norms[lane].sumsq;
    quad<f32_t> const distances_array = convert_to_distances<kit_>(kernel, dot_products_vec, query_norms.sumsq,
                                                                   std::bit_cast<finalized_vec_t>(sumsqs));
    quad<dot_output_t> const dots_array = std::bit_cast<quad<dot_output_t>>(dot_products_vec);
    scores_result<dot_output_t, fan_out_> scores;
    for (std::size_t lane = 0; lane != fan_out_; ++lane) {
        scores.dots[lane] = dots_array[lane];
        scores.distances[lane] = distances_array[lane];
    }
    return scores;
}

/** The scores loop as a type, so @c invoke_under_target_ can run it under a kit's target. */
template <std::size_t fan_out_>
struct scores_loop_ {
    template <a_quads_kit kit_, typename... arguments_types_>
    [[gnu::always_inline]] static auto invoke(arguments_types_&&... arguments) noexcept {
        return invoke_scores_<fan_out_, kit_>(std::forward<arguments_types_>(arguments)...);
    }
};

/** Compute @c (sum,sumsq) of @p vec via the kit's @c compute_norms - one source of truth, the
 *  kit. */
template <a_quads_kit kit_>
[[gnu::always_inline]] inline vector_norms<typename kit_::scalar_t> norms(
    nk::vector_view<typename kit_::scalar_t> vec) noexcept {
    using scalar_t = typename kit_::scalar_t;
    using dot_output_t = typename scalar_t::dot_output_t;
    // NumKong's moments count dimensions and write its raw types; a block-scaled row passes as its
    // reference, strided by one block's code bytes.
    typename scalar_t::reduce_moments_sum_t sum;
    typename scalar_t::reduce_moments_sumsq_t sumsq;
    [[maybe_unused]] nk_status_t status;
    if constexpr (nk::a_block_scaled_dtype<scalar_t>) {
        typename scalar_t::cref_t const row = vec.cref();
        status = kit_::compute_norms(&row, vec.size(), nk_block_scaled_format_of_dtype(scalar_t::dtype()).block_bytes,
                                     &sum.raw_, &sumsq.raw_, nullptr);
    }
    else
        status = kit_::compute_norms(vec.raw_values_data(), vec.size(), sizeof(scalar_t), &sum.raw_, &sumsq.raw_,
                                     nullptr);
    assert(status == nk_success_k && "A CPU tier reduces any vector, given no stream");
    return {static_cast<dot_output_t>(sum), static_cast<typename scalar_t::squared_norm_t>(sumsq)};
}

/**
 *  @brief 1-to-1 distance from @c query to @c candidate under @p kernel.
 *
 *  Free function template - the quads kit passed explicitly, the metric at runtime.
 */
template <a_quads_kit kit_>
inline f32_t distance(                                  //
    nk_kernel_kind_t kernel,                            //
    nk::vector_view<typename kit_::scalar_t> query,     //
    vector_norms<typename kit_::scalar_t> query_norms,  //
    nk::vector_view<typename kit_::scalar_t> candidate, //
    vector_norms<typename kit_::scalar_t> candidate_norms) noexcept {
    using vector_view_t = nk::vector_view<typename kit_::scalar_t>;
    return invoke_under_target_<scores_loop_<1>, kit_>( //
               kernel, query, query_norms, std::array<vector_view_t, 1> {candidate}, std::array {candidate_norms},
               std::array<vector_view_t, 1> {candidate}, object_prefetcher<dummy_cache_hints_t> {})
        .distances[0];
}

/** 1-to-4 distances from @c query to four @c candidates under @p kernel. */
template <a_quads_kit kit_>
inline quad<f32_t> distances(                                  //
    nk_kernel_kind_t kernel,                                   //
    nk::vector_view<typename kit_::scalar_t> query,            //
    vector_norms<typename kit_::scalar_t> query_norms,         //
    quad<nk::vector_view<typename kit_::scalar_t>> candidates, //
    quad<vector_norms<typename kit_::scalar_t>> candidates_norms) noexcept {
    return invoke_under_target_<scores_loop_<quad_lanes_k>, kit_>(kernel, query, query_norms, candidates,
                                                                  candidates_norms, candidates,
                                                                  object_prefetcher<dummy_cache_hints_t> {})
        .distances;
}

/** 1-to-4 native dots and the distances derived from them, from one finalize, under @p kernel. */
template <a_quads_kit kit_>
inline scores_result<typename kit_::scalar_t::dot_output_t> scores( //
    nk_kernel_kind_t kernel,                                        //
    nk::vector_view<typename kit_::scalar_t> query,                 //
    vector_norms<typename kit_::scalar_t> query_norms,              //
    quad<nk::vector_view<typename kit_::scalar_t>> candidates,      //
    quad<vector_norms<typename kit_::scalar_t>> candidates_norms) noexcept {
    return invoke_under_target_<scores_loop_<quad_lanes_k>, kit_>(kernel, query, query_norms, candidates,
                                                                  candidates_norms, candidates,
                                                                  object_prefetcher<dummy_cache_hints_t> {});
}

/** As @c scores, while streaming @p next_candidates toward L2 one line per line scored, so the walk's next quad
 *  arrives as this one finishes. */
template <a_quads_kit kit_, typename prefetcher_type_>
inline scores_result<typename kit_::scalar_t::dot_output_t> scores( //
    nk_kernel_kind_t kernel,                                        //
    nk::vector_view<typename kit_::scalar_t> query,                 //
    vector_norms<typename kit_::scalar_t> query_norms,              //
    quad<nk::vector_view<typename kit_::scalar_t>> candidates,      //
    quad<vector_norms<typename kit_::scalar_t>> candidates_norms,   //
    quad<nk::vector_view<typename kit_::scalar_t>> next_candidates, //
    prefetcher_type_ const& prefetcher) noexcept {
    return invoke_under_target_<scores_loop_<quad_lanes_k>, kit_>(kernel, query, query_norms, candidates,
                                                                  candidates_norms, next_candidates, prefetcher);
}

/**
 *  @brief Scores a @p step of stored rows against a block of @p queries resident in cache into
 *      @p step_distances, @b [rows,queries], each row in the query's seat against four queries a
 *      call, as @c fold_quads seats them.
 *
 *  Run by @c invoke_under_target_ under the kit's target, so one body per kit serves every
 *  residency and sink. Every metric is symmetric, so a row in the query's seat scores as a walk
 *  scores it. Empty @p row_norms stand for rows that keep none, which only an unbiased dot reads.
 */
struct score_step_loop_t {
    template <a_quads_kit kit_>
    [[gnu::always_inline]] static void invoke(nk_kernel_kind_t kernel, nk::matrix_view<typename kit_::scalar_t> step,
                                              std::span<vector_norms<typename kit_::scalar_t> const> row_norms,
                                              nk::matrix_view<typename kit_::scalar_t> queries,
                                              std::span<vector_norms<typename kit_::scalar_t> const> query_norms,
                                              nk::matrix_span<f32_t> step_distances) noexcept {
        using vector_view_t = nk::vector_view<typename kit_::scalar_t>;
        using norms_t = vector_norms<typename kit_::scalar_t>;
        std::size_t const rows = step.extent(0), columns = queries.extent(0);
        for (std::size_t row = 0; row != rows; ++row) {
            vector_view_t const row_vector = step.row(row).as_vector();
            norms_t const own_norms = row_norms.empty() ? norms_t {} : row_norms[row];
            f32_t* const distances = &step_distances[row, 0];
            for (std::size_t first = 0; first < columns; first += quad_lanes_k) {
                std::size_t const lanes = min_of(quad_lanes_k, columns - first);
                quad<vector_view_t> lane_queries;
                quad<norms_t> lane_norms;
                for (std::size_t lane = 0; lane != quad_lanes_k; ++lane) {
                    std::size_t const source = first + min_of(lane, lanes - 1);
                    lane_queries[lane] = queries.row(source).as_vector();
                    lane_norms[lane] = query_norms[source];
                }
                quad<f32_t> const lane_distances = invoke_scores_<quad_lanes_k, kit_>(
                                                       kernel, row_vector, own_norms, lane_queries, lane_norms,
                                                       lane_queries, object_prefetcher<dummy_cache_hints_t> {})
                                                       .distances;
                std::memcpy(distances + first, lane_distances.data(), lanes * sizeof(f32_t));
            }
        }
    }
};

/** The walks' default rescoring: none, so every node keeps the score the kit gave it. */
struct dummy_rescoring_t {
    template <typename ids_type_, typename keys_type_, typename norms_type_, typename scores_type_>
    static void operator()(ids_type_ const&, keys_type_ const&, norms_type_ const&, scores_type_&,
                           std::size_t) noexcept {}
};

/** The empty tiles kit: NumKong packs no dots for the scalar on the platform, so every scan stays
 *  on the 4-way kits. */
struct no_tiles_kit_t {
    inline static constexpr nk_capability_t capability_k = nk_cap_serial_k;
};

#if NUMKONG_TARGET_SAPPHIREAMX

/** bf16 tiles kit - Intel AMX-BF16 & AMX-INT8. */
struct bf16_sapphireamx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sapphireamx_k;
    using scalar_t = nk::bf16_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_sapphireamx;
    static constexpr auto pack = nk_dots_pack_bf16_sapphireamx;
    static constexpr auto dots_packed = nk_dots_packed_bf16_sapphireamx;
};

/** e5m2 tiles kit - Intel AMX-BF16 & AMX-INT8. */
struct e5m2_sapphireamx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sapphireamx_k;
    using scalar_t = nk::e5m2_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e5m2_sapphireamx;
    static constexpr auto pack = nk_dots_pack_e5m2_sapphireamx;
    static constexpr auto dots_packed = nk_dots_packed_e5m2_sapphireamx;
};

/** e4m3 tiles kit - Intel AMX-BF16 & AMX-INT8. */
struct e4m3_sapphireamx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sapphireamx_k;
    using scalar_t = nk::e4m3_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_sapphireamx;
    static constexpr auto pack = nk_dots_pack_e4m3_sapphireamx;
    static constexpr auto dots_packed = nk_dots_packed_e4m3_sapphireamx;
};

/** e3m2 tiles kit - Intel AMX-BF16 & AMX-INT8. */
struct e3m2_sapphireamx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sapphireamx_k;
    using scalar_t = nk::e3m2_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e3m2_sapphireamx;
    static constexpr auto pack = nk_dots_pack_e3m2_sapphireamx;
    static constexpr auto dots_packed = nk_dots_packed_e3m2_sapphireamx;
};

/** e2m3 tiles kit - Intel AMX-BF16 & AMX-INT8. */
struct e2m3_sapphireamx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sapphireamx_k;
    using scalar_t = nk::e2m3_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e2m3_sapphireamx;
    static constexpr auto pack = nk_dots_pack_e2m3_sapphireamx;
    static constexpr auto dots_packed = nk_dots_packed_e2m3_sapphireamx;
};

/** nvfp4 tiles kit - Intel AMX-BF16 & AMX-INT8. */
struct nvfp4_sapphireamx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sapphireamx_k;
    using scalar_t = nk::nvfp4_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_nvfp4_sapphireamx;
    static constexpr auto pack = nk_dots_pack_nvfp4_sapphireamx;
    static constexpr auto dots_packed = nk_dots_packed_nvfp4_sapphireamx;
};

/** i8 tiles kit - Intel AMX-BF16 & AMX-INT8. */
struct i8_sapphireamx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sapphireamx_k;
    using scalar_t = nk::i8_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i8_sapphireamx;
    static constexpr auto pack = nk_dots_pack_i8_sapphireamx;
    static constexpr auto dots_packed = nk_dots_packed_i8_sapphireamx;
};

/** u8 tiles kit - Intel AMX-BF16 & AMX-INT8. */
struct u8_sapphireamx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sapphireamx_k;
    using scalar_t = nk::u8_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u8_sapphireamx;
    static constexpr auto pack = nk_dots_pack_u8_sapphireamx;
    static constexpr auto dots_packed = nk_dots_packed_u8_sapphireamx;
};

#else
using bf16_sapphireamx_tiles_kit_t = uncompiled_kit_t;
using e5m2_sapphireamx_tiles_kit_t = uncompiled_kit_t;
using e4m3_sapphireamx_tiles_kit_t = uncompiled_kit_t;
using e3m2_sapphireamx_tiles_kit_t = uncompiled_kit_t;
using e2m3_sapphireamx_tiles_kit_t = uncompiled_kit_t;
using nvfp4_sapphireamx_tiles_kit_t = uncompiled_kit_t;
using i8_sapphireamx_tiles_kit_t = uncompiled_kit_t;
using u8_sapphireamx_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SAPPHIREAMX

#if NUMKONG_TARGET_GRANITEAMX

/** f16 tiles kit - Intel AMX-FP16. */
struct f16_graniteamx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_graniteamx_k;
    using scalar_t = nk::f16_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_f16_graniteamx;
    static constexpr auto pack = nk_dots_pack_f16_graniteamx;
    static constexpr auto dots_packed = nk_dots_packed_f16_graniteamx;
};

/** e5m2 tiles kit - Intel AMX-FP16. */
struct e5m2_graniteamx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_graniteamx_k;
    using scalar_t = nk::e5m2_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e5m2_graniteamx;
    static constexpr auto pack = nk_dots_pack_e5m2_graniteamx;
    static constexpr auto dots_packed = nk_dots_packed_e5m2_graniteamx;
};

#else
using f16_graniteamx_tiles_kit_t = uncompiled_kit_t;
using e5m2_graniteamx_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_GRANITEAMX

#if NUMKONG_TARGET_SME

/** bf16 tiles kit - Arm SME. */
struct bf16_sme_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sme_k;
    using scalar_t = nk::bf16_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_sme;
    static constexpr auto pack = nk_dots_pack_bf16_sme;
    static constexpr auto dots_packed = nk_dots_packed_bf16_sme;
};

/** f16 tiles kit - Arm SME. */
struct f16_sme_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sme_k;
    using scalar_t = nk::f16_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_f16_sme;
    static constexpr auto pack = nk_dots_pack_f16_sme;
    static constexpr auto dots_packed = nk_dots_packed_f16_sme;
};

/** e5m2 tiles kit - Arm SME. */
struct e5m2_sme_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sme_k;
    using scalar_t = nk::e5m2_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e5m2_sme;
    static constexpr auto pack = nk_dots_pack_e5m2_sme;
    static constexpr auto dots_packed = nk_dots_packed_e5m2_sme;
};

/** e4m3 tiles kit - Arm SME. */
struct e4m3_sme_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sme_k;
    using scalar_t = nk::e4m3_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_sme;
    static constexpr auto pack = nk_dots_pack_e4m3_sme;
    static constexpr auto dots_packed = nk_dots_packed_e4m3_sme;
};

/** e3m2 tiles kit - Arm SME. */
struct e3m2_sme_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sme_k;
    using scalar_t = nk::e3m2_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e3m2_sme;
    static constexpr auto pack = nk_dots_pack_e3m2_sme;
    static constexpr auto dots_packed = nk_dots_packed_e3m2_sme;
};

/** e2m3 tiles kit - Arm SME. */
struct e2m3_sme_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sme_k;
    using scalar_t = nk::e2m3_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e2m3_sme;
    static constexpr auto pack = nk_dots_pack_e2m3_sme;
    static constexpr auto dots_packed = nk_dots_packed_e2m3_sme;
};

/** nvfp4 tiles kit - Arm SME. */
struct nvfp4_sme_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sme_k;
    using scalar_t = nk::nvfp4_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_nvfp4_sme;
    static constexpr auto pack = nk_dots_pack_nvfp4_sme;
    static constexpr auto dots_packed = nk_dots_packed_nvfp4_sme;
};

/** i8 tiles kit - Arm SME. */
struct i8_sme_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sme_k;
    using scalar_t = nk::i8_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i8_sme;
    static constexpr auto pack = nk_dots_pack_i8_sme;
    static constexpr auto dots_packed = nk_dots_packed_i8_sme;
};

/** i4x2 tiles kit - Arm SME. */
struct i4x2_sme_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sme_k;
    using scalar_t = nk::i4x2_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i4_sme;
    static constexpr auto pack = nk_dots_pack_i4_sme;
    static constexpr auto dots_packed = nk_dots_packed_i4_sme;
};

/** u8 tiles kit - Arm SME. */
struct u8_sme_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sme_k;
    using scalar_t = nk::u8_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u8_sme;
    static constexpr auto pack = nk_dots_pack_u8_sme;
    static constexpr auto dots_packed = nk_dots_packed_u8_sme;
};

/** u4x2 tiles kit - Arm SME. */
struct u4x2_sme_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sme_k;
    using scalar_t = nk::u4x2_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u4_sme;
    static constexpr auto pack = nk_dots_pack_u4_sme;
    static constexpr auto dots_packed = nk_dots_packed_u4_sme;
};

#else
using bf16_sme_tiles_kit_t = uncompiled_kit_t;
using f16_sme_tiles_kit_t = uncompiled_kit_t;
using e5m2_sme_tiles_kit_t = uncompiled_kit_t;
using e4m3_sme_tiles_kit_t = uncompiled_kit_t;
using e3m2_sme_tiles_kit_t = uncompiled_kit_t;
using e2m3_sme_tiles_kit_t = uncompiled_kit_t;
using nvfp4_sme_tiles_kit_t = uncompiled_kit_t;
using i8_sme_tiles_kit_t = uncompiled_kit_t;
using i4x2_sme_tiles_kit_t = uncompiled_kit_t;
using u8_sme_tiles_kit_t = uncompiled_kit_t;
using u4x2_sme_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SME

#if NUMKONG_TARGET_SMEBI32

/** u1x8 tiles kit - Arm SME binary outer products. */
struct u1x8_smebi32_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_smebi32_k;
    using scalar_t = nk::u1x8_t;
    static constexpr std::size_t tile_columns_k = 16;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u1_smebi32;
    static constexpr auto pack = nk_dots_pack_u1_smebi32;
    static constexpr auto dots_packed = nk_dots_packed_u1_smebi32;
};

#else
using u1x8_smebi32_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SMEBI32

#if NUMKONG_TARGET_POWERMMA

/** bf16 tiles kit - IBM POWER MMA. */
struct bf16_powermma_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powermma_k;
    using scalar_t = nk::bf16_t;
    static constexpr std::size_t tile_columns_k = 8;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_powermma;
    static constexpr auto pack = nk_dots_pack_bf16_powermma;
    static constexpr auto dots_packed = nk_dots_packed_bf16_powermma;
};

/** f16 tiles kit - IBM POWER MMA. */
struct f16_powermma_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powermma_k;
    using scalar_t = nk::f16_t;
    static constexpr std::size_t tile_columns_k = 8;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_f16_powermma;
    static constexpr auto pack = nk_dots_pack_f16_powermma;
    static constexpr auto dots_packed = nk_dots_packed_f16_powermma;
};

/** e5m2 tiles kit - IBM POWER MMA. */
struct e5m2_powermma_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powermma_k;
    using scalar_t = nk::e5m2_t;
    static constexpr std::size_t tile_columns_k = 8;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e5m2_powermma;
    static constexpr auto pack = nk_dots_pack_e5m2_powermma;
    static constexpr auto dots_packed = nk_dots_packed_e5m2_powermma;
};

/** e4m3 tiles kit - IBM POWER MMA. */
struct e4m3_powermma_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powermma_k;
    using scalar_t = nk::e4m3_t;
    static constexpr std::size_t tile_columns_k = 8;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_powermma;
    static constexpr auto pack = nk_dots_pack_e4m3_powermma;
    static constexpr auto dots_packed = nk_dots_packed_e4m3_powermma;
};

/** e3m2 tiles kit - IBM POWER MMA. */
struct e3m2_powermma_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powermma_k;
    using scalar_t = nk::e3m2_t;
    static constexpr std::size_t tile_columns_k = 8;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e3m2_powermma;
    static constexpr auto pack = nk_dots_pack_e3m2_powermma;
    static constexpr auto dots_packed = nk_dots_packed_e3m2_powermma;
};

/** e2m3 tiles kit - IBM POWER MMA. */
struct e2m3_powermma_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powermma_k;
    using scalar_t = nk::e2m3_t;
    static constexpr std::size_t tile_columns_k = 8;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e2m3_powermma;
    static constexpr auto pack = nk_dots_pack_e2m3_powermma;
    static constexpr auto dots_packed = nk_dots_packed_e2m3_powermma;
};

/** i8 tiles kit - IBM POWER MMA. */
struct i8_powermma_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powermma_k;
    using scalar_t = nk::i8_t;
    static constexpr std::size_t tile_columns_k = 8;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i8_powermma;
    static constexpr auto pack = nk_dots_pack_i8_powermma;
    static constexpr auto dots_packed = nk_dots_packed_i8_powermma;
};

/** u8 tiles kit - IBM POWER MMA. */
struct u8_powermma_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powermma_k;
    using scalar_t = nk::u8_t;
    static constexpr std::size_t tile_columns_k = 8;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u8_powermma;
    static constexpr auto pack = nk_dots_pack_u8_powermma;
    static constexpr auto dots_packed = nk_dots_packed_u8_powermma;
};

#else
using bf16_powermma_tiles_kit_t = uncompiled_kit_t;
using f16_powermma_tiles_kit_t = uncompiled_kit_t;
using e5m2_powermma_tiles_kit_t = uncompiled_kit_t;
using e4m3_powermma_tiles_kit_t = uncompiled_kit_t;
using e3m2_powermma_tiles_kit_t = uncompiled_kit_t;
using e2m3_powermma_tiles_kit_t = uncompiled_kit_t;
using i8_powermma_tiles_kit_t = uncompiled_kit_t;
using u8_powermma_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_POWERMMA

#if NUMKONG_TARGET_LOONGSONASX

/** bf16 tiles kit - LoongArch LASX. */
struct bf16_loongsonasx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_loongsonasx_k;
    using scalar_t = nk::bf16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_loongsonasx;
    static constexpr auto pack = nk_dots_pack_bf16_loongsonasx;
    static constexpr auto dots_packed = nk_dots_packed_bf16_loongsonasx;
};

/** f16 tiles kit - LoongArch LASX. */
struct f16_loongsonasx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_loongsonasx_k;
    using scalar_t = nk::f16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_f16_loongsonasx;
    static constexpr auto pack = nk_dots_pack_f16_loongsonasx;
    static constexpr auto dots_packed = nk_dots_packed_f16_loongsonasx;
};

/** e5m2 tiles kit - LoongArch LASX. */
struct e5m2_loongsonasx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_loongsonasx_k;
    using scalar_t = nk::e5m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e5m2_loongsonasx;
    static constexpr auto pack = nk_dots_pack_e5m2_loongsonasx;
    static constexpr auto dots_packed = nk_dots_packed_e5m2_loongsonasx;
};

/** e4m3 tiles kit - LoongArch LASX. */
struct e4m3_loongsonasx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_loongsonasx_k;
    using scalar_t = nk::e4m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_loongsonasx;
    static constexpr auto pack = nk_dots_pack_e4m3_loongsonasx;
    static constexpr auto dots_packed = nk_dots_packed_e4m3_loongsonasx;
};

/** e3m2 tiles kit - LoongArch LASX. */
struct e3m2_loongsonasx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_loongsonasx_k;
    using scalar_t = nk::e3m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e3m2_loongsonasx;
    static constexpr auto pack = nk_dots_pack_e3m2_loongsonasx;
    static constexpr auto dots_packed = nk_dots_packed_e3m2_loongsonasx;
};

/** e2m3 tiles kit - LoongArch LASX. */
struct e2m3_loongsonasx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_loongsonasx_k;
    using scalar_t = nk::e2m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e2m3_loongsonasx;
    static constexpr auto pack = nk_dots_pack_e2m3_loongsonasx;
    static constexpr auto dots_packed = nk_dots_packed_e2m3_loongsonasx;
};

/** i8 tiles kit - LoongArch LASX. */
struct i8_loongsonasx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_loongsonasx_k;
    using scalar_t = nk::i8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i8_loongsonasx;
    static constexpr auto pack = nk_dots_pack_i8_loongsonasx;
    static constexpr auto dots_packed = nk_dots_packed_i8_loongsonasx;
};

/** u8 tiles kit - LoongArch LASX. */
struct u8_loongsonasx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_loongsonasx_k;
    using scalar_t = nk::u8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u8_loongsonasx;
    static constexpr auto pack = nk_dots_pack_u8_loongsonasx;
    static constexpr auto dots_packed = nk_dots_packed_u8_loongsonasx;
};

/** u1x8 tiles kit - LoongArch LASX. */
struct u1x8_loongsonasx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_loongsonasx_k;
    using scalar_t = nk::u1x8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u1_loongsonasx;
    static constexpr auto pack = nk_dots_pack_u1_loongsonasx;
    static constexpr auto dots_packed = nk_dots_packed_u1_loongsonasx;
};

#else
using bf16_loongsonasx_tiles_kit_t = uncompiled_kit_t;
using f16_loongsonasx_tiles_kit_t = uncompiled_kit_t;
using e5m2_loongsonasx_tiles_kit_t = uncompiled_kit_t;
using e4m3_loongsonasx_tiles_kit_t = uncompiled_kit_t;
using e3m2_loongsonasx_tiles_kit_t = uncompiled_kit_t;
using e2m3_loongsonasx_tiles_kit_t = uncompiled_kit_t;
using i8_loongsonasx_tiles_kit_t = uncompiled_kit_t;
using u8_loongsonasx_tiles_kit_t = uncompiled_kit_t;
using u1x8_loongsonasx_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_LOONGSONASX

#if NUMKONG_TARGET_HASWELL

/** bf16 tiles kit - Intel Haswell AVX2. */
struct bf16_haswell_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::bf16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_haswell;
    static constexpr auto pack = nk_dots_pack_bf16_haswell;
    static constexpr auto dots_packed = nk_dots_packed_bf16_haswell;
};

/** f16 tiles kit - Intel Haswell AVX2. */
struct f16_haswell_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::f16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_f16_haswell;
    static constexpr auto pack = nk_dots_pack_f16_haswell;
    static constexpr auto dots_packed = nk_dots_packed_f16_haswell;
};

/** e5m2 tiles kit - Intel Haswell AVX2. */
struct e5m2_haswell_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::e5m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e5m2_haswell;
    static constexpr auto pack = nk_dots_pack_e5m2_haswell;
    static constexpr auto dots_packed = nk_dots_packed_e5m2_haswell;
};

/** e4m3 tiles kit - Intel Haswell AVX2. */
struct e4m3_haswell_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::e4m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_haswell;
    static constexpr auto pack = nk_dots_pack_e4m3_haswell;
    static constexpr auto dots_packed = nk_dots_packed_e4m3_haswell;
};

/** e3m2 tiles kit - Intel Haswell AVX2. */
struct e3m2_haswell_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::e3m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e3m2_haswell;
    static constexpr auto pack = nk_dots_pack_e3m2_haswell;
    static constexpr auto dots_packed = nk_dots_packed_e3m2_haswell;
};

/** e2m3 tiles kit - Intel Haswell AVX2. */
struct e2m3_haswell_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::e2m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e2m3_haswell;
    static constexpr auto pack = nk_dots_pack_e2m3_haswell;
    static constexpr auto dots_packed = nk_dots_packed_e2m3_haswell;
};

/** nvfp4 tiles kit - Intel Haswell AVX2. */
struct nvfp4_haswell_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::nvfp4_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_nvfp4_haswell;
    static constexpr auto pack = nk_dots_pack_nvfp4_haswell;
    static constexpr auto dots_packed = nk_dots_packed_nvfp4_haswell;
};

/** i8 tiles kit - Intel Haswell AVX2. */
struct i8_haswell_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::i8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i8_haswell;
    static constexpr auto pack = nk_dots_pack_i8_haswell;
    static constexpr auto dots_packed = nk_dots_packed_i8_haswell;
};

/** i4x2 tiles kit - Intel Haswell AVX2. */
struct i4x2_haswell_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::i4x2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i4_haswell;
    static constexpr auto pack = nk_dots_pack_i4_haswell;
    static constexpr auto dots_packed = nk_dots_packed_i4_haswell;
};

/** u8 tiles kit - Intel Haswell AVX2. */
struct u8_haswell_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::u8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u8_haswell;
    static constexpr auto pack = nk_dots_pack_u8_haswell;
    static constexpr auto dots_packed = nk_dots_packed_u8_haswell;
};

/** u4x2 tiles kit - Intel Haswell AVX2. */
struct u4x2_haswell_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::u4x2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u4_haswell;
    static constexpr auto pack = nk_dots_pack_u4_haswell;
    static constexpr auto dots_packed = nk_dots_packed_u4_haswell;
};

/** u1x8 tiles kit - Intel Haswell AVX2. */
struct u1x8_haswell_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_haswell_k;
    using scalar_t = nk::u1x8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u1_haswell;
    static constexpr auto pack = nk_dots_pack_u1_haswell;
    static constexpr auto dots_packed = nk_dots_packed_u1_haswell;
};

#else
using bf16_haswell_tiles_kit_t = uncompiled_kit_t;
using f16_haswell_tiles_kit_t = uncompiled_kit_t;
using e5m2_haswell_tiles_kit_t = uncompiled_kit_t;
using e4m3_haswell_tiles_kit_t = uncompiled_kit_t;
using e3m2_haswell_tiles_kit_t = uncompiled_kit_t;
using e2m3_haswell_tiles_kit_t = uncompiled_kit_t;
using nvfp4_haswell_tiles_kit_t = uncompiled_kit_t;
using i8_haswell_tiles_kit_t = uncompiled_kit_t;
using i4x2_haswell_tiles_kit_t = uncompiled_kit_t;
using u8_haswell_tiles_kit_t = uncompiled_kit_t;
using u4x2_haswell_tiles_kit_t = uncompiled_kit_t;
using u1x8_haswell_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE

/** bf16 tiles kit - Intel Skylake-X AVX-512. */
struct bf16_skylake_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::bf16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_skylake;
    static constexpr auto pack = nk_dots_pack_bf16_skylake;
    static constexpr auto dots_packed = nk_dots_packed_bf16_skylake;
};

/** f16 tiles kit - Intel Skylake-X AVX-512. */
struct f16_skylake_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::f16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_f16_skylake;
    static constexpr auto pack = nk_dots_pack_f16_skylake;
    static constexpr auto dots_packed = nk_dots_packed_f16_skylake;
};

/** e5m2 tiles kit - Intel Skylake-X AVX-512. */
struct e5m2_skylake_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::e5m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e5m2_skylake;
    static constexpr auto pack = nk_dots_pack_e5m2_skylake;
    static constexpr auto dots_packed = nk_dots_packed_e5m2_skylake;
};

/** e4m3 tiles kit - Intel Skylake-X AVX-512. */
struct e4m3_skylake_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::e4m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_skylake;
    static constexpr auto pack = nk_dots_pack_e4m3_skylake;
    static constexpr auto dots_packed = nk_dots_packed_e4m3_skylake;
};

/** e3m2 tiles kit - Intel Skylake-X AVX-512. */
struct e3m2_skylake_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::e3m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e3m2_skylake;
    static constexpr auto pack = nk_dots_pack_e3m2_skylake;
    static constexpr auto dots_packed = nk_dots_packed_e3m2_skylake;
};

/** e2m3 tiles kit - Intel Skylake-X AVX-512. */
struct e2m3_skylake_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::e2m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e2m3_skylake;
    static constexpr auto pack = nk_dots_pack_e2m3_skylake;
    static constexpr auto dots_packed = nk_dots_packed_e2m3_skylake;
};

/** nvfp4 tiles kit - Intel Skylake-X AVX-512. */
struct nvfp4_skylake_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_skylake_k;
    using scalar_t = nk::nvfp4_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_nvfp4_skylake;
    static constexpr auto pack = nk_dots_pack_nvfp4_skylake;
    static constexpr auto dots_packed = nk_dots_packed_nvfp4_skylake;
};

#else
using bf16_skylake_tiles_kit_t = uncompiled_kit_t;
using f16_skylake_tiles_kit_t = uncompiled_kit_t;
using e5m2_skylake_tiles_kit_t = uncompiled_kit_t;
using e4m3_skylake_tiles_kit_t = uncompiled_kit_t;
using e3m2_skylake_tiles_kit_t = uncompiled_kit_t;
using e2m3_skylake_tiles_kit_t = uncompiled_kit_t;
using nvfp4_skylake_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_ICELAKE

/** e2m3 tiles kit - Intel Ice Lake AVX-512 VNNI. */
struct e2m3_icelake_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_icelake_k;
    using scalar_t = nk::e2m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e2m3_icelake;
    static constexpr auto pack = nk_dots_pack_e2m3_icelake;
    static constexpr auto dots_packed = nk_dots_packed_e2m3_icelake;
};

/** nvfp4 tiles kit - Intel Ice Lake AVX-512 VNNI. */
struct nvfp4_icelake_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_icelake_k;
    using scalar_t = nk::nvfp4_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_nvfp4_icelake;
    static constexpr auto pack = nk_dots_pack_nvfp4_icelake;
    static constexpr auto dots_packed = nk_dots_packed_nvfp4_icelake;
};

/** i8 tiles kit - Intel Ice Lake AVX-512 VNNI. */
struct i8_icelake_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_icelake_k;
    using scalar_t = nk::i8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i8_icelake;
    static constexpr auto pack = nk_dots_pack_i8_icelake;
    static constexpr auto dots_packed = nk_dots_packed_i8_icelake;
};

/** i4x2 tiles kit - Intel Ice Lake AVX-512 VNNI. */
struct i4x2_icelake_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_icelake_k;
    using scalar_t = nk::i4x2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i4_icelake;
    static constexpr auto pack = nk_dots_pack_i4_icelake;
    static constexpr auto dots_packed = nk_dots_packed_i4_icelake;
};

/** u8 tiles kit - Intel Ice Lake AVX-512 VNNI. */
struct u8_icelake_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_icelake_k;
    using scalar_t = nk::u8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u8_icelake;
    static constexpr auto pack = nk_dots_pack_u8_icelake;
    static constexpr auto dots_packed = nk_dots_packed_u8_icelake;
};

/** u4x2 tiles kit - Intel Ice Lake AVX-512 VNNI. */
struct u4x2_icelake_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_icelake_k;
    using scalar_t = nk::u4x2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u4_icelake;
    static constexpr auto pack = nk_dots_pack_u4_icelake;
    static constexpr auto dots_packed = nk_dots_packed_u4_icelake;
};

/** u1x8 tiles kit - Intel Ice Lake AVX-512 VNNI. */
struct u1x8_icelake_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_icelake_k;
    using scalar_t = nk::u1x8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u1_icelake;
    static constexpr auto pack = nk_dots_pack_u1_icelake;
    static constexpr auto dots_packed = nk_dots_packed_u1_icelake;
};

#else
using e2m3_icelake_tiles_kit_t = uncompiled_kit_t;
using nvfp4_icelake_tiles_kit_t = uncompiled_kit_t;
using i8_icelake_tiles_kit_t = uncompiled_kit_t;
using i4x2_icelake_tiles_kit_t = uncompiled_kit_t;
using u8_icelake_tiles_kit_t = uncompiled_kit_t;
using u4x2_icelake_tiles_kit_t = uncompiled_kit_t;
using u1x8_icelake_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_GENOA

/** bf16 tiles kit - AMD Genoa AVX-512 BF16. */
struct bf16_genoa_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_genoa_k;
    using scalar_t = nk::bf16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_genoa;
    static constexpr auto pack = nk_dots_pack_bf16_genoa;
    static constexpr auto dots_packed = nk_dots_packed_bf16_genoa;
};

/** e5m2 tiles kit - AMD Genoa AVX-512 BF16. */
struct e5m2_genoa_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_genoa_k;
    using scalar_t = nk::e5m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e5m2_genoa;
    static constexpr auto pack = nk_dots_pack_e5m2_genoa;
    static constexpr auto dots_packed = nk_dots_packed_e5m2_genoa;
};

/** e4m3 tiles kit - AMD Genoa AVX-512 BF16. */
struct e4m3_genoa_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_genoa_k;
    using scalar_t = nk::e4m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_genoa;
    static constexpr auto pack = nk_dots_pack_e4m3_genoa;
    static constexpr auto dots_packed = nk_dots_packed_e4m3_genoa;
};

#else
using bf16_genoa_tiles_kit_t = uncompiled_kit_t;
using e5m2_genoa_tiles_kit_t = uncompiled_kit_t;
using e4m3_genoa_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_ALDER

/** e2m3 tiles kit - Intel Alder Lake AVX-VNNI. */
struct e2m3_alder_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_alder_k;
    using scalar_t = nk::e2m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e2m3_alder;
    static constexpr auto pack = nk_dots_pack_e2m3_alder;
    static constexpr auto dots_packed = nk_dots_packed_e2m3_alder;
};

/** i8 tiles kit - Intel Alder Lake AVX-VNNI. */
struct i8_alder_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_alder_k;
    using scalar_t = nk::i8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i8_alder;
    static constexpr auto pack = nk_dots_pack_i8_alder;
    static constexpr auto dots_packed = nk_dots_packed_i8_alder;
};

/** u8 tiles kit - Intel Alder Lake AVX-VNNI. */
struct u8_alder_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_alder_k;
    using scalar_t = nk::u8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u8_alder;
    static constexpr auto pack = nk_dots_pack_u8_alder;
    static constexpr auto dots_packed = nk_dots_packed_u8_alder;
};

#else
using e2m3_alder_tiles_kit_t = uncompiled_kit_t;
using i8_alder_tiles_kit_t = uncompiled_kit_t;
using u8_alder_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_ALDER

#if NUMKONG_TARGET_SIERRA

/** e2m3 tiles kit - Intel Sierra Forest AVX-VNNI-INT8. */
struct e2m3_sierra_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sierra_k;
    using scalar_t = nk::e2m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e2m3_sierra;
    static constexpr auto pack = nk_dots_pack_e2m3_sierra;
    static constexpr auto dots_packed = nk_dots_packed_e2m3_sierra;
};

/** nvfp4 tiles kit - Intel Sierra Forest AVX-VNNI-INT8. */
struct nvfp4_sierra_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sierra_k;
    using scalar_t = nk::nvfp4_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_nvfp4_sierra;
    static constexpr auto pack = nk_dots_pack_nvfp4_sierra;
    static constexpr auto dots_packed = nk_dots_packed_nvfp4_sierra;
};

/** i8 tiles kit - Intel Sierra Forest AVX-VNNI-INT8. */
struct i8_sierra_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sierra_k;
    using scalar_t = nk::i8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i8_sierra;
    static constexpr auto pack = nk_dots_pack_i8_sierra;
    static constexpr auto dots_packed = nk_dots_packed_i8_sierra;
};

/** u8 tiles kit - Intel Sierra Forest AVX-VNNI-INT8. */
struct u8_sierra_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_sierra_k;
    using scalar_t = nk::u8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u8_sierra;
    static constexpr auto pack = nk_dots_pack_u8_sierra;
    static constexpr auto dots_packed = nk_dots_packed_u8_sierra;
};

#else
using e2m3_sierra_tiles_kit_t = uncompiled_kit_t;
using nvfp4_sierra_tiles_kit_t = uncompiled_kit_t;
using i8_sierra_tiles_kit_t = uncompiled_kit_t;
using u8_sierra_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_SIERRA

#if NUMKONG_TARGET_DIAMOND

/** e5m2 tiles kit - Intel Diamond Rapids AVX10.2. */
struct e5m2_diamond_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_diamond_k;
    using scalar_t = nk::e5m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e5m2_diamond;
    static constexpr auto pack = nk_dots_pack_e5m2_diamond;
    static constexpr auto dots_packed = nk_dots_packed_e5m2_diamond;
};

/** e4m3 tiles kit - Intel Diamond Rapids AVX10.2. */
struct e4m3_diamond_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_diamond_k;
    using scalar_t = nk::e4m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_diamond;
    static constexpr auto pack = nk_dots_pack_e4m3_diamond;
    static constexpr auto dots_packed = nk_dots_packed_e4m3_diamond;
};

/** nvfp4 tiles kit - Intel Diamond Rapids AVX10.2. */
struct nvfp4_diamond_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_diamond_k;
    using scalar_t = nk::nvfp4_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_nvfp4_diamond;
    static constexpr auto pack = nk_dots_pack_nvfp4_diamond;
    static constexpr auto dots_packed = nk_dots_packed_nvfp4_diamond;
};

#else
using e5m2_diamond_tiles_kit_t = uncompiled_kit_t;
using e4m3_diamond_tiles_kit_t = uncompiled_kit_t;
using nvfp4_diamond_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_DIAMOND

#if NUMKONG_TARGET_NEON

/** bf16 tiles kit - Arm NEON. */
struct bf16_neon_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    using scalar_t = nk::bf16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_neon;
    static constexpr auto pack = nk_dots_pack_bf16_neon;
    static constexpr auto dots_packed = nk_dots_packed_bf16_neon;
};

/** f16 tiles kit - Arm NEON. */
struct f16_neon_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    using scalar_t = nk::f16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_f16_neon;
    static constexpr auto pack = nk_dots_pack_f16_neon;
    static constexpr auto dots_packed = nk_dots_packed_f16_neon;
};

/** nvfp4 tiles kit - Arm NEON. */
struct nvfp4_neon_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    using scalar_t = nk::nvfp4_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_nvfp4_neon;
    static constexpr auto pack = nk_dots_pack_nvfp4_neon;
    static constexpr auto dots_packed = nk_dots_packed_nvfp4_neon;
};

/** u1x8 tiles kit - Arm NEON. */
struct u1x8_neon_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neon_k;
    using scalar_t = nk::u1x8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u1_neon;
    static constexpr auto pack = nk_dots_pack_u1_neon;
    static constexpr auto dots_packed = nk_dots_packed_u1_neon;
};

#else
using bf16_neon_tiles_kit_t = uncompiled_kit_t;
using f16_neon_tiles_kit_t = uncompiled_kit_t;
using nvfp4_neon_tiles_kit_t = uncompiled_kit_t;
using u1x8_neon_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONBFDOT

/** bf16 tiles kit - Arm NEON BFDOT. */
struct bf16_neonbfdot_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonbfdot_k;
    using scalar_t = nk::bf16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_neonbfdot;
    static constexpr auto pack = nk_dots_pack_bf16_neonbfdot;
    static constexpr auto dots_packed = nk_dots_packed_bf16_neonbfdot;
};

#else
using bf16_neonbfdot_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONBFDOT

#if NUMKONG_TARGET_NEONFHM

/** f16 tiles kit - Arm NEON FHM. */
struct f16_neonfhm_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfhm_k;
    using scalar_t = nk::f16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_f16_neonfhm;
    static constexpr auto pack = nk_dots_pack_f16_neonfhm;
    static constexpr auto dots_packed = nk_dots_packed_f16_neonfhm;
};

/** e5m2 tiles kit - Arm NEON FHM. */
struct e5m2_neonfhm_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfhm_k;
    using scalar_t = nk::e5m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e5m2_neonfhm;
    static constexpr auto pack = nk_dots_pack_e5m2_neonfhm;
    static constexpr auto dots_packed = nk_dots_packed_e5m2_neonfhm;
};

/** e4m3 tiles kit - Arm NEON FHM. */
struct e4m3_neonfhm_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfhm_k;
    using scalar_t = nk::e4m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_neonfhm;
    static constexpr auto pack = nk_dots_pack_e4m3_neonfhm;
    static constexpr auto dots_packed = nk_dots_packed_e4m3_neonfhm;
};

#else
using f16_neonfhm_tiles_kit_t = uncompiled_kit_t;
using e5m2_neonfhm_tiles_kit_t = uncompiled_kit_t;
using e4m3_neonfhm_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_NEONSDOT

/** e3m2 tiles kit - Arm NEON SDOT. */
struct e3m2_neonsdot_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonsdot_k;
    using scalar_t = nk::e3m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e3m2_neonsdot;
    static constexpr auto pack = nk_dots_pack_e3m2_neonsdot;
    static constexpr auto dots_packed = nk_dots_packed_e3m2_neonsdot;
};

/** e2m3 tiles kit - Arm NEON SDOT. */
struct e2m3_neonsdot_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonsdot_k;
    using scalar_t = nk::e2m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e2m3_neonsdot;
    static constexpr auto pack = nk_dots_pack_e2m3_neonsdot;
    static constexpr auto dots_packed = nk_dots_packed_e2m3_neonsdot;
};

/** nvfp4 tiles kit - Arm NEON SDOT. */
struct nvfp4_neonsdot_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonsdot_k;
    using scalar_t = nk::nvfp4_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_nvfp4_neonsdot;
    static constexpr auto pack = nk_dots_pack_nvfp4_neonsdot;
    static constexpr auto dots_packed = nk_dots_packed_nvfp4_neonsdot;
};

/** i8 tiles kit - Arm NEON SDOT. */
struct i8_neonsdot_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonsdot_k;
    using scalar_t = nk::i8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i8_neonsdot;
    static constexpr auto pack = nk_dots_pack_i8_neonsdot;
    static constexpr auto dots_packed = nk_dots_packed_i8_neonsdot;
};

/** i4x2 tiles kit - Arm NEON SDOT. */
struct i4x2_neonsdot_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonsdot_k;
    using scalar_t = nk::i4x2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i4_neonsdot;
    static constexpr auto pack = nk_dots_pack_i4_neonsdot;
    static constexpr auto dots_packed = nk_dots_packed_i4_neonsdot;
};

/** u8 tiles kit - Arm NEON SDOT. */
struct u8_neonsdot_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonsdot_k;
    using scalar_t = nk::u8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u8_neonsdot;
    static constexpr auto pack = nk_dots_pack_u8_neonsdot;
    static constexpr auto dots_packed = nk_dots_packed_u8_neonsdot;
};

/** u4x2 tiles kit - Arm NEON SDOT. */
struct u4x2_neonsdot_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonsdot_k;
    using scalar_t = nk::u4x2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u4_neonsdot;
    static constexpr auto pack = nk_dots_pack_u4_neonsdot;
    static constexpr auto dots_packed = nk_dots_packed_u4_neonsdot;
};

#else
using e3m2_neonsdot_tiles_kit_t = uncompiled_kit_t;
using e2m3_neonsdot_tiles_kit_t = uncompiled_kit_t;
using nvfp4_neonsdot_tiles_kit_t = uncompiled_kit_t;
using i8_neonsdot_tiles_kit_t = uncompiled_kit_t;
using i4x2_neonsdot_tiles_kit_t = uncompiled_kit_t;
using u8_neonsdot_tiles_kit_t = uncompiled_kit_t;
using u4x2_neonsdot_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONSDOT

#if NUMKONG_TARGET_NEONFP8

/** e5m2 tiles kit - Arm NEON FP8. */
struct e5m2_neonfp8_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfp8_k;
    using scalar_t = nk::e5m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e5m2_neonfp8;
    static constexpr auto pack = nk_dots_pack_e5m2_neonfp8;
    static constexpr auto dots_packed = nk_dots_packed_e5m2_neonfp8;
};

/** e4m3 tiles kit - Arm NEON FP8. */
struct e4m3_neonfp8_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfp8_k;
    using scalar_t = nk::e4m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_neonfp8;
    static constexpr auto pack = nk_dots_pack_e4m3_neonfp8;
    static constexpr auto dots_packed = nk_dots_packed_e4m3_neonfp8;
};

/** e3m2 tiles kit - Arm NEON FP8. */
struct e3m2_neonfp8_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfp8_k;
    using scalar_t = nk::e3m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e3m2_neonfp8;
    static constexpr auto pack = nk_dots_pack_e3m2_neonfp8;
    static constexpr auto dots_packed = nk_dots_packed_e3m2_neonfp8;
};

/** e2m3 tiles kit - Arm NEON FP8. */
struct e2m3_neonfp8_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_neonfp8_k;
    using scalar_t = nk::e2m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e2m3_neonfp8;
    static constexpr auto pack = nk_dots_pack_e2m3_neonfp8;
    static constexpr auto dots_packed = nk_dots_packed_e2m3_neonfp8;
};

#else
using e5m2_neonfp8_tiles_kit_t = uncompiled_kit_t;
using e4m3_neonfp8_tiles_kit_t = uncompiled_kit_t;
using e3m2_neonfp8_tiles_kit_t = uncompiled_kit_t;
using e2m3_neonfp8_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_NEONFP8

#if NUMKONG_TARGET_POWERVSX

/** bf16 tiles kit - IBM POWER VSX. */
struct bf16_powervsx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    using scalar_t = nk::bf16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_powervsx;
    static constexpr auto pack = nk_dots_pack_bf16_powervsx;
    static constexpr auto dots_packed = nk_dots_packed_bf16_powervsx;
};

/** f16 tiles kit - IBM POWER VSX. */
struct f16_powervsx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    using scalar_t = nk::f16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_f16_powervsx;
    static constexpr auto pack = nk_dots_pack_f16_powervsx;
    static constexpr auto dots_packed = nk_dots_packed_f16_powervsx;
};

/** nvfp4 tiles kit - IBM POWER VSX. */
struct nvfp4_powervsx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    using scalar_t = nk::nvfp4_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_nvfp4_powervsx;
    static constexpr auto pack = nk_dots_pack_nvfp4_powervsx;
    static constexpr auto dots_packed = nk_dots_packed_nvfp4_powervsx;
};

/** i8 tiles kit - IBM POWER VSX. */
struct i8_powervsx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    using scalar_t = nk::i8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i8_powervsx;
    static constexpr auto pack = nk_dots_pack_i8_powervsx;
    static constexpr auto dots_packed = nk_dots_packed_i8_powervsx;
};

/** u8 tiles kit - IBM POWER VSX. */
struct u8_powervsx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    using scalar_t = nk::u8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u8_powervsx;
    static constexpr auto pack = nk_dots_pack_u8_powervsx;
    static constexpr auto dots_packed = nk_dots_packed_u8_powervsx;
};

/** u1x8 tiles kit - IBM POWER VSX. */
struct u1x8_powervsx_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_powervsx_k;
    using scalar_t = nk::u1x8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u1_powervsx;
    static constexpr auto pack = nk_dots_pack_u1_powervsx;
    static constexpr auto dots_packed = nk_dots_packed_u1_powervsx;
};

#else
using bf16_powervsx_tiles_kit_t = uncompiled_kit_t;
using f16_powervsx_tiles_kit_t = uncompiled_kit_t;
using nvfp4_powervsx_tiles_kit_t = uncompiled_kit_t;
using i8_powervsx_tiles_kit_t = uncompiled_kit_t;
using u8_powervsx_tiles_kit_t = uncompiled_kit_t;
using u1x8_powervsx_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_POWERVSX

#if NUMKONG_TARGET_V128

/** bf16 tiles kit - WebAssembly SIMD128. */
struct bf16_v128_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128_k;
    using scalar_t = nk::bf16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_v128;
    static constexpr auto pack = nk_dots_pack_bf16_v128;
    static constexpr auto dots_packed = nk_dots_packed_bf16_v128;
};

/** i8 tiles kit - WebAssembly SIMD128. */
struct i8_v128_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128_k;
    using scalar_t = nk::i8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i8_v128;
    static constexpr auto pack = nk_dots_pack_i8_v128;
    static constexpr auto dots_packed = nk_dots_packed_i8_v128;
};

/** u8 tiles kit - WebAssembly SIMD128. */
struct u8_v128_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128_k;
    using scalar_t = nk::u8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u8_v128;
    static constexpr auto pack = nk_dots_pack_u8_v128;
    static constexpr auto dots_packed = nk_dots_packed_u8_v128;
};

/** u1x8 tiles kit - WebAssembly SIMD128. */
struct u1x8_v128_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128_k;
    using scalar_t = nk::u1x8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u1_v128;
    static constexpr auto pack = nk_dots_pack_u1_v128;
    static constexpr auto dots_packed = nk_dots_packed_u1_v128;
};

#else
using bf16_v128_tiles_kit_t = uncompiled_kit_t;
using i8_v128_tiles_kit_t = uncompiled_kit_t;
using u8_v128_tiles_kit_t = uncompiled_kit_t;
using u1x8_v128_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128

#if NUMKONG_TARGET_V128RELAXED

/** bf16 tiles kit - WebAssembly relaxed SIMD. */
struct bf16_v128relaxed_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::bf16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_v128relaxed;
    static constexpr auto pack = nk_dots_pack_bf16_v128relaxed;
    static constexpr auto dots_packed = nk_dots_packed_bf16_v128relaxed;
};

/** f16 tiles kit - WebAssembly relaxed SIMD. */
struct f16_v128relaxed_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::f16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_f16_v128relaxed;
    static constexpr auto pack = nk_dots_pack_f16_v128relaxed;
    static constexpr auto dots_packed = nk_dots_packed_f16_v128relaxed;
};

/** e5m2 tiles kit - WebAssembly relaxed SIMD. */
struct e5m2_v128relaxed_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::e5m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e5m2_v128relaxed;
    static constexpr auto pack = nk_dots_pack_e5m2_v128relaxed;
    static constexpr auto dots_packed = nk_dots_packed_e5m2_v128relaxed;
};

/** e4m3 tiles kit - WebAssembly relaxed SIMD. */
struct e4m3_v128relaxed_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::e4m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_v128relaxed;
    static constexpr auto pack = nk_dots_pack_e4m3_v128relaxed;
    static constexpr auto dots_packed = nk_dots_packed_e4m3_v128relaxed;
};

/** e3m2 tiles kit - WebAssembly relaxed SIMD. */
struct e3m2_v128relaxed_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::e3m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e3m2_v128relaxed;
    static constexpr auto pack = nk_dots_pack_e3m2_v128relaxed;
    static constexpr auto dots_packed = nk_dots_packed_e3m2_v128relaxed;
};

/** e2m3 tiles kit - WebAssembly relaxed SIMD. */
struct e2m3_v128relaxed_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::e2m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e2m3_v128relaxed;
    static constexpr auto pack = nk_dots_pack_e2m3_v128relaxed;
    static constexpr auto dots_packed = nk_dots_packed_e2m3_v128relaxed;
};

/** nvfp4 tiles kit - WebAssembly relaxed SIMD. */
struct nvfp4_v128relaxed_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::nvfp4_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_nvfp4_v128relaxed;
    static constexpr auto pack = nk_dots_pack_nvfp4_v128relaxed;
    static constexpr auto dots_packed = nk_dots_packed_nvfp4_v128relaxed;
};

/** i8 tiles kit - WebAssembly relaxed SIMD. */
struct i8_v128relaxed_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::i8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i8_v128relaxed;
    static constexpr auto pack = nk_dots_pack_i8_v128relaxed;
    static constexpr auto dots_packed = nk_dots_packed_i8_v128relaxed;
};

/** i4x2 tiles kit - WebAssembly relaxed SIMD. */
struct i4x2_v128relaxed_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::i4x2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i4_v128relaxed;
    static constexpr auto pack = nk_dots_pack_i4_v128relaxed;
    static constexpr auto dots_packed = nk_dots_packed_i4_v128relaxed;
};

/** u8 tiles kit - WebAssembly relaxed SIMD. */
struct u8_v128relaxed_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::u8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u8_v128relaxed;
    static constexpr auto pack = nk_dots_pack_u8_v128relaxed;
    static constexpr auto dots_packed = nk_dots_packed_u8_v128relaxed;
};

/** u4x2 tiles kit - WebAssembly relaxed SIMD. */
struct u4x2_v128relaxed_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_v128relaxed_k;
    using scalar_t = nk::u4x2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u4_v128relaxed;
    static constexpr auto pack = nk_dots_pack_u4_v128relaxed;
    static constexpr auto dots_packed = nk_dots_packed_u4_v128relaxed;
};

#else
using bf16_v128relaxed_tiles_kit_t = uncompiled_kit_t;
using f16_v128relaxed_tiles_kit_t = uncompiled_kit_t;
using e5m2_v128relaxed_tiles_kit_t = uncompiled_kit_t;
using e4m3_v128relaxed_tiles_kit_t = uncompiled_kit_t;
using e3m2_v128relaxed_tiles_kit_t = uncompiled_kit_t;
using e2m3_v128relaxed_tiles_kit_t = uncompiled_kit_t;
using nvfp4_v128relaxed_tiles_kit_t = uncompiled_kit_t;
using i8_v128relaxed_tiles_kit_t = uncompiled_kit_t;
using i4x2_v128relaxed_tiles_kit_t = uncompiled_kit_t;
using u8_v128relaxed_tiles_kit_t = uncompiled_kit_t;
using u4x2_v128relaxed_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_RVV

/** bf16 tiles kit - RISC-V RVV. */
struct bf16_rvv_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    using scalar_t = nk::bf16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_bf16_rvv;
    static constexpr auto pack = nk_dots_pack_bf16_rvv;
    static constexpr auto dots_packed = nk_dots_packed_bf16_rvv;
};

/** f16 tiles kit - RISC-V RVV. */
struct f16_rvv_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    using scalar_t = nk::f16_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_f16_rvv;
    static constexpr auto pack = nk_dots_pack_f16_rvv;
    static constexpr auto dots_packed = nk_dots_packed_f16_rvv;
};

/** e5m2 tiles kit - RISC-V RVV. */
struct e5m2_rvv_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    using scalar_t = nk::e5m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e5m2_rvv;
    static constexpr auto pack = nk_dots_pack_e5m2_rvv;
    static constexpr auto dots_packed = nk_dots_packed_e5m2_rvv;
};

/** e4m3 tiles kit - RISC-V RVV. */
struct e4m3_rvv_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    using scalar_t = nk::e4m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e4m3_rvv;
    static constexpr auto pack = nk_dots_pack_e4m3_rvv;
    static constexpr auto dots_packed = nk_dots_packed_e4m3_rvv;
};

/** e3m2 tiles kit - RISC-V RVV. */
struct e3m2_rvv_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    using scalar_t = nk::e3m2_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e3m2_rvv;
    static constexpr auto pack = nk_dots_pack_e3m2_rvv;
    static constexpr auto dots_packed = nk_dots_packed_e3m2_rvv;
};

/** e2m3 tiles kit - RISC-V RVV. */
struct e2m3_rvv_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    using scalar_t = nk::e2m3_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_e2m3_rvv;
    static constexpr auto pack = nk_dots_pack_e2m3_rvv;
    static constexpr auto dots_packed = nk_dots_packed_e2m3_rvv;
};

/** nvfp4 tiles kit - RISC-V RVV. */
struct nvfp4_rvv_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    using scalar_t = nk::nvfp4_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_nvfp4_rvv;
    static constexpr auto pack = nk_dots_pack_nvfp4_rvv;
    static constexpr auto dots_packed = nk_dots_packed_nvfp4_rvv;
};

/** i8 tiles kit - RISC-V RVV. */
struct i8_rvv_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    using scalar_t = nk::i8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_i8_rvv;
    static constexpr auto pack = nk_dots_pack_i8_rvv;
    static constexpr auto dots_packed = nk_dots_packed_i8_rvv;
};

/** u8 tiles kit - RISC-V RVV. */
struct u8_rvv_tiles_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_rvv_k;
    using scalar_t = nk::u8_t;
    static constexpr std::size_t tile_columns_k = 4;
    static constexpr std::size_t pack_columns_k = 256;
    static constexpr std::size_t stream_rows_k = 256;
    static constexpr auto pack_size = nk_dots_pack_size_u8_rvv;
    static constexpr auto pack = nk_dots_pack_u8_rvv;
    static constexpr auto dots_packed = nk_dots_packed_u8_rvv;
};

#else
using bf16_rvv_tiles_kit_t = uncompiled_kit_t;
using f16_rvv_tiles_kit_t = uncompiled_kit_t;
using e5m2_rvv_tiles_kit_t = uncompiled_kit_t;
using e4m3_rvv_tiles_kit_t = uncompiled_kit_t;
using e3m2_rvv_tiles_kit_t = uncompiled_kit_t;
using e2m3_rvv_tiles_kit_t = uncompiled_kit_t;
using nvfp4_rvv_tiles_kit_t = uncompiled_kit_t;
using i8_rvv_tiles_kit_t = uncompiled_kit_t;
using u8_rvv_tiles_kit_t = uncompiled_kit_t;
#endif // NUMKONG_TARGET_RVV

/** Packed-dots capability cascade for every scalar, over the same @p caps_ bitmask as
 *  @c quads_ladder: matrix engines first, then the quads ladder's SIMD rungs, then LoongArch
 *  and RVV. Scalars no tier packs keep the primary template's @c no_tiles_kit_t. */
template <nk::a_dtype scalar_, nk_capability_t caps_>
struct tiles_ladder {
    using kit_t = no_tiles_kit_t;
    static constexpr bool has_tiles_k = false;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct tiles_ladder<nk::bf16_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        no_tiles_kit_t,                 //
        bf16_sme_tiles_kit_t,           //
        bf16_sapphireamx_tiles_kit_t,   //
        bf16_powermma_tiles_kit_t,      //
        bf16_genoa_tiles_kit_t,         //
        bf16_skylake_tiles_kit_t,       //
        bf16_haswell_tiles_kit_t,       //
        bf16_neonbfdot_tiles_kit_t,     //
        bf16_neon_tiles_kit_t,          //
        bf16_v128relaxed_tiles_kit_t,   //
        bf16_v128_tiles_kit_t,          //
        bf16_powervsx_tiles_kit_t,      //
        bf16_loongsonasx_tiles_kit_t,   //
        bf16_rvv_tiles_kit_t            //
        >::type;
    static constexpr bool has_tiles_k = !std::is_same_v<kit_t, no_tiles_kit_t>;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct tiles_ladder<nk::f16_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        no_tiles_kit_t,                 //
        f16_sme_tiles_kit_t,            //
        f16_graniteamx_tiles_kit_t,     //
        f16_powermma_tiles_kit_t,       //
        f16_skylake_tiles_kit_t,        //
        f16_haswell_tiles_kit_t,        //
        f16_neonfhm_tiles_kit_t,        //
        f16_neon_tiles_kit_t,           //
        f16_v128relaxed_tiles_kit_t,    //
        f16_powervsx_tiles_kit_t,       //
        f16_loongsonasx_tiles_kit_t,    //
        f16_rvv_tiles_kit_t             //
        >::type;
    static constexpr bool has_tiles_k = !std::is_same_v<kit_t, no_tiles_kit_t>;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct tiles_ladder<nk::e5m2_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        no_tiles_kit_t,                 //
        e5m2_sme_tiles_kit_t,           //
        e5m2_graniteamx_tiles_kit_t,    //
        e5m2_sapphireamx_tiles_kit_t,   //
        e5m2_powermma_tiles_kit_t,      //
        e5m2_diamond_tiles_kit_t,       //
        e5m2_genoa_tiles_kit_t,         //
        e5m2_skylake_tiles_kit_t,       //
        e5m2_haswell_tiles_kit_t,       //
        e5m2_neonfp8_tiles_kit_t,       //
        e5m2_neonfhm_tiles_kit_t,       //
        e5m2_v128relaxed_tiles_kit_t,   //
        e5m2_loongsonasx_tiles_kit_t,   //
        e5m2_rvv_tiles_kit_t            //
        >::type;
    static constexpr bool has_tiles_k = !std::is_same_v<kit_t, no_tiles_kit_t>;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct tiles_ladder<nk::e4m3_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        no_tiles_kit_t,                 //
        e4m3_sme_tiles_kit_t,           //
        e4m3_sapphireamx_tiles_kit_t,   //
        e4m3_powermma_tiles_kit_t,      //
        e4m3_diamond_tiles_kit_t,       //
        e4m3_genoa_tiles_kit_t,         //
        e4m3_skylake_tiles_kit_t,       //
        e4m3_haswell_tiles_kit_t,       //
        e4m3_neonfp8_tiles_kit_t,       //
        e4m3_neonfhm_tiles_kit_t,       //
        e4m3_v128relaxed_tiles_kit_t,   //
        e4m3_loongsonasx_tiles_kit_t,   //
        e4m3_rvv_tiles_kit_t            //
        >::type;
    static constexpr bool has_tiles_k = !std::is_same_v<kit_t, no_tiles_kit_t>;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct tiles_ladder<nk::e3m2_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        no_tiles_kit_t,                 //
        e3m2_sme_tiles_kit_t,           //
        e3m2_sapphireamx_tiles_kit_t,   //
        e3m2_powermma_tiles_kit_t,      //
        e3m2_skylake_tiles_kit_t,       //
        e3m2_haswell_tiles_kit_t,       //
        e3m2_neonfp8_tiles_kit_t,       //
        e3m2_neonsdot_tiles_kit_t,      //
        e3m2_v128relaxed_tiles_kit_t,   //
        e3m2_loongsonasx_tiles_kit_t,   //
        e3m2_rvv_tiles_kit_t            //
        >::type;
    static constexpr bool has_tiles_k = !std::is_same_v<kit_t, no_tiles_kit_t>;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct tiles_ladder<nk::e2m3_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        no_tiles_kit_t,                 //
        e2m3_sme_tiles_kit_t,           //
        e2m3_sapphireamx_tiles_kit_t,   //
        e2m3_powermma_tiles_kit_t,      //
        e2m3_icelake_tiles_kit_t,       //
        e2m3_skylake_tiles_kit_t,       //
        e2m3_sierra_tiles_kit_t,        //
        e2m3_alder_tiles_kit_t,         //
        e2m3_haswell_tiles_kit_t,       //
        e2m3_neonfp8_tiles_kit_t,       //
        e2m3_neonsdot_tiles_kit_t,      //
        e2m3_v128relaxed_tiles_kit_t,   //
        e2m3_loongsonasx_tiles_kit_t,   //
        e2m3_rvv_tiles_kit_t            //
        >::type;
    static constexpr bool has_tiles_k = !std::is_same_v<kit_t, no_tiles_kit_t>;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct tiles_ladder<nk::nvfp4_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        no_tiles_kit_t,                 //
        nvfp4_sme_tiles_kit_t,          //
        nvfp4_sapphireamx_tiles_kit_t,  //
        nvfp4_diamond_tiles_kit_t,      //
        nvfp4_icelake_tiles_kit_t,      //
        nvfp4_sierra_tiles_kit_t,       //
        nvfp4_skylake_tiles_kit_t,      //
        nvfp4_haswell_tiles_kit_t,      //
        nvfp4_neonsdot_tiles_kit_t,     //
        nvfp4_neon_tiles_kit_t,         //
        nvfp4_v128relaxed_tiles_kit_t,  //
        nvfp4_powervsx_tiles_kit_t,     //
        nvfp4_rvv_tiles_kit_t           //
        >::type;
    static constexpr bool has_tiles_k = !std::is_same_v<kit_t, no_tiles_kit_t>;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct tiles_ladder<nk::i8_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        no_tiles_kit_t,                 //
        i8_sme_tiles_kit_t,             //
        i8_sapphireamx_tiles_kit_t,     //
        i8_powermma_tiles_kit_t,        //
        i8_icelake_tiles_kit_t,         //
        i8_sierra_tiles_kit_t,          //
        i8_alder_tiles_kit_t,           //
        i8_haswell_tiles_kit_t,         //
        i8_neonsdot_tiles_kit_t,        //
        i8_v128relaxed_tiles_kit_t,     //
        i8_v128_tiles_kit_t,            //
        i8_powervsx_tiles_kit_t,        //
        i8_loongsonasx_tiles_kit_t,     //
        i8_rvv_tiles_kit_t              //
        >::type;
    static constexpr bool has_tiles_k = !std::is_same_v<kit_t, no_tiles_kit_t>;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct tiles_ladder<nk::i4x2_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        no_tiles_kit_t,                 //
        i4x2_sme_tiles_kit_t,           //
        i4x2_icelake_tiles_kit_t,       //
        i4x2_haswell_tiles_kit_t,       //
        i4x2_neonsdot_tiles_kit_t,      //
        i4x2_v128relaxed_tiles_kit_t    //
        >::type;
    static constexpr bool has_tiles_k = !std::is_same_v<kit_t, no_tiles_kit_t>;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct tiles_ladder<nk::u8_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        no_tiles_kit_t,                 //
        u8_sme_tiles_kit_t,             //
        u8_sapphireamx_tiles_kit_t,     //
        u8_powermma_tiles_kit_t,        //
        u8_icelake_tiles_kit_t,         //
        u8_sierra_tiles_kit_t,          //
        u8_alder_tiles_kit_t,           //
        u8_haswell_tiles_kit_t,         //
        u8_neonsdot_tiles_kit_t,        //
        u8_v128relaxed_tiles_kit_t,     //
        u8_v128_tiles_kit_t,            //
        u8_powervsx_tiles_kit_t,        //
        u8_loongsonasx_tiles_kit_t,     //
        u8_rvv_tiles_kit_t              //
        >::type;
    static constexpr bool has_tiles_k = !std::is_same_v<kit_t, no_tiles_kit_t>;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct tiles_ladder<nk::u4x2_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        no_tiles_kit_t,                 //
        u4x2_sme_tiles_kit_t,           //
        u4x2_icelake_tiles_kit_t,       //
        u4x2_haswell_tiles_kit_t,       //
        u4x2_neonsdot_tiles_kit_t,      //
        u4x2_v128relaxed_tiles_kit_t    //
        >::type;
    static constexpr bool has_tiles_k = !std::is_same_v<kit_t, no_tiles_kit_t>;
};

template <nk_capability_t caps_>
    requires((caps_ & nk_cap_cpus_k) != 0)
struct tiles_ladder<nk::u1x8_t, caps_> {
    using kit_t = typename highest_kit< //
        caps_,                          //
        no_tiles_kit_t,                 //
        u1x8_smebi32_tiles_kit_t,       //
        u1x8_icelake_tiles_kit_t,       //
        u1x8_haswell_tiles_kit_t,       //
        u1x8_neon_tiles_kit_t,          //
        u1x8_v128_tiles_kit_t,          //
        u1x8_powervsx_tiles_kit_t,      //
        u1x8_loongsonasx_tiles_kit_t    //
        >::type;
    static constexpr bool has_tiles_k = !std::is_same_v<kit_t, no_tiles_kit_t>;
};

} // namespace unum::usearch::dense
