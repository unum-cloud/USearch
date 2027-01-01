/**
 *  @file include/usearch/dense/vram_index.cuh
 *  @author Ash Vardanian
 *  @date July 22, 2026
 *  @brief The device bodies every dense VRAM index compiled by NVCC or HIP-Clang shares: the views,
 *      the greedy walk, the diversity selection, the back-linker, insertion, the fold of a
 *      reshard's shards, the attention fold, the reachability audits, the health check, a round's
 *      gather and restitch, the sharded search's rankings, and a split's moves.
 *
 *  Every body here is templated on a quads kit and its vendor's warp policy, or on that warp policy
 *  alone; see @c vram_queue.cuh for what a warp policy provides. Walks and builders also take a
 *  schedule, which names the warp policy as @c schedule_::warp_t, scores a walk's batch and moves
 *  candidate rows into the warp's cache; every other body takes the policy beside the kit. The
 *  views are read off the plain records of @c vram_index.hpp. The kernels that launch these bodies,
 *  their launch bounds and the exact scan's tile stay in each vendor's own @c vram_<vendor>_index
 *  file, beside the kits in @c vram_<vendor>_metric - the split @c utilities/vram_device.hpp keeps
 *  beside its vendor twins.
 */
#pragma once

#include <cmath>   // `std::fmax` - a head's best dot and a fold's clamp
#include <cstddef> // `std::size_t` - a head's columns
#include <cstdint> // `std::uintptr_t` - a lane's row start crosses the warp as an integer

#include <concepts>    // `std::same_as` - what a kit's and a sink's members answer
#include <limits>      // `std::numeric_limits` - a best dot's identity
#include <type_traits> // `std::conditional_t` - a builder's frontier by its rung

#include <numkong/capabilities.h> // `nk_kernel_kind_t` - the views name the metric
#include <numkong/types.h>        // `nk_dtype_t` - and the vendor detection the two below test
#include <numkong/cast/simt.cuh>  // `nk_cast_unit_simt_` - a gathered row's cast
#include <numkong/each/simt.cuh>  // `nk_each_inverse_rms_f32_simt_` & kin - the unit-RMS import's scales

#include "usearch/utilities/types.hpp"      // `u32_t`, `min_of` - the words & bounds a kernel counts by
#include "usearch/dense/types.hpp"          // `node_id_t`, `a_final_ranks_sink` - what the walks rank & where
#include "usearch/utilities/vram_queue.cuh" // `a_vram_warp`, `vram_scored_node` - the warps & their queues
#include "usearch/dense/vram_index.hpp"     // `vram_gather_neighborhoods_t` - the records the views are read off

namespace unum::usearch::dense {

/** What a lane dots of a row and against a walk's query: the fragment, or for a block-scaled kit
 *  its own steps, codes beside their scales. */
template <typename kit_>
struct vram_steps {
    using step_vec_t = typename kit_::fragment_t;
    using query_step_vec_t = typename kit_::fragment_t;
    static __device__ __forceinline__ step_vec_t load_step(typename kit_::fragment_t const* row, u32_t,
                                                           u32_t index) noexcept {
        return row[index];
    }
    static __device__ __forceinline__ query_step_vec_t widen_query_step(step_vec_t operand) noexcept { return operand; }
};
template <typename kit_>
    requires nk::a_block_scaled_dtype<typename kit_::scalar_t>
struct vram_steps<kit_> {
    using step_vec_t = typename kit_::step_vec_t;
    using query_step_vec_t = typename kit_::query_step_vec_t;
    static __device__ __forceinline__ step_vec_t load_step(typename kit_::fragment_t const* row, u32_t scales_offset,
                                                           u32_t index) noexcept {
        return kit_::load_step(row, scales_offset, index);
    }
    static __device__ __forceinline__ query_step_vec_t widen_query_step(step_vec_t operand) noexcept {
        return kit_::widen_query_step(operand);
    }
};

/** A lane's NVFP4 step: 32 codes, two per byte, and their two blocks' UE4M3 scales, the first
 *  block's in the low byte, which every vendor's NVFP4 kits load and dot. */
struct nvfp4_step_vec_t {
    uint4 codes;
    u32_t scales;
};

/** Operand @p index of a planar NVFP4 @p row, whose scales start @p scales_offset bytes in. A half
 *  fragment past the last whole pair of blocks would read scales as codes and a pad byte as its
 *  second scale, so those are zeroed. */
__device__ __forceinline__ nvfp4_step_vec_t vram_load_nvfp4(uint4 const* row, u32_t scales_offset,
                                                            u32_t index) noexcept {
    uint4 codes = row[index];
    bool const half_fragment = 16 * index + 8 == scales_offset;
    if (half_fragment) codes.z = 0, codes.w = 0;
    byte_t const* const scales = reinterpret_cast<byte_t const*>(row) + scales_offset + 2 * index;
    u32_t const pair = *reinterpret_cast<u16_t const*>(scales);
    return {codes, half_fragment ? pair & 0xFFu : pair};
}

/** Block @p block 's UE4M3 scale of @p scales in f32: its seven value bits read as E4M3, so the
 *  code 0x7F is NaN and subnormal scales stay exact. */
__device__ __forceinline__ f32_t vram_ue4m3_to_f32(u32_t scales, u32_t block) noexcept {
    nk_e4m3_t const code = static_cast<nk_e4m3_t>((scales >> (8 * block)) & 0x7Fu);
    f32_t scale;
    nk_e4m3_to_f32_simt_(&code, &scale);
    return scale;
}

/** What a vendor's quads kit binds: one storage dtype on one GPU generation. */
template <typename kit_>
concept a_vram_quads_kit = requires(typename vram_steps<kit_>::step_vec_t step,
                                    typename vram_steps<kit_>::query_step_vec_t query_step, typename kit_::dot_t dot,
                                    typename kit_::norms_accumulator_t norms_accumulator, typename kit_::norms_t norms,
                                    distance_t ranked, nk_kernel_kind_t kernel) {
    typename kit_::scalar_t;
    typename kit_::fragment_t;
    requires std::is_convertible_v<decltype(kit_::capability_k), nk_capability_t>;
    { kit_::accumulate_dot(step, query_step, dot) } -> std::same_as<typename kit_::dot_t>;
    { kit_::accumulate_dot(step, step, dot) } -> std::same_as<typename kit_::dot_t>;
    { kit_::accumulate_norms(step, norms_accumulator) } -> std::same_as<typename kit_::norms_accumulator_t>;
    { kit_::partials_to_norms(norms_accumulator) } -> std::same_as<typename kit_::norms_t>;
    { kit_::distance(kernel, dot, norms, norms) } -> std::same_as<distance_t>;
    { kit_::convert_to_distance(kernel, ranked) } -> std::same_as<distance_t>;
};

/** A kit dotting whole fragments, with no operands of its own: the other side of a choice between
 *  two overloads on the kit's scalar being block-scaled, never deduced, so partial ordering
 *  cannot rank a constrained one over an unconstrained one. */
template <typename kit_>
concept a_vram_fragment_kit = a_vram_quads_kit<kit_> && !nk::a_block_scaled_dtype<typename kit_::scalar_t>;

/** Runtime-strided view over the warp's vector cache - rows of @c row_fragments_ fragments each,
 *  aliasing the scratch slice, in shared memory or the warp's arena slice. In the arena the cache
 *  is by reference: a staged row is the storage row its ID names, read in place, not a copy. */
template <typename fragment_type_>
struct vram_vector_cache {
    fragment_type_* data_;
    u32_t row_fragments_;

    /** The staged IDs a by-reference cache resolves its rows through, or null when it copies
     *  them. */
    u32_t* ids_ = nullptr;

    __device__ __forceinline__ fragment_type_* row(u32_t row_index) const noexcept {
        return data_ + row_index * row_fragments_;
    }
    __device__ __forceinline__ fragment_type_& at(u32_t row_index, u32_t fragment_index) const noexcept {
        return data_[row_index * row_fragments_ + fragment_index];
    }

    /** Row @p row_index as a staging or @ref place_row left it. */
    template <typename storage_>
    __device__ __forceinline__ fragment_type_ const* staged_row(storage_ const& storage,
                                                                u32_t row_index) const noexcept {
        return ids_ ? storage.vector_span_for(ids_[row_index]) : row(row_index);
    }

    /** Puts the storage row of @p node_id at @p row_index for one warp, which syncs before reading
     *  it. */
    template <a_vram_warp warp_, typename storage_>
    __device__ __forceinline__ void place_row(storage_ const& storage, u32_t row_index, u32_t node_id,
                                              u32_t lane) const noexcept {
        if (ids_) {
            if (lane == 0) ids_[row_index] = node_id;
            return;
        }
        for (u32_t fragment = lane; fragment < row_fragments_; fragment += warp_::width_k)
            at(row_index, fragment) = storage.vector_for(node_id, fragment);
    }
};

/** Carves the re-selection spans of @p rows entries each past the last of @p cache's @p rows
 *  rows. */
template <typename node_id_type_, typename fragment_type_>
__device__ __forceinline__ vram_selection_scratch<node_id_type_> carve_selection_scratch(
    vram_vector_cache<fragment_type_> cache, u32_t rows) noexcept {
    return vram_selection_scratch<node_id_type_>::carve(reinterpret_cast<byte_t*>(cache.row(rows)), rows);
}

/** Generic cross-lane reduction: folds sub-warp partials of width @p lanes_per_row, a warp-uniform
 *  power of two, down to the leader lane. One tree serves every kit. */
template <a_vram_warp warp_type_, typename dot_type_>
__device__ __forceinline__ dot_type_ vram_reduce(dot_type_ partial, u32_t lanes_per_row) noexcept {
    for (u32_t offset = lanes_per_row / 2; offset; offset >>= 1)
        partial += warp_type_::shuffle_down(partial, offset, lanes_per_row);
    return partial;
}

/** The bits of an f32 infinity, above every finite magnitude's and below every NaN's. */
constexpr u32_t vram_f32_infinity_bits_k = 0x7F800000u;

/** The largest of every lane's @p value. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ u32_t vram_reduce_max(u32_t value) noexcept {
    for (u32_t mask = warp_type_::width_k / 2; mask; mask >>= 1)
        value = max_of(value, warp_type_::shuffle_xor(value, mask));
    return value;
}

/** The bits of the largest magnitude in the f32 @p row across the block that @p dtype_ can hold,
 *  classified per value before the reduction: a NaN counts as zero, an infinity as
 *  @c vram_f32_infinity_bits_k, and for an unsigned @p dtype_ a negative as zero. Every thread of
 *  the block must call it. */
template <a_vram_warp warp_type_, nk_dtype_t dtype_>
__device__ __forceinline__ u32_t vram_block_absmax(f32_t const* row, std::size_t columns) noexcept {
    __shared__ u32_t partials[1024 / warp_type_::width_k];
    constexpr bool unsigned_k = dtype_ == nk_u8_k || dtype_ == nk_u4_k;
    u32_t const warps = blockDim.x / warp_type_::width_k;
    u32_t largest = 0;
    for (std::size_t column = threadIdx.x; column < columns; column += blockDim.x) {
        u32_t const bits = __float_as_uint(row[column]);
        u32_t const magnitude = unsigned_k && (bits >> 31) ? 0u : bits & 0x7FFFFFFFu;
        largest = max_of(largest, magnitude > vram_f32_infinity_bits_k ? 0u : magnitude);
    }
    largest = vram_reduce_max<warp_type_>(largest);
    if (threadIdx.x % warp_type_::width_k == 0) partials[threadIdx.x / warp_type_::width_k] = largest;
    __syncthreads();
    largest = partials[0];
    for (u32_t warp = 1; warp < warps; ++warp) largest = max_of(largest, partials[warp]);
    __syncthreads();
    return largest;
}

/** The integer dtypes an angular VRAM index narrows into through @c vram_absmax_cast. */
template <nk_dtype_t dtype_>
concept an_absmax_integer_dtype = dtype_ == nk_i8_k || dtype_ == nk_u8_k || dtype_ == nk_i4_k || dtype_ == nk_u4_k;

/** Narrows one launch's f32 rows into the integer @p dtype_ with each row's largest magnitude at
 *  the type's top, one block per row, as the CPU kits do: NumKong's device integer RMS-casts read
 *  integer dots, and an angular index is blind to magnitude. Unsigned types scale by the largest
 *  positive value, so negatives saturate at zero; a row of zeros or holding an infinity narrows to
 *  zeros, and NaNs to zero. Each thread stores a byte of a packed 4-bit row, even column low. */
template <a_vram_warp warp_type_, nk_dtype_t dtype_>
__device__ __forceinline__ void vram_absmax_cast(vram_narrow_t const& arguments) noexcept {
    constexpr bool packed_k = dtype_ == nk_i4_k || dtype_ == nk_u4_k;
    constexpr f32_t bottom_k = dtype_ == nk_i8_k ? -128.0f : dtype_ == nk_i4_k ? -8.0f : 0.0f;
    constexpr f32_t top_k = dtype_ == nk_i8_k ? 127.0f : dtype_ == nk_u8_k ? 255.0f : dtype_ == nk_i4_k ? 7.0f : 15.0f;
    for (nk_size_t row = blockIdx.x; row < arguments.vectors; row += gridDim.x) {
        f32_t const* const x = advance_bytes<f32_t>(arguments.x, row * arguments.x_stride);
        nk_u8_t* const y = advance_bytes<nk_u8_t>(arguments.y, row * arguments.y_stride);
        u32_t const largest_bits = vram_block_absmax<warp_type_, dtype_>(x, arguments.columns);
        f32_t const largest = __uint_as_float(largest_bits);
        // Dividing first keeps rows under about 3.7e-37, whose reciprocal overflows, finite
        bool const spread = largest_bits != 0 && largest_bits < vram_f32_infinity_bits_k;
        auto const code = [&](nk_size_t column) noexcept -> nk_i32_t {
            f32_t const scaled = spread ? x[column] / largest * top_k : 0.0f;
            return nk_cast_rint_f32_simt_(scaled, bottom_k, top_k);
        };
        if constexpr (packed_k) {
            for (nk_size_t pair = threadIdx.x; pair * 2 < arguments.columns; pair += blockDim.x) {
                nk_i32_t const low = code(pair * 2);
                nk_i32_t const high = pair * 2 + 1 < arguments.columns ? code(pair * 2 + 1) : 0;
                y[pair] = nk_u8_t(((high & 0x0F) << 4) | (low & 0x0F));
            }
        }
        else {
            for (nk_size_t column = threadIdx.x; column < arguments.columns; column += blockDim.x)
                y[column] = nk_u8_t(code(column));
        }
    }
}

/** Narrows one launch's f32 rows into bits set where a value is above zero, one block per row, as
 *  the CPU kits do. */
__device__ __forceinline__ void vram_sign_cast(vram_narrow_t const& arguments) noexcept {
    for (nk_size_t row = blockIdx.x; row < arguments.vectors; row += gridDim.x) {
        f32_t const* const x = advance_bytes<f32_t>(arguments.x, row * arguments.x_stride);
        nk_u8_t* const y = advance_bytes<nk_u8_t>(arguments.y, row * arguments.y_stride);
        for (nk_size_t byte = threadIdx.x; byte * 8 < arguments.columns; byte += blockDim.x) {
            u32_t bits = 0;
            for (nk_size_t bit = 0; bit != 8 && byte * 8 + bit < arguments.columns; ++bit)
                bits |= u32_t(x[byte * 8 + bit] > 0.0f) << bit;
            y[byte] = nk_u8_t(bits);
        }
    }
}

/** The sum across the block of the squares of the f32 @p row, each value first times @p power.
 *  Every thread of the block must call it. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ f32_t vram_block_sumsq(f32_t const* row, std::size_t columns, f32_t power) noexcept {
    __shared__ f32_t partials[1024 / warp_type_::width_k];
    u32_t const warps = blockDim.x / warp_type_::width_k;
    f32_t sum = 0.0f;
    for (std::size_t column = threadIdx.x; column < columns; column += blockDim.x) {
        f32_t const scaled = row[column] * power;
        sum += scaled * scaled;
    }
    for (u32_t mask = warp_type_::width_k / 2; mask; mask >>= 1) sum += warp_type_::shuffle_xor(sum, mask);
    if (threadIdx.x % warp_type_::width_k == 0) partials[threadIdx.x / warp_type_::width_k] = sum;
    __syncthreads();
    sum = partials[0];
    for (u32_t warp = 1; warp < warps; ++warp) sum += partials[warp];
    __syncthreads();
    return sum;
}

/** The floating dtypes an angular VRAM index narrows into through @c vram_rms_cast. */
template <nk_dtype_t dtype_>
concept a_unit_rms_dtype = dtype_ == nk_f16_k || dtype_ == nk_e4m3_k || dtype_ == nk_e5m2_k || dtype_ == nk_e2m3_k ||
                           dtype_ == nk_e3m2_k;

/** Narrows one launch's f32 rows into the floating @p dtype_ at unit RMS, one block per row, with
 *  the scales and converters of NumKong's device RMS-casts, whole kernels that no other kernel can
 *  call. Its sums may round otherwise, so a value on an edge may land one code away. */
template <a_vram_warp warp_type_, nk_dtype_t dtype_>
    requires a_unit_rms_dtype<dtype_>
__device__ __forceinline__ void vram_rms_cast(vram_narrow_t const& arguments) noexcept {
    using raw_t = typename nk::type_for<dtype_>::type::raw_t;
    for (nk_size_t row = blockIdx.x; row < arguments.vectors; row += gridDim.x) {
        f32_t const* const x = advance_bytes<f32_t>(arguments.x, row * arguments.x_stride);
        raw_t* const y = advance_bytes<raw_t>(arguments.y, row * arguments.y_stride);
        f32_t sum = vram_block_sumsq<warp_type_>(x, arguments.columns, 1.0f);
        f32_t const power = nk_each_rms_scale_f32_simt_(sum, arguments.epsilon);
        if (power != 1.0f) sum = vram_block_sumsq<warp_type_>(x, arguments.columns, power);
        f32_t scale, factor;
        nk_each_inverse_rms_f32_simt_(sum, arguments.columns, arguments.epsilon * power * power, &scale, &factor);
        scale *= power;
        for (nk_size_t column = threadIdx.x; column < arguments.columns; column += blockDim.x) {
            f32_t const normalized = x[column] * scale * factor;
            if constexpr (dtype_ == nk_f16_k) nk_f32_to_f16_simt_(&normalized, y + column);
            else if constexpr (dtype_ == nk_e4m3_k) nk_f32_to_e4m3_simt_(&normalized, y + column);
            else if constexpr (dtype_ == nk_e5m2_k) nk_f32_to_e5m2_simt_(&normalized, y + column);
            else if constexpr (dtype_ == nk_e2m3_k) nk_f32_to_e2m3_simt_(&normalized, y + column);
            else nk_f32_to_e3m2_simt_(&normalized, y + column);
        }
    }
}

/** Full-warp reduction of a two-component norms accumulator, {sum,sumsq} for the arithmetic kits
 *  and {popcount,popcount} for the binary ones, in one step per component where the scan kit sums
 *  its integers so. */
template <a_vram_warp warp_type_, typename scan_type_, typename pair_type_>
__device__ __forceinline__ pair_type_ vram_reduce_norms(pair_type_ partial) noexcept {
    if constexpr (requires { scan_type_::warp_sum(partial.x); }) {
        partial.x = scan_type_::warp_sum(partial.x);
        partial.y = scan_type_::warp_sum(partial.y);
    }
    else {
#pragma unroll warp_type_::width_log2_k
        for (u32_t step = 0; step != warp_type_::width_log2_k; ++step) {
            u32_t const offset = warp_type_::width_k >> (step + 1);
            partial.x += warp_type_::shuffle_down(partial.x, offset);
            partial.y += warp_type_::shuffle_down(partial.y, offset);
        }
    }
    return partial;
}

/** Rebroadcasts lane 0's reduced norms to every lane - values that feed
 *  lane-divergent control flow must be warp-uniform. */
template <a_vram_warp warp_type_, typename pair_type_>
__device__ __forceinline__ pair_type_ vram_broadcast_norms(pair_type_ reduced) noexcept {
    reduced.x = warp_type_::shuffle(reduced.x, 0);
    reduced.y = warp_type_::shuffle(reduced.y, 0);
    return reduced;
}

/** How every vector row a view reads is laid out and scored: the fragment stride, the code
 *  fragments and the lanes covering one row, and the metric. */
struct vram_row_geometry_t {

    /** Fragments per vector row - the stride of the vectors: its packed bytes, a block-scaled row's
     *  scales included, rounded up to whole fragments, tail bytes zeroed. */
    u32_t fragments_per_row;

    /** Code fragments per vector row a kit dots: its fragments, or a block-scaled row's codes
     *  alone, the last of them half codes where the dimensions are an odd multiple of 16. */
    u32_t code_fragments_per_row;

    /** Bytes from a row's start to its block scales, which @ref vram_steps reads beside each code
     *  fragment; the whole packed row for a dtype without them. */
    u32_t scales_offset;

    /** Lanes cooperating on one row while scoring: the smallest power of two covering
     *  @c code_fragments_per_row, capped at the warp width. */
    u32_t lanes_per_row;

    /** Code fragments each of those lanes reads to cover one full row. */
    u32_t code_fragments_per_lane;

    /** Fixed-point reciprocal of @c fragments_per_row, the ceiling of 2^shift over it at
     *  @ref vram_fragment_reciprocal_shift_k, so flat fragment indices split without division;
     *  never below the quotient, and at most one above it for every index under 2^31, which
     *  @c row_of_fragment corrects. */
    u32_t fragments_per_row_magic;

    /** The metric the kit's epilogue finalizes dots into - runtime, so one kernel serves every
     *  metric. */
    nk_kernel_kind_t kernel;

    /** The staged row holding @p flat_fragment, a fragment's index across all rows, exact for every
     *  index under 2^31, so for any cache a slice under 4 GB fits. */
    __device__ __forceinline__ u32_t row_of_fragment(u32_t flat_fragment) const noexcept {
        u32_t const row = static_cast<u32_t>((static_cast<u64_t>(flat_fragment) * fragments_per_row_magic) >>
                                             vram_fragment_reciprocal_shift_k);
        return row - (row * fragments_per_row > flat_fragment);
    }
    __device__ __forceinline__ u32_t fragment_in_row(u32_t flat_fragment, u32_t row) const noexcept {
        return flat_fragment - row * fragments_per_row;
    }
};

/** Typed views over the device's flat storage, @b [rows,*] each: the packed vectors matrix, the
 *  per-row norms column, and the fixed-capacity neighbors matrix. Under the flat virtual-memory
 *  arena the node ID @b is the location - one multiply, no chunk directory. */
template <a_vram_quads_kit kit_>
struct vram_flat_view {
    using fragment_t = typename kit_::fragment_t;
    using norms_t = typename kit_::norms_t;

    /** Vectors matrix, @b [rows,fragments_per_row] fragments, one aligned row per node. */
    fragment_t* vectors;

    /** Norms column, @b [rows] records, written once pre-publication; null under dot, which reads
     *  none. */
    norms_t* norms;

    /** Neighbors matrix, @b [rows,connectivity] IDs; slot 0 holds the sentinel until the row
     *  publishes. */
    u32_t* neighbors;

    /** Neighbor slots per node: the stride of @c neighbors and the connectivity. */
    u32_t connectivity;

    vram_row_geometry_t geometry;

    /** Rows physically resident on the executing device, feeding the locality telemetry; both zero
     *  when the view spans one device. */
    u32_t resident_begin = 0, resident_end = 0;

    __device__ __forceinline__ fragment_t vector_for(node_id_t node_id, u32_t fragment_index) const noexcept {
        fragment_t const* const row = vector_span_for(node_id);
        return row[fragment_index];
    }
    __device__ __forceinline__ fragment_t* vector_span_for(node_id_t node_id) const noexcept {
        return vram_row(vectors, node_id, geometry.fragments_per_row);
    }

    /** A row's norms, or zeros from the empty column - a warp-uniform branch on a launch
     *  argument. */
    __device__ __forceinline__ norms_t norm_for(node_id_t node_id) const noexcept {
        return norms ? norms[node_id] : norms_t {};
    }
    __device__ __forceinline__ norms_t& norm_ref_for(node_id_t node_id) const noexcept { return norms[node_id]; }
    __device__ __forceinline__ u32_t* neighbors_for(node_id_t node_id) const noexcept {
        return vram_row(neighbors, node_id, connectivity);
    }
};

/** The shards of one fold bin as one storage: a bin ID keeps its shard's place in the bin from bit
 *  @c row_bits up and its row below, so one shift finds the shard, whose slabs every device of the
 *  bin maps. The neighbors are the fold's own rows, never a shard's live ones. */
template <a_vram_quads_kit kit_>
struct vram_bin_view {
    using fragment_t = typename kit_::fragment_t;
    using norms_t = typename kit_::norms_t;

    /** Every shard of the bin by its place, resident on the executing device. */
    vram_bin_shard_t const* shards;

    /** Neighbor slots per node, as in @ref vram_flat_view. */
    u32_t connectivity;

    /** The geometry every shard of the bin shares. */
    vram_row_geometry_t geometry;

    /** The low bits of a bin ID, its row in its shard, and their mask; a bin holds two shards at
     *  least, so never all 32. */
    u32_t row_bits;
    u32_t row_mask;

    __device__ __forceinline__ u32_t shard_of(node_id_t node_id) const noexcept { return node_id >> row_bits; }
    __device__ __forceinline__ u32_t row_of(node_id_t node_id) const noexcept { return node_id & row_mask; }

    __device__ __forceinline__ fragment_t vector_for(node_id_t node_id, u32_t fragment_index) const noexcept {
        fragment_t const* const row = vector_span_for(node_id);
        return row[fragment_index];
    }
    __device__ __forceinline__ fragment_t* vector_span_for(node_id_t node_id) const noexcept {
        return vram_row(reinterpret_cast<fragment_t*>(shards[shard_of(node_id)].vectors), row_of(node_id),
                        geometry.fragments_per_row);
    }

    /** A row's norms, or zeros where the shards keep none - every shard alike. */
    __device__ __forceinline__ norms_t norm_for(node_id_t node_id) const noexcept {
        norms_t const* const norms = reinterpret_cast<norms_t const*>(shards[shard_of(node_id)].norms);
        return norms ? norms[row_of(node_id)] : norms_t {};
    }
    __device__ __forceinline__ u32_t* neighbors_for(node_id_t node_id) const noexcept {
        return vram_row(shards[shard_of(node_id)].neighbors, row_of(node_id), connectivity);
    }
};

/** One warp's staged batch: candidate IDs, then the scored nodes and native dots of up to a
 *  lane-width of them. */
template <a_vram_quads_kit kit_, a_vram_warp warp_type_>
struct vram_gathered {

    /** Candidate node IDs of a round's staging, two warp-widths: the scored batch, then the carry
     *  toward the next one; a builder caches its selection's in its own scratch. */
    u32_t ids[2 * warp_type_::width_k];

    /** The scored nodes of one batch, by batch row. */
    vram_scored_node<node_id_t> scored[warp_type_::width_k];

    /** The native dots of one batch, parallel to @c scored. */
    typename kit_::dot_t dots[warp_type_::width_k];
};

/** Graph products of one query row as a device fold: each scored batch appends its node IDs and
 *  native dots to the row until it fills, while @c scored keeps counting past it. */
template <a_vram_quads_kit kit_, a_vram_warp warp_type_>
struct vram_multiply_fold {
    using dot_t = typename kit_::dot_t;

    /** The row's node ID outputs. */
    node_id_t* ids;

    /** The row's product outputs, positionally paired with @c ids. */
    dot_t* products;

    /** The row's width. */
    u32_t wanted;

    /** Pairs written so far, identical on every lane. */
    u32_t written = 0;

    /** Pairs scored, written or not, identical on every lane. */
    u32_t scored = 0;

    __device__ __forceinline__ walk_demand_t absorb(vram_gathered<kit_, warp_type_> const& gathered,
                                                    u32_t gathered_count, u32_t lane) noexcept {
        u32_t const writable = min_of<u32_t>(gathered_count, wanted - written);
        if (lane < writable) {
            ids[written + lane] = gathered.ids[lane];
            products[written + lane] = gathered.dots[lane];
        }
        written += writable;
        scored += gathered_count;
        return walk_demand_t::continue_k;
    }
};

/** This lane's share of the dot of the rows @p first and @p second, laid out as @p geometry says:
 *  every @p lanes th operand from @p lane on, @p operands_in_flight_ of them unrolled. */
template <a_vram_quads_kit kit_, u32_t operands_in_flight_>
__device__ __forceinline__ typename kit_::dot_t vram_rows_dot(typename kit_::fragment_t const* first,
                                                              typename kit_::fragment_t const* second,
                                                              vram_row_geometry_t const& geometry, u32_t lane,
                                                              u32_t lanes) noexcept {
    using steps_t = vram_steps<kit_>;
    typename kit_::dot_t dot {};
#pragma unroll operands_in_flight_
    for (u32_t operand = lane; operand < geometry.code_fragments_per_row; operand += lanes)
        dot = kit_::accumulate_dot(steps_t::load_step(first, geometry.scales_offset, operand),
                                   steps_t::load_step(second, geometry.scales_offset, operand), dot);
    return dot;
}

/** One step's operands of @p row from @p first_operand on: the adjacent fragments @p load_type_
 *  spans in one request, or the kit's own operand. */
template <a_vram_quads_kit kit_, typename load_type_>
__device__ __forceinline__ load_type_ vram_load_step(typename kit_::fragment_t const* row, u32_t scales_offset,
                                                     u32_t first_operand) noexcept {
    if constexpr (nk::a_block_scaled_dtype<typename kit_::scalar_t>)
        return {vram_steps<kit_>::load_step(row, scales_offset, first_operand)};
    else return *reinterpret_cast<load_type_ const*>(row + first_operand);
}

/** Adds one step's dots into @p accumulators: each gathered slot's @p loaded operands against the
 *  query's operands from @p first_operand on, each query operand loaded once for every slot: a
 *  walk's widened query as it is, or a row as rows read. */
template <a_vram_quads_kit kit_, u32_t fragments_per_load_, u32_t slots_, typename load_type_, typename query_type_>
__device__ __forceinline__ void vram_accumulate_step(load_type_ const (&loaded)[slots_], query_type_ const* query_span,
                                                     u32_t scales_offset, u32_t first_operand,
                                                     typename kit_::dot_t (&accumulators)[slots_]) noexcept {
    using steps_t = vram_steps<kit_>;
    constexpr bool row_query_k = std::is_same_v<query_type_, typename kit_::fragment_t>;
    using query_value_t = std::conditional_t<row_query_k, typename steps_t::step_vec_t, query_type_>;
#pragma unroll fragments_per_load_
    for (u32_t fragment = 0; fragment != fragments_per_load_; ++fragment) {
        query_value_t query_value;
        if constexpr (row_query_k)
            query_value = steps_t::load_step(query_span, scales_offset, first_operand + fragment);
        else query_value = query_span[first_operand + fragment];
#pragma unroll slots_
        for (u32_t slot = 0; slot != slots_; ++slot)
            accumulators[slot] = kit_::accumulate_dot(loaded[slot].operands[fragment], query_value, accumulators[slot]);
    }
}

/**
 *  @brief Scores the batch @p batch_ids points at, writing each row's scored node and native dot to
 *      @p gathered.
 *
 *  A sub-warp of @c lanes_per_row lanes owns one row, re-reading the query from its span each step,
 *  so no register budget caps the dimensions. A lane whose row lies past the batch re-reads the
 *  batch's first row instead of taking a guard, since guards around each gather slot would split
 *  the slots' dot chains, which the float kits need interleaved. Each lane finalizes its own row,
 *  so the metric's epilogue runs once per lane. Plain loads are safe: every staged ID came through
 *  an acquiring slot-0 read.
 *
 *  The query is a walk's own, widened once by its staging, or a row, read as rows are.
 *
 *  Each lane loads @p fragments_per_load_ adjacent fragments a step, the schedule's load width: the
 *  lanes per row shrink while one step still spans the row, and the steps shrink past it. A wider
 *  load needs every row aligned to it, so rows of another stride score one fragment at a time, and
 *  so do the rows of a kit with its own operand.
 *
 *  @return This lane's scored entry, or the sentinel on lanes past @p gathered_count.
 */
template <a_vram_quads_kit kit_, typename schedule_, u32_t resident_blocks_,
          u32_t fragments_per_load_ =
              nk::a_block_scaled_dtype<typename kit_::scalar_t> ? 1u : schedule_::fragments_per_load_k,
          typename storage_, typename query_type_>
__device__ __forceinline__ vram_scored_node<node_id_t> vram_score_batch( //
    storage_ const& storage, query_type_ const* query_span, typename kit_::norms_t query_state, u32_t const* batch_ids,
    u32_t gathered_count, vram_gathered<kit_, typename schedule_::warp_t>& gathered, u32_t lane) noexcept {

    using warp_t = typename schedule_::warp_t;
    using fragment_t = typename kit_::fragment_t;
    using step_vec_t = typename vram_steps<kit_>::step_vec_t;
    using dot_t = typename kit_::dot_t;
    static_assert(fragments_per_load_ == 1 || !nk::a_block_scaled_dtype<typename kit_::scalar_t>,
                  "A kit's own operand reads its row beside each fragment, so it loads one fragment at a time");
    if constexpr (fragments_per_load_ != 1)
        if (storage.geometry.code_fragments_per_row % fragments_per_load_ != 0)
            return vram_score_batch<kit_, schedule_, resident_blocks_, 1>(storage, query_span, query_state, batch_ids,
                                                                          gathered_count, gathered, lane);

    // Aligned to its own size, so the compiler issues each lane's load as one request.
    struct alignas(alignof(step_vec_t) * fragments_per_load_) load_t {
        step_vec_t operands[fragments_per_load_];
    };
    // The schedule's concurrent random gathers of a fragment saturate the memory path, so the
    // window spreads them over the resident warps, which a wider load fills with fewer gathers.
    constexpr u32_t gathers_in_flight_k = min_of(vram_max_gathers_in_flight_k,
                                                 schedule_::concurrent_gathers_k /
                                                     (vram_warps_per_block_k * resident_blocks_)) /
                                          fragments_per_load_;
    u32_t const lanes_per_row = storage.geometry.lanes_per_row >= storage.geometry.code_fragments_per_row
                                    ? storage.geometry.lanes_per_row / fragments_per_load_
                                    : storage.geometry.lanes_per_row;
    u32_t const loads_per_lane = divide_round_up(storage.geometry.code_fragments_per_lane, fragments_per_load_);
    u32_t const loads_per_row = storage.geometry.code_fragments_per_row / fragments_per_load_;
    u32_t const lanes_log2 = warp_t::highest_bit(lanes_per_row);
    u32_t const rows_per_gather = warp_t::width_k >> lanes_log2;
    u32_t const lane_in_row = lane & (lanes_per_row - 1);
    u32_t const subwarp = lane >> lanes_log2;
    u32_t const live_slots = divide_round_up(gathered_count * lanes_per_row, warp_t::width_k);
    bool const live = lane < gathered_count;
    // Requested before the rows, so the two round trips overlap.
    typename kit_::norms_t const target_state = live ? storage.norm_for(batch_ids[lane]) : typename kit_::norms_t {};
    u32_t const scales_offset = storage.geometry.scales_offset;
    u32_t const lane_operands = lane_in_row * fragments_per_load_;

    // Slot groups are independent; tiling keeps at most `gathers_in_flight_k` loads live per lane.
#pragma unroll 1
    for (u32_t first_slot = 0; first_slot < live_slots; first_slot += gathers_in_flight_k) {
        fragment_t const* rows[gathers_in_flight_k];
#pragma unroll gathers_in_flight_k
        for (u32_t slot = 0; slot != gathers_in_flight_k; ++slot) {
            u32_t const row = (first_slot + slot) * rows_per_gather + subwarp;
            rows[slot] = storage.vector_span_for(batch_ids[row < gathered_count ? row : 0]);
        }
        dot_t accumulators[gathers_in_flight_k];
#pragma unroll gathers_in_flight_k
        for (u32_t slot = 0; slot != gathers_in_flight_k; ++slot) accumulators[slot] = {};
#pragma unroll 1
        for (u32_t step = 0; step != loads_per_lane; ++step) {
            if (lane_in_row + (step << lanes_log2) >= loads_per_row) continue;
            u32_t const first_operand = lane_operands + (step << lanes_log2) * fragments_per_load_;
            load_t loaded[gathers_in_flight_k];
#pragma unroll gathers_in_flight_k
            for (u32_t slot = 0; slot != gathers_in_flight_k; ++slot)
                loaded[slot] = vram_load_step<kit_, load_t>(rows[slot], scales_offset, first_operand);
            vram_accumulate_step<kit_, fragments_per_load_>(loaded, query_span, scales_offset, first_operand,
                                                            accumulators);
        }
#pragma unroll gathers_in_flight_k
        for (u32_t slot = 0; slot != gathers_in_flight_k; ++slot) {
            // Warp-uniform, so the reduction's full-mask shuffles stay legal.
            if (first_slot + slot >= live_slots) continue;
            dot_t const dot = vram_reduce<warp_t>(accumulators[slot], lanes_per_row);
            u32_t const row = (first_slot + slot) * rows_per_gather + subwarp;
            if (lane_in_row == 0 && row < gathered_count) gathered.dots[row] = dot;
        }
    }
    warp_t::sync();
    if (!live) return vram_scored_node<node_id_t>::sentinel();
    vram_scored_node<node_id_t> const scored = vram_scored_node<node_id_t>::make(
        kit_::distance(storage.geometry.kernel, gathered.dots[lane], query_state, target_state), batch_ids[lane]);
    gathered.scored[lane] = scored;
    return scored;
}

/** What a vendor's schedule binds for one kit: how a walk scores its gathered batch, and how one
 *  warp's candidate rows reach its vector cache in shared memory, a by-reference cache staging
 *  none, apart from the kit's arithmetic. @c score_batch writes what
 *  @ref unum::usearch::dense::vram_score_batch writes for the batch's IDs, its load window sized
 *  for @c resident_blocks_ blocks per multiprocessor. @c stage_rows queues the rows of an ID span
 *  into the cache's leading rows over @c stages_k stages, and @c await_rows waits for at least that
 *  many leading rows for every lane; every staged row is in place before the next staging.
 *  @c keep_diverse runs the greedy diversity prefix @ref unum::usearch::dense::vram_keep_diverse
 *  runs, on the kit's tensor-core tiles where the vendor has them. A schedule is one warp's state
 *  over its @c shared_t in static shared memory, picked by the class like the kit, and names its
 *  warp policy as @c warp_t and its generation's scan kit as @c scan_t. It states its load width as
 *  @c fragments_per_load_k, and its depths as @c concurrent_gathers_k and
 *  @c pairwise_fragments_in_flight_k. */
template <typename schedule_, typename kit_>
concept a_vram_schedule = requires(
    schedule_& schedule, u32_t rows, vram_flat_view<kit_> const& storage,
    typename vram_steps<kit_>::query_step_vec_t const* query_span, typename kit_::norms_t query_state,
    vram_gathered<kit_, typename schedule_::warp_t>& gathered, u32_t lane,
    vram_vector_cache<typename kit_::fragment_t> cache,
    vram_sorted_buffer<typename schedule_::warp_t, node_id_t> const& sorted,
    vram_selection_scratch<node_id_t> selection, typename kit_::norms_t const* candidate_norms, bool& kept_zero,
    vram_telemetry_t& telemetry) {
    typename schedule_::shared_t;
    typename schedule_::warp_t;
    typename schedule_::scan_t;
    { schedule_::stages_k } -> std::convertible_to<u32_t>;
    { schedule_::fragments_per_load_k } -> std::convertible_to<u32_t>;
    { schedule_::concurrent_gathers_k } -> std::convertible_to<u32_t>;
    { schedule_::pairwise_fragments_in_flight_k } -> std::convertible_to<u32_t>;
    schedule.await_rows(rows);
    {
        schedule_::template score_batch<kit_, 1>(storage, query_span, query_state, gathered, rows, lane)
    } -> std::same_as<vram_scored_node<node_id_t>>;
    {
        schedule.template keep_diverse<kit_>(storage, cache, sorted, rows, rows, selection, candidate_norms, kept_zero,
                                             telemetry, lane)
    } -> std::same_as<u32_t>;
};

/** The schedule cascade, the twin of @c quads_ladder: each vendor specializes it under a constraint
 *  on @p caps_, naming the picked @c schedule_t. Schedules state their @c capability_k as kits do,
 *  and the first it admits wins. */
template <nk_capability_t caps_>
struct schedule_ladder;

/** The plain walk's rescoring: none, so every batch stays as the kit scored it. */
struct vram_no_rescoring_t {

    template <a_vram_frontier frontier_>
    __device__ __forceinline__ vram_no_rescoring_t for_query(u32_t,
                                                             vram_warp_context<frontier_> const&) const noexcept {
        return {};
    }
};

/** The insertion and refine walks' rescoring: scores stay as the kit scored them, but a
 *  zero-distance lane enters only while @c frontier 's nearest holds no zero, and only the lowest
 *  such lane of its batch, so a duplicate class spends one rank of the pool instead of all. */
template <a_vram_frontier frontier_>
struct vram_single_zero_rescoring {
    frontier_ const& frontier;

    template <u32_t resident_blocks_, a_vram_quads_kit kit_, a_vram_warp warp_type_>
    __device__ __forceinline__ vram_scored_node<node_id_t> rescore(vram_flat_view<kit_> const&,
                                                                   vram_gathered<kit_, warp_type_>&, u32_t, u32_t lane,
                                                                   vram_scored_node<node_id_t> scored) const noexcept {
        bool const zero = scored.distance() == 0;
        typename warp_type_::mask_t const zeros = warp_type_::ballot(zero);
        bool const held = frontier.nearest().distance() == 0;
        return zero && (held || lane != warp_type_::first(zeros)) ? vram_scored_node<node_id_t>::sentinel() : scored;
    }
};

/** Indexer heads as a device rescoring: each scored dot becomes the score Σₕ wₕ · ReLU(qₕ · k) and its distance
 *  1 − score, the warp scoring the batch once per head exactly as it scored the navigating query. */
template <a_vram_quads_kit kit_, typename schedule_>
struct vram_indexer_rescoring {
    using warp_t = typename schedule_::warp_t;
    using fragment_t = typename kit_::fragment_t;

    /** Every query's heads as staged rows, @b [queries·heads,fragments_per_row], on the device. */
    fragment_t const* heads;

    /** The signed head weights, @b [queries,heads], device-resident. */
    f32_t const* weights;

    /** Heads per query. */
    u32_t heads_count;

    /** Fragments per staged head row. */
    u32_t fragments_per_row;

    template <a_vram_frontier frontier_>
    __device__ __forceinline__ vram_indexer_rescoring for_query(u32_t query_index,
                                                                vram_warp_context<frontier_> const&) const noexcept {
        vram_indexer_rescoring narrowed = *this;
        narrowed.heads = vram_row(heads, query_index, heads_count * fragments_per_row);
        narrowed.weights = vram_row(weights, query_index, heads_count);
        return narrowed;
    }

    template <u32_t resident_blocks_>
    __device__ __forceinline__ vram_scored_node<node_id_t> rescore(vram_flat_view<kit_> const& storage,
                                                                   vram_gathered<kit_, warp_t>& gathered,
                                                                   u32_t gathered_count, u32_t lane,
                                                                   vram_scored_node<node_id_t> scored) const noexcept {
        bool const live = lane < gathered_count;
        f32_t indexed = 0;
        for (u32_t head = 0; head != heads_count; ++head) {
            vram_score_batch<kit_, schedule_, resident_blocks_, 1>(storage, heads + head * fragments_per_row,
                                                                   typename kit_::norms_t {}, gathered.ids,
                                                                   gathered_count, gathered, lane);
            if (live) indexed += weights[head] * std::fmax(static_cast<f32_t>(gathered.dots[lane]), 0.f);
            // The next head's scoring overwrites the dots, so every lane reads its own first.
            warp_t::sync();
        }
        if (!live) return scored;
        gathered.dots[lane] = indexed;
        scored = vram_scored_node<node_id_t>::make(1 - indexed, gathered.ids[lane]);
        gathered.scored[lane] = scored;
        return scored;
    }
};

/** Scores one gathered batch against the query through @p schedule_ under @p resident_blocks_
 *  blocks per multiprocessor, counting it in the walk's telemetry. */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_, a_vram_frontier frontier_>
__device__ __forceinline__ vram_scored_node<node_id_t> vram_score_counted( //
    vram_flat_view<kit_> const& storage, typename vram_steps<kit_>::query_step_vec_t const* query_span,
    typename kit_::norms_t query_state, vram_gathered<kit_, typename schedule_::warp_t>& gathered, u32_t gathered_count,
    vram_warp_context<frontier_>& context, u32_t lane) noexcept {
    using warp_t = typename schedule_::warp_t;
    context.telemetry.scored += gathered_count;
    if (storage.resident_end) {
        bool const counted = lane < gathered_count;
        u32_t const candidate = counted ? gathered.ids[lane] : 0;
        typename warp_t::mask_t const local_mask = warp_t::ballot(counted && candidate >= storage.resident_begin &&
                                                                  candidate < storage.resident_end);
        context.telemetry.local_scored += warp_t::count(local_mask);
        context.telemetry.remote_scored += gathered_count - warp_t::count(local_mask);
    }
    return schedule_::template score_batch<kit_, resident_blocks_>(storage, query_span, query_state, gathered,
                                                                   gathered_count, lane);
}

/** Scores one gathered batch as @ref vram_score_counted does, lets @p rescoring rewrite the scores
 *  under the same count, folds it into the candidates, and hands it to @p fold - whose answer says
 *  whether the walk goes on. */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_, a_vram_frontier frontier_,
          typename fold_, typename rescoring_ = vram_no_rescoring_t>
__device__ __forceinline__ walk_demand_t vram_score_into_frontier( //
    vram_flat_view<kit_> const& storage, typename vram_steps<kit_>::query_step_vec_t const* query_span,
    typename kit_::norms_t query_state, vram_gathered<kit_, typename schedule_::warp_t>& gathered, u32_t gathered_count,
    vram_warp_context<frontier_>& context, u32_t lane, fold_&& fold,
    rescoring_ const& rescoring = rescoring_ {}) noexcept {
    vram_scored_node<node_id_t> staged = vram_score_counted<kit_, schedule_, resident_blocks_>( //
        storage, query_span, query_state, gathered, gathered_count, context, lane);
    // Even a call that changes nothing reorders the register-capped wide walk, so the plain walk makes none.
    if constexpr (!std::is_same_v<rescoring_, vram_no_rescoring_t>)
        staged = rescoring.template rescore<resident_blocks_>(storage, gathered, gathered_count, lane, staged);
    // No dedup: the exact visited set upstream guarantees every ID stages once.
    context.frontier.insert_batch(staged, lane);
    return fold.absorb(gathered, gathered_count, lane);
}

/**
 *  @brief Samples one lane-wide batch of distinct, published landmarks in
 *      @b [sampling_first,sampling_bound) into @p candidate_ids.
 *
 *  The draws are uniform and gated on the slot-0 publication word: a lane meeting an unpublished
 *  row draws again, which ends since a wave admits at most a share of the rows below it, so a draw
 *  is published with probability at least a half, and a lane meeting a visited row steps forward,
 *  for one lap of the range at most.
 *
 *  @param[in] storage The graph's rows.
 *  @param[in] sampling_first The first row of the range sampled.
 *  @param[in] sampling_bound One past the last row of the range sampled.
 *  @param[in,out] visited The rows this walk has scored already.
 *  @param[in] frontier The walk's frontier, asked whether it holds a draw once a saturated visited
 *      set re-scores it.
 *  @param[in,out] random_generator The draw state of this lane.
 *  @param[out] candidate_ids Receives the staged landmarks.
 *  @param[in] lane This lane's index in its warp.
 *  @return The number of staged landmarks; zero once every published row of the range is
 *      visited, or the visited set saturated.
 */
template <a_vram_quads_kit kit_, a_vram_warp warp_type_, a_vram_frontier frontier_>
__device__ __forceinline__ u32_t vram_sample_landmarks( //
    vram_flat_view<kit_> const& storage, node_id_t sampling_first, node_id_t sampling_bound,
    vram_visited_set<warp_type_, node_id_t>& visited, frontier_ const& frontier, splitmix64_t& random_generator,
    u32_t (&candidate_ids)[2 * warp_type_::width_k], u32_t lane) noexcept {

    using warp_t = warp_type_;
    node_id_t const span = sampling_bound - sampling_first;
    uniform_below<node_id_t> const uniform {span};
    node_id_t draw = sampling_first + uniform(random_generator);
    node_id_t steps = 0;
    bool fresh = false;
    u32_t const saturations = visited.saturations_;
    // The trip count is warp-uniform, since every lane takes part in each collective claim, and the
    // lap ends at the set's first saturation, whose claims re-score.
    while (!warp_t::all(fresh || steps == span) && visited.saturations_ == saturations) {
        bool const searching = !fresh && steps != span;
        bool published = false;
        if (searching) {
            vram_neighbors_ref<warp_t, node_id_t> const row {storage.neighbors_for(draw), storage.connectivity};
            published = row.peek_first() != node_id_unknown_k;
        }
        // A saturating claim re-scores, so a draw the frontier holds stages no second copy; every
        // lane takes part in that collective scan.
        bool const drawn = visited.test_and_set(searching && published ? draw : node_id_unknown_k, lane);
        bool const claimed = !(visited.saturations_ != saturations && frontier.holds(draw, lane)) && drawn;
        // An unpublished row draws again; a visited one steps forward, one lap at most.
        bool const stepping = searching && !claimed && published;
        if (searching && !claimed && !published) draw = sampling_first + uniform(random_generator);
        if (stepping) draw = draw + 1 == sampling_bound ? sampling_first : draw + 1;
        steps += stepping;
        fresh = fresh || claimed;
    }
    typename warp_t::mask_t const fresh_mask = warp_t::ballot(fresh);
    u32_t const ordinal = warp_t::count(fresh_mask & warp_t::below(lane));
    if (fresh) candidate_ids[ordinal] = draw;
    warp_t::sync();
    return warp_t::count(fresh_mask);
}

/** Continues a greedy best-first walk toward the query over whatever the frontier holds - one warp,
 *  one traversal, its landmark seeds drawn from @b [sampling_first,sampling_bound); pre-staged
 *  entries compete with them and must already be visited, and each call walks to convergence.
 *  Read-only on the graph: no locks taken, a transiently locked candidate held through one other
 *  expansion and dropped if still locked then, and no neighbor at or past @p first_invisible_id
 *  followed, since a batch's back-links splice its IDs into visible rows before the host turns its
 *  watermark. */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_, a_vram_frontier frontier_,
          typename fold_ = dummy_fold_t, typename rescoring_ = vram_no_rescoring_t>
__device__ __forceinline__ void vram_search_ahead( //
    vram_flat_view<kit_> const& storage, typename vram_steps<kit_>::query_step_vec_t const* query_span,
    typename kit_::norms_t query_state, node_id_t sampling_first, node_id_t sampling_bound,
    node_id_t first_invisible_id, vram_visited_set<typename schedule_::warp_t, node_id_t>& visited,
    vram_gathered<kit_, typename schedule_::warp_t>& gathered, vram_warp_context<frontier_>& context, u32_t lane,
    fold_&& fold = fold_ {}, rescoring_ const& rescoring = rescoring_ {}) noexcept {

    using warp_t = typename schedule_::warp_t;
    frontier_& frontier = context.frontier;
    vram_telemetry_t& telemetry = context.telemetry;

    // The one candidate held for its second look, and the hop it was held at; a drained frontier
    // moves that hop out of reach, so the next iteration looks at once.
    vram_scored_node<node_id_t> held = vram_scored_node<node_id_t>::sentinel();
    u32_t held_at_hop = 0;
    bool seeding = true;
    while (true) {
        if (seeding) {
            u32_t const gathered_count = vram_sample_landmarks<kit_, warp_t>( //
                storage, sampling_first, sampling_bound, visited, frontier, context.random_generator, gathered.ids,
                lane);
            if (!gathered_count) break; // Every published row of the range is already visited.
            if (vram_score_into_frontier<kit_, schedule_, resident_blocks_>( //
                    storage, query_span, query_state, gathered, gathered_count, context, lane, fold, rescoring) ==
                walk_demand_t::sated_k)
                return;
            seeding = false;
        }
        else {
            bool const revisiting = !(held == vram_scored_node<node_id_t>::sentinel()) && telemetry.hops != held_at_hop;
            vram_scored_node<node_id_t> const candidate = revisiting ? held : frontier.pop_nearest(lane);
            if (revisiting) held = vram_scored_node<node_id_t>::sentinel();
            if (candidate == vram_scored_node<node_id_t>::sentinel()) {
                if (!(held == vram_scored_node<node_id_t>::sentinel())) {
                    held_at_hop = ~0u;
                    continue;
                }
                // A drained frontier before an exhausted walk re-seeds, until no published row of
                // the range is left unvisited.
                if (frontier.exhausted()) break;
                seeding = true;
                ++telemetry.restarts;
                continue;
            }
            if (frontier.beyond_radius(candidate)) break;
            ++telemetry.hops;

            // Only the leader reads the racing lock word: per-lane reads could disagree on one
            // unlock, and a value-dependent `continue` would fork the warp across iterations.
            vram_neighbors_ref<warp_t, node_id_t> const row {storage.neighbors_for(candidate.id()),
                                                             storage.connectivity};
            node_id_t first_value = lane == 0 ? row.peek_first() : node_id_unknown_k;
            first_value = warp_t::shuffle(first_value, 0);
            // The shuffle moves the word, not the leader's acquire; the lane barrier orders the
            // other lanes' slot loads after it.
            warp_t::sync();
            if (first_value == node_id_unknown_k) {
                // Held through one other expansion instead of waited on; a second refusal drops it.
                if (revisiting || !(held == vram_scored_node<node_id_t>::sentinel())) ++telemetry.locked_drops;
                else held = candidate, held_at_hop = telemetry.hops;
                continue;
            }
            auto const score = [&](u32_t count) noexcept {
                return vram_score_into_frontier<kit_, schedule_, resident_blocks_>( //
                    storage, query_span, query_state, gathered, count, context, lane, fold, rescoring);
            };
            u32_t pending = 0;
            if (vram_expand_round<warp_t>(frontier, visited, telemetry, storage, candidate, first_value,
                                          context.walk_width, first_invisible_id, held, held_at_hop, gathered.ids,
                                          pending, warp_t::width_k, lane, score) == walk_demand_t::sated_k)
                return;
            // A dense kit pays per score call, not per idle lane, so the round scores what it
            // staged.
            if (pending && score(pending) == walk_demand_t::sated_k) return;
        }
    }
    telemetry.locked_drops += !(held == vram_scored_node<node_id_t>::sentinel());
}

/** Greedy best-first walk from random published landmarks toward the query: a fresh frontier
 *  handed to @ref vram_search_ahead. */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_, a_vram_frontier frontier_,
          typename fold_ = dummy_fold_t, typename rescoring_ = vram_no_rescoring_t>
__device__ __forceinline__ void vram_search_around( //
    vram_flat_view<kit_> const& storage, typename vram_steps<kit_>::query_step_vec_t const* query_span,
    typename kit_::norms_t query_state, node_id_t sampling_bound, node_id_t first_invisible_id,
    vram_visited_set<typename schedule_::warp_t, node_id_t>& visited,
    vram_gathered<kit_, typename schedule_::warp_t>& gathered, vram_warp_context<frontier_>& context, u32_t lane,
    fold_&& fold = fold_ {}, rescoring_ const& rescoring = rescoring_ {}) noexcept {
    context.frontier.clear(lane);
    vram_search_ahead<kit_, schedule_, resident_blocks_>( //
        storage, query_span, query_state, 0, sampling_bound, first_invisible_id, visited, gathered, context, lane, fold,
        rescoring);
}

/**
 *  @brief The greedy diversity prefix over the @p candidates_count candidates @p sorted_candidates
 *      ranks, ascending by distance with ties on the ring, each pair scored as the greedy meets it.
 *
 *  A candidate is kept only when it is closer to the row than to every kept one, and at most one
 *  zero-distance candidate is kept, which @p kept_zero tells. The low @p position_mask bits of a
 *  ranked ID are its cache row, @c selection.candidate_distances holds each cache row's distance to
 *  the row, and @p candidate_norms its norms. Schedules without a tensor-core step run this.
 *
 *  @return The kept count; @c selection.selected_ids holds their cache rows in kept order.
 */
template <a_vram_quads_kit kit_, typename schedule_, typename storage_>
__device__ __forceinline__ u32_t vram_keep_diverse( //
    storage_ const& storage, vram_vector_cache<typename kit_::fragment_t> cache, schedule_& schedule,
    vram_sorted_buffer<typename schedule_::warp_t, node_id_t> const& sorted_candidates, u32_t position_mask,
    u32_t candidates_count, vram_selection_scratch<node_id_t> selection, typename kit_::norms_t const* candidate_norms,
    bool& kept_zero, vram_telemetry_t& telemetry, u32_t lane) noexcept {

    using warp_t = typename schedule_::warp_t;
    u32_t* const selected_ids = selection.selected_ids;
    u32_t selected_count = 0, staged_through = 0;
    // Rolled: unrolled, every candidate would get its own pairwise dot and metric dispatch.
#pragma unroll 1
    for (u32_t order = 0; order < candidates_count && selected_count < storage.connectivity; ++order) {
        u32_t const candidate_index = sorted_candidates.at(order).id() & position_mask;
        // Ties visit rows out of staging order, so the wait covers every row visited so far, the
        // kept ones included.
        staged_through = max_of(staged_through, candidate_index + 1);
        schedule.await_rows(staged_through);
        f32_t const to_query = selection.candidate_distances[candidate_index];
        // A second duplicate of the row would only repeat the first one's links.
        bool diverse = !(to_query == 0 && kept_zero);
        for (u32_t base = 0; base < selected_count && diverse; base += warp_t::width_k) { // Warp-uniform bounds.
            bool lane_diverse = true;
            if (base + lane < selected_count) {
                u32_t const kept_position = selected_ids[base + lane];
                typename kit_::fragment_t const* const candidate_row = cache.staged_row(storage, candidate_index);
                typename kit_::fragment_t const* const kept_row = cache.staged_row(storage, kept_position);
                // Unrolled deeper, the pairwise loops grow the builders by thousands of
                // `accumulate_dot` copies.
                typename kit_::dot_t const accumulator = vram_rows_dot<kit_, schedule_::pairwise_fragments_in_flight_k>(
                    candidate_row, kept_row, storage.geometry, 0, 1);
                f32_t const between = kit_::distance(storage.geometry.kernel, accumulator,
                                                     candidate_norms[candidate_index], candidate_norms[kept_position]);
                lane_diverse = between >= to_query;
            }
            telemetry.scored += min_of(selected_count - base, warp_t::width_k);
            diverse = warp_t::all(lane_diverse);
        }
        if (diverse) {
            kept_zero |= to_query == 0;
            if (lane == 0) selected_ids[selected_count] = candidate_index;
            ++selected_count;
            warp_t::sync();
        }
    }
    return selected_count;
}

/**
 *  @brief Greedy diversity selection over all of the walk's @p selection_nodes candidates,
 *      ascending, for the row @p node_id.
 *
 *  A candidate is kept only when it is closer to the query than to every kept neighbor, so
 *  neighbors spread across directions; the kept neighbors are ascending by construction. Equal
 *  distances order on the hashed ring around @p node_id, and at most one zero-distance candidate
 *  is kept, by diversity or backfill.
 *
 *  @return The kept count; @p selection.selected_ids holds that many node IDs on return.
 */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, a_vram_frontier frontier_>
__device__ __forceinline__ u32_t vram_select_diverse( //
    vram_flat_view<kit_> const& storage, node_id_t node_id, vram_vector_cache<typename kit_::fragment_t> cache,
    u32_t selection_nodes, schedule_& schedule, typename kit_::norms_t* candidate_norms,
    vram_selection_scratch<node_id_t> selection, vram_warp_context<frontier_>& context, u32_t lane) noexcept {

    using warp_t = typename schedule_::warp_t;
    using scored_node_t = vram_scored_node<node_id_t>;
    u32_t* const selected_ids = selection.selected_ids;
    u32_t* const candidate_ids = selection.candidate_ids;

    // Stage the candidates' IDs and distances by rank & cache their vectors and norms.
    u32_t candidates_count = 0;
    context.frontier.for_each_rank(selection_nodes, lane, [&](u32_t rank, scored_node_t entry) noexcept {
        bool const live = rank < selection_nodes && !(entry == scored_node_t::sentinel());
        if (live) {
            candidate_ids[rank] = entry.id();
            selection.candidate_distances[rank] = entry.distance();
        }
        candidates_count += warp_t::count(warp_t::ballot(live));
    });
    warp_t::sync();
    schedule.stage_rows(storage, cache, candidate_ids, candidates_count, lane);
    for (u32_t row = lane; row < candidates_count; row += warp_t::width_k)
        candidate_norms[row] = storage.norm_for(candidate_ids[row]);
    warp_t::sync();

    // Re-sort by distance, ties on the ring around the row, while the rows copy in; the low bits
    // keep the cache position.
    u32_t const position_mask = ~0u >> warp_t::leading_zeros(selection_nodes);
    vram_sorted_buffer<warp_t, node_id_t> sorted_candidates {selection.scored_entries, 0, selection_nodes};
    for (u32_t base = 0; base < candidates_count; base += warp_t::width_k) {
        u32_t const position = base + lane, batch_count = min_of(candidates_count - base, warp_t::width_k);
        scored_node_t const keyed =
            lane < batch_count
                ? scored_node_t::make(selection.candidate_distances[position],
                                      (ring_offset(candidate_ids[position], node_id) & ~position_mask) | position)
                : scored_node_t::sentinel();
        sorted_candidates.insert_batch(sort_lanes<warp_t>(keyed, lane), batch_count, lane);
    }

    // The greedy prefix, on tensor-core tiles where the kit has them.
    bool kept_zero = false;
    u32_t selected_count = schedule.template keep_diverse<kit_>( //
        storage, cache, sorted_candidates, position_mask, candidates_count, selection, candidate_norms, kept_zero,
        context.telemetry, lane);
    // The cache outlives this selection, so no staged copy may still be writing into it.
    schedule.await_rows(candidates_count);
    // The slots diversity leaves empty take the nearest rejected candidates, as the CPU's `select_diverse` does:
    // on a dot graph, whose hubs reject one another, a row of diverse picks alone is a handful of links.
    u32_t const diverse_count = selected_count;
    for (u32_t order = 0, matched = 0; order < candidates_count && selected_count < storage.connectivity; ++order) {
        u32_t const candidate_index = sorted_candidates.at(order).id() & position_mask;
        if (matched != diverse_count && selected_ids[matched] == candidate_index) {
            ++matched;
            continue;
        }
        if (kept_zero && selection.candidate_distances[candidate_index] == 0) continue;
        if (lane == 0) selected_ids[selected_count] = candidate_index;
        ++selected_count;
        warp_t::sync();
    }
    // Rewrite the kept positions as node IDs in place - the caller links to nodes, not cache rows.
    warp_t::sync();
    for (u32_t slot = lane; slot < selected_count; slot += warp_t::width_k)
        selected_ids[slot] = candidate_ids[selected_ids[slot]];
    warp_t::sync();
    return selected_count;
}

/** Geometry & storage pointers one insertion launch operates on. Every storage row an assignable
 *  new_node_id can touch is mapped and sentinel-filled ahead of the launch. */
template <a_vram_quads_kit kit_>
struct vram_build_view {
    vram_flat_view<kit_> storage;

    /** Incoming vectors, @b [rows,fragments_per_row] in assigned-ID order, device-resident. */
    typename kit_::fragment_t const* staging;

    /** IDs strictly below this bound may be claimed & inserted by this launch. */
    u32_t end_id;

    /** Bytes of the per-warp dynamic-shared slice: the query span, grown to fit the candidate
     *  cache and the re-selection spans; zero when the arena shape holds them instead. */
    u32_t scratch_bytes_per_warp;

    /** Candidates the launch's warps cache, as the host sized them: all of an insert's walk
     *  candidates, or a back-link round's re-selection rows. */
    u32_t selection_nodes;

    /** The batch's base ID: staging row 0 goes there, and the warps assign themselves offsets
     *  within @b [first_id,end_id). */
    node_id_t first_id;

    /** The traversal arena every warp carves its slice from. */
    byte_t* arena;

    /** Shape of one warp's slice: the exact visited set, the arena frontier's tail on the rung past
     *  the register ladder, and the builders' scratch when shared memory cannot fit it. */
    vram_arena_shape_t arena_shape;

    /** The arena frontier's expansion budget on the rung past the register ladder; the ladder's
     *  rungs ignore it. */
    u32_t expansion;

    /** The context's epoch floor at launch: batch-local epochs ride above it, so stale arena slots
     *  compare older and a warm arena is never re-zeroed. */
    u32_t epoch_base;

    /** The index's published-row count, advanced at each slot-0 release and read by the host; it
     *  implies nothing about @b which rows. */
    u32_t* published_rows;
    vram_telemetry_block_t* telemetry;

    /** Rows of the batch warps have assigned themselves so far, zeroed per launch. */
    u32_t* assigned_nodes;

    /** Each node's last pick an appended node of the launch made, @b [rows], unknown for none; pick
     *  @b p is appended node @c first_id + p / connectivity, its slot p % connectivity. */
    u32_t* link_heads;

    /** The pick each pick was threaded before, @b [launch rows,connectivity]. */
    u32_t* link_next;

    /** The nodes picked by any appended node, each once, and their count, zeroed per launch. */
    u32_t* touched_ids;
    u32_t* touched_count;
};

/** Inputs & outputs of one search launch: a batch of queries in, the nearest IDs and - when
 *  requested - their distances out, both ascending per query. */
template <a_vram_quads_kit kit_>
struct vram_search_view {
    vram_flat_view<kit_> storage;

    /** The query rows, @c queries_stride fragments apart, device-resident. */
    typename kit_::fragment_t const* queries;

    u32_t queries_count;

    /** Fragments from one query row to the next: a row's own, or every head of a token where an
     *  attend navigates by its first head. */
    u32_t queries_stride;

    /** The watermark snapshotted at launch: landmarks are drawn below it and no neighbor at or past
     *  it is followed, while the walk still gates on slot-0 words, which concurrent insertions
     *  publish. */
    u32_t sampling_bound;

    /** Bytes of the per-warp dynamic-shared slice - the query span. */
    u32_t scratch_bytes_per_warp;

    /** Bytes of the query span as the host padded it, where a walk's own scratch starts. */
    u32_t query_span_bytes;

    /** Requested expansion; past the register ladder it is the wide walk's budget and sizes the
     *  arena's spill tail. */
    u32_t expansion;

    /** The traversal arena every warp carves its slice from. */
    byte_t* arena;

    /** Shape of one warp's slice: the exact visited set, then the wide frontier's spill tail. */
    vram_arena_shape_t arena_shape;

    /** The context's epoch floor at launch - see the build view's twin. */
    u32_t epoch_base;
    vram_telemetry_block_t* telemetry;

    /** Queries of the batch warps have assigned themselves so far, zeroed per launch. */
    u32_t* assigned_queries;

    /** Walks the device runs at once on the launch's rung: multiprocessors × resident blocks ×
     *  warps per block. */
    u32_t concurrent_walks;

    /** Rows whose neighbors fill a walk's candidates, the widest round a walk expands. */
    u32_t filling_nodes;

    /** Row ranges a scan splits the visible rows into, which its merge folds back per query. */
    u32_t scan_ranges;
};

/** Inserts the node identified by @p new_node_id: writes the payload and norms, walks the published
 *  graph, selects diverse neighbors, publishes with one release store, then back-links them - one
 *  warp per node. */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_, a_vram_frontier frontier_>
__device__ __forceinline__ void vram_insert_one( //
    vram_build_view<kit_> const& view, node_id_t new_node_id,
    vram_visited_set<typename schedule_::warp_t, node_id_t>& visited,
    typename vram_steps<kit_>::query_step_vec_t* query_span, vram_vector_cache<typename kit_::fragment_t> cache,
    schedule_& schedule, vram_selection_scratch<node_id_t> selection, typename kit_::norms_t* candidate_norms,
    vram_gathered<kit_, typename schedule_::warp_t>& gathered, vram_warp_context<frontier_>& context,
    u32_t lane) noexcept {

    using warp_t = typename schedule_::warp_t;
    vram_flat_view<kit_> const& storage = view.storage;

    // One pass writes the payload, derives the norms, and parks the widened query in its span.
    typename kit_::fragment_t const* staging_row = vram_row(view.staging, new_node_id - view.first_id,
                                                            storage.geometry.fragments_per_row);
    typename kit_::fragment_t* owned_row = storage.vector_span_for(new_node_id);
    u32_t const scales_offset = storage.geometry.scales_offset;
    typename kit_::norms_accumulator_t norms_accumulator {};
    for (u32_t fragment = lane; fragment < storage.geometry.fragments_per_row; fragment += warp_t::width_k) {
        owned_row[fragment] = staging_row[fragment];
        if (fragment >= storage.geometry.code_fragments_per_row) continue;
        typename vram_steps<kit_>::step_vec_t const value = vram_steps<kit_>::load_step(staging_row, scales_offset,
                                                                                        fragment);
        query_span[fragment] = vram_steps<kit_>::widen_query_step(value);
        norms_accumulator = kit_::accumulate_norms(value, norms_accumulator);
    }
    norms_accumulator = vram_reduce_norms<warp_t, typename schedule_::scan_t>(norms_accumulator);
    norms_accumulator = vram_broadcast_norms<warp_t>(norms_accumulator);
    typename kit_::norms_t const new_norms = kit_::partials_to_norms(norms_accumulator);
    if (lane == 0 && storage.norms) storage.norm_ref_for(new_node_id) = new_norms;
    typename kit_::norms_t const query_state = new_norms;
    warp_t::sync();

    // Walk the watermark - a virgin index publishes an empty node instead.
    if (new_node_id != 0)
        vram_search_around<kit_, schedule_, resident_blocks_>( //
            storage, query_span, query_state, new_node_id, view.end_id, visited, gathered, context, lane,
            dummy_fold_t {}, vram_single_zero_rescoring<frontier_> {context.frontier});
    else context.frontier.clear(lane);

    // The own row needs no lock: no reader arrives before the slot-0 release below flips the sentinel.
    u32_t const selected_count = vram_select_diverse<kit_>( //
        storage, new_node_id, cache, view.selection_nodes, schedule, candidate_norms, selection, context, lane);
    vram_neighbors_ref<warp_t, node_id_t> const own_neighbors {storage.neighbors_for(new_node_id),
                                                               storage.connectivity};
    for (u32_t slot = lane; slot < selected_count; slot += warp_t::width_k)
        if (slot > 0) own_neighbors.store_slot(slot, selection.selected_ids[slot]);
    warp_t::sync();
    node_id_t const first_link = selected_count ? selection.selected_ids[0] : new_node_id;
    if (lane == 0) {
        own_neighbors.unlock(first_link); // A self-loop encodes published-empty.
        // A tally for the host; the slot-0 release above is what publishes the row.
        warp_t::fetch_add_relaxed(*view.published_rows, 1u);
    }

    // Only now - published, no locks held - thread the picks onto their targets' chains, which the
    // wave's back-link launch merges.
    for (u32_t slot = lane; slot < selected_count; slot += warp_t::width_k) {
        node_id_t const target = selection.selected_ids[slot];
        u32_t const pick = (new_node_id - view.first_id) * storage.connectivity + slot;
        u32_t const previous = warp_t::exchange_acquire(view.link_heads[target], pick);
        view.link_next[pick] = previous;
        if (previous == node_id_unknown_k)
            view.touched_ids[warp_t::fetch_add_relaxed(*view.touched_count, 1u)] = target;
    }
    warp_t::sync();
}

/**
 *  @brief Ranks the @p candidates_count distinct candidates staged in @c selection.candidate_ids
 *      for @p node_id and keeps their greedy diverse prefix, as every re-selection starts.
 *
 *  Caches the candidates' vectors and norms for the pairwise checks, and the node's own row as the
 *  cache's @p query_row, its last; scores every candidate against the node into
 *  @c selection.candidate_distances; sorts them ascending into @c selection.scored_entries, ties
 *  on the ring around the node, the low bits of each sorted ID its cache row; then keeps those
 *  closer to the node than to every kept one, at most one at zero distance, as @p kept_zero says
 *  of the kept ones.
 *
 *  @return The kept count; @c selection.selected_ids holds their cache rows in kept order.
 */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_, typename storage_>
__device__ __forceinline__ u32_t vram_rank_diverse( //
    storage_ const& storage, node_id_t node_id, u32_t candidates_count,
    vram_vector_cache<typename kit_::fragment_t> cache, u32_t query_row, schedule_& schedule,
    typename kit_::norms_t* candidate_norms, vram_selection_scratch<node_id_t> selection,
    vram_gathered<kit_, typename schedule_::warp_t>& gathered, vram_telemetry_t& telemetry, bool& kept_zero,
    u32_t lane) noexcept {

    using warp_t = typename schedule_::warp_t;
    u32_t* const candidate_ids = selection.candidate_ids;
    typename kit_::norms_t const query_state = storage.norm_for(node_id);

    // Cache the candidate vectors & norms for the pairwise diversity checks, and the node's own
    // row, so the copies finish while the candidates are scored.
    schedule.stage_rows(storage, cache, candidate_ids, candidates_count, lane);
    cache.template place_row<warp_t>(storage, query_row, node_id, lane);
    for (u32_t cache_row = lane; cache_row < candidates_count; cache_row += warp_t::width_k)
        candidate_norms[cache_row] = storage.norm_for(candidate_ids[cache_row]);
    warp_t::sync();
    typename kit_::fragment_t const* const node_span = cache.staged_row(storage, query_row);

    // Score every candidate against the node & sort ascending, ties on the ring around the node;
    // the IDs' low bits are cache-row indices.
    telemetry.scored += candidates_count;
    u32_t const position_mask = ~0u >> warp_t::leading_zeros(query_row);
    vram_sorted_buffer<warp_t, node_id_t> sorted_candidates {selection.scored_entries, 0, query_row};
    for (u32_t base = 0; base < candidates_count; base += warp_t::width_k) {
        u32_t const position = base + lane, batch_count = min_of(candidates_count - base, warp_t::width_k);
        vram_scored_node<node_id_t> const scored = vram_score_batch<kit_, schedule_, resident_blocks_, 1>( //
            storage, node_span, query_state, candidate_ids + base, batch_count, gathered, lane);
        vram_scored_node<node_id_t> const sorted_batch = sort_lanes<warp_t>(
            lane < batch_count
                ? vram_scored_node<node_id_t>::make(
                      scored.distance(), (ring_offset(candidate_ids[position], node_id) & ~position_mask) | position)
                : vram_scored_node<node_id_t>::sentinel(),
            lane);
        sorted_candidates.insert_batch(sorted_batch, batch_count, lane);
        if (lane < batch_count) selection.candidate_distances[position] = scored.distance();
    }

    // The diversity checks visit the rows by distance, so every row is copied first.
    schedule.await_rows(candidates_count);
    warp_t::sync();

    // The greedy prefix, on tensor-core tiles where the kit has them.
    return schedule.template keep_diverse<kit_>( //
        storage, cache, sorted_candidates, position_mask, candidates_count, selection, candidate_norms, kept_zero,
        telemetry, lane);
}

/**
 *  @brief Re-selects one node's neighbors from the @p candidates_count distinct candidates staged
 *      in @c selection.candidate_ids.
 *
 *  The diversity heuristic of @ref unum::usearch::dense::vram_rank_diverse runs over them,
 *  backfilled with the nearest pruned ones, and writes them in its live row slot by slot, so a
 *  concurrent walk reads every slot whole. The node's own row is the cache's @p query_row, its
 *  last, and the first @p incumbents candidates are the members its live row holds.
 *
 *  @return Whether a candidate past them was kept: a member the row lacked.
 */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_, typename storage_>
__device__ __forceinline__ bool vram_reselect_staged( //
    storage_ const& storage, node_id_t node_id, u32_t candidates_count, u32_t incumbents,
    vram_vector_cache<typename kit_::fragment_t> cache, u32_t query_row, schedule_& schedule,
    typename kit_::norms_t* candidate_norms, vram_selection_scratch<node_id_t> selection,
    vram_gathered<kit_, typename schedule_::warp_t>& gathered, vram_telemetry_t& telemetry, u32_t lane) noexcept {

    using warp_t = typename schedule_::warp_t;
    u32_t* const candidate_ids = selection.candidate_ids;
    u32_t* const selected_ids = selection.selected_ids;
    bool kept_zero = false;
    u32_t refined_count = vram_rank_diverse<kit_, schedule_, resident_blocks_>( //
        storage, node_id, candidates_count, cache, query_row, schedule, candidate_norms, selection, gathered, telemetry,
        kept_zero, lane);
    u32_t const position_mask = ~0u >> warp_t::leading_zeros(query_row);
    vram_sorted_buffer<warp_t, node_id_t> const sorted_candidates {selection.scored_entries, candidates_count,
                                                                   query_row};

    // Fill the remaining slots with the nearest pruned candidates, past the node's other
    // duplicates. The diverse prefix is a subsequence of the sorted candidates, so one cursor tells
    // a kept candidate from a rejected one.
    u32_t const diverse_count = refined_count;
    for (u32_t merge_index = 0, matched = 0;
         merge_index != sorted_candidates.size_ && refined_count != storage.connectivity; ++merge_index) {
        vram_scored_node<node_id_t> const entry = sorted_candidates.at(merge_index);
        u32_t const candidate_position = entry.id() & position_mask;
        if (matched != diverse_count && selected_ids[matched] == candidate_position) {
            ++matched;
            continue;
        }
        if (kept_zero && entry.distance() == 0) continue;
        if (lane == 0) selected_ids[refined_count] = candidate_position;
        ++refined_count;
        warp_t::sync();
    }

    // Write the final neighbors in the live matrix - the insertion's slot convention - rewriting
    // only the slots that differ.
    warp_t::sync();
    vram_neighbors_ref<warp_t, node_id_t> const live_row {storage.neighbors_for(node_id), storage.connectivity};
    typename warp_t::mask_t gained_mask = 0;
    for (u32_t slot_base = 0; slot_base < storage.connectivity; slot_base += warp_t::width_k) { // Warp-uniform.
        u32_t const slot = slot_base + lane;
        u32_t const value = slot < refined_count ? candidate_ids[selected_ids[slot]]
                            : slot == 0          ? node_id
                                                 : node_id_unknown_k;
        // The incumbents lead the cache rows, so a kept row past them is a member the row lacked.
        gained_mask |= warp_t::ballot(slot < refined_count && selected_ids[slot] >= incumbents);
        if (slot < storage.connectivity && live_row.load_slot(slot) != value) live_row.store_slot(slot, value);
    }
    warp_t::sync();
    return gained_mask != 0;
}

/**
 *  @brief Back-links one node in rounds, so no appended node is dropped.
 *
 *  Each round caches the live row and as many appended nodes as fit before the node's own row at
 *  @p query_row - a fold's @p forward_count @p forward_picks first, whose unknown slots stand
 *  for none, then the chain from the node's @p link_head through @p link_next - skipping any the
 *  round already holds, appends them into the free slots when they all fit, and otherwise
 *  re-selects over both through @ref unum::usearch::dense::vram_reselect_staged; the next round
 *  starts from the row the last one wrote. A chain links picks, pick @b p naming appended node
 *  @b first_id+p/connectivity.
 *
 *  @return Whether a round kept a member its live row lacked.
 */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_, typename storage_>
__device__ __forceinline__ bool vram_back_link_one( //
    storage_ const& storage, node_id_t node_id, u32_t const* forward_picks, u32_t forward_count, u32_t link_head,
    u32_t const* link_next, node_id_t first_id, vram_vector_cache<typename kit_::fragment_t> cache, u32_t query_row,
    schedule_& schedule, typename kit_::norms_t* candidate_norms, vram_selection_scratch<node_id_t> selection,
    vram_gathered<kit_, typename schedule_::warp_t>& gathered, vram_telemetry_t& telemetry, u32_t lane) noexcept {

    using warp_t = typename schedule_::warp_t;
    u32_t const connectivity = storage.connectivity;
    u32_t* const candidate_ids = selection.candidate_ids;
    vram_neighbors_ref<warp_t, node_id_t> const live_row {storage.neighbors_for(node_id), connectivity};

    // Every lane follows the serial chain in step, reading the same words; the rounds resume where
    // it stopped.
    u32_t forward_slot = 0;
    u32_t link = link_head;
    bool gained = false;
    while (forward_slot != forward_count || link != node_id_unknown_k) {
        // The live neighbors first, a self-loop in slot 0 meaning none, then the appended nodes.
        u32_t live_count = 0;
        for (u32_t slot_base = 0; slot_base < connectivity; slot_base += warp_t::width_k) {
            u32_t const slot = slot_base + lane;
            u32_t const live_id = slot < connectivity ? live_row.load_slot(slot) : node_id_unknown_k;
            bool const usable = live_id != node_id_unknown_k && live_id != node_id;
            typename warp_t::mask_t const usable_mask = warp_t::ballot(usable);
            if (usable) candidate_ids[live_count + warp_t::count(usable_mask & warp_t::below(lane))] = live_id;
            live_count += warp_t::count(usable_mask);
            warp_t::sync();
        }
        u32_t candidates_count = live_count;
        while (candidates_count != query_row) {
            u32_t appended_node = node_id_unknown_k;
            if (forward_slot != forward_count) appended_node = forward_picks[forward_slot++];
            else if (link == node_id_unknown_k) break;
            else appended_node = first_id + link / connectivity, link = link_next[link];
            if (appended_node == node_id_unknown_k || appended_node == node_id) continue;
            // Mutual picks reach a node twice: through its live row or forward picks, and through
            // its chain.
            bool held = false;
            for (u32_t index = lane; index < candidates_count; index += warp_t::width_k)
                held |= candidate_ids[index] == appended_node;
            if (warp_t::any(held)) continue;
            if (lane == 0) candidate_ids[candidates_count] = appended_node;
            ++candidates_count;
            warp_t::sync();
        }

        // Room for every appended node left: append them past the live neighbors, a published-empty
        // row's self-loop giving way to the first, and nothing to re-judge.
        if (candidates_count <= connectivity) {
            for (u32_t slot = live_count + lane; slot < candidates_count; slot += warp_t::width_k)
                live_row.store_slot(slot, candidate_ids[slot]);
            warp_t::sync();
            return gained || candidates_count != live_count;
        }
        ++telemetry.reselections;
        gained |= vram_reselect_staged<kit_, schedule_, resident_blocks_>(
            storage, node_id, candidates_count, live_count, cache, query_row, schedule, candidate_norms, selection,
            gathered, telemetry, lane);
    }
    return gained;
}

/** One fold launch's view over the rows of one shard of a bin: the bin as one storage, every
 *  shard's fold buffers, the launching shard's place, the cross results each row holds from every
 *  other shard, and the scratch its re-selections or merges carve. */
template <a_vram_quads_kit kit_>
struct vram_fold_view {
    vram_bin_view<kit_> bin;

    /** Every shard's fold buffers by its place, resident on the executing device. */
    vram_fold_shard_t const* fold_shards;

    /** The bin's shards, and the launching one's place among them. */
    u32_t shards_count;
    u32_t shard;

    /** Cross results a row holds from every other shard, leading its picks row in bin order. */
    u32_t cross_count;

    /** Candidates a warp caches, the node's own row last: a row's members and its cross results,
     *  or a merge round's live row and its appended nodes. */
    u32_t selection_nodes;

    /** Bytes of the per-warp dynamic-shared slice, zero where the arena holds it. */
    u32_t scratch_bytes_per_warp;
    vram_fold_step_t step;

    /** The arena the slices carve from when shared memory cannot hold them, and their shape. */
    byte_t* arena;
    vram_arena_shape_t arena_shape;
    vram_telemetry_block_t* telemetry;

    /** Rows of the launching shard warps have assigned themselves so far, zeroed per launch. */
    u32_t* assigned_nodes;

    /** Where the chains of the shard at @p source onto the rows of the shard at @p target start in
     *  its heads: past the runs of every shard before @p target, its own aside. */
    __device__ __forceinline__ u32_t heads_offset(u32_t target, u32_t source) const noexcept {
        return bin.shards[target].first_id - (target > source ? bin.shards[source].rows_count : 0u);
    }
};

/**
 *  @brief Re-selects the fold row of @p node_id from its live members and its cross results, both
 *      tagged into bin IDs, freezes the picks for the merge, and chains the row onto every pick in
 *      another shard.
 *
 *  The members lead the candidates, so @ref unum::usearch::dense::vram_reselect_staged tells a
 *  gained member apart; the cross results follow, @c cross_count of every other shard in bin order,
 *  the sentinel past what a shard returned. The shards' live rows stay as they were, and every
 *  chain head this row moves belongs to its own shard, so no other device contends for it.
 */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_>
__device__ __forceinline__ void vram_fold_reselect_one( //
    vram_fold_view<kit_> const& view, node_id_t node_id, vram_vector_cache<typename kit_::fragment_t> cache,
    schedule_& schedule, vram_selection_scratch<node_id_t> selection, typename kit_::norms_t* candidate_norms,
    vram_gathered<kit_, typename schedule_::warp_t>& gathered, vram_telemetry_t& telemetry, u32_t lane) noexcept {

    using warp_t = typename schedule_::warp_t;
    vram_bin_view<kit_> const& bin = view.bin;
    u32_t const connectivity = bin.connectivity, row = bin.row_of(node_id);
    vram_fold_shard_t const own = view.fold_shards[view.shard];
    u32_t* const candidate_ids = selection.candidate_ids;

    // Every lane offers one candidate, packed past the ones staged before it.
    u32_t candidates_count = 0;
    auto const stage = [&](node_id_t candidate) noexcept {
        bool const usable = candidate != node_id_unknown_k;
        typename warp_t::mask_t const usable_mask = warp_t::ballot(usable);
        if (usable) candidate_ids[candidates_count + warp_t::count(usable_mask & warp_t::below(lane))] = candidate;
        candidates_count += warp_t::count(usable_mask);
        warp_t::sync();
    };
    // The live members first, a self-loop in slot 0 meaning none.
    u32_t const* const live = vram_row(own.live, row, connectivity);
    for (u32_t slot_base = 0; slot_base < connectivity; slot_base += warp_t::width_k) {
        u32_t const slot = slot_base + lane;
        u32_t const member = slot < connectivity ? live[slot] : node_id_unknown_k;
        stage(member != node_id_unknown_k && member != row ? node_id - row + member : node_id_unknown_k);
    }
    u32_t const incumbents = candidates_count;
    // The cross results lead the picks row until the picks overwrite them.
    u32_t* const picks = vram_row(own.picks, row, connectivity);
    u32_t const crossed = (view.shards_count - 1) * view.cross_count;
    for (u32_t column_base = 0; column_base < crossed; column_base += warp_t::width_k) {
        u32_t const column = column_base + lane;
        u32_t const block = column / view.cross_count;
        u32_t const found = column < crossed ? picks[column] : node_id_unknown_k;
        u32_t const other = block + (block >= view.shard);
        stage(found != node_id_unknown_k ? (other << bin.row_bits) | found : node_id_unknown_k);
    }
    ++telemetry.reselections;
    vram_reselect_staged<kit_, schedule_, resident_blocks_>( //
        bin, node_id, candidates_count, incumbents, cache, view.selection_nodes - 1, schedule, candidate_norms,
        selection, gathered, telemetry, lane);

    // The picks freeze for the merge, whose walkers are found beside the pick each one threads.
    vram_neighbors_ref<warp_t, node_id_t> const folded {bin.neighbors_for(node_id), connectivity};
    u32_t* const own_links = vram_row(own.links, row, connectivity);
    for (u32_t slot = lane; slot < connectivity; slot += warp_t::width_k) {
        node_id_t const pick = folded.load_slot(slot);
        picks[slot] = pick;
        if (pick == node_id_unknown_k || bin.shard_of(pick) == view.shard) continue;
        u32_t* const head = own.heads + view.heads_offset(bin.shard_of(pick), view.shard) + bin.row_of(pick);
        own_links[slot] = warp_t::exchange_acquire(*head, node_id);
    }
    warp_t::sync();
}

/**
 *  @brief Merges into the fold row of @p node_id the rows of the bin's other shards that picked it,
 *      a row of them at a time through @ref unum::usearch::dense::vram_back_link_one, then rewrites
 *      its bin IDs into the bin's dense ID space.
 *
 *  Each other shard threads its own chain onto the row; a walker is found beside its frozen pick of
 *  the row and enters the inbox, which a round folds in once it fills a row. Only this warp reaches
 *  the row, so the rewrite races no merge.
 *
 *  @return Whether a round kept a member the row lacked.
 */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_>
__device__ __forceinline__ bool vram_fold_merge_one( //
    vram_fold_view<kit_> const& view, node_id_t node_id, vram_vector_cache<typename kit_::fragment_t> cache,
    schedule_& schedule, vram_selection_scratch<node_id_t> selection, typename kit_::norms_t* candidate_norms,
    vram_gathered<kit_, typename schedule_::warp_t>& gathered, vram_telemetry_t& telemetry, u32_t lane) noexcept {

    using warp_t = typename schedule_::warp_t;
    vram_bin_view<kit_> const& bin = view.bin;
    u32_t const connectivity = bin.connectivity, row = bin.row_of(node_id);
    // Neither the back-link nor its re-selection reads the kept positions, so they hold the inbox.
    u32_t* const inbox = selection.kept_positions;
    u32_t inboxed = 0;
    bool gained = false;
    auto const fold_inbox = [&]() noexcept {
        for (u32_t slot = inboxed + lane; slot < connectivity; slot += warp_t::width_k) inbox[slot] = node_id_unknown_k;
        warp_t::sync();
        gained |= vram_back_link_one<kit_, schedule_, resident_blocks_>( //
            bin, node_id, inbox, connectivity, node_id_unknown_k, nullptr, 0, cache, view.selection_nodes - 1, schedule,
            candidate_norms, selection, gathered, telemetry, lane);
        inboxed = 0;
    };
    for (u32_t source = 0; source != view.shards_count; ++source) {
        if (source == view.shard) continue;
        vram_fold_shard_t const from = view.fold_shards[source];
        // Every lane follows the serial chain in step, reading the same words.
        u32_t link = from.heads[view.heads_offset(view.shard, source) + row];
        while (link != node_id_unknown_k) {
            u32_t const walker = bin.row_of(link);
            u32_t const* const walker_picks = vram_row(from.picks, walker, connectivity);
            u32_t slot = connectivity;
            for (u32_t slot_base = 0; slot_base < connectivity; slot_base += warp_t::width_k) {
                typename warp_t::mask_t const found = warp_t::ballot(slot_base + lane < connectivity &&
                                                                     walker_picks[slot_base + lane] == node_id);
                if (found) {
                    slot = slot_base + warp_t::first(found);
                    break;
                }
            }
            // A walker missing its pick ends the chain.
            u32_t const* const walker_links = vram_row(from.links, walker, connectivity);
            if (lane == 0) inbox[inboxed] = link;
            ++inboxed;
            link = slot != connectivity ? walker_links[slot] : node_id_unknown_k;
            warp_t::sync();
            if (inboxed == connectivity) fold_inbox();
        }
    }
    if (inboxed) fold_inbox();

    vram_neighbors_ref<warp_t, node_id_t> const folded {bin.neighbors_for(node_id), connectivity};
    for (u32_t slot = lane; slot < connectivity; slot += warp_t::width_k)
        if (node_id_t const member = folded.load_slot(slot); member != node_id_unknown_k)
            folded.store_slot(slot, bin.shards[bin.shard_of(member)].first_id + bin.row_of(member));
    warp_t::sync();
    return gained;
}

/** Writes each query's nearest @c count IDs and distances out of a search walk, ascending, with
 *  sentinel IDs past the live prefix, and how many it found. */
template <a_vram_quads_kit kit_>
struct vram_search_sink {
    using fold_t = dummy_fold_t;

    /** The outputs for the matched IDs, @b [queries,wanted]. */
    node_id_t* result_ids;

    /** The outputs for the matched distances, @b [queries,wanted]; null skips the writes. */
    distance_t* result_distances;

    /** The matches each query found, one per query; null skips the writes. */
    u32_t* counts;

    /** Matches kept per query. */
    u32_t wanted;

    /** The metric the ranked distances convert out of. */
    nk_kernel_kind_t kernel;

    template <a_vram_frontier frontier_>
    __device__ __forceinline__ fold_t open(u32_t, vram_warp_context<frontier_> const&, u32_t) const noexcept {
        return {};
    }

    template <a_vram_frontier frontier_>
    __device__ __forceinline__ void close(fold_t const&, vram_warp_context<frontier_>& context, u32_t query_index,
                                          u32_t lane) const noexcept {
        using warp_t = typename frontier_::warp_t;
        // The rank extraction shuffles - every lane participates, only in-range ones store.
        node_id_t* const ids_row = vram_row(result_ids, query_index, wanted);
        distance_t* const distances_row = result_distances ? vram_row(result_distances, query_index, wanted) : nullptr;
        u32_t found = 0;
        context.frontier.for_each_rank(wanted, lane, [&](u32_t rank, vram_scored_node<node_id_t> entry) noexcept {
            found += warp_t::count(warp_t::ballot(rank < wanted && entry.id() != node_id_unknown_k));
            if (rank >= wanted) return;
            ids_row[rank] = entry.id();
            if (distances_row) distances_row[rank] = kit_::convert_to_distance(kernel, entry.distance());
        });
        if (counts && lane == 0) counts[query_index] = found;
    }
};

/** Writes each query's kept node IDs and native dots out of a multiply walk, and the pairs it scored. */
template <a_vram_quads_kit kit_, a_vram_warp warp_type_>
struct vram_multiply_sink {
    using fold_t = vram_multiply_fold<kit_, warp_type_>;

    /** Node IDs of the kept pairs, @b [queries,wanted], sentinel past them. */
    node_id_t* ids;

    /** Native dots of the kept pairs, parallel to @c ids. */
    typename kit_::dot_t* products;

    /** Pairs scored per query, above @c wanted when a row was truncated. */
    u32_t* counts;

    /** Pairs kept per query. */
    u32_t wanted;

    template <a_vram_frontier frontier_>
    __device__ __forceinline__ fold_t open(u32_t query_index, vram_warp_context<frontier_> const&,
                                           u32_t) const noexcept {
        return {vram_row(ids, query_index, wanted), vram_row(products, query_index, wanted), wanted};
    }

    template <a_vram_frontier frontier_>
    __device__ __forceinline__ void close(fold_t const& fold, vram_warp_context<frontier_>&, u32_t query_index,
                                          u32_t lane) const noexcept {
        for (u32_t slot = fold.written + lane; slot < wanted; slot += warp_type_::width_k)
            fold.ids[slot] = node_id_unknown_k;
        if (lane == 0) counts[query_index] = fold.scored;
    }
};

/** One query's full walk: stages the query into its shared span, walks the graph under the fold the
 *  sink opens and the query's slice of @p rescorings, and lets the sink close the query. It is safe
 *  against concurrent insertions, since the walk gates on every slot-0 word and writes nothing. A
 *  @c a_final_ranks_sink walks under no fold, then folds the frontier's nearest ranks, at most the
 *  expansion, as many as it wants. */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_, typename sink_,
          typename rescoring_, a_vram_frontier frontier_>
__device__ __forceinline__ void vram_walk_one( //
    vram_search_view<kit_> const& view, sink_ const& sink, rescoring_ const& rescorings, u32_t query_index,
    typename vram_steps<kit_>::query_step_vec_t* query_span,
    vram_visited_set<typename schedule_::warp_t, node_id_t>& visited, frontier_ frontier,
    vram_gathered<kit_, typename schedule_::warp_t>& gathered, u32_t lane) noexcept {

    using warp_t = typename schedule_::warp_t;
    typename kit_::fragment_t const* query_row = vram_row(view.queries, query_index, view.queries_stride);
    u32_t const scales_offset = view.storage.geometry.scales_offset;
    typename kit_::norms_accumulator_t norms_accumulator {};
    for (u32_t operand = lane; operand < view.storage.geometry.code_fragments_per_row; operand += warp_t::width_k) {
        typename vram_steps<kit_>::step_vec_t const value = vram_steps<kit_>::load_step(query_row, scales_offset,
                                                                                        operand);
        query_span[operand] = vram_steps<kit_>::widen_query_step(value);
        norms_accumulator = kit_::accumulate_norms(value, norms_accumulator);
    }
    norms_accumulator = vram_reduce_norms<warp_t, typename schedule_::scan_t>(norms_accumulator);
    norms_accumulator = vram_broadcast_norms<warp_t>(norms_accumulator);
    typename kit_::norms_t const query_state = kit_::partials_to_norms(norms_accumulator);
    warp_t::sync();

    vram_warp_context<frontier_> context;
    context.frontier = frontier;
    context.random_generator = vram_lane_generator<warp_t>(query_index, lane);
    context.scratch = reinterpret_cast<byte_t*>(query_span) + view.query_span_bytes;
    // The walks still to start widen this one, at most to its filling rows, so batches repeat.
    context.walk_width = walk_width(view.concurrent_walks, view.queries_count - query_index, view.filling_nodes);
    typename sink_::fold_t fold = sink.open(query_index, context, lane);
    rescoring_ const rescoring = rescorings.for_query(query_index, context);
    if constexpr (a_vram_watching_frontier<frontier_>)
        context.frontier.watch(rescoring.dots, rescoring.heads_count, view.expansion);
    if constexpr (a_final_ranks_sink<sink_>) {
        vram_search_around<kit_, schedule_, resident_blocks_>( //
            view.storage, query_span, query_state, view.sampling_bound, view.sampling_bound, visited, gathered, context,
            lane, dummy_fold_t {}, rescoring);
        // Ranks ascend, so a batch's live lanes lead it; each batch scores again for its dots.
        u32_t const wanted = min_of<u32_t>(sink.wanted(), view.expansion);
        bool sated = false;
        context.frontier.for_each_rank(wanted, lane, [&](u32_t rank, vram_scored_node<node_id_t> entry) noexcept {
            u32_t const count = warp_t::count(
                warp_t::ballot(rank < wanted && !(entry == vram_scored_node<node_id_t>::sentinel())));
            if (sated || !count) return;
            gathered.ids[lane] = entry.id();
            warp_t::sync();
            vram_scored_node<node_id_t> const scored = vram_score_counted<kit_, schedule_, resident_blocks_>(
                view.storage, query_span, query_state, gathered, count, context, lane);
            rescoring.template rescore<resident_blocks_>(view.storage, gathered, count, lane, scored);
            sated = fold.absorb(gathered, count, lane) == walk_demand_t::sated_k;
        });
    }
    else
        vram_search_around<kit_, schedule_, resident_blocks_>( //
            view.storage, query_span, query_state, view.sampling_bound, view.sampling_bound, visited, gathered, context,
            lane, fold, rescoring);
    sink.close(fold, context, query_index, lane);
    context.telemetry.tail_compactions = context.frontier.compactions();
    context.telemetry.tail_dropped = context.frontier.dropped();
    context.telemetry.visited_saturations = visited.saturations_;
    context.telemetry.template flush<warp_t, vram_traversal_t::searching_k>(view.telemetry, lane);
}

/** Moves rows @b [first_row,first_row+rows_count) of @p neighbors between ID spaces as the host's
 *  @c rebase_neighbors and @c compact_neighbors do, one warp per row.
 *  An ID from @p source_first below @p source_bound goes to @p shift past its offset, the rest fold
 *  away, the survivors pack to the front, and a row nothing survived in points at itself. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_rebase_links(u32_t* neighbors, u32_t first_row, u32_t rows_count,
                                                  u32_t connectivity, u32_t source_first, u32_t source_bound,
                                                  u32_t shift) noexcept {
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    for (u32_t row = first_row + warp.index; row < first_row + rows_count; row += warp.count) {
        u32_t* const slots = vram_row(neighbors, row, connectivity);
        u32_t kept = 0;
        for (u32_t base = 0; base < connectivity; base += warp_type_::width_k) { // Warp-uniform trip count.
            u32_t const slot = base + warp.lane;
            u32_t const id = slot < connectivity ? slots[slot] : node_id_unknown_k;
            bool const inside = source_first <= id && id < source_bound;
            // Every lane read its slot before the vote, and a survivor only moves down.
            typename warp_type_::mask_t const survivors = warp_type_::ballot(inside);
            if (inside)
                slots[kept + warp_type_::count(survivors & warp_type_::below(warp.lane))] = id - source_first + shift;
            kept += warp_type_::count(survivors);
        }
        for (u32_t slot = kept + warp.lane; slot < connectivity; slot += warp_type_::width_k)
            slots[slot] = node_id_unknown_k;
        if (!kept && warp.lane == 0) slots[0] = row;
    }
}

/** Widens @p rows_count rows of @p neighbors, from @p first_row on, out of a load's saved
 *  neighbors, one warp per row: fixed rows of @p degree IDs skip their sentinels, any ID from
 *  @p entries on, while a run that @p saved_offsets index marks such an ID @p malformed. Each kept
 *  ID moves @p shift up, a row keeping none points at itself, sentinels pad the rest, and a row
 *  keeping more than @p connectivity marks the load @p malformed too. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_widen_links(u32_t* neighbors, u32_t first_row, u32_t rows_count,
                                                 u32_t connectivity, u32_t const* saved_neighbors,
                                                 u64_t const* saved_offsets, u32_t degree, u32_t entries, u32_t shift,
                                                 u64_t* malformed) noexcept {
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    u64_t const saved_first = saved_offsets ? saved_offsets[0] : 0;
    for (u32_t row = warp.index; row < rows_count; row += warp.count) {
        u32_t const* const saved = saved_offsets ? saved_neighbors + (saved_offsets[row] - saved_first)
                                                 : saved_neighbors + std::size_t {row} * degree;
        u32_t const count = saved_offsets ? static_cast<u32_t>(saved_offsets[row + 1] - saved_offsets[row]) : degree;
        u32_t* const slots = vram_row(neighbors, first_row + row, connectivity);
        u32_t kept = 0;
        for (u32_t base = 0; base < count; base += warp_type_::width_k) { // Warp-uniform trip count.
            u32_t const slot = base + warp.lane;
            u32_t const id = slot < count ? saved[slot] : node_id_unknown_k;
            bool const inside = id < entries;
            if (saved_offsets && slot < count && !inside) *malformed = 1;
            typename warp_type_::mask_t const survivors = warp_type_::ballot(inside);
            u32_t const position = kept + warp_type_::count(survivors & warp_type_::below(warp.lane));
            if (inside && position < connectivity) slots[position] = id + shift;
            kept += warp_type_::count(survivors);
        }
        if (kept > connectivity && warp.lane == 0) *malformed = 1;
        for (u32_t slot = kept + warp.lane; slot < connectivity; slot += warp_type_::width_k)
            slots[slot] = node_id_unknown_k;
        if (!kept && warp.lane == 0) slots[0] = first_row + row;
    }
}

/** A ranking of opaque keys as a sharded search writes it on a device: per query, @c width keys of
 *  @c key_bytes bytes and as many scores, f64 or f32 by @c score_bytes, rows @c keys_stride bytes
 *  apart and scores @c scores_stride bytes apart, and each query's count of ranks held. */
struct vram_ranking_view_t {
    byte_t* keys;        // device-boundary
    byte_t* scores;      // device-boundary
    std::size_t* counts; // device-boundary
    std::size_t keys_stride, scores_stride;
    u32_t width, key_bytes, score_bytes;

    __device__ __forceinline__ byte_t* key(u32_t query, u32_t rank) const noexcept {
        return keys + query * keys_stride + std::size_t {rank} * key_bytes;
    }

    __device__ __forceinline__ f64_t score(u32_t query, u32_t rank) const noexcept {
        byte_t const* const row = scores + query * scores_stride;
        f64_t const* const wide_row = reinterpret_cast<f64_t const*>(row);
        f32_t const* const narrow_row = reinterpret_cast<f32_t const*>(row);
        return score_bytes == sizeof(f64_t) ? wide_row[rank] : narrow_row[rank];
    }

    /** Writes @p key and @p score at @p rank of @p query; an f32 row narrows exactly, since every
     *  score began as an f32 distance. */
    __device__ __forceinline__ void store(u32_t query, u32_t rank, byte_t const* key_source,
                                          f64_t score_value) const noexcept {
        store_key(query, rank, key_source);
        byte_t* const row = scores + query * scores_stride;
        f64_t* const wide_row = reinterpret_cast<f64_t*>(row);
        f32_t* const narrow_row = reinterpret_cast<f32_t*>(row);
        if (score_bytes == sizeof(f64_t)) wide_row[rank] = score_value;
        else narrow_row[rank] = static_cast<f32_t>(score_value);
    }

    /** Writes @p key_source at @p rank of @p query, leaving its score. */
    __device__ __forceinline__ void store_key(u32_t query, u32_t rank, byte_t const* key_source) const noexcept {
        // A loop, since `std::memcpy` names the host function under HIP.
        byte_t* const key_target = key(query, rank);
        for (u32_t offset = 0; offset != key_bytes; ++offset) key_target[offset] = key_source[offset];
    }

    /** The score bytes at @p rank of @p query, whatever their type. */
    __device__ __forceinline__ byte_t* score_bytes_at(u32_t query, u32_t rank) const noexcept {
        return scores + query * scores_stride + std::size_t {rank} * score_bytes;
    }

    /** The same ranking @p bytes further on, where the next shard's gathered block starts. */
    __device__ __forceinline__ vram_ranking_view_t shifted(std::size_t bytes) const noexcept {
        vram_ranking_view_t next = *this;
        next.keys += bytes, next.scores += bytes;
        next.counts = advance_bytes<std::size_t>(counts, bytes);
        return next;
    }
};

/** Whether a rank counts the values equal to the probed one, or only the ones below it. */
enum class vram_ties_t : bool { excluded_k, included_k };

/** How many of the ascending @p count values @p value_of yields lie below @p value, or at most at
 *  it when @p ties are included: one binary search, with NaNs after every number and tied with each
 *  other, as @c compare_distances orders them. */
template <std::totally_ordered value_type_, typename value_of_type_>
__device__ __forceinline__ u32_t vram_rank_below(u32_t count, value_type_ value, vram_ties_t ties,
                                                 value_of_type_&& value_of) noexcept {
    u32_t first = 0;
    while (count) {
        u32_t const half = count / 2;
        value_type_ const probe = value_of(first + half);
        bool below = ties == vram_ties_t::included_k ? probe <= value : probe < value;
        if constexpr (std::is_floating_point_v<value_type_>)
            below |= (value != value) & ((ties == vram_ties_t::included_k) | (probe == probe));
        if (below) first += half + 1, count -= half + 1;
        else count = half;
    }
    return first;
}

/**
 *  @brief Resolves one shard's walked matches into @p ranking, one warp per query: each live
 *      match's key through the shard's device @p keys column, its distance as its score, and the
 *      query's count.
 *
 *  A query's matches, @p walked per row at @p ids and @p distances, end at its first sentinel ID.
 *  Ranks follow @c merge_search_results filling an empty ranking, which places each match after
 *  the equal ones already held, so every match keeps its walked rank; ranks past the width drop.
 */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_resolve_matches(node_id_t const* ids, distance_t const* distances, u32_t walked,
                                                     byte_t const* keys, u32_t queries_count,
                                                     vram_ranking_view_t const& ranking) noexcept {
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    for (u32_t query = warp.index; query < queries_count; query += warp.count) {
        node_id_t const* const query_ids = vram_row(ids, query, walked);
        distance_t const* const query_distances = vram_row(distances, query, walked);
        u32_t live = walked;
        for (u32_t base = 0; base < walked; base += warp_type_::width_k) { // Warp-uniform bounds for the vote.
            u32_t const slot = base + warp.lane;
            typename warp_type_::mask_t const ended = warp_type_::ballot(slot >= walked ||
                                                                         query_ids[slot] == node_id_unknown_k);
            if (ended) {
                live = base + warp_type_::first(ended);
                break;
            }
        }
        u32_t const kept = min_of(live, ranking.width);
        for (u32_t position = warp.lane; position < kept; position += warp_type_::width_k)
            ranking.store(query, position, keys + std::size_t {query_ids[position]} * ranking.key_bytes,
                          f64_t {query_distances[position]});
        if (warp.lane == 0) ranking.counts[query] = kept;
    }
}

/** The rank an entry of @p shard scoring @p score at @p rank in its own shard takes among every
 *  shard's entries for @p query, counting another shard's below it, or at most at it from an
 *  earlier shard, and stopping once the rank passes @p width. */
template <std::totally_ordered score_type_>
__device__ __forceinline__ u32_t vram_merged_rank(vram_ranking_view_t const& gathered, std::size_t block_bytes,
                                                  u32_t shards, u32_t shard, u32_t query, score_type_ score, u32_t rank,
                                                  std::size_t width) noexcept {
    for (u32_t other = 0; other != shards && rank < width; ++other) {
        if (other == shard) continue;
        vram_ranking_view_t const theirs = gathered.shifted(other * block_bytes);
        vram_ties_t const ties = other < shard ? vram_ties_t::included_k : vram_ties_t::excluded_k;
        rank += vram_rank_below(static_cast<u32_t>(theirs.counts[query]), score, ties,
                                [&](u32_t rank_there) noexcept { return theirs.score(query, rank_there); });
    }
    return rank;
}

/**
 *  @brief Merges the @p shards rankings gathered @p block_bytes apart from @p gathered into
 *      @p merged, one warp per query, exactly as @c merge_search_results folds them in shard
 *      order, without sorting.
 *
 *  An entry's merged rank is its own plus the entries every other shard ranks ahead of it: an
 *  earlier shard's at most at its score, and a later shard's below it, since a later fold places
 *  its entries after the equal ones already held. Ranks past the width drop. The host gather folds
 *  shards as they finish rather than in shard order, so where distances tie across shards the two
 *  paths may order, and at the width keep, different keys over the same distances.
 */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_merge_matches(vram_ranking_view_t const& gathered, std::size_t block_bytes,
                                                   u32_t shards, u32_t queries_count,
                                                   vram_ranking_view_t const& merged) noexcept {
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    for (u32_t query = warp.index; query < queries_count; query += warp.count) {
        std::size_t held = 0;
        for (u32_t shard = 0; shard != shards; ++shard) {
            vram_ranking_view_t const own = gathered.shifted(shard * block_bytes);
            u32_t const own_count = static_cast<u32_t>(own.counts[query]);
            held += own_count;
            for (u32_t position = warp.lane; position < own_count; position += warp_type_::width_k) {
                f64_t const score = own.score(query, position);
                u32_t const rank = vram_merged_rank(gathered, block_bytes, shards, shard, query, score, position,
                                                    merged.width);
                if (rank < merged.width) merged.store(query, rank, own.key(query, position), score);
            }
        }
        if (warp.lane == 0) merged.counts[query] = min_of<std::size_t>(held, merged.width);
    }
}

#pragma region Exact Scans

/** Which span of a row's fragments a tile step loads: a full one unconditionally, the one partial
 *  span testing each fragment against the row. */
enum class vram_span_t : bool { full_k, partial_k };

/** Keeps the candidates each of a block's @p block_queries queries staged among its nearest
 *  @p count matches, a warp per query from @p warp, query @c local keeping them at @p kept +
 *  @c local * @p stride, then empties its staging and takes its new worst match. Kept matches
 *  only move up, so moving them top down overwrites none unread. */
template <a_vram_warp warp_type_, typename norms_type_>
__device__ __forceinline__ void vram_scan_keep(vram_scan_shared<vram_scored_node<node_id_t>, norms_type_>& shared,
                                               vram_scored_node<node_id_t>* kept, std::size_t stride, u32_t count,
                                               u32_t block_queries, u32_t warp, u32_t lane) noexcept {
    using scored_t = vram_scored_node<node_id_t>;
    constexpr u32_t width_k = warp_type_::width_k, rounds_k = divide_round_up(vram_scan_staging_k, width_k);
    for (u32_t local = warp; local < block_queries; local += vram_warps_per_block_k) {
        u32_t const pending = shared.staged_counts[local], held = shared.kept_counts[local];
        if (!pending) continue;
        scored_t* const matches = kept + local * stride;
        scored_t const* const candidates = shared.staged[local];
        u32_t places[rounds_k];
        for (u32_t round = 0; round != rounds_k; ++round) {
            u32_t const index = round * width_k + lane;
            places[round] = 0;
            if (index >= pending) continue;
            scored_t const candidate = candidates[index];
            for (u32_t other = 0; other != pending; ++other) places[round] += candidates[other] < candidate;
            places[round] += vram_rank_below(held, candidate.bits_, vram_ties_t::excluded_k,
                                             [&](u32_t rank) noexcept { return matches[rank].bits_; });
        }
        for (u32_t top = held; top;) {
            u32_t const first = top > width_k ? top - width_k : 0;
            u32_t const index = first + lane;
            scored_t const value = index < top ? matches[index] : scored_t::sentinel();
            warp_type_::sync();
            u32_t place = index;
            for (u32_t other = 0; other != pending; ++other) place += candidates[other] < value;
            if (index < top && place < count) matches[place] = value;
            warp_type_::sync();
            top = first;
        }
        for (u32_t round = 0; round != rounds_k; ++round) {
            u32_t const index = round * width_k + lane;
            if (index < pending && places[round] < count) matches[places[round]] = candidates[index];
        }
        warp_type_::sync();
        u32_t const now_held = min_of(held + pending, count);
        if (lane == 0) {
            shared.kept_counts[local] = now_held, shared.staged_counts[local] = 0;
            shared.worst[local] = now_held == count ? matches[count - 1] : scored_t::sentinel();
        }
    }
}

/**
 *  @brief Scans every query against every visible row on @p tile_type_ 's step, a persistent grid
 *      of blocks claiming work items of one block of queries against one range of rows.
 *
 *  An item keeps each query's nearest @c count matches of its range in the scratch at @c arena, a
 *  short range's ending in the sentinel, and @ref vram_merge_ranges folds every range's matches
 *  into the sink once the scan finishes. Each step multiplies a square tile of rows by the block's
 *  queries, four warps of 32 by 32, and the kit finalizes every dot by the storage's metric, as a
 *  walk does. The warps holding the first half of the rows, then those holding the second, stage
 *  each candidate beating its query's worst match in shared memory, and after each half every
 *  query keeps its staged candidates among its matches, a warp per query, so no query stages more
 *  than one warp's rows at once.
 *
 *  Items are claimed through @c assigned_queries range by range, so the blocks in flight read the
 *  same rows. Candidates order as @c vram_scored_node, so a tie in distance keeps the lower row.
 */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, typename tile_type_>
__device__ __forceinline__ void vram_scan(vram_search_view<kit_> const& view, vram_search_sink<kit_> const& sink) {
    using warp_t = typename schedule_::warp_t;
    using fragment_t = typename kit_::fragment_t;
    using dot_t = typename kit_::dot_t;
    using scored_t = vram_scored_node<node_id_t>;
    using shared_t = vram_scan_shared<scored_t, typename kit_::norms_t>;
    using sums_t = typename tile_type_::sums_t;
    static_assert(vram_warps_per_block_k == 4, "Four warps split a scanning step two by two");
    static_assert(sizeof(shared_t) <= vram_scan_shared_bytes_k, "The host sizes the grid by it");
    constexpr u32_t tile_k = vram_scan_tile_k, width_k = warp_t::width_k;
    __shared__ shared_t shared;

    vram_flat_view<kit_> const& storage = view.storage;
    u32_t const warp = threadIdx.x / width_k, lane = threadIdx.x % width_k;
    u32_t const warp_queries = (warp >> 1) * 32, warp_rows = (warp & 1) * 32;
    u32_t const blocks = divide_round_up(view.queries_count, tile_k);
    u32_t const visible = view.sampling_bound, count = sink.wanted, ranges = view.scan_ranges;
    u64_t const range_rows = round_up_to_multiple<u64_t>(divide_round_up(visible, ranges), tile_k);
    scored_t* const matches = reinterpret_cast<scored_t*>(view.arena);

    for (;;) {
        // The barrier also parts the last item's matches from this item's counts.
        if (threadIdx.x == 0) shared.claimed = warp_t::fetch_add_relaxed(*view.assigned_queries, 1u);
        __syncthreads();
        u32_t const item = shared.claimed;
        if (item >= blocks * ranges) return;
        u32_t const range = item / blocks, block = item % blocks;
        u32_t const first_query = block * tile_k, block_queries = min_of(tile_k, view.queries_count - first_query);
        u32_t const first_row = static_cast<u32_t>(min_of<u64_t>(u64_t {range} * range_rows, visible));
        u32_t const end_row = static_cast<u32_t>(min_of<u64_t>(u64_t {first_row} + range_rows, visible));
        scored_t* const kept = matches + (std::size_t {first_query} * ranges + range) * count;
        std::size_t const stride = std::size_t {ranges} * count;

        // Queries past the block or keeping none rank nothing: no entry orders below the zero word.
        for (u32_t local = threadIdx.x; local < tile_k; local += blockDim.x) {
            shared.worst[local] = local < block_queries && count ? scored_t::sentinel() : scored_t {0};
            shared.staged_counts[local] = 0, shared.kept_counts[local] = 0;
        }
        for (u32_t local = warp; local < tile_k; local += vram_warps_per_block_k) {
            fragment_t const* const query_row = vram_row(view.queries, first_query + min_of(local, block_queries - 1),
                                                         view.queries_stride);
            typename kit_::norms_accumulator_t accumulator {};
            for (u32_t operand = lane; operand < storage.geometry.code_fragments_per_row; operand += width_k)
                accumulator = kit_::accumulate_norms(
                    vram_steps<kit_>::load_step(query_row, storage.geometry.scales_offset, operand), accumulator);
            accumulator = vram_reduce_norms<warp_t, typename schedule_::scan_t>(accumulator);
            if (lane == 0) shared.query_norms[local] = kit_::partials_to_norms(accumulator);
        }
        __syncthreads();

        auto const query_at = [&](u32_t query) noexcept {
            return vram_row(view.queries, first_query + min_of(warp_queries + query, block_queries - 1),
                            view.queries_stride);
        };
        for (u32_t base = first_row; base < end_row; base += min_of(tile_k, end_row - base)) {
            auto const row_at = [&](u32_t row) noexcept {
                return storage.vector_span_for(min_of(base + warp_rows + row, end_row - 1));
            };
            u32_t const warp_tile_rows = base + warp_rows < end_row ? min_of(32u, end_row - base - warp_rows) : 0;
            sums_t sums {};
            tile_type_::multiply(query_at, row_at, storage.geometry, lane, sums);
            auto const stage = [&](u32_t query, u32_t row, dot_t dot) noexcept {
                u32_t const local = warp_queries + query, node = base + warp_rows + row;
                scored_t const candidate = scored_t::make_ranked(
                    kit_::distance(storage.geometry.kernel, dot, shared.query_norms[local], storage.norm_for(node)),
                    node);
                if (!(candidate < shared.worst[local])) return;
                shared.staged[local][warp_t::fetch_add_relaxed(shared.staged_counts[local], 1u)] = candidate;
            };
            for (u32_t half = 0; half != 2; ++half) {
                // The warps holding the other half's rows stage none this turn.
                tile_type_::for_each_sum(sums, lane, (warp & 1) == half ? warp_tile_rows : 0, stage);
                __syncthreads();
                vram_scan_keep<warp_t>(shared, kept, stride, count, block_queries, warp, lane);
                // No warp stages again or reads a worst match until every query took its own.
                __syncthreads();
            }
        }

        for (u32_t local = threadIdx.x; local < block_queries; local += blockDim.x) {
            u32_t const held = shared.kept_counts[local];
            if (held < count) kept[local * stride + held] = scored_t::sentinel();
        }
        if (threadIdx.x == 0)
            warp_t::fetch_add_relaxed(view.telemetry->scored, u64_t {end_row - first_row} * block_queries);
    }
}

/** The nearest unmerged match among the ranges a warp's @p lane holds of a query's @p ranges
 *  ranges of @p count matches at @p matches, @p taken of each merged, with its range in
 *  @p chosen, or @p ranges for none. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ vram_scored_node<node_id_t> vram_nearest_unmerged(vram_scored_node<node_id_t> const* matches,
                                                                             u32_t const* taken, u32_t ranges,
                                                                             u32_t count, u32_t lane,
                                                                             u32_t& chosen) noexcept {
    using scored_t = vram_scored_node<node_id_t>;
    scored_t nearest = scored_t::sentinel();
    chosen = ranges;
    for (u32_t range = lane; range < ranges; range += warp_type_::width_k) {
        u32_t const position = taken[range];
        scored_t const head = position < count ? matches[std::size_t {range} * count + position] : scored_t::sentinel();
        if (head < nearest) chosen = range, nearest = head;
    }
    return nearest;
}

/**
 *  @brief Merges each query's matches in every row range of a scan into the sink, one warp per
 *      query, nearest first.
 *
 *  Each lane holds the nearest unmerged match of its ranges, and the warp's nearest is written
 *  next. How many matches the merge took from each range sits in the scratch past the matches,
 *  zeroed by the query's own warp. Every row sits in one range and earlier ranges hold lower rows,
 *  so a tie in distance keeps the earlier range.
 */
template <a_vram_quads_kit kit_, a_vram_warp warp_type_>
__device__ __forceinline__ void vram_merge_ranges(vram_search_view<kit_> const& view,
                                                  vram_search_sink<kit_> const& sink) noexcept {
    using scored_t = vram_scored_node<node_id_t>;
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    u32_t const ranges = view.scan_ranges, count = sink.wanted;
    scored_t const* const matches = reinterpret_cast<scored_t const*>(view.arena);
    u32_t* const taken = advance_bytes<u32_t>(view.arena, vram_scan_matches_bytes(view.queries_count, ranges, count));
    for (u32_t query = warp.index; query < view.queries_count; query += warp.count) {
        scored_t const* const query_matches = matches + std::size_t {query} * ranges * count;
        u32_t* const query_taken = taken + std::size_t {query} * ranges;
        // A lane reads and advances only its own ranges, so the zeroes need no barrier.
        for (u32_t range = warp.lane; range < ranges; range += warp_type_::width_k) query_taken[range] = 0;
        node_id_t* const ids_row = vram_row(sink.result_ids, query, count);
        distance_t* const distances_row = sink.result_distances ? vram_row(sink.result_distances, query, count)
                                                                : nullptr;
        u32_t chosen = ranges, found = 0;
        scored_t held = scored_t::sentinel();
        bool advanced = true;
        for (u32_t rank = 0; rank != count; ++rank) {
            if (advanced)
                held = vram_nearest_unmerged<warp_type_>(query_matches, query_taken, ranges, count, warp.lane, chosen);
            scored_t const least = vram_reduce_least<warp_type_>(held);
            if (warp.lane == 0) ids_row[rank] = least.id();
            if (warp.lane == 0 && distances_row)
                distances_row[rank] = kit_::convert_to_distance(sink.kernel, least.ranked_distance());
            found += least.id() != node_id_unknown_k;
            // Every row sits in one range, so one lane at most holds the nearest.
            advanced = held == least && !(least == scored_t::sentinel());
            if (advanced) ++query_taken[chosen];
        }
        if (sink.counts && warp.lane == 0) sink.counts[query] = found;
    }
}

#pragma endregion Exact Scans

#pragma region Gathers and Products

/**
 *  @brief Copies the row of every entry @p gather lists into its output row, one warp per entry,
 *      converting one dtype into another as NumKong's casts do on the SIMT cores: one lane per
 *      unit of a plain pair's cast, or per chunk of a block-scaled pair's.
 *
 *  Every row shares the one plan or chunked template, which the host built over addresses aligned
 *  as every row's are.
 */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_gather_vectors(vram_gather_t const& gather) noexcept {
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    nk_cast_block_scaled_arguments_t block_cast {};
    block_cast.count = gather.dimensions;
    block_cast.from_dtype = gather.from_format.element_dtype;
    block_cast.from_scale_dtype = gather.from_format.scale_dtype;
    block_cast.from_block = static_cast<unsigned>(gather.from_format.block_size);
    block_cast.to_dtype = gather.to_format.element_dtype;
    block_cast.to_scale_dtype = gather.to_format.scale_dtype;
    block_cast.to_block = static_cast<unsigned>(gather.to_format.block_size);
    for (u32_t entry = warp.index; entry < gather.count; entry += warp.count) {
        vram_gathered_row_t const row = gather.rows ? gather.rows[entry] : vram_gathered_row_t {entry, entry};
        byte_t const* const from = gather.source + std::size_t {row.node} * gather.source_stride;
        byte_t* const to = gather.outputs + std::size_t {row.output_row} * gather.output_stride;
        if (!gather.chunks_count) {
            nk_cast_arguments_t cast {};
            cast.from = reinterpret_cast<unsigned char const*>(from);
            cast.to = reinterpret_cast<unsigned char*>(to);
            cast.plan = gather.cast;
            for (nk_size_t unit = warp.lane; unit < gather.cast.units; unit += warp_type_::width_k)
                nk_cast_unit_simt_(&cast, unit);
        }
        else {
            nk_cast_block_scaled_arguments_t cast = block_cast;
            cast.from = reinterpret_cast<unsigned char const*>(from);
            cast.from_scales = reinterpret_cast<unsigned char const*>(from + gather.from_scales_offset);
            cast.to = reinterpret_cast<unsigned char*>(to);
            cast.to_scales = reinterpret_cast<unsigned char*>(to + gather.to_scales_offset);
            for (u32_t chunk = warp.lane; chunk < gather.chunks_count; chunk += warp_type_::width_k)
                nk_cast_block_scaled_chunk_simt_(&cast, nk_size_t {chunk} * gather.chunk_dimensions);
        }
    }
}

/** Sums the @p queries_count counts at @p counts into @p total on the grid's first warp alone, so
 *  the host copies back one word instead of every query's count. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_sum_counts(std::size_t const* counts, u32_t queries_count,
                                                std::size_t* total) noexcept {
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    if (warp.index != 0) return;
    std::size_t sum = 0;
    for (u32_t query = warp.lane; query < queries_count; query += warp_type_::width_k) sum += counts[query];
    for (u32_t mask = warp_type_::width_k / 2; mask; mask >>= 1) sum += warp_type_::shuffle_xor(sum, mask);
    if (warp.lane == 0) *total = sum;
}

/**
 *  @brief Resolves one shard's walked products into @p ranking, one warp per query: the first
 *      @p scored of the query's @p ids, no more than the ranking's width, become their keys
 *      through the shard's device @p keys column, and their @p products come along beside them,
 *      exactly as they are.
 *
 *  The IDs and products, of @p dot_type_, lie @p ids_stride values apart per query; a ranking of
 *  f64 scores widens each product, any other copies it as it is, and a null @p products leaves the
 *  scores. The ranking's counts, where it keeps any, take the whole scored count, so a ranking of
 *  width zero still counts.
 */
template <a_vram_warp warp_type_, typename dot_type_>
__device__ __forceinline__ void vram_resolve_products(node_id_t const* ids, dot_type_ const* products,
                                                      u32_t const* scored, byte_t const* keys, u32_t ids_stride,
                                                      u32_t queries_count,
                                                      vram_ranking_view_t const& ranking) noexcept {
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    for (u32_t query = warp.index; query < queries_count; query += warp.count) {
        node_id_t const* const query_ids = vram_row(ids, query, ids_stride);
        u32_t const kept = min_of(scored[query], ranking.width);
        for (u32_t pair = warp.lane; pair < kept; pair += warp_type_::width_k) {
            ranking.store_key(query, pair, keys + std::size_t {query_ids[pair]} * ranking.key_bytes);
            if (!products) continue;
            dot_type_ const product = products[std::size_t {query} * ids_stride + pair];
            if (ranking.score_bytes == sizeof(f64_t) && sizeof(dot_type_) != sizeof(f64_t))
                *reinterpret_cast<f64_t*>(ranking.score_bytes_at(query, pair)) = static_cast<f64_t>(product);
            else warp_type_::copy_bytes(ranking.score_bytes_at(query, pair), &product, sizeof(dot_type_));
        }
        if (ranking.counts && warp.lane == 0) ranking.counts[query] = scored[query];
    }
}

/** How many pairs query @p query keeps across the @p shards rankings @p block_bytes apart from
 *  @p gathered: the sum of their counts, no more than the width. */
__device__ __forceinline__ std::size_t vram_kept_pairs(vram_ranking_view_t const& gathered, std::size_t block_bytes,
                                                       u32_t shards, u32_t query) noexcept {
    std::size_t total = 0;
    for (u32_t shard = 0; shard != shards; ++shard) total += gathered.shifted(shard * block_bytes).counts[query];
    return min_of<std::size_t>(total, gathered.width);
}

/**
 *  @brief Packs the @p shards rankings @p block_bytes apart from @p gathered into @p tape on one
 *      block: each query keeps the pairs of the first shard, then of the next, until the width
 *      fills, keys and scores alike, back to back from its offset.
 *
 *  The block's first warp scans the kept counts into the @p queries_count offsets past
 *  @c tape.offsets[0], the base the previous window ended at, and sums every query's counts into
 *  @p totals unless it is null; then every warp of the block copies whole queries. A tape never
 *  overlaps the rankings, whose rows a packed run of an earlier query could otherwise overwrite
 *  before they move. A ranking without scores packs its keys alone.
 */
template <a_vram_warp warp_type_, typename scan_type_>
__device__ __forceinline__ void vram_compact_products(vram_ranking_view_t const& gathered, std::size_t block_bytes,
                                                      u32_t shards, u32_t queries_count,
                                                      vram_products_tape_t const& tape, std::size_t* totals) noexcept {
    u32_t const lane = threadIdx.x % warp_type_::width_k, warp = threadIdx.x / warp_type_::width_k,
                warps = blockDim.x / warp_type_::width_k;
    if (warp == 0) {
        std::size_t carried = tape.offsets[0];
        for (u32_t base = 0; base < queries_count; base += warp_type_::width_k) { // Warp-uniform for the scan.
            u32_t const query = base + lane;
            std::size_t kept = query < queries_count ? vram_kept_pairs(gathered, block_bytes, shards, query) : 0;
            if (totals && query < queries_count) {
                std::size_t total = 0;
                for (u32_t shard = 0; shard != shards; ++shard)
                    total += gathered.shifted(shard * block_bytes).counts[query];
                totals[query] = total;
            }
            kept = scan_type_::warp_inclusive_sum(kept, lane);
            if (query < queries_count) tape.offsets[query + 1] = carried + kept;
            carried += warp_type_::shuffle(kept, warp_type_::width_k - 1);
        }
    }
    __syncthreads();
    for (u32_t query = warp; query < queries_count; query += warps) {
        std::size_t const first = tape.offsets[query];
        std::size_t kept = 0;
        for (u32_t shard = 0; shard != shards && kept < gathered.width; ++shard) {
            vram_ranking_view_t const own = gathered.shifted(shard * block_bytes);
            std::size_t const taking = min_of<std::size_t>(own.counts[query], gathered.width - kept);
            for (u32_t pair = lane; pair < taking; pair += warp_type_::width_k) {
                std::size_t const position = first + kept + pair;
                warp_type_::copy_bytes(tape.keys + position * own.key_bytes, own.key(query, pair), own.key_bytes);
                warp_type_::copy_bytes(tape.scores + position * own.score_bytes, own.score_bytes_at(query, pair),
                                       own.score_bytes);
            }
            kept += taking;
        }
    }
}

#pragma endregion Gathers and Products

#pragma region Exact MaxSim

/** Whether the @p key_bytes bytes at @p first and @p second are one key. */
__device__ __forceinline__ bool vram_same_key(byte_t const* first, byte_t const* second, u32_t key_bytes) noexcept {
    for (u32_t offset = 0; offset != key_bytes; ++offset)
        if (first[offset] != second[offset]) return false;
    return true;
}

/**
 *  @brief Nominates every query's distinct keys, one warp per query: the keys any of the
 *      @p shards rankings @p block_bytes apart from @p gathered holds for any of the query's
 *      token rows, @p query_offsets apart, written to the query's row of @p nominees in the order
 *      first visited, shard by shard, row by row, rank by rank, and counted in its counts.
 *
 *  Each key meets the nominees so far across the warp's lanes before the first lane files it, so
 *  the warp syncs before the next key reads them; keys past the nominees' width drop.
 */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_nominate_keys(vram_ranking_view_t const& gathered, std::size_t block_bytes,
                                                   u32_t shards, u32_t const* query_offsets, u32_t queries_count,
                                                   vram_ranking_view_t const& nominees) noexcept {
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    for (u32_t query = warp.index; query < queries_count; query += warp.count) {
        u32_t held = 0;
        for (u32_t shard = 0; shard != shards; ++shard) {
            vram_ranking_view_t const own = gathered.shifted(shard * block_bytes);
            for (u32_t row = query_offsets[query]; row != query_offsets[query + 1]; ++row) {
                u32_t const ranked = static_cast<u32_t>(min_of<std::size_t>(own.counts[row], own.width));
                for (u32_t rank = 0; rank != ranked && held != nominees.width; ++rank) {
                    byte_t const* const key = own.key(row, rank);
                    bool present = false;
                    for (u32_t nominee = warp.lane; nominee < held && !present; nominee += warp_type_::width_k)
                        present = vram_same_key(nominees.key(query, nominee), key, own.key_bytes);
                    if (warp_type_::any(present)) continue;
                    if (warp.lane == 0) nominees.store_key(query, held, key);
                    ++held;
                    warp_type_::sync();
                }
            }
        }
        if (warp.lane == 0) nominees.counts[query] = held;
    }
}

/** The query whose nominees the union tape's @p offsets, one past each of @p queries_count
 *  queries, place @p nominee among. */
__device__ __forceinline__ u32_t vram_query_of(std::size_t const* offsets, u32_t queries_count,
                                               std::size_t nominee) noexcept {
    return vram_rank_below(queries_count, nominee, vram_ties_t::included_k,
                           [&](u32_t query) noexcept { return offsets[query + 1]; });
}

/**
 *  @brief Rescores every nominee of the union tape on one shard, one warp per nominee: for each
 *      token row of its query, the largest dot of that row with any of the shard's @p entries
 *      of the nominee, or the dot's lowest value where the shard holds none.
 *
 *  The @p entries list the shard's nodes of each nominee as their output rows, ascending, so a
 *  nominee's run is found by two binary searches. The token rows are the window's staged
 *  @p queries, fragment rows as the storage pads them, @p query_offsets apart per query; the
 *  dots, in the kit's own type, land @p rows_stride apart per nominee in @p partials.
 */
template <a_vram_quads_kit kit_, a_vram_warp warp_type_>
__device__ __forceinline__ void vram_maxsim_rescore(vram_flat_view<kit_> const& storage,
                                                    typename kit_::fragment_t const* queries,
                                                    u32_t const* query_offsets, u32_t queries_count,
                                                    std::size_t const* nominee_offsets, u32_t nominees_count,
                                                    vram_gathered_row_t const* entries, u32_t entries_count,
                                                    typename kit_::dot_t* partials, u32_t rows_stride) noexcept {
    using dot_t = typename kit_::dot_t;
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    u32_t const fragments_per_row = storage.geometry.fragments_per_row;
    auto output_row_of = [&](u32_t entry) noexcept { return entries[entry].output_row; };
    for (u32_t nominee = warp.index; nominee < nominees_count; nominee += warp.count) {
        u32_t const query = vram_query_of(nominee_offsets, queries_count, nominee);
        u32_t const first_row = query_offsets[query], rows = query_offsets[query + 1] - first_row;
        u32_t const first_entry = vram_rank_below(entries_count, nominee, vram_ties_t::excluded_k, output_row_of);
        u32_t const end_entry = vram_rank_below(entries_count, nominee, vram_ties_t::included_k, output_row_of);
        for (u32_t row = 0; row != rows; ++row) {
            typename kit_::fragment_t const* const token = queries + std::size_t {first_row + row} * fragments_per_row;
            dot_t best = std::numeric_limits<dot_t>::lowest();
            for (u32_t entry = first_entry; entry != end_entry; ++entry) {
                dot_t const partial = vram_rows_dot<kit_, 1>(storage.vector_span_for(entries[entry].node), token,
                                                             storage.geometry, warp.lane, warp_type_::width_k);
                dot_t const dot = vram_reduce<warp_type_>(partial, warp_type_::width_k);
                if (dot > best) best = dot;
            }
            if (warp.lane == 0) partials[std::size_t {nominee} * rows_stride + row] = best;
        }
    }
}

/** Folds every shard's partials into each nominee's score, one warp per nominee: per token row of
 *  its query the largest of the @p shards partials @p block_bytes apart from @p partials, summed
 *  over the rows in f64. */
template <a_vram_quads_kit kit_, a_vram_warp warp_type_>
__device__ __forceinline__ void vram_maxsim_fold(typename kit_::dot_t const* partials, std::size_t block_bytes,
                                                 u32_t shards, u32_t rows_stride, u32_t const* query_offsets,
                                                 u32_t queries_count, std::size_t const* nominee_offsets,
                                                 u32_t nominees_count, f64_t* totals) noexcept {
    using dot_t = typename kit_::dot_t;
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    for (u32_t nominee = warp.index; nominee < nominees_count; nominee += warp.count) {
        u32_t const query = vram_query_of(nominee_offsets, queries_count, nominee);
        u32_t const rows = query_offsets[query + 1] - query_offsets[query];
        f64_t sum = 0;
        for (u32_t row = warp.lane; row < rows; row += warp_type_::width_k) {
            dot_t best = std::numeric_limits<dot_t>::lowest();
            for (u32_t shard = 0; shard != shards; ++shard) {
                dot_t const* const own = advance_bytes<dot_t>(partials, shard * block_bytes);
                dot_t const partial = own[std::size_t {nominee} * rows_stride + row];
                if (partial > best) best = partial;
            }
            sum += static_cast<f64_t>(best);
        }
        for (u32_t mask = warp_type_::width_k / 2; mask; mask >>= 1) sum += warp_type_::shuffle_xor(sum, mask);
        if (warp.lane == 0) totals[nominee] = sum;
    }
}

/**
 *  @brief Appends every query's @p wanted best nominees to @p tape, one warp per query: their
 *      keys from the union tape @p nominated, and their f64 @p totals, largest first, ties broken
 *      by nominee order.
 *
 *  A query's run starts past the runs of every query before it, from @c tape.offsets[0], the base
 *  the previous window ended at, which each warp sums for its own query, so no warp waits on
 *  another; a nominee's rank counts the nominees ahead of it. Every query's nominee count is
 *  written to @p scored.
 */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_top_k(f64_t const* totals, vram_products_tape_t const& nominated,
                                           u32_t queries_count, std::size_t wanted, u32_t key_bytes,
                                           vram_products_tape_t const& tape, std::size_t* scored) noexcept {
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    for (u32_t query = warp.index; query < queries_count; query += warp.count) {
        std::size_t before = 0;
        for (u32_t earlier = warp.lane; earlier < query; earlier += warp_type_::width_k)
            before += min_of<std::size_t>(nominated.offsets[earlier + 1] - nominated.offsets[earlier], wanted);
        for (u32_t mask = warp_type_::width_k / 2; mask; mask >>= 1) before += warp_type_::shuffle_xor(before, mask);
        std::size_t const first = nominated.offsets[query], count = nominated.offsets[query + 1] - first;
        std::size_t const start = tape.offsets[0] + before, kept = min_of(count, wanted);
        if (warp.lane == 0) tape.offsets[query + 1] = start + kept, scored[query] = count;
        for (std::size_t own = warp.lane; own < count; own += warp_type_::width_k) {
            f64_t const total = totals[first + own];
            std::size_t rank = 0;
            for (std::size_t other = 0; other != count && rank < kept; ++other) {
                f64_t const other_total = totals[first + other];
                rank += other_total > total || (other_total == total && other < own);
            }
            if (rank >= kept) continue;
            warp_type_::copy_bytes(tape.keys + (start + rank) * key_bytes, nominated.keys + (first + own) * key_bytes,
                                   key_bytes);
            f64_t* const ranked_scores = reinterpret_cast<f64_t*>(tape.scores);
            ranked_scores[start + rank] = total;
        }
    }
}

#pragma endregion Exact MaxSim

#pragma region Views

static_assert(sizeof(vram_scored_node<node_id_t>) == gpu_scored_node_bytes<node_id_t>,
              "The host sizes frontier scratch by gpu_scored_node_bytes, so a scored node must take exactly that");

/** The shared views and sinks, field by field from the host's records. */
template <a_vram_quads_kit kit_>
__device__ __forceinline__ vram_flat_view<kit_> vram_view(vram_flat_storage_t const& storage) noexcept {
    return {reinterpret_cast<typename kit_::fragment_t*>(storage.vectors),
            reinterpret_cast<typename kit_::norms_t*>(storage.norms),
            storage.neighbors,
            storage.connectivity,
            {storage.fragments_per_row, storage.code_fragments_per_row, storage.scales_offset, storage.lanes_per_row,
             storage.code_fragments_per_lane, storage.fragments_per_row_magic, storage.kernel}};
}
template <a_vram_quads_kit kit_>
__device__ __forceinline__ vram_build_view<kit_> vram_view(vram_build_t const& build) noexcept {
    return {vram_view<kit_>(build.storage),
            reinterpret_cast<typename kit_::fragment_t const*>(build.staging),
            build.end_id,
            build.scratch_bytes_per_warp,
            build.selection_nodes,
            build.first_id,
            build.arena,
            vram_view(build.arena_shape),
            build.expansion,
            build.epoch_base,
            build.published_rows,
            build.telemetry,
            build.assigned_nodes,
            build.link_heads,
            build.link_next,
            build.touched_ids,
            build.touched_count};
}
template <a_vram_quads_kit kit_>
__device__ __forceinline__ vram_search_view<kit_> vram_view(vram_search_t const& search) noexcept {
    return {vram_view<kit_>(search.storage),
            reinterpret_cast<typename kit_::fragment_t const*>(search.queries),
            search.queries_count,
            search.queries_stride,
            search.sampling_bound,
            search.scratch_bytes_per_warp,
            search.query_span_bytes,
            search.expansion,
            search.arena,
            vram_view(search.arena_shape),
            search.epoch_base,
            search.telemetry,
            search.assigned_queries,
            search.concurrent_walks,
            search.filling_nodes,
            search.scan_ranges};
}
template <a_vram_quads_kit kit_>
__device__ __forceinline__ vram_search_sink<kit_> vram_view(vram_search_sink_t const& sink) noexcept {
    return {sink.result_ids, sink.result_distances, sink.counts, sink.wanted, sink.kernel};
}
template <a_vram_quads_kit kit_, a_vram_warp warp_type_>
__device__ __forceinline__ vram_multiply_sink<kit_, warp_type_> vram_view(vram_multiply_sink_t const& sink) noexcept {
    return {sink.ids, reinterpret_cast<typename kit_::dot_t*>(sink.products), sink.counts, sink.wanted};
}
template <a_vram_quads_kit kit_, typename schedule_>
__device__ __forceinline__ vram_indexer_rescoring<kit_, schedule_> vram_view(
    vram_rescoring_t const& rescoring, vram_flat_storage_t const& storage) noexcept {
    return {reinterpret_cast<typename kit_::fragment_t const*>(rescoring.heads), rescoring.weights,
            rescoring.heads_count, storage.fragments_per_row};
}
template <a_vram_quads_kit kit_>
__device__ __forceinline__ vram_fold_view<kit_> vram_view(vram_fold_t const& fold) noexcept {
    return {{fold.bin_shards, fold.storage.connectivity, vram_view<kit_>(fold.storage).geometry, fold.row_bits,
             (1u << fold.row_bits) - 1u},
            fold.fold_shards,
            fold.shards_count,
            fold.shard,
            fold.cross_count,
            fold.selection_nodes,
            fold.scratch_bytes_per_warp,
            fold.step,
            fold.arena,
            vram_view(fold.arena_shape),
            fold.telemetry,
            fold.assigned_nodes};
}
__device__ __forceinline__ vram_ranking_view_t vram_view(vram_ranking_t const& ranking) noexcept {
    return {ranking.keys,          ranking.scores, ranking.counts,    ranking.keys_stride,
            ranking.scores_stride, ranking.width,  ranking.key_bytes, ranking.score_bytes};
}

#pragma endregion Views

/** Slot zero spills to the arena. Only an attention rung with whole slots per group splits. */
template <u32_t slots_, typename schedule_, vram_order_t order_ = vram_order_t::walk_k>
struct vram_frontier_of {
    using warp_t = typename schedule_::warp_t;
    static constexpr bool grouped_k = order_ == vram_order_t::attend_k && vram_rung_fits_head_groups(slots_);
    using registers_t = std::conditional_t<grouped_k, vram_head_groups_frontier<slots_, warp_t, node_id_t>,
                                           vram_register_frontier<slots_, warp_t, node_id_t, distance_t, order_>>;
    using arena_t = vram_arena_frontier<warp_t, typename schedule_::scan_t, node_id_t, distance_t, order_>;
    using type = std::conditional_t<slots_ == 0, arena_t, registers_t>;
};

#pragma region Builders

/**
 *  @brief One warp inserts one node, and warps never synchronize beyond per-neighbor slot-0
 *      locks: no device watermark, no publication order, no compare-and-swap.
 *
 *  @section dense_vram_nvidia_index_concurrency Concurrency & Publication
 *
 *  IDs are batch-local: the host claims a dense range, and each warp assigns itself the next offset
 *  within it, so sibling batches never cross-claim. To an inserting walk a node is usable exactly
 *  when its slot 0 acquire-loads a non-sentinel; a self-loop there means published-empty, and every
 *  give-up path still publishes one, so an assigned ID never stalls anyone. Landmark sampling
 *  probes past unpublished hits, so out-of-order publication costs retries, never correctness. The
 *  host launches a batch in admission waves, each no wider than the rows already published nor
 *  narrower than 32, so no walk waits on its graph while the graph is small. A appended node only
 *  threads its picks onto their chains; the wave's @ref unum::usearch::dense::vram_back_link launch
 *  links them back, so appended nodes of one wave reach each other only through their own picks.
 *  Searches see a batch only once the host has drained it and turned the watermark past it, a whole
 *  batch at a time and in claim order, and follow no neighbor at or past the watermark they
 *  launched under.
 */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t candidate_slots_, u32_t resident_blocks_>
__device__ __forceinline__ void vram_insert(vram_build_view<kit_> const& view) {
    using warp_t = typename schedule_::warp_t;
    // The scratch slice hosts the query span while traversing, then the candidate cache while
    // selecting; the exact visited set lives in the warp's arena slice, not in shared memory.
    extern __shared__ byte_t dynamic_scratch[];
    __shared__ vram_gathered<kit_, warp_t> gathered[vram_warps_per_block_k];
    __shared__ typename schedule_::shared_t schedule_states[vram_warps_per_block_k];

    vram_warp_slice_t const slice = vram_carve_slice<warp_t, node_id_t>(view, dynamic_scratch);
    u32_t const warp = slice.warp, lane = slice.lane;
    typename vram_steps<kit_>::query_step_vec_t* const query_span =
        reinterpret_cast<typename vram_steps<kit_>::query_step_vec_t*>(slice.scratch);
    u32_t const selection_nodes = view.selection_nodes;
    vram_vector_cache<typename kit_::fragment_t> cache {reinterpret_cast<typename kit_::fragment_t*>(slice.scratch),
                                                        view.storage.geometry.fragments_per_row};
    vram_selection_scratch<node_id_t> const selection = carve_selection_scratch<node_id_t>(cache, selection_nodes);
    cache.ids_ = view.arena_shape.scratch_bytes ? selection.candidate_ids : nullptr;
    typename kit_::norms_t* const candidate_norms = reinterpret_cast<typename kit_::norms_t*>(
        selection.end(selection_nodes));
    schedule_ schedule {schedule_states[warp], lane};
    using frontier_t = typename vram_frontier_of<candidate_slots_, schedule_>::type;
    while (true) {
        u32_t new_node_id = lane == 0 ? warp_t::fetch_add_relaxed(*view.assigned_nodes, 1u) : 0;
        new_node_id = view.first_id + warp_t::shuffle(new_node_id, 0);
        if (new_node_id >= view.end_id) return;

        vram_warp_context<frontier_t> context;
        if constexpr (candidate_slots_ == 0) {
            context.frontier.tail_.entries_ = view.arena_shape.template tail_span<node_id_t>(view.arena,
                                                                                             slice.warp_index);
            context.frontier.tail_.capacity_ = view.arena_shape.tail_entries;
            context.frontier.expansion_target_ = view.expansion;
        }
        context.random_generator = vram_lane_generator<warp_t>(new_node_id, lane);
        vram_visited_set<warp_t, node_id_t> visited {slice.visited_slots, view.arena_shape.visited_hash_shift,
                                                     view.epoch_base + (new_node_id - view.first_id) + 1};
        vram_insert_one<kit_, schedule_, resident_blocks_>( //
            view, new_node_id, visited, query_span, cache, schedule, selection, candidate_norms, gathered[warp],
            context, lane);
        context.telemetry.tail_compactions = context.frontier.compactions();
        context.telemetry.tail_dropped = context.frontier.dropped();
        context.telemetry.visited_saturations = visited.saturations_;
        context.telemetry.template flush<warp_t, vram_traversal_t::inserting_k>(view.telemetry, lane);
    }
}

/** Back-links an insertion wave: one warp per node any appended node picked, each assigned from the
 *  launch counter, the only writer of that node's row, so no row is locked. Each node's chain head
 *  resets to unknown once merged, leaving the heads ready for the next wave. */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_>
__device__ __forceinline__ void vram_back_link(vram_build_view<kit_> const& view) {
    using warp_t = typename schedule_::warp_t;
    extern __shared__ byte_t dynamic_scratch[];
    __shared__ vram_gathered<kit_, warp_t> gathered[vram_warps_per_block_k];
    __shared__ typename schedule_::shared_t schedule_states[vram_warps_per_block_k];

    vram_warp_slice_t const slice = vram_carve_slice<warp_t, node_id_t>(view, dynamic_scratch);
    u32_t const warp = slice.warp, lane = slice.lane;
    u32_t const selection_nodes = view.selection_nodes;
    vram_vector_cache<typename kit_::fragment_t> cache {reinterpret_cast<typename kit_::fragment_t*>(slice.scratch),
                                                        view.storage.geometry.fragments_per_row};
    vram_selection_scratch<node_id_t> const selection = carve_selection_scratch<node_id_t>(cache, selection_nodes);
    cache.ids_ = view.arena_shape.scratch_bytes ? selection.candidate_ids : nullptr;
    typename kit_::norms_t* const candidate_norms = reinterpret_cast<typename kit_::norms_t*>(
        selection.end(selection_nodes));
    schedule_ schedule {schedule_states[warp], lane};
    u32_t const touched = *view.touched_count;
    while (true) {
        u32_t offset = lane == 0 ? warp_t::fetch_add_relaxed(*view.assigned_nodes, 1u) : 0;
        offset = warp_t::shuffle(offset, 0);
        if (offset >= touched) return;
        node_id_t const node_id = view.touched_ids[offset];
        vram_telemetry_t telemetry;
        vram_back_link_one<kit_, schedule_, resident_blocks_>( //
            view.storage, node_id, nullptr, 0, view.link_heads[node_id], view.link_next, view.first_id, cache,
            selection_nodes - 1, schedule, candidate_norms, selection, gathered[warp], telemetry, lane);
        if (lane == 0) view.link_heads[node_id] = node_id_unknown_k;
        telemetry.template flush<warp_t, vram_traversal_t::inserting_k>(view.telemetry, lane);
    }
}

/** One warp folds one row of the launching shard at a time, assigning itself rows from the pass
 *  counter: a re-selection reads every shard of the bin and writes only its own rows' fold rows,
 *  picks and links, and a merge writes only its own rows' fold rows. */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_>
__device__ __forceinline__ void vram_fold(vram_fold_view<kit_> const& view) {
    using warp_t = typename schedule_::warp_t;
    extern __shared__ byte_t dynamic_scratch[];
    __shared__ vram_gathered<kit_, warp_t> gathered[vram_warps_per_block_k];
    __shared__ typename schedule_::shared_t schedule_states[vram_warps_per_block_k];

    vram_warp_slice_t const slice = vram_carve_slice<warp_t, node_id_t>(view, dynamic_scratch);
    u32_t const warp = slice.warp, lane = slice.lane;
    u32_t const selection_nodes = view.selection_nodes;
    vram_vector_cache<typename kit_::fragment_t> cache {reinterpret_cast<typename kit_::fragment_t*>(slice.scratch),
                                                        view.bin.geometry.fragments_per_row};
    vram_selection_scratch<node_id_t> const selection = carve_selection_scratch<node_id_t>(cache, selection_nodes);
    cache.ids_ = view.arena_shape.scratch_bytes ? selection.candidate_ids : nullptr;
    typename kit_::norms_t* const candidate_norms = reinterpret_cast<typename kit_::norms_t*>(
        selection.end(selection_nodes));
    schedule_ schedule {schedule_states[warp], lane};
    u32_t const rows = view.bin.shards[view.shard].rows_count;
    node_id_t const base = view.shard << view.bin.row_bits;
    auto const assign = [&]() noexcept -> u32_t {
        u32_t const row = lane == 0 ? warp_t::fetch_add_relaxed(*view.assigned_nodes, 1u) : 0;
        return warp_t::shuffle(row, 0);
    };
    // The phase is a launch argument, so the branch sits outside the loop every warp spins in.
    if (view.step == vram_fold_step_t::reselect_k)
        for (u32_t row = assign(); row < rows; row = assign()) {
            vram_telemetry_t telemetry;
            vram_fold_reselect_one<kit_, schedule_, resident_blocks_>( //
                view, base | row, cache, schedule, selection, candidate_norms, gathered[warp], telemetry, lane);
            telemetry.template flush<warp_t, vram_traversal_t::searching_k>(view.telemetry, lane);
        }
    else
        for (u32_t row = assign(); row < rows; row = assign()) {
            vram_telemetry_t telemetry;
            telemetry.changed_nodes += vram_fold_merge_one<kit_, schedule_, resident_blocks_>( //
                view, base | row, cache, schedule, selection, candidate_norms, gathered[warp], telemetry, lane);
            telemetry.template flush<warp_t, vram_traversal_t::searching_k>(view.telemetry, lane);
        }
}

/** Rebuilds the norms column from the vectors matrix for rows @c [first_row,first_row+rows_count),
 *  one warp per row; norms are derived state, never serialized. */
template <a_vram_quads_kit kit_, a_vram_warp warp_type_, typename scan_type_>
__device__ __forceinline__ void vram_derive_norms(vram_flat_view<kit_> const& storage, u32_t first_row,
                                                  u32_t rows_count) {
    using warp_t = warp_type_;
    vram_grid_warp_t const warp = vram_grid_warp<warp_t>();
    for (u32_t row = first_row + warp.index; row < first_row + rows_count; row += warp.count) {
        typename kit_::fragment_t const* const stored = storage.vector_span_for(row);
        typename kit_::norms_accumulator_t accumulator {};
        for (u32_t operand = warp.lane; operand < storage.geometry.code_fragments_per_row; operand += warp_t::width_k)
            accumulator = kit_::accumulate_norms(
                vram_steps<kit_>::load_step(stored, storage.geometry.scales_offset, operand), accumulator);
        accumulator = vram_reduce_norms<warp_t, scan_type_>(accumulator);
        if (warp.lane == 0) storage.norm_ref_for(row) = kit_::partials_to_norms(accumulator);
    }
}

#pragma endregion Builders

#pragma region Walks

/** Grouped-query heads as a device rescoring: the walk navigates by a token's first head and keeps
 *  its dots, the warp reads the batch once more for every further head, every head's dots go into
 *  the warp's scratch for the attend fold, and a node's distance is 1 − maxₕ qₕ · k, so every
 *  head's own region is explored. */
template <a_vram_quads_kit kit_, a_vram_warp warp_type_>
struct vram_attend_heads_rescoring {
    using warp_t = warp_type_;
    using fragment_t = typename kit_::fragment_t;
    using step_vec_t = typename vram_steps<kit_>::step_vec_t;
    using dot_t = typename kit_::dot_t;

    /** Every token's heads as staged rows, @b [tokens·heads,fragments_per_row], device-resident. */
    fragment_t const* heads; // device-boundary

    /** The walking warp's scratch, opening with the batch dots, @b [heads,lanes]; set per walk. */
    f32_t* dots; // device-boundary

    /** Heads per token. */
    u32_t heads_count;

    /** Fragments per staged head row. */
    u32_t fragments_per_row;

    template <a_vram_frontier frontier_>
    __device__ __forceinline__ vram_attend_heads_rescoring
    for_query(u32_t query_index, vram_warp_context<frontier_> const& context) const noexcept {
        vram_attend_heads_rescoring narrowed = *this;
        narrowed.heads = vram_row(heads, query_index, heads_count * fragments_per_row);
        narrowed.dots = reinterpret_cast<f32_t*>(context.scratch);
        return narrowed;
    }

    /** Scores the batch against every head past the first as
     *  @ref unum::usearch::dense::vram_score_batch scores it against the query: a sub-warp of
     *  @c lanes_per_row lanes owns one row, and each key fragment it loads meets every head, so no
     *  load window reads @p resident_blocks_. */
    template <u32_t resident_blocks_>
    __device__ __forceinline__ vram_scored_node<node_id_t> rescore(vram_flat_view<kit_> const& storage,
                                                                   vram_gathered<kit_, warp_t>& gathered,
                                                                   u32_t gathered_count, u32_t lane,
                                                                   vram_scored_node<node_id_t> scored) const noexcept {
        constexpr u32_t lanes_k = warp_t::width_k;
        u32_t const lanes_log2 = warp_t::highest_bit(storage.geometry.lanes_per_row);
        u32_t const lane_in_row = lane & (storage.geometry.lanes_per_row - 1);
        bool const live = lane < gathered_count;
        if (live) dots[lane] = static_cast<f32_t>(gathered.dots[lane]);
        for (u32_t row_base = 0; heads_count != 1 && row_base < gathered_count; row_base += lanes_k >> lanes_log2) {
            u32_t const row = row_base + (lane >> lanes_log2);
            for (u32_t step = 0; step != storage.geometry.code_fragments_per_lane; ++step) {
                u32_t const operand_index = lane_in_row + (step << lanes_log2);
                bool const loads = row < gathered_count && operand_index < storage.geometry.code_fragments_per_row;
                step_vec_t const key = loads
                                           ? vram_steps<kit_>::load_step(storage.vector_span_for(gathered.ids[row]),
                                                                         storage.geometry.scales_offset, operand_index)
                                           : step_vec_t {};
                for (u32_t head = 1; head != heads_count; ++head) {
                    step_vec_t const query = loads ? vram_steps<kit_>::load_step(heads + head * fragments_per_row,
                                                                                 storage.geometry.scales_offset,
                                                                                 operand_index)
                                                   : step_vec_t {};
                    dot_t const dot = vram_reduce<warp_t>(kit_::accumulate_dot(key, query, dot_t {}),
                                                          storage.geometry.lanes_per_row);
                    f32_t& slot = dots[head * lanes_k + row];
                    if (lane_in_row == 0 && row < gathered_count) slot = (step ? slot : 0.f) + static_cast<f32_t>(dot);
                }
            }
        }
        warp_t::sync();
        if (!live) return scored;
        f32_t best = dots[lane];
        for (u32_t head = 1; head != heads_count; ++head) best = std::fmax(best, dots[head * lanes_k + lane]);
        scored = vram_scored_node<node_id_t>::make(1 - best, gathered.ids[lane]);
        gathered.scored[lane] = scored;
        return scored;
    }
};

/** The walk's sink over a caller's @c an_attend_sink: opens the caller's fold past every head's
 *  batch dots in the warp's scratch, hands it each scored batch with those dots, and lets the
 *  caller close the token. */
template <a_vram_quads_kit kit_, a_vram_warp warp_type_, typename sink_type_>
struct vram_attend_sink {
    using warp_t = warp_type_;

    /** The caller's fold of one walk, and the dots @ref vram_attend_heads_rescoring leaves it,
     *  @b [heads,lanes]. */
    struct fold_t {
        typename sink_type_::fold_t folded;
        f32_t* head_dots; // device-boundary

        __device__ __forceinline__ walk_demand_t absorb(vram_gathered<kit_, warp_t> const& gathered,
                                                        u32_t gathered_count, u32_t lane) noexcept {
            return folded.template absorb<warp_t>(gathered.scored, gathered_count, head_dots, lane);
        }
    };

    sink_type_ sink;

    /** The keys the walk scores, which the caller's fold may read as well. */
    vram_flat_view<kit_> storage;

    /** Heads per token. */
    u32_t heads_count;

    __device__ __forceinline__ u32_t wanted() const noexcept
        requires a_final_ranks_sink<sink_type_>
    {
        return sink.wanted();
    }

    template <a_vram_frontier frontier_>
    __device__ __forceinline__ fold_t open(u32_t query_index, vram_warp_context<frontier_> const& context,
                                           u32_t lane) const noexcept {
        f32_t* const head_dots = reinterpret_cast<f32_t*>(context.scratch);
        byte_t* const scratch = reinterpret_cast<byte_t*>(head_dots + heads_count * warp_t::width_k);
        return {sink.template open<kit_, warp_t>(query_index, storage, scratch, lane), head_dots};
    }

    template <a_vram_frontier frontier_>
    __device__ __forceinline__ void close(fold_t const& fold, vram_warp_context<frontier_>&, u32_t query_index,
                                          u32_t lane) const noexcept {
        sink.template close<warp_t>(fold.folded, query_index, lane);
    }
};

/** Runs one walk family on its rung, the arena frontier at slot zero, under @p resident_blocks_
 *  blocks per multiprocessor. */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t slots_, u32_t resident_blocks_, typename sink_,
          typename rescoring_>
__device__ __forceinline__ void vram_walk_rung(vram_search_view<kit_> const& view, sink_ const& sink,
                                               rescoring_ const& rescorings) {
    using warp_t = typename schedule_::warp_t;
    extern __shared__ byte_t dynamic_scratch[];
    __shared__ vram_gathered<kit_, warp_t> gathered[vram_warps_per_block_k];

    vram_warp_slice_t const slice = vram_carve_slice<warp_t, node_id_t>(view, dynamic_scratch);
    typename vram_steps<kit_>::query_step_vec_t* const query_span =
        reinterpret_cast<typename vram_steps<kit_>::query_step_vec_t*>(slice.scratch);
    constexpr vram_order_t order_k = std::is_same_v<rescoring_, vram_attend_heads_rescoring<kit_, warp_t>>
                                         ? vram_order_t::attend_k
                                         : vram_order_t::walk_k;
    typename vram_frontier_of<slots_, schedule_, order_k>::type frontier {};
    if constexpr (slots_ == 0) {
        frontier.tail_.entries_ = view.arena_shape.template tail_span<node_id_t>(view.arena, slice.warp_index);
        frontier.tail_.capacity_ = view.arena_shape.tail_entries;
        frontier.expansion_target_ = view.expansion;
    }
    while (true) {
        u32_t query_index = slice.lane == 0 ? warp_t::fetch_add_relaxed(*view.assigned_queries, 1u) : 0;
        query_index = warp_t::shuffle(query_index, 0);
        if (query_index >= view.queries_count) return;
        vram_visited_set<warp_t, node_id_t> visited {slice.visited_slots, view.arena_shape.visited_hash_shift,
                                                     view.epoch_base + query_index + 1};
        vram_walk_one<kit_, schedule_, resident_blocks_>(view, sink, rescorings, query_index, query_span, visited,
                                                         frontier, gathered[slice.warp], slice.lane);
    }
}

#pragma endregion Walks

#pragma region Audits

/** Marks @p seed_count stride-spread rows reached and in the first frontier - the audit's landmark
 *  set, spread over the ID space like the traversal samplers. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_mark_landmarks(vram_bitset_t reached, vram_bitset_t frontier, u32_t rows_count,
                                                    u32_t seed_count) {
    u32_t const seed = blockIdx.x * blockDim.x + threadIdx.x;
    if (seed >= seed_count) return;
    u32_t const row = static_cast<u32_t>(static_cast<u64_t>(seed) * rows_count / seed_count);
    vram_bitset_insert<warp_type_>(reached, row);
    vram_bitset_insert<warp_type_>(frontier, row);
}

/** One level of forward reachability: every row of @p frontier marks its targets reached, and the
 *  ones it reaches first enter @p next_frontier. Only the frontier expands, so a level is the same
 *  set of rows however the warps interleave, and sweeping until a level expands nothing takes the
 *  landmarks' eccentricity in levels; a level whose @p expanded_before reads zero was queued past
 *  convergence and has nothing to expand. The first expansion of a level counts it in @p levels, so
 *  the host reads the depth from one word. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_reachability_sweep(u32_t const* neighbors, u32_t rows_count, u32_t connectivity,
                                                        vram_bitset_t reached, vram_bitset_t frontier,
                                                        vram_bitset_t next_frontier, u32_t* expanded,
                                                        u32_t const* expanded_before, u32_t* levels) {
    // The level before finished ahead of this launch, so every thread reads one settled word.
    if (expanded_before && !*expanded_before) return;
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    for (u32_t row = warp.index; row < rows_count; row += warp.count) {
        if (!vram_bitset_contains<warp_type_>(frontier, row)) continue;
        if (warp.lane == 0 && !warp_type_::fetch_add_relaxed(*expanded, 1u)) warp_type_::fetch_add_relaxed(*levels, 1u);
        vram_for_each_link<warp_type_>(neighbors, connectivity, rows_count, row, warp.lane, [&](u32_t target) noexcept {
            if (vram_bitset_insert<warp_type_>(reached, target)) vram_bitset_insert<warp_type_>(next_frontier, target);
        });
    }
}

/** One level of reachability back toward the landmarks: every row outside @p reaches_root with a
 *  target in @p back_settled, the rows reaching back before this level, enters it. No reverse
 *  adjacency is built, so a warp reads each such row's own links, and a level is the same set of
 *  rows however the warps interleave. Each row it marks counts in @p expanded beside the forward
 *  sweep's, so one counter ends both directions, and stamps @p sweep_number into @p back_levels;
 *  a level whose @p expanded_before reads zero was queued past convergence. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_reachability_back_sweep(u32_t const* neighbors, u32_t rows_count,
                                                             u32_t connectivity, vram_bitset_t reaches_root,
                                                             vram_bitset_t back_settled, u32_t* expanded,
                                                             u32_t const* expanded_before, u32_t* back_levels,
                                                             u32_t sweep_number) {
    if (expanded_before && !*expanded_before) return;
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    for (u32_t row = warp.index; row < rows_count; row += warp.count) {
        // Only this warp sets the row's bit, so every lane reads the same answer.
        if (vram_bitset_contains<warp_type_>(reaches_root, row)) continue;
        bool settled_target = false;
        vram_for_each_link<warp_type_>(neighbors, connectivity, rows_count, row, warp.lane, [&](u32_t target) noexcept {
            settled_target = settled_target || vram_bitset_contains<warp_type_>(back_settled, target);
        });
        if (!warp_type_::any(settled_target) || warp.lane != 0) continue;
        vram_bitset_insert<warp_type_>(reaches_root, row);
        warp_type_::fetch_add_relaxed(*expanded, 1u);
        // Every marking warp of the level stores the same value.
        warp_type_::store_relaxed(*back_levels, sweep_number);
    }
}

/** Counts the islands - the rows @p reached lacks, or @p reaches_root lacks when the audit swept
 *  back - in @p islands_cursor, collecting their IDs into @p island_ids when it is given, and the
 *  unreached among them in @p unreached_cursor when it is given. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_reachability_islands(vram_bitset_t reached, u32_t rows_count, u32_t* island_ids,
                                                          u32_t* islands_cursor, vram_bitset_t reaches_root = {},
                                                          u32_t* unreached_cursor = nullptr) {
    u32_t const row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows_count) return;
    bool const unreached = !vram_bitset_contains<warp_type_>(reached, row);
    if (unreached && unreached_cursor) warp_type_::fetch_add_relaxed(*unreached_cursor, 1u);
    if (!unreached && (!reaches_root.words || vram_bitset_contains<warp_type_>(reaches_root, row))) return;
    u32_t const slot = warp_type_::fetch_add_relaxed(*islands_cursor, 1u);
    if (island_ids) island_ids[slot] = row;
}

/** Counts, for every row, the reached rows that point at it - the links a reconnection may take
 *  from a reached resident only while another one remains. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_reached_in_links(u32_t const* neighbors, u32_t rows_count, u32_t connectivity,
                                                      vram_bitset_t reached, u32_t* in_links) {
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    for (u32_t row = warp.index; row < rows_count; row += warp.count) {
        if (!vram_bitset_contains<warp_type_>(reached, row)) continue;
        vram_for_each_link<warp_type_>(neighbors, connectivity, rows_count, row, warp.lane, [&](u32_t target) noexcept {
            warp_type_::fetch_add_relaxed(in_links[target], 1u);
        });
    }
}

/** Reconnects each island, bypassing the diversity judgment that dropped its links. An unreached
 *  island links into the first of its reached forward picks with room for it, or into the landmark
 *  covering its ID. One reaching no landmark back, when the audit swept back, takes an out-link in
 *  its own row to that landmark, unless a live pick already reaches one. A link takes a free slot
 *  when one is left, otherwise a slot spread across the tail. Every link is a compare-and-swap that
 *  never displaces an unreached resident of a reached row, the round's sibling moves, nor a reached
 *  resident whose own @p in_links would drop to zero, so no reconnection leaves another node an
 *  island; @p reconnected counts the links actually written. Exclusive pass: the launch boundary
 *  publishes every write, so each access is relaxed. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_reconnect_island(u32_t* neighbors, u32_t connectivity, u32_t const* island_ids,
                                                      u32_t islands_count, vram_bitset_t reached, u32_t rows_count,
                                                      u32_t seed_count, u32_t* in_links, u32_t* reconnected,
                                                      vram_bitset_t reaches_root = {}) {
    u32_t const island_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (island_index >= islands_count) return;
    u32_t const island = island_ids[island_index];
    u32_t const spread = heal_spread(connectivity);

    // Whether `linked` now sits in the owner's row, placing it there when a slot allows.
    auto const attach = [&](u32_t owner, u32_t linked) noexcept {
        u32_t* const owner_row = vram_row(neighbors, owner, connectivity);
        bool const owner_reached = vram_bitset_contains<warp_type_>(reached, owner);
        auto const claim = [&](u32_t slot, u32_t resident) noexcept {
            if (!warp_type_::compare_exchange_relaxed(owner_row[slot], resident, linked)) return false;
            warp_type_::fetch_add_relaxed(*reconnected, 1u);
            return true;
        };
        for (u32_t slot = 0; slot != connectivity; ++slot) {
            u32_t const resident = warp_type_::load_relaxed(owner_row[slot]);
            if (resident == linked) return true; // Already wired; the audit raced a heal.
            if (resident != node_id_unknown_k && resident != owner) continue;
            if (claim(slot, resident)) return true;
        }
        for (u32_t attempt = 0; attempt != spread; ++attempt) {
            u32_t const target_slot = connectivity - 1 - (linked + attempt) % spread;
            u32_t const resident = warp_type_::load_relaxed(owner_row[target_slot]);
            if (resident == linked) return true;
            // An unreached row proves no in-link, and only its own island writes it.
            if (!owner_reached) {
                if (claim(target_slot, resident)) return true;
                continue;
            }
            if (resident != node_id_unknown_k && !vram_bitset_contains<warp_type_>(reached, resident))
                continue; // A sibling island linked first.
            // A reached resident gives this link up only while another reached row still points at
            // it.
            bool const evicting = resident != node_id_unknown_k && resident != owner;
            if (evicting && warp_type_::fetch_sub_relaxed(in_links[resident], 1u) <= 1u) {
                warp_type_::fetch_add_relaxed(in_links[resident], 1u);
                continue;
            }
            if (claim(target_slot, resident)) return true;
            if (evicting) warp_type_::fetch_add_relaxed(in_links[resident], 1u);
        }
        return false;
    };
    // The first of the row's picks in `bitset`, or the sentinel.
    auto const first_pick_in = [&](u32_t* picks, vram_bitset_t bitset) noexcept {
        for (u32_t slot = 0; slot != connectivity; ++slot) {
            u32_t const pick = warp_type_::load_relaxed(picks[slot]);
            if (pick != node_id_unknown_k && pick != island && pick < rows_count &&
                vram_bitset_contains<warp_type_>(bitset, pick))
                return pick;
        }
        return node_id_unknown_k;
    };

    // A walk starts at the landmark covering this ID by definition, which is what makes it reached
    // and reaching back.
    u32_t landmark = island;
    if (seed_count) {
        u32_t const seed = static_cast<u32_t>(static_cast<u64_t>(island) * seed_count / rows_count);
        landmark = static_cast<u32_t>(static_cast<u64_t>(seed) * rows_count / seed_count);
    }
    u32_t* const island_row = vram_row(neighbors, island, connectivity);
    if (!vram_bitset_contains<warp_type_>(reached, island)) {
        bool attached = false;
        for (u32_t slot = 0; slot != connectivity && !attached; ++slot) {
            u32_t const pick = island_row[slot];
            attached = pick != node_id_unknown_k && pick != island && vram_bitset_contains<warp_type_>(reached, pick) &&
                       attach(pick, island);
        }
        if (!attached && landmark != island) attach(landmark, island);
    }
    if (!reaches_root.words || vram_bitset_contains<warp_type_>(reaches_root, island)) return;
    if (first_pick_in(island_row, reaches_root) != node_id_unknown_k) return;
    if (landmark != island) attach(island, landmark);
}

#pragma endregion Audits

#pragma region Health Check

/** An island node's roles, the bits of its word in the island roles: the first two are its strong
 *  component's, as on RAM, and the last marks a member reaching its color's least rank while its
 *  component is being named. */
enum vram_island_role_t : u32_t {
    vram_unreached_island_k = 1,
    vram_stranded_island_k = 2,
    vram_links_to_component_k = 4,
    vram_linked_from_component_k = 8,
    vram_reaches_color_root_k = 16,
};

/** Lowers @p word to @p value where it holds more, answering whether this call lowered it. */
template <a_vram_warp warp_type_, typename value_type_>
__device__ __forceinline__ bool vram_fetch_min(value_type_& word, value_type_ value) noexcept {
    for (value_type_ observed = warp_type_::load_relaxed(word); value < observed;
         observed = warp_type_::load_relaxed(word))
        if (warp_type_::compare_exchange_relaxed(word, observed, value)) return true;
    return false;
}

/** Raises @p word to @p value where it holds less. */
template <a_vram_warp warp_type_, typename value_type_>
__device__ __forceinline__ void vram_fetch_max(value_type_& word, value_type_ value) noexcept {
    for (value_type_ observed = warp_type_::load_relaxed(word); observed < value;
         observed = warp_type_::load_relaxed(word))
        if (warp_type_::compare_exchange_relaxed(word, observed, value)) return;
}

/** Clears @p bits in @p word, answering whether any of them was set. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ bool vram_fetch_clear(u32_t& word, u32_t bits) noexcept {
    for (u32_t observed = warp_type_::load_relaxed(word); observed & bits; observed = warp_type_::load_relaxed(word))
        if (warp_type_::compare_exchange_relaxed(word, observed, observed & ~bits)) return true;
    return false;
}

/** The least of every lane's @p value. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ u32_t vram_reduce_min(u32_t value) noexcept {
    for (u32_t mask = warp_type_::width_k / 2; mask; mask >>= 1)
        value = min_of(value, warp_type_::shuffle_xor(value, mask));
    return value;
}

/** Whether @p node is in the root's strong component: reached from it, reaching it. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ bool vram_in_component(vram_health_t const& health, u32_t node) noexcept {
    return vram_bitset_contains<warp_type_>(health.reached, node) &&
           vram_bitset_contains<warp_type_>(health.reaches_root, node);
}

/** The rank of island node @p node among the @p islands ascending island nodes. */
__device__ __forceinline__ u32_t vram_island_rank(vram_health_t const& health, u32_t islands, u32_t node) noexcept {
    u32_t first = 0;
    for (u32_t count = islands; count;) {
        u32_t const half = count / 2;
        if (health.island_nodes[first + half] < node) first += half + 1, count -= half + 1;
        else count = half;
    }
    return first;
}

/** Hands @p visit the rank of every island the calling lane's slots of island node @p node link
 *  to. */
template <a_vram_warp warp_type_, typename visit_type_>
__device__ __forceinline__ void vram_for_each_island_link(vram_health_t const& health, u32_t islands, u32_t node,
                                                          u32_t lane, visit_type_&& visit) noexcept {
    vram_for_each_link<warp_type_>(health.neighbors, health.connectivity, health.rows_count, node, lane,
                                   [&](u32_t target) noexcept {
                                       if (!vram_in_component<warp_type_>(health, target))
                                           visit(vram_island_rank(health, islands, target));
                                   });
}

/** The lowest depth to root among the links one warp read, and how many links met it. */
struct vram_way_to_root_t {
    u32_t lowest = vram_unknown_depth_k, at_lowest = 0;

    __device__ __forceinline__ void note(u32_t depth) noexcept {
        if (depth < lowest) lowest = depth, at_lowest = 1;
        else at_lowest += depth == lowest && depth != vram_unknown_depth_k;
    }

    /** The warp's way, folded from every lane's. */
    template <a_vram_warp warp_type_>
    __device__ __forceinline__ vram_way_to_root_t reduced() const noexcept {
        u32_t const least = vram_reduce_min<warp_type_>(lowest);
        return {least, vram_reduce_sum<warp_type_>(lowest == least ? at_lowest : 0u)};
    }
};

/** Lowers @p node 's depth to root to one past @p way 's lowest, marking its way to the root the
 *  first time, so passes repeated until none lowers leave every entry at its shortest depth,
 *  whatever order the warps run in. Called by one lane, which counts the write in @p lowered and a
 *  first mark in @p marked. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_mark_reaches_root(vram_health_t const& health, u32_t node, vram_way_to_root_t way,
                                                       u32_t& lowered, u32_t& marked) noexcept {
    u32_t const depth = min_of(way.lowest + 1u, vram_unknown_depth_k - 1u);
    if (way.lowest == vram_unknown_depth_k || depth >= warp_type_::load_relaxed(health.depths_to_root[node])) return;
    warp_type_::store_relaxed(health.depths_to_root[node], static_cast<u8_t>(depth));
    ++lowered;
    marked += vram_bitset_insert<warp_type_>(health.reaches_root, node);
}

/** Adds the depths one warp's lane zero @p lowered into @p counter, and the entries it @p marked
 *  first to the swept ones. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_count_marks(vram_health_t const& health, u32_t& counter, u32_t lowered,
                                                 u32_t marked, u32_t lane) noexcept {
    if (lane != 0) return;
    if (lowered) warp_type_::fetch_add_relaxed(counter, lowered);
    if (marked) warp_type_::fetch_add_relaxed(health.counters->swept, u64_t {marked});
}

/** One depth of a health check from its root, one warp an entry: every entry at @c health.depth
 *  counts an in-link into each target, reaches the targets no entry reached before one depth
 *  deeper, counts a shallower in-link into every target at that depth or still being stored, and
 *  marks its own way to the root in the same read. A depth whose predecessor reached nothing was
 *  queued past convergence and leaves. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_health_expand(vram_health_t const& health) {
    u32_t const parity = health.depth & 1u;
    if (health.depth && !warp_type_::load_relaxed(health.counters->reached[parity ^ 1u])) return;
    bool const saturated = health.depth >= vram_unknown_depth_k - 1u;
    u8_t const own = static_cast<u8_t>(min_of(health.depth, vram_unknown_depth_k - 1u));
    u8_t const child = static_cast<u8_t>(min_of(health.depth + 1u, vram_unknown_depth_k - 1u));
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    u32_t reached = 0, lowered = 0, marked = 0;
    for (u32_t row = warp.index; row < health.rows_count; row += warp.count) {
        if (!vram_bitset_contains<warp_type_>(health.reached, row) ||
            warp_type_::load_relaxed(health.depths_from_root[row]) != own)
            continue;
        // Past the deepest recorded depth an entry marks its expansion in its shallower in-links,
        // which no link counts into there.
        if (saturated) {
            u32_t expanded = 0;
            if (warp.lane == 0) expanded = warp_type_::exchange_acquire(health.shallower_in_links[row], 1u);
            if (warp_type_::shuffle(expanded, 0)) continue;
        }
        vram_way_to_root_t way;
        vram_for_each_link<warp_type_>(
            health.neighbors, health.connectivity, health.rows_count, row, warp.lane, [&](u32_t target) noexcept {
                // Every reached in-link counts; the first one reaches the target.
                if (!warp_type_::fetch_add_relaxed(health.in_links[target], 1u) &&
                    vram_bitset_insert<warp_type_>(health.reached, target))
                    warp_type_::store_relaxed(health.depths_from_root[target], child), ++reached;
                // A depth still unknown is one another warp reached this depth and is storing.
                u8_t const target_depth = warp_type_::load_relaxed(health.depths_from_root[target]);
                if (child != vram_unknown_depth_k - 1 &&
                    (target_depth == child || target_depth == vram_unknown_depth_k))
                    warp_type_::fetch_add_relaxed(health.shallower_in_links[target], 1u);
                way.note(warp_type_::load_relaxed(health.depths_to_root[target]));
            });
        way = way.template reduced<warp_type_>();
        if (warp.lane == 0) vram_mark_reaches_root<warp_type_>(health, row, way, lowered, marked);
    }
    reached = vram_reduce_sum<warp_type_>(reached);
    if (warp.lane == 0 && reached) {
        warp_type_::fetch_add_relaxed(health.counters->reached[parity], reached);
        warp_type_::fetch_add_relaxed(health.counters->swept, u64_t {reached});
        warp_type_::fetch_add_relaxed(health.depth_entries[child], reached);
        // Every warp reaching anything at this depth stores the same count of depths.
        warp_type_::store_relaxed(health.counters->depth_from_root, health.depth + 1u);
    }
    vram_count_marks<warp_type_>(health, health.counters->marked[parity], lowered, marked, warp.lane);
}

/** One recheck of a health check, one warp an entry: every reached entry lowers its depth to root
 *  when a link now leads to an entry nearer to the root. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_health_recheck(vram_health_t const& health) {
    u32_t const parity = health.depth & 1u;
    if (health.depth && !warp_type_::load_relaxed(health.counters->marked[parity ^ 1u])) return;
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    u32_t lowered = 0, marked = 0;
    for (u32_t row = warp.index; row < health.rows_count; row += warp.count) {
        if (!vram_bitset_contains<warp_type_>(health.reached, row)) continue;
        vram_way_to_root_t way;
        vram_for_each_link<warp_type_>(
            health.neighbors, health.connectivity, health.rows_count, row, warp.lane,
            [&](u32_t target) noexcept { way.note(warp_type_::load_relaxed(health.depths_to_root[target])); });
        way = way.template reduced<warp_type_>();
        if (warp.lane == 0) vram_mark_reaches_root<warp_type_>(health, row, way, lowered, marked);
    }
    if (warp.lane == 0 && lowered) warp_type_::store_relaxed(health.counters->depth_to_root, health.depth + 1u);
    vram_count_marks<warp_type_>(health, health.counters->marked[parity], lowered, marked, warp.lane);
}

/** Writes the islands, the entries outside the root's component, in ascending order from one block
 *  walking the bitset words in order under a block-wide prefix sum, so ranks match RAM's; every
 *  island's columns start empty, its color its own rank, and the counters take the count. */
template <a_vram_warp warp_type_, typename scan_type_>
__device__ __forceinline__ void vram_order_islands(vram_health_t const& health) {
    if (blockIdx.x) return;
    constexpr u32_t width_k = warp_type_::width_k;
    __shared__ u32_t warp_totals[vram_warps_per_block_k];
    u32_t const lane = threadIdx.x % width_k, warp = threadIdx.x / width_k;
    u32_t const words = divide_round_up(health.rows_count, 32u);
    u32_t carried = 0;
    for (u32_t base = 0; base < words; base += blockDim.x) {
        u32_t const word = base + threadIdx.x;
        u32_t lanes = 0;
        if (word < words) {
            u32_t const tail = health.rows_count - word * 32;
            u32_t const visible_lanes = tail >= 32 ? ~0u : (1u << tail) - 1u;
            lanes = ~(warp_type_::load_relaxed(health.reached.words[word]) &
                      warp_type_::load_relaxed(health.reaches_root.words[word])) &
                    visible_lanes;
        }
        u32_t const count = warp_type_::count(lanes);
        u32_t const inclusive = scan_type_::warp_inclusive_sum(count, lane);
        if (lane == width_k - 1) warp_totals[warp] = inclusive;
        __syncthreads();
        u32_t rank = carried + inclusive - count;
        for (u32_t earlier = 0; earlier != warp; ++earlier) rank += warp_totals[earlier];
        for (; lanes; lanes &= lanes - 1, ++rank) {
            health.island_nodes[rank] = word * 32 + warp_type_::first(lanes);
            health.island_components[rank] = node_id_unknown_k;
            health.island_parents[rank] = node_id_unknown_k;
            health.island_labels[rank] = rank;
            health.island_roles[rank] = 0;
            health.island_entries[rank] = 0;
        }
        for (u32_t each = 0; each != vram_warps_per_block_k; ++each) carried += warp_totals[each];
        __syncthreads();
    }
    if (threadIdx.x == 0) health.counters->islands = carried;
}

/** One pass over the islands, one warp an island: the first marks those linking into the root's
 *  component, and every pass lowers the depth to root of those whose links now lead to an entry
 *  nearer to the root, as RAM's gather and components mark them; a pass after one that lowered
 *  nothing leaves at entry. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_health_islands(vram_health_t const& health) {
    u32_t const parity = health.depth & 1u;
    if (health.depth && !warp_type_::load_relaxed(health.counters->marked[parity ^ 1u])) return;
    u32_t const islands = warp_type_::load_relaxed(health.counters->islands);
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    u32_t lowered = 0, marked = 0;
    for (u32_t rank = warp.index; rank < islands; rank += warp.count) {
        u32_t const node = health.island_nodes[rank];
        bool links_to_component = false;
        vram_way_to_root_t way;
        vram_for_each_link<warp_type_>(health.neighbors, health.connectivity, health.rows_count, node, warp.lane,
                                       [&](u32_t target) noexcept {
                                           links_to_component |= vram_in_component<warp_type_>(health, target);
                                           way.note(warp_type_::load_relaxed(health.depths_to_root[target]));
                                       });
        bool const linking = warp_type_::any(links_to_component);
        way = way.template reduced<warp_type_>();
        if (warp.lane != 0) continue;
        if (!health.depth && linking) health.island_roles[rank] |= vram_links_to_component_k;
        vram_mark_reaches_root<warp_type_>(health, node, way, lowered, marked);
    }
    vram_count_marks<warp_type_>(health, health.counters->marked[parity], lowered, marked, warp.lane);
}

/**
 *  @brief One step of naming the islands' strong components by their least rank, as
 *      @c health.pass picks it.
 *
 *  Forward, one warp an island no component claims: its color, the least rank reaching it so far,
 *  runs along its links into every unclaimed island. Backward: an unclaimed island whose color is
 *  its own rank, or which links to an island of its color reaching that rank, reaches it too; a
 *  color's root reaches every member, so those reaching it back are its strong component, and its
 *  least rank is its root, as RAM's Tarjan names it. A forward or backward pass whose predecessor
 *  changed nothing leaves. The settle, one thread an island, closes every marked island's
 *  component and tallies its members, and starts every other one's color over; the largest step
 *  keeps the largest component's tally and least node.
 */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_island_components(vram_health_t const& health) {
    u32_t const islands = warp_type_::load_relaxed(health.counters->islands);
    vram_island_pass_t const pass = static_cast<vram_island_pass_t>(health.pass);
    u32_t const threads = gridDim.x * blockDim.x, thread = blockIdx.x * blockDim.x + threadIdx.x;
    if (pass == vram_island_pass_t::settle_k) {
        u32_t unassigned = 0;
        for (u32_t rank = thread; rank < islands; rank += threads) {
            if (health.island_components[rank] != node_id_unknown_k) continue;
            u32_t const roles = health.island_roles[rank];
            if (roles & vram_reaches_color_root_k) {
                u32_t const color = health.island_labels[rank];
                health.island_components[rank] = color;
                health.island_roles[rank] = roles & ~u32_t {vram_reaches_color_root_k};
                warp_type_::fetch_add_relaxed(health.island_entries[color], u64_t {1});
            }
            else health.island_labels[rank] = rank, ++unassigned;
        }
        unassigned = vram_reduce_sum<warp_type_>(unassigned);
        if (threadIdx.x % warp_type_::width_k == 0 && unassigned)
            warp_type_::fetch_add_relaxed(health.counters->unassigned, unassigned);
        return;
    }
    if (pass == vram_island_pass_t::largest_k) {
        for (u32_t rank = thread; rank < islands; rank += threads)
            if (health.island_components[rank] == rank)
                vram_fetch_max<warp_type_>(health.counters->largest_island,
                                           health.island_entries[rank] << 32 | ~health.island_nodes[rank]);
        return;
    }
    u32_t const parity = health.depth & 1u;
    if (health.depth && !warp_type_::load_relaxed(health.counters->relabeled[parity ^ 1u])) return;
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    u32_t changed = 0;
    for (u32_t rank = warp.index; rank < islands; rank += warp.count) {
        if (health.island_components[rank] != node_id_unknown_k) continue;
        u32_t const node = health.island_nodes[rank], color = warp_type_::load_relaxed(health.island_labels[rank]);
        if (pass == vram_island_pass_t::forward_k) {
            vram_for_each_island_link<warp_type_>(health, islands, node, warp.lane, [&](u32_t linked) noexcept {
                if (health.island_components[linked] == node_id_unknown_k)
                    changed += vram_fetch_min<warp_type_>(health.island_labels[linked], color);
            });
            continue;
        }
        if (warp_type_::load_relaxed(health.island_roles[rank]) & vram_reaches_color_root_k) continue;
        bool reaches = color == rank;
        vram_for_each_island_link<warp_type_>(health, islands, node, warp.lane, [&](u32_t linked) noexcept {
            reaches |= health.island_components[linked] == node_id_unknown_k &&
                       warp_type_::load_relaxed(health.island_labels[linked]) == color &&
                       (warp_type_::load_relaxed(health.island_roles[linked]) & vram_reaches_color_root_k);
        });
        if (!warp_type_::any(reaches) || warp.lane != 0) continue;
        warp_type_::fetch_or_relaxed(health.island_roles[rank], u32_t {vram_reaches_color_root_k});
        ++changed;
    }
    changed = vram_reduce_sum<warp_type_>(changed);
    if (warp.lane == 0 && changed) warp_type_::fetch_add_relaxed(health.counters->relabeled[parity], changed);
}

/** Counts the entries no reached entry links to and those linked to by fewer entries than they link
 *  to, one warp an entry, in-links read saturated at 255 as RAM keeps them, marks from the final
 *  depths the two ways to the root of those with two links one depth nearer, and files the least
 *  entry of the root's component linking to each island as its parent; one thread then sums the
 *  entries past the depth holding the most. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_health_count_links(vram_health_t const& health) {
    u32_t const islands = warp_type_::load_relaxed(health.counters->islands);
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    u32_t unlinked = 0, underlinked = 0;
    for (u32_t row = warp.index; row < health.rows_count; row += warp.count) {
        bool const member = vram_in_component<warp_type_>(health, row);
        u32_t out_links = 0;
        vram_way_to_root_t way;
        vram_for_each_link<warp_type_>(health.neighbors, health.connectivity, health.rows_count, row, warp.lane,
                                       [&](u32_t target) noexcept {
                                           ++out_links;
                                           way.note(warp_type_::load_relaxed(health.depths_to_root[target]));
                                           if (!member || vram_in_component<warp_type_>(health, target)) return;
                                           u32_t const rank = vram_island_rank(health, islands, target);
                                           vram_fetch_min<warp_type_>(health.island_parents[rank], row);
                                       });
        out_links = vram_reduce_sum<warp_type_>(out_links);
        way = way.template reduced<warp_type_>();
        if (warp.lane == 0 && way.at_lowest > 1 && way.lowest < warp_type_::load_relaxed(health.depths_to_root[row]))
            vram_bitset_insert<warp_type_>(health.two_ways_to_root, row);
        u32_t const in_links = min_of(warp_type_::load_relaxed(health.in_links[row]), 255u);
        // Saturated as RAM's byte, so a hub giving up a link falls behind the other hubs.
        if (warp.lane == 0) warp_type_::store_relaxed(health.in_links[row], in_links);
        unlinked += in_links == 0, underlinked += in_links < out_links;
    }
    if (warp.lane == 0 && unlinked) warp_type_::fetch_add_relaxed(health.counters->unlinked, unlinked);
    if (warp.lane == 0 && underlinked) warp_type_::fetch_add_relaxed(health.counters->underlinked, underlinked);
    if (blockIdx.x || threadIdx.x) return;
    u32_t most_populated = 0, beyond = 0;
    for (u32_t depth = 1; depth != vram_unknown_depth_k; ++depth)
        if (health.depth_entries[depth] > health.depth_entries[most_populated]) most_populated = depth;
    for (u32_t depth = most_populated + 1; depth < vram_unknown_depth_k; ++depth) beyond += health.depth_entries[depth];
    health.counters->beyond_most_populated_depth = beyond;
}

/**
 *  @brief One step of labeling the islands once their components closed, as @c health.pass picks
 *      it, mirroring RAM's labels.
 *
 *  The start marks every component unreached and stranded, empties the entries and starts every
 *  weak label at one past its rank, the root's component at zero. The roles step, one warp an
 *  island, clears what its parent and its links into the root's component or other components
 *  disprove; the spread copies the two component roles onto every member and counts them. The
 *  entries step files, per component, the member a link crosses through first, then the fewest
 *  in-links, ties by a keyed draw and then the rank. The weak steps lower every label along the
 *  islands' links both ways, and toward the root's component through its links, a pass whose
 *  predecessor lowered nothing leaving; the count tallies the weak components.
 */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_label_islands(vram_health_t const& health) {
    constexpr u32_t component_roles_k = vram_unreached_island_k | vram_stranded_island_k;
    u32_t const islands = warp_type_::load_relaxed(health.counters->islands);
    vram_island_pass_t const pass = static_cast<vram_island_pass_t>(health.pass);
    u32_t const threads = gridDim.x * blockDim.x, thread = blockIdx.x * blockDim.x + threadIdx.x;
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    switch (pass) {
    case vram_island_pass_t::roles_start_k:
        for (u32_t rank = thread; rank < islands; rank += threads) {
            u32_t const roles = health.island_roles[rank] & ~u32_t {vram_reaches_color_root_k};
            health.island_roles[rank] = health.island_components[rank] == rank ? roles | component_roles_k : roles;
            health.island_entries[rank] = ~u64_t {0};
            health.island_labels[rank] = rank + 1;
        }
        if (!thread) health.island_labels[islands] = 0;
        return;
    case vram_island_pass_t::roles_k:
        for (u32_t rank = warp.index; rank < islands; rank += warp.count) {
            u32_t const component = health.island_components[rank];
            if (warp.lane == 0) {
                if (health.island_parents[rank] != node_id_unknown_k) {
                    warp_type_::fetch_or_relaxed(health.island_roles[rank], u32_t {vram_linked_from_component_k});
                    vram_fetch_clear<warp_type_>(health.island_roles[component], vram_unreached_island_k);
                }
                if (warp_type_::load_relaxed(health.island_roles[rank]) & vram_links_to_component_k)
                    vram_fetch_clear<warp_type_>(health.island_roles[component], vram_stranded_island_k);
            }
            vram_for_each_island_link<warp_type_>(
                health, islands, health.island_nodes[rank], warp.lane, [&](u32_t linked) noexcept {
                    u32_t const next = health.island_components[linked];
                    if (next == component) return;
                    vram_fetch_clear<warp_type_>(health.island_roles[component], vram_stranded_island_k);
                    vram_fetch_clear<warp_type_>(health.island_roles[next], vram_unreached_island_k);
                });
        }
        return;
    case vram_island_pass_t::roles_spread_k: {
        u32_t unreached = 0, stranded = 0;
        for (u32_t rank = thread; rank < islands; rank += threads) {
            u32_t const component = health.island_components[rank];
            u32_t const roles = health.island_roles[component] & component_roles_k;
            if (component != rank) warp_type_::fetch_or_relaxed(health.island_roles[rank], roles);
            else unreached += (roles & vram_unreached_island_k) != 0, stranded += (roles & vram_stranded_island_k) != 0;
        }
        unreached = vram_reduce_sum<warp_type_>(unreached), stranded = vram_reduce_sum<warp_type_>(stranded);
        if (warp.lane == 0 && unreached) warp_type_::fetch_add_relaxed(health.counters->unreached_islands, unreached);
        if (warp.lane == 0 && stranded) warp_type_::fetch_add_relaxed(health.counters->stranded_islands, stranded);
        return;
    }
    case vram_island_pass_t::entries_k:
        for (u32_t rank = thread; rank < islands; rank += threads) {
            u32_t const node = health.island_nodes[rank];
            bool const crosses = health.island_parents[rank] != node_id_unknown_k ||
                                 (health.island_roles[rank] & vram_links_to_component_k) != 0;
            u64_t const in_links = min_of(warp_type_::load_relaxed(health.in_links[node]), 255u);
            u64_t const key = u64_t {!crosses} << 63 | in_links << 55 | (mix_bits(node) >> 41) << 32 | rank;
            vram_fetch_min<warp_type_>(health.island_entries[health.island_components[rank]], key);
        }
        return;
    case vram_island_pass_t::weak_k: {
        u32_t const parity = health.depth & 1u;
        if (health.depth && !warp_type_::load_relaxed(health.counters->relabeled[parity ^ 1u])) return;
        u32_t lowered = 0;
        for (u32_t rank = warp.index; rank < islands; rank += warp.count) {
            if (warp.lane == 0 && (warp_type_::load_relaxed(health.island_roles[rank]) &
                                   (vram_links_to_component_k | vram_linked_from_component_k)))
                lowered += vram_fetch_min<warp_type_>(health.island_labels[rank], 0u);
            vram_for_each_island_link<warp_type_>(
                health, islands, health.island_nodes[rank], warp.lane, [&](u32_t linked) noexcept {
                    u32_t const own = warp_type_::load_relaxed(health.island_labels[rank]);
                    u32_t const other = warp_type_::load_relaxed(health.island_labels[linked]);
                    lowered += vram_fetch_min<warp_type_>(health.island_labels[linked], own);
                    lowered += vram_fetch_min<warp_type_>(health.island_labels[rank], other);
                });
        }
        lowered = vram_reduce_sum<warp_type_>(lowered);
        if (warp.lane == 0 && lowered) warp_type_::fetch_add_relaxed(health.counters->relabeled[parity], lowered);
        return;
    }
    case vram_island_pass_t::weak_count_k: {
        u32_t components = !thread;
        for (u32_t rank = thread; rank < islands; rank += threads)
            components += warp_type_::load_relaxed(health.island_labels[rank]) == rank + 1;
        components = vram_reduce_sum<warp_type_>(components);
        if (warp.lane == 0 && components) warp_type_::fetch_add_relaxed(health.counters->components, components);
        return;
    }
    default: return;
    }
}

/** Takes the link from @p owner to @p resident for a swap as RAM does: one not from the depth
 *  before the resident goes freely, a shallower in-link only while the resident keeps another. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ bool vram_take_link_for_swap_if_spare(vram_health_t const& health, u32_t owner,
                                                                 u32_t resident) noexcept {
    u32_t const owner_depth = warp_type_::load_relaxed(health.depths_from_root[owner]);
    u32_t const child = owner_depth < vram_unknown_depth_k - 1 ? owner_depth + 1 : vram_unknown_depth_k;
    return child == vram_unknown_depth_k || warp_type_::load_relaxed(health.depths_from_root[resident]) != child ||
           vram_take_if_spare<warp_type_>(health.shallower_in_links[resident]);
}

/** Takes the link from @p owner to @p resident for a swap under the reach rule, as RAM's
 *  take-link-under-lock does: never the resident's last shallower in-link, and a link toward the
 *  root only while the owner keeps another at that depth to root. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ bool vram_take_link_under_lock_if_spare(vram_health_t const& health, u32_t owner,
                                                                   u32_t resident) noexcept {
    u32_t const owner_to_root = warp_type_::load_relaxed(health.depths_to_root[owner]);
    bool const way_to_root = vram_bitset_contains<warp_type_>(health.reaches_root, owner) && owner_to_root != 0 &&
                             warp_type_::load_relaxed(health.depths_to_root[resident]) < owner_to_root;
    if (way_to_root && !vram_bitset_contains<warp_type_>(health.two_ways_to_root, owner)) return false;
    if (!vram_take_link_for_swap_if_spare<warp_type_>(health, owner, resident)) return false;
    if (way_to_root) vram_fetch_clear<warp_type_>(health.two_ways_to_root.words[owner >> 5], 1u << (owner & 31u));
    return true;
}

/** Files a link the heal wrote from @p owner to island entry @p member in the columns a restitch
 *  keeps reach by, as RAM's @c record_heal_link does. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_record_heal_link(vram_health_t const& health, u32_t owner, u32_t member) noexcept {
    u32_t const owner_depth = warp_type_::load_relaxed(health.depths_from_root[owner]);
    if (warp_type_::load_relaxed(health.depths_from_root[member]) == vram_unknown_depth_k &&
        owner_depth < vram_unknown_depth_k - 1) {
        warp_type_::store_relaxed(health.depths_from_root[member], static_cast<u8_t>(owner_depth + 1));
        warp_type_::store_relaxed(health.shallower_in_links[member], 1u);
    }
    u32_t const member_to_root = warp_type_::load_relaxed(health.depths_to_root[member]);
    if (warp_type_::load_relaxed(health.depths_to_root[owner]) == vram_unknown_depth_k &&
        member_to_root < vram_unknown_depth_k - 1)
        warp_type_::store_relaxed(health.depths_to_root[owner], static_cast<u8_t>(member_to_root + 1));
}

/** Links @p member from @p owner 's row as RAM's @c add_or_swap_link_ does: a free slot first;
 *  else, inside the root's component, the slot whose resident is linked to by the most entries,
 *  when it stays linked to by more than @p member, @p keeps does not hold it and the reach rule
 *  releases it. The in-link counts and the changed bits follow every write; answers whether it
 *  wrote. One thread of a launch running alone calls it, so the row takes plain stores. */
template <a_vram_warp warp_type_, typename keeps_type_>
__device__ __forceinline__ bool vram_add_or_swap_link(vram_health_t const& health, u32_t owner, u32_t member,
                                                      u32_t& changed, keeps_type_ const& keeps) noexcept {
    u32_t const rows = health.rows_count, connectivity = health.connectivity;
    if (owner == member || owner >= rows || member >= rows) return false;
    auto in_links = [&](u32_t node) noexcept { return min_of(warp_type_::load_relaxed(health.in_links[node]), 255u); };
    u32_t* const row = vram_row(health.neighbors, owner, connectivity);
    u32_t const first = row[0];
    bool written = first == owner;
    // Published with no neighbors: the member becomes the only one.
    if (written) warp_type_::store_relaxed(row[0], member);
    else {
        u32_t free_slot = connectivity, richest = connectivity;
        bool present = first == member;
        for (u32_t slot = 1; slot != connectivity && !present; ++slot) {
            u32_t const resident = row[slot];
            present = resident == member;
            if (resident == node_id_unknown_k) {
                free_slot = slot;
                break;
            }
        }
        u32_t richest_links = in_links(member);
        if (!present && free_slot == connectivity && vram_in_component<warp_type_>(health, owner))
            for (u32_t slot = 0; slot != connectivity; ++slot) {
                u32_t const resident = row[slot];
                if (resident >= rows || keeps(resident) || in_links(resident) <= richest_links + 1u) continue;
                richest = slot, richest_links = in_links(resident);
            }
        if (present) {}
        else if (free_slot != connectivity) warp_type_::store_relaxed(row[free_slot], member), written = true;
        else if (richest != connectivity &&
                 vram_take_link_under_lock_if_spare<warp_type_>(health, owner, row[richest])) {
            u32_t const displaced = row[richest];
            warp_type_::store_relaxed(row[richest], member);
            vram_take_if_spare<warp_type_>(health.in_links[displaced]);
            written = true;
        }
    }
    if (!written) return false;
    warp_type_::fetch_add_relaxed(health.in_links[member], 1u);
    changed += vram_bitset_insert<warp_type_>(health.changed, owner);
    return true;
}

/** Links unreached island entry @p entry as RAM's @c link_unreached_ does: from the first of its
 *  own links inside the root's component that takes it, else, as full hubs refuse every link, from
 *  a free slot of the first row of the component its links link to; answers the owner or none.
 *  Only a heal after the restitch swaps, as the restitch itself links most entries by distance. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ u32_t vram_link_unreached(vram_health_t const& health, u32_t entry,
                                                     u32_t& changed) noexcept {
    auto keeps_opening = [opening = health.pass == 0](u32_t) noexcept { return opening; };
    auto keeps_all = [](u32_t) noexcept { return true; };
    auto owns = [&](u32_t link) noexcept {
        return link != node_id_unknown_k && link != entry && link < health.rows_count &&
               vram_in_component<warp_type_>(health, link);
    };
    u32_t const* const links = vram_row(health.neighbors, entry, health.connectivity);
    for (u32_t slot = 0; slot != health.connectivity; ++slot)
        if (owns(links[slot]) && vram_add_or_swap_link<warp_type_>(health, links[slot], entry, changed, keeps_opening))
            return links[slot];
    for (u32_t slot = 0; slot != health.connectivity; ++slot) {
        u32_t const hop = links[slot];
        if (hop == node_id_unknown_k || hop == entry || hop >= health.rows_count) continue;
        u32_t const* const hop_links = vram_row(health.neighbors, hop, health.connectivity);
        for (u32_t hop_slot = 0; hop_slot != health.connectivity; ++hop_slot)
            if (owns(hop_links[hop_slot]) &&
                vram_add_or_swap_link<warp_type_>(health, hop_links[hop_slot], entry, changed, keeps_all))
                return hop_links[hop_slot];
    }
    return node_id_unknown_k;
}

/** Links every unreached or stranded island component through the root's component with no
 *  distance, in rank order, as RAM's @c heal_ does: an unreached one's entry as
 *  @c vram_link_unreached does, a stranded one's entry to the entry of the component linking to
 *  it. One thread runs it, the launch alone, writing rows with plain stores. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_heal_islands(vram_health_t const& health) {
    if (blockIdx.x || threadIdx.x) return;
    u32_t const islands = health.counters->islands;
    u32_t healed = 0, changed = 0;
    auto keeps_none = [](u32_t) noexcept { return false; };
    for (u32_t rank = 0; rank != islands; ++rank) {
        if (health.island_components[rank] != rank) continue;
        u32_t const roles = health.island_roles[rank];
        u32_t const entry_rank = static_cast<u32_t>(health.island_entries[rank]);
        u32_t const entry = health.island_nodes[entry_rank];
        if (roles & vram_unreached_island_k)
            if (u32_t const owner = vram_link_unreached<warp_type_>(health, entry, changed); owner != node_id_unknown_k)
                vram_record_heal_link<warp_type_>(health, owner, entry), ++healed;
        u32_t const parent = health.island_parents[entry_rank];
        if ((roles & vram_stranded_island_k) && parent != node_id_unknown_k &&
            vram_add_or_swap_link<warp_type_>(health, entry, parent, changed, keeps_none))
            vram_record_heal_link<warp_type_>(health, entry, parent), ++healed;
    }
    health.counters->healed += healed;
    health.counters->changed += changed;
}

/** Whether @p kernel is a pass of the health check, which every vendor dispatches through
 *  @ref vram_health_pass. */
constexpr bool vram_health_kernel(vram_kernel_t kernel) noexcept {
    return kernel >= vram_kernel_t::health_expand_k && kernel <= vram_kernel_t::heal_islands_k;
}

/** Runs the health check's pass @p kernel_ over @p health, as every vendor's kernel dispatches
 *  it. */
template <vram_kernel_t kernel_, a_vram_warp warp_type_, typename scan_type_>
__device__ __forceinline__ void vram_health_pass(vram_health_t const& health) noexcept {
    if constexpr (kernel_ == vram_kernel_t::health_expand_k) vram_health_expand<warp_type_>(health);
    else if constexpr (kernel_ == vram_kernel_t::health_recheck_k) vram_health_recheck<warp_type_>(health);
    else if constexpr (kernel_ == vram_kernel_t::order_islands_k) vram_order_islands<warp_type_, scan_type_>(health);
    else if constexpr (kernel_ == vram_kernel_t::health_islands_k) vram_health_islands<warp_type_>(health);
    else if constexpr (kernel_ == vram_kernel_t::island_components_k) vram_island_components<warp_type_>(health);
    else if constexpr (kernel_ == vram_kernel_t::health_count_links_k) vram_health_count_links<warp_type_>(health);
    else if constexpr (kernel_ == vram_kernel_t::label_islands_k) vram_label_islands<warp_type_>(health);
    else vram_heal_islands<warp_type_>(health);
}

#pragma endregion Health Check

#pragma region Rounds

/** One gather launch as its blocks read it, field by field from @c vram_gather_neighborhoods_t. */
template <a_vram_quads_kit kit_>
struct vram_gather_neighborhoods_view {
    vram_flat_view<kit_> storage;

    /** The entries in neighborhood order, or null in the first gather, whose one run spans IDs. */
    u32_t const* entries;

    /** The hubs of every run back to back, the runs, and the items before each run, one more than
     *  the runs. */
    u32_t const* hub_nodes;
    vram_neighborhood_run_t const* runs;
    u32_t const* run_items;
    u32_t runs_count;

    /** Shared memory the hub rows and their norms take, zero to read them in place. */
    u32_t staged_bytes;

    /** Per entry, the hub of its run nearest to it, which the launch writes. */
    u16_t* entry_neighborhoods;

    /** Items the blocks claimed so far, zeroed per launch. */
    u32_t* assigned_items;
    vram_telemetry_block_t* telemetry;
};

/** One restitch launch as its blocks read it, field by field from @c vram_restitch_t. */
template <a_vram_quads_kit kit_>
struct vram_restitch_view {
    vram_flat_view<kit_> storage;

    /** The entries in neighborhood order, the starts, one more than the neighborhoods, and the
     *  most entries one holds. */
    u32_t const* neighborhood_entries;
    u32_t const* neighborhood_offsets;
    u32_t neighborhoods_count;
    u32_t capacity;

    /** Shared memory the mate scoring may take at the block's base, zero for none. */
    u32_t staged_bytes;

    /** Every block's slice of a neighborhood capacity of mates, @b [capacity,connectivity] each. */
    vram_scored_node<node_id_t>* mates;

    /** Candidates a warp's selection caches, its row last, and the bytes of its slice of the
     *  block's shared memory, zero when its arena slice holds it. */
    u32_t selection_nodes;
    u32_t scratch_bytes_per_warp;
    byte_t* arena;
    vram_arena_shape_t arena_shape;

    /** The check's columns the reach rule reads and takes from, the changed bits and the
     *  counters. */
    vram_health_t health;

    /** Neighborhoods the blocks claimed so far, zeroed per launch. */
    u32_t* assigned;
    vram_telemetry_block_t* telemetry;
};

template <a_vram_quads_kit kit_>
__device__ __forceinline__ vram_gather_neighborhoods_view<kit_> vram_view(
    vram_gather_neighborhoods_t const& gather) noexcept {
    return {vram_view<kit_>(gather.storage),
            gather.entries,
            gather.hub_nodes,
            gather.runs,
            gather.run_items,
            gather.runs_count,
            gather.staged_bytes,
            gather.entry_neighborhoods,
            gather.assigned_items,
            gather.telemetry};
}
template <a_vram_quads_kit kit_>
__device__ __forceinline__ vram_restitch_view<kit_> vram_view(vram_restitch_t const& restitch) noexcept {
    return {vram_view<kit_>(restitch.storage),
            restitch.neighborhood_entries,
            restitch.neighborhood_offsets,
            restitch.neighborhoods_count,
            restitch.capacity,
            restitch.staged_bytes,
            reinterpret_cast<vram_scored_node<node_id_t>*>(restitch.mates),
            restitch.selection_nodes,
            restitch.scratch_bytes_per_warp,
            restitch.arena,
            vram_view(restitch.arena_shape),
            restitch.health,
            restitch.assigned,
            restitch.telemetry};
}

/** The entry scored against @p id from their @p dot and norms, the one epilogue every gather and
 *  mate scoring finalizes a dot through, on SIMT dots and kit tiles alike, so no two paths can rank
 *  by different formulas. */
template <a_vram_quads_kit kit_>
__device__ __forceinline__ vram_scored_node<node_id_t> vram_scored_pair(nk_kernel_kind_t kernel,
                                                                        typename kit_::dot_t dot,
                                                                        typename kit_::norms_t entry_norms,
                                                                        typename kit_::norms_t other_norms,
                                                                        u32_t id) noexcept {
    return vram_scored_node<node_id_t>::make(kit_::distance(kernel, dot, entry_norms, other_norms), id);
}

/** One item of a gather: its run, and the positions of the run's entries it files. */
struct vram_gather_item_t {
    vram_neighborhood_run_t run;
    u32_t first, bound;
};

/** Item @p item of @p view 's runs: the last run whose items start at or before it, and its share
 *  of that run's entries, as many as the run's hubs and never fewer than @p warps. */
template <typename view_>
__device__ __forceinline__ vram_gather_item_t vram_gather_item(view_ const& view, u32_t item, u32_t warps) noexcept {
    u32_t run_index = 0;
    for (u32_t count = view.runs_count; count;) {
        u32_t const half = count / 2;
        if (view.run_items[run_index + half + 1] <= item) run_index += half + 1, count -= half + 1;
        else count = half;
    }
    vram_neighborhood_run_t const run = view.runs[run_index];
    u32_t const item_entries = max_of(run.hubs, warps);
    u32_t const first = (item - view.run_items[run_index]) * item_entries;
    return {run, first, min_of(first + item_entries, run.width)};
}

/**
 *  @brief Files every entry of a gather's runs under its nearest hub, the lower one among equals,
 *      one item a block, as RAM's gather files them.
 *
 *  The item's run stages its hub rows and norms in shared memory, or reads them in place under a
 *  zero @c staged_bytes, and each warp takes an entry, one hub a lane, whole dots, no reduction
 *  per hub; only the nearest crosses lanes. An entry that no distance reached joins its run's
 *  first hub, as the RAM gather files it.
 */
template <a_vram_quads_kit kit_, a_vram_warp warp_type_>
__device__ __forceinline__ void vram_gather_neighborhoods(vram_gather_neighborhoods_view<kit_> const& view) {
    using fragment_t = typename kit_::fragment_t;
    using norms_t = typename kit_::norms_t;
    using scored_t = vram_scored_node<node_id_t>;
    extern __shared__ byte_t dynamic_scratch[];
    __shared__ u32_t claimed;
    vram_flat_view<kit_> const& storage = view.storage;
    u32_t const fragments = storage.geometry.fragments_per_row;
    u32_t const warp = threadIdx.x / warp_type_::width_k, lane = threadIdx.x % warp_type_::width_k;
    u32_t const warps = blockDim.x / warp_type_::width_k, items = view.run_items[view.runs_count];
    fragment_t* const hub_rows = reinterpret_cast<fragment_t*>(dynamic_scratch);
    vram_telemetry_t telemetry;
    for (;;) {
        if (threadIdx.x == 0) claimed = warp_type_::fetch_add_relaxed(*view.assigned_items, 1u);
        __syncthreads();
        u32_t const item = claimed;
        if (item >= items) break;
        vram_gather_item_t const share = vram_gather_item(view, item, warps);
        vram_neighborhood_run_t const run = share.run;
        u32_t const first = share.first, bound = share.bound;
        u32_t const* const hub_nodes = view.hub_nodes + run.first_hub;
        bool const staged = view.staged_bytes != 0, normed = storage.norms != nullptr;
        norms_t* const hub_norms = reinterpret_cast<norms_t*>(hub_rows + run.hubs * fragments);
        if (staged) {
            for (u32_t at = threadIdx.x; at < run.hubs * fragments; at += blockDim.x)
                hub_rows[at] = storage.vector_for(hub_nodes[at / fragments], at % fragments);
            for (u32_t hub = threadIdx.x; normed && hub < run.hubs; hub += blockDim.x)
                hub_norms[hub] = storage.norm_for(hub_nodes[hub]);
        }
        __syncthreads();
        for (u32_t position = first + warp; position < bound; position += warps) {
            u32_t const node = view.entries ? view.entries[run.first + position] : run.first + position;
            fragment_t const* const entry = storage.vector_span_for(node);
            norms_t const entry_norms = storage.norm_for(node);
            scored_t nearest = scored_t::sentinel();
            for (u32_t hub = lane; hub < run.hubs; hub += warp_type_::width_k) {
                fragment_t const* const row = staged ? hub_rows + hub * fragments
                                                     : storage.vector_span_for(hub_nodes[hub]);
                norms_t const row_norms = staged && normed ? hub_norms[hub] : storage.norm_for(hub_nodes[hub]);
                scored_t const scored = vram_scored_pair<kit_>(
                    storage.geometry.kernel, vram_rows_dot<kit_, 1>(entry, row, storage.geometry, 0, 1), entry_norms,
                    row_norms, hub);
                if (scored < nearest) nearest = scored;
            }
            telemetry.scored += run.hubs;
            nearest = vram_reduce_least<warp_type_>(nearest);
            if (lane == 0)
                view.entry_neighborhoods[node] = static_cast<u16_t>(nearest == scored_t::sentinel() ? 0 : nearest.id());
        }
        __syncthreads();
    }
    telemetry.template flush<warp_type_, vram_traversal_t::searching_k>(view.telemetry, lane);
}

/** Scores the @p count entries of one neighborhood all against all, one warp an entry, and keeps
 *  each entry's nearest @c connectivity mates, by position, ascending, into its slice of @p mates,
 *  the sentinel past the last; both directions of every pair are scored and none with itself, so
 *  no atomic merges a pair. Rows come from @p staged_rows when staged, and from storage in place
 *  where no shared memory holds them. */
template <a_vram_quads_kit kit_, a_vram_warp warp_type_>
__device__ __forceinline__ void vram_score_mates(vram_flat_view<kit_> const& storage, u32_t const* entries, u32_t count,
                                                 typename kit_::fragment_t const* staged_rows,
                                                 typename kit_::norms_t const* staged_norms,
                                                 vram_scored_node<node_id_t>* mates, u32_t warp, u32_t lane,
                                                 vram_telemetry_t& telemetry) noexcept {
    using fragment_t = typename kit_::fragment_t;
    using norms_t = typename kit_::norms_t;
    using scored_t = vram_scored_node<node_id_t>;
    u32_t const fragments = storage.geometry.fragments_per_row, connectivity = storage.connectivity;
    auto row_of = [&](u32_t position) noexcept -> fragment_t const* {
        return staged_rows ? staged_rows + position * fragments : storage.vector_span_for(entries[position]);
    };
    auto norms_of = [&](u32_t position) noexcept -> norms_t {
        return staged_rows && storage.norms ? staged_norms[position] : storage.norm_for(entries[position]);
    };
    for (u32_t position = warp; position < count; position += vram_warps_per_block_k) {
        scored_t* const kept = mates + position * connectivity;
        vram_sorted_buffer<warp_type_, node_id_t> nearest {kept, 0, connectivity};
        fragment_t const* const own = row_of(position);
        norms_t const own_norms = norms_of(position);
        for (u32_t base = 0; base < count; base += warp_type_::width_k) {
            u32_t const other = base + lane;
            bool const scoring = other < count && other != position;
            scored_t scored = scored_t::sentinel();
            if (scoring)
                scored = vram_scored_pair<kit_>(storage.geometry.kernel,
                                                vram_rows_dot<kit_, 1>(own, row_of(other), storage.geometry, 0, 1),
                                                own_norms, norms_of(other), other);
            u32_t const scored_count = warp_type_::count(warp_type_::ballot(scoring));
            nearest.insert_batch(sort_lanes<warp_type_>(scored, lane), scored_count, lane);
            telemetry.scored += scored_count;
        }
        for (u32_t slot = nearest.size_ + lane; slot < connectivity; slot += warp_type_::width_k)
            kept[slot] = scored_t::sentinel();
        warp_type_::sync();
    }
}

/**
 *  @brief Re-stitches entry @p position of a neighborhood: its live links and its @p mates no live
 *      link names compete, ascending, ties on the ring around it; only the diverse ones stay, with
 *      no refill, then those the reach rule needs.
 *
 *  The row is rewritten slot by slot only where it changed, counted once in the changed bits; its
 *  additions and drops add to @p added and @p dropped, identical on every lane.
 */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_>
__device__ __forceinline__ void vram_stitch_entry(vram_restitch_view<kit_> const& view, u32_t const* entries,
                                                  u32_t position, vram_scored_node<node_id_t> const* mates,
                                                  vram_vector_cache<typename kit_::fragment_t> cache,
                                                  schedule_& schedule, typename kit_::norms_t* candidate_norms,
                                                  vram_selection_scratch<node_id_t> selection,
                                                  vram_gathered<kit_, typename schedule_::warp_t>& gathered,
                                                  vram_telemetry_t& telemetry, u32_t& added, u32_t& dropped,
                                                  u32_t& changed, u32_t lane) noexcept {
    using warp_t = typename schedule_::warp_t;
    vram_flat_view<kit_> const& storage = view.storage;
    vram_health_t const& health = view.health;
    node_id_t const node_id = entries[position];
    u32_t const connectivity = storage.connectivity;
    u32_t* const candidate_ids = selection.candidate_ids;
    u32_t* const selected_ids = selection.selected_ids;
    vram_neighbors_ref<warp_t, node_id_t> const live_row {storage.neighbors_for(node_id), connectivity};
    // The live links first; a self-loop in slot 0 means none.
    u32_t live_count = 0;
    for (u32_t slot_base = 0; slot_base < connectivity; slot_base += warp_t::width_k) {
        u32_t const slot = slot_base + lane;
        u32_t const live_id = slot < connectivity ? live_row.load_slot(slot) : node_id_unknown_k;
        bool const usable = live_id != node_id_unknown_k && live_id != node_id && live_id < health.rows_count;
        typename warp_t::mask_t const usable_mask = warp_t::ballot(usable);
        if (usable) candidate_ids[live_count + warp_t::count(usable_mask & warp_t::below(lane))] = live_id;
        live_count += warp_t::count(usable_mask);
        warp_t::sync();
    }
    // Then the mates no live link names.
    u32_t candidates_count = live_count;
    for (u32_t mate = 0; mate != connectivity && !(mates[mate] == vram_scored_node<node_id_t>::sentinel()); ++mate) {
        u32_t const mate_id = entries[mates[mate].id()];
        bool held = false;
        for (u32_t index = lane; index < live_count; index += warp_t::width_k) held |= candidate_ids[index] == mate_id;
        if (warp_t::any(held)) continue;
        if (lane == 0) candidate_ids[candidates_count] = mate_id;
        ++candidates_count;
        warp_t::sync();
    }
    if (!candidates_count) return;
    bool kept_zero = false;
    u32_t kept = vram_rank_diverse<kit_, schedule_, resident_blocks_>( //
        storage, node_id, candidates_count, cache, view.selection_nodes - 1, schedule, candidate_norms, selection,
        gathered, telemetry, kept_zero, lane);
    // The cache outlives this entry, so no staged copy may still be writing into it.
    schedule.await_rows(candidates_count);
    if (lane == 0)
        kept = vram_keep_reach<warp_t>(health, node_id, candidate_ids, selection.candidate_distances, live_count,
                                       selected_ids, kept, connectivity);
    kept = warp_t::shuffle(kept, 0);
    warp_t::sync();
    // Positions below the live count are live links, so the kept ones among them stay.
    u32_t in_live = 0;
    for (u32_t slot = lane; slot < kept; slot += warp_t::width_k) in_live += selected_ids[slot] < live_count;
    in_live = vram_reduce_sum<warp_t>(in_live);
    added += kept - in_live, dropped += live_count - in_live;
    if (in_live == kept && in_live == live_count) return;
    for (u32_t slot_base = 0; slot_base < connectivity; slot_base += warp_t::width_k) { // Warp-uniform.
        u32_t const slot = slot_base + lane;
        u32_t const value = slot < kept ? candidate_ids[selected_ids[slot]] : slot == 0 ? node_id : node_id_unknown_k;
        if (slot < connectivity && live_row.load_slot(slot) != value) live_row.store_slot(slot, value);
    }
    warp_t::sync();
    if (lane == 0) changed += vram_bitset_insert<warp_t>(health.changed, node_id);
}

/** The SIMT mate scoring: the block stages the neighborhood's rows and norms in the shared memory
 *  at @p shared when the launch granted them, then every warp scores its entries' mates on whole
 *  dots, as @ref unum::usearch::dense::vram_score_mates does. */
struct vram_simt_mates_t {
    template <a_vram_quads_kit kit_, a_vram_warp warp_type_>
    static __device__ __forceinline__ void score(vram_restitch_view<kit_> const& view, u32_t const* entries,
                                                 u32_t count, byte_t* shared, vram_scored_node<node_id_t>* mates,
                                                 u32_t warp, u32_t lane, vram_telemetry_t& telemetry) noexcept {
        using fragment_t = typename kit_::fragment_t;
        using norms_t = typename kit_::norms_t;
        vram_flat_view<kit_> const& storage = view.storage;
        u32_t const fragments = storage.geometry.fragments_per_row;
        fragment_t* const staged_rows = view.staged_bytes ? reinterpret_cast<fragment_t*>(shared) : nullptr;
        norms_t* const staged_norms = reinterpret_cast<norms_t*>(reinterpret_cast<fragment_t*>(shared) +
                                                                 std::size_t {view.capacity} * fragments);
        if (staged_rows) {
            for (u32_t at = threadIdx.x; at < count * fragments; at += blockDim.x)
                staged_rows[at] = storage.vector_for(entries[at / fragments], at % fragments);
            for (u32_t at = threadIdx.x; storage.norms && at < count; at += blockDim.x)
                staged_norms[at] = storage.norm_for(entries[at]);
        }
        __syncthreads();
        vram_score_mates<kit_, warp_type_>(storage, entries, count, staged_rows, staged_norms, mates, warp, lane,
                                           telemetry);
    }
};

/**
 *  @brief Re-stitches every neighborhood, one a block, claimed from a counter.
 *
 *  @p mates_type_ scores each neighborhood's mates first, in the block's shared memory, then every
 *  warp re-stitches its entries, its selection scratch aliasing that memory, which the scoring is
 *  done with by then.
 *  A block writes only its own neighborhood's rows, and an entry sits in one neighborhood, so no
 *  row is locked; the links added and dropped and the rows changed add to the counters.
 */
template <a_vram_quads_kit kit_, a_vram_schedule<kit_> schedule_, u32_t resident_blocks_, typename mates_type_>
__device__ __forceinline__ void vram_restitch(vram_restitch_view<kit_> const& view) {
    using warp_t = typename schedule_::warp_t;
    using fragment_t = typename kit_::fragment_t;
    using norms_t = typename kit_::norms_t;
    extern __shared__ byte_t dynamic_scratch[];
    __shared__ vram_gathered<kit_, warp_t> gathered[vram_warps_per_block_k];
    __shared__ typename schedule_::shared_t schedule_states[vram_warps_per_block_k];
    __shared__ u32_t claimed;

    vram_warp_slice_t const slice = vram_carve_slice<warp_t, node_id_t>(view, dynamic_scratch);
    u32_t const warp = slice.warp, lane = slice.lane;
    u32_t const selection_nodes = view.selection_nodes;
    vram_vector_cache<fragment_t> cache {reinterpret_cast<fragment_t*>(slice.scratch),
                                         view.storage.geometry.fragments_per_row};
    vram_selection_scratch<node_id_t> const selection = carve_selection_scratch<node_id_t>(cache, selection_nodes);
    cache.ids_ = view.arena_shape.scratch_bytes ? selection.candidate_ids : nullptr;
    norms_t* const candidate_norms = reinterpret_cast<norms_t*>(selection.end(selection_nodes));
    schedule_ schedule {schedule_states[warp], lane};

    u32_t const connectivity = view.storage.connectivity;
    vram_scored_node<node_id_t>* const block_mates = view.mates +
                                                     std::size_t {blockIdx.x} * view.capacity * connectivity;
    vram_telemetry_t telemetry;
    u32_t added = 0, dropped = 0, changed = 0;
    for (;;) {
        if (threadIdx.x == 0) claimed = warp_t::fetch_add_relaxed(*view.assigned, 1u);
        __syncthreads();
        u32_t const neighborhood = claimed;
        if (neighborhood >= view.neighborhoods_count) break;
        u32_t const first = view.neighborhood_offsets[neighborhood];
        u32_t const count = view.neighborhood_offsets[neighborhood + 1] - first;
        u32_t const* const entries = view.neighborhood_entries + first;
        mates_type_::template score<kit_, warp_t>(view, entries, count, dynamic_scratch, block_mates, warp, lane,
                                                  telemetry);
        __syncthreads();
        for (u32_t position = warp; position < count; position += vram_warps_per_block_k)
            vram_stitch_entry<kit_, schedule_, resident_blocks_>( //
                view, entries, position, block_mates + position * connectivity, cache, schedule, candidate_norms,
                selection, gathered[warp], telemetry, added, dropped, changed, lane);
        __syncthreads();
    }
    vram_round_counters_t* const counters = view.health.counters;
    if (lane == 0 && added) warp_t::fetch_add_relaxed(counters->added_links, added);
    if (lane == 0 && dropped) warp_t::fetch_add_relaxed(counters->dropped_links, dropped);
    if (lane == 0 && changed) warp_t::fetch_add_relaxed(counters->changed, changed);
    telemetry.template flush<warp_t, vram_traversal_t::searching_k>(view.telemetry, lane);
}

#pragma endregion Rounds

#pragma region Splits

/** Places the first @p roots_count parts of a split: part @c p takes row @p roots[p], alone in
 *  @p frontier. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_partition_roots(u32_t const* roots, u32_t roots_count, u32_t* node_parts,
                                                     vram_bitset_t frontier, u32_t* part_sizes) noexcept {
    u32_t const part = blockIdx.x * blockDim.x + threadIdx.x;
    if (part >= roots_count) return;
    node_parts[roots[part]] = part;
    vram_bitset_insert<warp_type_>(frontier, roots[part]);
    part_sizes[part] = 1;
}

/** A growth round's first pass, one warp per frontier row: a row of a part with room proposes
 *  itself to every unplaced row it links to, and each keeps its lowest-ID proposer, so no warp
 *  order sways the round. A round whose @p placed_before reads zero follows one that placed nothing
 *  and leaves at entry, as every later pass of it does. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_partition_propose(u32_t const* neighbors, u32_t rows_count, u32_t connectivity,
                                                       u32_t const* node_parts, u32_t* proposals,
                                                       vram_bitset_t frontier, u32_t const* part_sizes,
                                                       u32_t part_capacity, u32_t const* placed_before) noexcept {
    if (placed_before && !*placed_before) return;
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    for (u32_t row = warp.index; row < rows_count; row += warp.count) {
        if (!vram_bitset_contains<warp_type_>(frontier, row) || part_sizes[node_parts[row]] >= part_capacity) continue;
        vram_for_each_link<warp_type_>(neighbors, connectivity, rows_count, row, warp.lane, [&](u32_t target) noexcept {
            if (node_parts[target] != node_id_unknown_k) return;
            for (u32_t held = warp_type_::load_relaxed(proposals[target]); row < held;
                 held = warp_type_::load_relaxed(proposals[target]))
                if (warp_type_::compare_exchange_relaxed(proposals[target], held, row)) return;
        });
    }
}

/** A growth round's second pass, one lane per row: counts the rows proposed to each part in
 *  @p round_counts, the lanes of a warp proposed to one part adding at once. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_partition_count(u32_t const* node_parts, u32_t const* proposals, u32_t rows_count,
                                                     u32_t* round_counts, u32_t const* placed_before) noexcept {
    if (placed_before && !*placed_before) return;
    u32_t const lane = threadIdx.x % warp_type_::width_k, threads = gridDim.x * blockDim.x;
    // The trip count is warp-uniform, so every lane enters each vote.
    for (u32_t first = blockIdx.x * blockDim.x + threadIdx.x - lane; first < rows_count; first += threads) {
        u32_t const row = first + lane;
        u32_t const proposal = row < rows_count ? proposals[row] : node_id_unknown_k;
        u32_t const part = proposal != node_id_unknown_k ? node_parts[proposal] : node_id_unknown_k;
        typename warp_type_::mask_t const peers = warp_type_::match_any(part);
        if (part != node_id_unknown_k && warp_type_::first(peers) == lane)
            warp_type_::fetch_add_relaxed(round_counts[part], warp_type_::count(peers));
    }
}

/** A growth round's third pass, one lane per row: places every row proposed to a part with room for
 *  the round's whole count, in @p next_frontier, counting them in @p placed. The rows a round count
 *  would overflow stay proposed for @ref unum::usearch::dense::vram_partition_fill. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_partition_accept(u32_t* node_parts, u32_t* proposals, u32_t rows_count,
                                                      vram_bitset_t next_frontier, u32_t const* part_sizes,
                                                      u32_t const* round_counts, u32_t part_capacity, u32_t* placed,
                                                      u32_t const* placed_before) noexcept {
    if (placed_before && !*placed_before) return;
    u32_t const lane = threadIdx.x % warp_type_::width_k, threads = gridDim.x * blockDim.x;
    for (u32_t first = blockIdx.x * blockDim.x + threadIdx.x - lane; first < rows_count; first += threads) {
        u32_t const row = first + lane;
        u32_t const proposal = row < rows_count ? proposals[row] : node_id_unknown_k;
        // Proposers were placed in earlier rounds, so no lane rewrites a label another one reads.
        u32_t const part = proposal != node_id_unknown_k ? node_parts[proposal] : node_id_unknown_k;
        bool const placing = part != node_id_unknown_k && round_counts[part] <= part_capacity - part_sizes[part];
        if (placing) {
            node_parts[row] = part;
            proposals[row] = node_id_unknown_k;
            vram_bitset_insert<warp_type_>(next_frontier, row);
        }
        typename warp_type_::mask_t const placed_lanes = warp_type_::ballot(placing);
        if (lane == 0 && placed_lanes) warp_type_::fetch_add_relaxed(*placed, warp_type_::count(placed_lanes));
    }
}

/** A growth round's last pass, one block per part: a part whose round count fit takes it into its
 *  size, and one the round count overflows places its lowest-ID proposed rows up to its room, in
 *  @p next_frontier, and fills up. Either way the part's proposals and round count clear for the
 *  round that follows. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_partition_fill(u32_t* node_parts, u32_t* proposals, u32_t rows_count,
                                                    vram_bitset_t next_frontier, u32_t* part_sizes, u32_t* round_counts,
                                                    u32_t part_capacity, u32_t* placed,
                                                    u32_t const* placed_before) noexcept {
    if (placed_before && !*placed_before) return;
    __shared__ u32_t warp_counts[vram_warps_per_block_k];
    u32_t const part = blockIdx.x, lane = threadIdx.x % warp_type_::width_k, warp = threadIdx.x / warp_type_::width_k;
    u32_t const warps = blockDim.x / warp_type_::width_k;
    u32_t const wanted = round_counts[part], room = part_capacity - part_sizes[part];
    __syncthreads();
    if (wanted > room)
        for (u32_t first = 0, taken = 0; first < rows_count; first += blockDim.x) {
            u32_t const row = first + threadIdx.x;
            u32_t const proposal = row < rows_count ? proposals[row] : node_id_unknown_k;
            bool const proposed_here = proposal != node_id_unknown_k && node_parts[proposal] == part;
            typename warp_type_::mask_t const voted = warp_type_::ballot(proposed_here);
            if (lane == 0) warp_counts[warp] = warp_type_::count(voted);
            __syncthreads();
            u32_t rank = taken + warp_type_::count(voted & warp_type_::below(lane)), total = 0;
            for (u32_t other = 0; other != warps; ++other) {
                if (other < warp) rank += warp_counts[other];
                total += warp_counts[other];
            }
            if (proposed_here) {
                if (rank < room) {
                    node_parts[row] = part;
                    vram_bitset_insert<warp_type_>(next_frontier, row);
                }
                proposals[row] = node_id_unknown_k;
            }
            taken += total;
            __syncthreads();
        }
    if (threadIdx.x != 0) return;
    part_sizes[part] += wanted > room ? room : wanted;
    round_counts[part] = 0;
    if (wanted > room) warp_type_::fetch_add_relaxed(*placed, room);
}

/** Places every row no growth round reached, one block walking them in ID order: each enters the
 *  part smallest at its turn, the lowest-indexed among equals. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_partition_islands(u32_t* node_parts, u32_t rows_count, u32_t* part_sizes,
                                                       u32_t parts_count) noexcept {
    __shared__ u32_t warp_counts[vram_warps_per_block_k];
    __shared__ u32_t picks[vram_warps_per_block_k * warp_type_::width_k];
    u32_t const lane = threadIdx.x % warp_type_::width_k, warp = threadIdx.x / warp_type_::width_k;
    u32_t const warps = blockDim.x / warp_type_::width_k;
    for (u32_t first = 0; first < rows_count; first += blockDim.x) {
        u32_t const row = first + threadIdx.x;
        bool const unplaced = row < rows_count && node_parts[row] == node_id_unknown_k;
        typename warp_type_::mask_t const voted = warp_type_::ballot(unplaced);
        if (lane == 0) warp_counts[warp] = warp_type_::count(voted);
        __syncthreads();
        u32_t rank = warp_type_::count(voted & warp_type_::below(lane)), total = 0;
        for (u32_t other = 0; other != warps; ++other) {
            if (other < warp) rank += warp_counts[other];
            total += warp_counts[other];
        }
        if (threadIdx.x == 0)
            for (u32_t pick = 0; pick != total; ++pick) {
                u32_t smallest = 0;
                for (u32_t part = 1; part != parts_count; ++part)
                    if (part_sizes[part] < part_sizes[smallest]) smallest = part;
                ++part_sizes[smallest];
                picks[pick] = smallest;
            }
        __syncthreads();
        if (unplaced) node_parts[row] = picks[rank];
        __syncthreads();
    }
}

/** Marks in @p picked every row linking into another part, one warp per row. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_partition_picked(u32_t const* neighbors, u32_t rows_count, u32_t connectivity,
                                                      u32_t const* node_parts, vram_bitset_t picked) noexcept {
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    for (u32_t row = warp.index; row < rows_count; row += warp.count) {
        u32_t const part = node_parts[row];
        bool across = false;
        vram_for_each_link<warp_type_>(neighbors, connectivity, rows_count, row, warp.lane,
                                       [&](u32_t target) noexcept { across = across || node_parts[target] != part; });
        if (warp_type_::any(across) && warp.lane == 0) vram_bitset_insert<warp_type_>(picked, row);
    }
}

/** Moves every row's neighbors into its part's receiver, one warp per row, at the row its slot
 *  names past the part's first slot, each part @p part_capacity slots wide: the links inside the
 *  part rebased through their own slots and packed to the front, the links across dropped, and a
 *  row nothing survived in pointing at itself. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_split_links(u32_t const* neighbors, u32_t rows_count, u32_t connectivity,
                                                 u32_t const* slots, u32_t part_capacity,
                                                 u32_t* const* part_neighbors) noexcept {
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    for (u32_t row = warp.index; row < rows_count; row += warp.count) {
        u32_t const part = slots[row] / part_capacity, position = slots[row] % part_capacity;
        u32_t const* const from = vram_row(neighbors, row, connectivity);
        u32_t* const into = vram_row(part_neighbors[part], position, connectivity);
        u32_t kept = 0;
        for (u32_t base = 0; base < connectivity; base += warp_type_::width_k) { // Warp-uniform trip count.
            u32_t const slot = base + warp.lane;
            u32_t const id = slot < connectivity ? from[slot] : node_id_unknown_k;
            u32_t const target = id < rows_count && id != row ? slots[id] : node_id_unknown_k;
            bool const inside = target != node_id_unknown_k && target / part_capacity == part;
            typename warp_type_::mask_t const survivors = warp_type_::ballot(inside);
            if (inside)
                into[kept + warp_type_::count(survivors & warp_type_::below(warp.lane))] = target % part_capacity;
            kept += warp_type_::count(survivors);
        }
        for (u32_t slot = kept + warp.lane; slot < connectivity; slot += warp_type_::width_k)
            into[slot] = node_id_unknown_k;
        if (!kept && warp.lane == 0) into[0] = position;
    }
}

/** Moves every row's ragged value into its part's receiver, one warp per row, from the bytes
 *  @p offsets bound into the receiver's tape at its own @p part_offsets, laid out in slot order. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_split_tape(byte_t const* values, u64_t const* offsets, u32_t rows_count,
                                                u32_t const* slots, u32_t part_capacity, byte_t* const* part_values,
                                                u64_t const* const* part_offsets) noexcept {
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    for (u32_t row = warp.index; row < rows_count; row += warp.count) {
        u32_t const part = slots[row] / part_capacity, position = slots[row] % part_capacity;
        byte_t const* const from = values + offsets[row];
        byte_t* const into = part_values[part] + part_offsets[part][position];
        u64_t const bytes = offsets[row + 1] - offsets[row];
        for (u64_t byte = warp.lane; byte < bytes; byte += warp_type_::width_k) into[byte] = from[byte];
    }
}

/**
 *  @brief Copies the ragged values of the @p listed_count nodes at @p listed back to back into
 *      @p outputs on one block, the bytes @p offsets bound in @p values.
 *
 *  The block's first warp scans their lengths into @p output_offsets, one past each listed node
 *  from the base at its first, the previous call's end; then every warp copies whole values,
 *  one lane after another.
 */
template <a_vram_warp warp_type_, typename scan_type_, typename node_id_type_>
__device__ __forceinline__ void vram_gather_tape(byte_t const* values, u64_t const* offsets,
                                                 node_id_type_ const* listed, u32_t listed_count, byte_t* outputs,
                                                 u64_t* output_offsets) noexcept {
    u32_t const lane = threadIdx.x % warp_type_::width_k, warp = threadIdx.x / warp_type_::width_k,
                warps = blockDim.x / warp_type_::width_k;
    if (warp == 0) {
        u64_t carried = output_offsets[0];
        for (u32_t base = 0; base < listed_count; base += warp_type_::width_k) { // Warp-uniform for the scan.
            u32_t const entry = base + lane;
            u64_t bytes = entry < listed_count ? offsets[listed[entry] + 1] - offsets[listed[entry]] : 0;
            bytes = scan_type_::warp_inclusive_sum(bytes, lane);
            if (entry < listed_count) output_offsets[entry + 1] = carried + bytes;
            carried += warp_type_::shuffle(bytes, warp_type_::width_k - 1);
        }
    }
    __syncthreads();
    for (u32_t entry = warp; entry < listed_count; entry += warps) {
        byte_t const* const from = values + offsets[listed[entry]];
        byte_t* const into = outputs + output_offsets[entry];
        u64_t const bytes = output_offsets[entry + 1] - output_offsets[entry];
        for (u64_t byte = lane; byte < bytes; byte += warp_type_::width_k) into[byte] = from[byte];
    }
}

/** Moves every fixed-width row of @p row_words words into its part's receiver, one warp per row, at
 *  the row its slot names. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_split_rows(u32_t const* rows, u32_t row_words, u32_t rows_count,
                                                u32_t const* slots, u32_t part_capacity,
                                                u32_t* const* part_rows) noexcept {
    vram_grid_warp_t const warp = vram_grid_warp<warp_type_>();
    for (u32_t row = warp.index; row < rows_count; row += warp.count) {
        u32_t const part = slots[row] / part_capacity, position = slots[row] % part_capacity;
        u32_t const* const from = vram_row(rows, row, row_words);
        u32_t* const into = vram_row(part_rows[part], position, row_words);
        for (u32_t word = warp.lane; word < row_words; word += warp_type_::width_k) into[word] = from[word];
    }
}

/** Moves every row's vector, norms and key into its part's receiver at the row its slot names:
 *  @p part_columns holds the receivers' vectors, norms and keys, @p parts_count bases each, and a
 *  zero @p norm_words moves no norms. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_split_nodes(u32_t const* vectors, u32_t vector_words, u32_t const* norms,
                                                 u32_t norm_words, u32_t const* keys, u32_t key_words, u32_t rows_count,
                                                 u32_t const* slots, u32_t part_capacity, u32_t parts_count,
                                                 u32_t* const* part_columns) noexcept {
    vram_split_rows<warp_type_>(vectors, vector_words, rows_count, slots, part_capacity, part_columns);
    if (norm_words)
        vram_split_rows<warp_type_>(norms, norm_words, rows_count, slots, part_capacity, part_columns + parts_count);
    vram_split_rows<warp_type_>(keys, key_words, rows_count, slots, part_capacity, part_columns + 2 * parts_count);
}

/** Whether @p kernel partitions or scatters a split, which @ref vram_split_pass runs. */
constexpr bool vram_split_kernel(vram_kernel_t kernel) noexcept {
    return kernel >= vram_kernel_t::partition_roots_k && kernel <= vram_kernel_t::split_links_k;
}

/** Runs the dense split's pass @p kernel_ over @p graph, as every vendor's dense kernel dispatches
 *  it. */
template <vram_kernel_t kernel_, a_vram_warp warp_type_>
__device__ __forceinline__ void vram_split_pass(vram_graph_t const& graph) noexcept {
    if constexpr (kernel_ == vram_kernel_t::partition_roots_k)
        vram_partition_roots<warp_type_>(graph.roots, graph.seed_count, graph.node_parts, graph.frontier,
                                         graph.part_sizes);
    else if constexpr (kernel_ == vram_kernel_t::partition_propose_k)
        vram_partition_propose<warp_type_>(graph.storage.neighbors, graph.rows_count, graph.storage.connectivity,
                                           graph.node_parts, graph.proposals, graph.frontier, graph.part_sizes,
                                           graph.part_capacity, graph.previous_counter);
    else if constexpr (kernel_ == vram_kernel_t::partition_count_k)
        vram_partition_count<warp_type_>(graph.node_parts, graph.proposals, graph.rows_count, graph.round_counts,
                                         graph.previous_counter);
    else if constexpr (kernel_ == vram_kernel_t::partition_accept_k)
        vram_partition_accept<warp_type_>(graph.node_parts, graph.proposals, graph.rows_count, graph.next_frontier,
                                          graph.part_sizes, graph.round_counts, graph.part_capacity, graph.counter,
                                          graph.previous_counter);
    else if constexpr (kernel_ == vram_kernel_t::partition_fill_k)
        vram_partition_fill<warp_type_>(graph.node_parts, graph.proposals, graph.rows_count, graph.next_frontier,
                                        graph.part_sizes, graph.round_counts, graph.part_capacity, graph.counter,
                                        graph.previous_counter);
    else if constexpr (kernel_ == vram_kernel_t::partition_islands_k)
        vram_partition_islands<warp_type_>(graph.node_parts, graph.rows_count, graph.part_sizes, graph.parts_count);
    else if constexpr (kernel_ == vram_kernel_t::partition_picked_k)
        vram_partition_picked<warp_type_>(graph.storage.neighbors, graph.rows_count, graph.storage.connectivity,
                                          graph.node_parts, graph.picked);
    else
        vram_split_links<warp_type_>(graph.storage.neighbors, graph.rows_count, graph.storage.connectivity,
                                     graph.node_parts, graph.part_capacity, graph.part_columns);
}

/** Runs the dense split's last pass over @p graph, moving every node's vector, norms and key, which
 *  each vendor's dense kernel dispatches as @c vram_dense_kernel_t::split_nodes_k. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ void vram_split_nodes_pass(vram_graph_t const& graph) noexcept {
    vram_split_nodes<warp_type_>(reinterpret_cast<u32_t const*>(graph.storage.vectors), graph.vector_words,
                                 reinterpret_cast<u32_t const*>(graph.storage.norms), graph.norm_words, graph.keys,
                                 graph.key_words, graph.rows_count, graph.node_parts, graph.part_capacity,
                                 graph.parts_count, graph.part_columns + graph.parts_count);
}

#pragma endregion Splits

} // namespace unum::usearch::dense
