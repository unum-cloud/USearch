/**
 *  @file include/usearch/utilities/vram_queue.cuh
 *  @author Ash Vardanian
 *  @date July 23, 2026
 *  @brief Device-side dynamic data-structures for Graph traversals on GPUs.
 *
 *  Standalone header providing per-warp traversal structures over registers, shared
 *  memory, and global arenas, like:
 *
 *  - Packed scored-node @b candidates ordered by raw distance bits
 *  - Register-resident and arena-backed @b frontiers with append-only tail candidates
 *  - Exact epoch-tagged @b visited-sets probed warp-cooperatively
 *  - Locked @b neighbor rows, sorted @b buffers, @b telemetry and the @b arena slices every
 *    index's walks carve
 *
 *  Compiled by NVCC and HIP-Clang alike: every collective goes through a warp policy each vendor
 *  defines beside its device vocabulary, so lane masks, rank striping and the bitonic stages all
 *  derive from its @c width_k, 32 or 64 lanes. A policy names @c mask_t, @c width_k, the
 *  @c shuffle, @c shuffle_xor, @c shuffle_up and @c shuffle_down moves, the @c ballot, @c any,
 *  @c all and @c match_any votes, @c sync, the @c count, @c first and @c below mask arithmetic,
 *  the relaxed, acquire and release atomics, and the @c fence_release fence. Scans belong to a
 *  scan kit per GPU generation beside it, which names the @c warp_inclusive_sum scan and may name
 *  a one-step @c warp_sum of 32-bit integers. Lanes are @c u32_t throughout. Staging candidates
 *  into shared memory is the vendor's schedule, not the warp policy, and no policy sleeps:
 *  contended nodes are revisited after other work instead.
 */
#pragma once

#include <cmath> // `std::fmax` - a head group's best dot

#include "usearch/utilities/types.hpp"
#include "usearch/utilities/vram_walks.hpp" // `gpu_arena_shape_t`, the host twin of the arena shape

namespace unum::usearch::utilities {

/** A CUDA warp or a HIP wave, as the walks and queues take it: its lanes, its lane mask type and
 *  the mask of every lane. Its shuffles and votes are device functions, which a host pass cannot
 *  name, so the concept stops at what both passes see. */
template <typename warp_type_>
concept a_vram_warp = requires {
    typename warp_type_::mask_t;
    { warp_type_::width_k } -> std::convertible_to<u32_t>;
    { warp_type_::width_log2_k } -> std::convertible_to<u32_t>;
    { warp_type_::all_k } -> std::convertible_to<typename warp_type_::mask_t>;
};

/** A read-only run of device bytes under 4 GB, the device twin of @c bytes_view_t: a stored value
 *  or a query as a kit reads it. */
struct vram_bytes_view_u32_t {
    byte_t const* start; // device-boundary
    u32_t bytes;
};

/** The writable twin of @ref vram_bytes_view_u32_t and of @c bytes_span_t: a scoring warp's own
 *  scratch. */
struct vram_bytes_span_u32_t {
    byte_t* start; // device-boundary
    u32_t bytes;
};

/** Row @p row of a @b [rows,stride] matrix at @p base - the one place a row offset widens past 32
 *  bits, since node IDs times row strides outgrow them. */
template <typename value_type_>
__device__ __forceinline__ value_type_* vram_row(value_type_* base, std::size_t row, u32_t stride) noexcept {
    return base + row * stride;
}

/** The random stream of @p lane walking for @p stream_key - the node it inserts or refines, or the
 *  query it answers - seeded through @ref mix_bits as the host seeds its streams, so no two lanes
 *  or keys share one. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ splitmix64_t vram_lane_generator(u64_t stream_key, u32_t lane) noexcept {
    return seeded_stream(stream_key * warp_type_::width_k + lane + 1);
}

/** The calling warp's place in a launch: its grid-wide index, its lane, and the grid's warps. */
struct vram_grid_warp_t {
    u32_t index, lane, count;
};

template <a_vram_warp warp_type_>
__device__ __forceinline__ vram_grid_warp_t vram_grid_warp() noexcept {
    return {(blockIdx.x * blockDim.x + threadIdx.x) / warp_type_::width_k, threadIdx.x % warp_type_::width_k,
            gridDim.x * blockDim.x / warp_type_::width_k};
}

/** Whether @p bitset - a reachability audit's reached set or frontier, a sweep's changed nodes -
 *  holds @p position. Every access is relaxed: the launch boundary orders the marks before any
 *  later launch or host copy reads them. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ bool vram_bitset_contains(vram_bitset_t bitset, u32_t position) noexcept {
    return (warp_type_::load_relaxed(bitset.words[position >> 5]) >> (position & 31u)) & 1u;
}

/** Sets the bit at @p position, answering whether this call was the one that set it. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ bool vram_bitset_insert(vram_bitset_t bitset, u32_t position) noexcept {
    u32_t const bit = 1u << (position & 31u);
    return !(warp_type_::fetch_or_relaxed(bitset.words[position >> 5], bit) & bit);
}

/** Hands @p callback every neighbor of @p node the calling lane owns - its lane-strided slots, past
 *  sentinels, self-loops and IDs at or past @p nodes_count. */
template <a_vram_warp warp_type_, typename node_id_type_, typename callback_type_>
__device__ __forceinline__ void vram_for_each_link(node_id_type_ const* neighbors, u32_t connectivity,
                                                   node_id_type_ nodes_count, node_id_type_ node, u32_t lane,
                                                   callback_type_&& callback) noexcept {
    node_id_type_ const* const slots = vram_row(neighbors, node, connectivity);
    for (u32_t slot = lane; slot < connectivity; slot += warp_type_::width_k)
        if (node_id_type_ const target = slots[slot];
            target != (std::numeric_limits<node_id_type_>::max)() && target != node && target < nodes_count)
            callback(target);
}

/** One traversal candidate, ordered by distance, then ID, as raw unsigned keys: @c u32_t or
 *  @c u64_t IDs with @c f32 distances, the dense ones, and @c u32_t IDs with @c u32_t and 64-bit
 *  distances each specialize it. Each names its @c distance_t and the @c key_t its
 *  @c distance_bits answer in. */
template <typename node_id_type_, typename distance_type_ = distance_t>
struct vram_scored_node;

/**
 *  @brief One traversal candidate packed into eight bytes, ordered by distance as raw
 *      unsigned words: bits [63:33] hold the top 31 bits of the sign-flipped @c f32
 *      distance, bit 32 holds the "already expanded" flag, bits [31:0] the full node ID.
 *
 *  The all-ones pattern is the empty slot: its distance prefix is the flipped NaN that sorts last,
 *  it reads as expanded, and its ID is the all-ones unknown ID - so traversal loops need no
 *  emptiness guards. Dropping the distance LSB costs one ulp of ordering precision: candidates are
 *  "sorted by @c distance_bits(), tie order unspecified", which is the practical semantic of
 *  approximate search either way, and in exchange IDs keep all 32 bits - the ID ceiling matches the
 *  CPU-resident index exactly.
 */
template <>
struct vram_scored_node<u32_t, f32_t> {
    using distance_t = f32_t;
    using key_t = u32_t;

    u64_t bits_;

    inline static constexpr u64_t expanded_bit_k = u64_t(1) << 32;

    /** Dispensable IDs: everything but the reserved all-ones sentinel. */
    inline static constexpr std::size_t id_capacity_k = (u64_t(1) << 32) - 1u;

    /** A scan never expands a node, so its rank keeps all 32 ordering bits. */
    static __device__ __forceinline__ vram_scored_node make_ranked(distance_t distance, u32_t node_id) noexcept {
        u32_t flipped = __float_as_uint(distance);
        flipped = (flipped & 0x7FFFFFFFu) > 0x7F800000u ? 0x7FC00000u : flipped;
        flipped ^= (flipped & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
        return {(static_cast<u64_t>(flipped) << 32) | node_id};
    }
    static __device__ __forceinline__ vram_scored_node make(distance_t distance, u32_t node_id) noexcept {
        return make_ranked(distance, node_id).walk_rank();
    }
    __device__ static constexpr vram_scored_node sentinel() noexcept { return {~u64_t(0)}; }

    /** The flag-free comparison currency: 31 ordering bits of the flipped distance. */
    __device__ __forceinline__ key_t distance_bits() const noexcept { return static_cast<u32_t>(bits_ >> 33); }

    __device__ __forceinline__ vram_scored_node walk_rank() const noexcept { return {bits_ & ~expanded_bit_k}; }
    __device__ __forceinline__ distance_t ranked_distance() const noexcept {
        u32_t const rank = static_cast<u32_t>(bits_ >> 32);
        return __uint_as_float(rank ^ (((rank >> 31) - 1u) | 0x80000000u));
    }
    __device__ __forceinline__ distance_t distance() const noexcept {
        u32_t const bits = __float_as_uint(walk_rank().ranked_distance());
        // Clearing the expansion bit displaces negative infinity and negative zero by one bit.
        u32_t const repair = u32_t(bits == 0xFF800001u) | u32_t(bits == 0x80000001u);
        return __uint_as_float(bits - repair);
    }
    __device__ __forceinline__ u32_t id() const noexcept { return static_cast<u32_t>(bits_); }
    __device__ __forceinline__ bool expanded() const noexcept { return bits_ & expanded_bit_k; }

    /** Lazily deletes the entry from the frontier; a no-op on the sentinel. */
    __device__ __forceinline__ void mark_expanded() noexcept { bits_ |= expanded_bit_k; }
    __device__ __forceinline__ bool operator<(vram_scored_node other) const noexcept { return bits_ < other.bits_; }
    __device__ __forceinline__ bool operator==(vram_scored_node other) const noexcept { return bits_ == other.bits_; }
};
static_assert(sizeof(vram_scored_node<u32_t, f32_t>) == gpu_scored_node_bytes<u32_t, f32_t>,
              "Entries shuffle as one 64-bit word");
static_assert(std::is_trivially_copyable_v<vram_scored_node<u32_t, f32_t>>,
              "Lane shuffles move entries as raw words, which only a trivially-copyable entry allows");

/** One traversal candidate with a @c u32_t distance packed into eight bytes as its @c f32 twin is:
 *  bits [63:33] hold the distance as an exact integer key, saturated at 2³¹ - 1, bit 32 holds the
 *  "already expanded" flag, and bits [31:0] the full node ID; the all-ones word is the empty slot,
 *  sorting last at the saturated key. */
template <>
struct vram_scored_node<u32_t, u32_t> {
    using distance_t = u32_t;
    using key_t = u32_t;

    u64_t ordered_;

    inline static constexpr u64_t expanded_bit_k = u64_t(1) << 32;
    inline static constexpr u32_t largest_key_k = (u32_t(1) << 31) - 1u;

    /** Dispensable IDs: everything but the reserved all-ones sentinel. */
    inline static constexpr std::size_t id_capacity_k = (u64_t(1) << 32) - 1u;

    static __device__ __forceinline__ vram_scored_node make(distance_t distance, u32_t node_id) noexcept {
        return {(static_cast<u64_t>(min_of(distance, largest_key_k)) << 33) | node_id};
    }
    __device__ static constexpr vram_scored_node sentinel() noexcept { return {~u64_t(0)}; }

    /** The flag-free comparison currency: the saturated distance itself. */
    __device__ __forceinline__ key_t distance_bits() const noexcept { return static_cast<u32_t>(ordered_ >> 33); }
    __device__ __forceinline__ distance_t distance() const noexcept { return distance_bits(); }
    __device__ __forceinline__ u32_t id() const noexcept { return static_cast<u32_t>(ordered_); }
    __device__ __forceinline__ bool expanded() const noexcept { return ordered_ & expanded_bit_k; }

    /** Lazily deletes the entry from the frontier; a no-op on the sentinel. */
    __device__ __forceinline__ void mark_expanded() noexcept { ordered_ |= expanded_bit_k; }
    __device__ __forceinline__ bool operator<(vram_scored_node other) const noexcept {
        return ordered_ < other.ordered_;
    }
    __device__ __forceinline__ bool operator==(vram_scored_node other) const noexcept {
        return ordered_ == other.ordered_;
    }
};
static_assert(sizeof(vram_scored_node<u32_t, u32_t>) == gpu_scored_node_bytes<u32_t, u32_t>,
              "Entries shuffle as one 64-bit word");

/**
 *  @brief One traversal candidate with a 64-bit ID, in two words ordered by distance, then ID:
 *      bits [63:32] of the key hold the whole sign-flipped @c f32 distance, bit 0 holds the
 *      "already expanded" flag, and the second word is the full node ID.
 *
 *  The all-ones pair is the empty slot, as in the 32-bit twin: its distance is the flipped NaN that
 *  sorts last, it reads as expanded, and its ID is the all-ones sentinel. The ID has a word of its
 *  own, so the distance keeps every bit.
 */
template <>
struct vram_scored_node<u64_t, f32_t> {
    using distance_t = f32_t;
    using key_t = u32_t;

    u64_t key_;
    u64_t id_;

    inline static constexpr u64_t expanded_bit_k = 1;

    /** Dispensable IDs: everything but the reserved all-ones sentinel. */
    inline static constexpr std::size_t id_capacity_k = ~u64_t(0);

    static __device__ __forceinline__ vram_scored_node make(distance_t distance, u64_t node_id) noexcept {
        u32_t flipped = __float_as_uint(distance);
        flipped ^= (flipped & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
        return {static_cast<u64_t>(flipped) << 32, node_id};
    }
    __device__ static constexpr vram_scored_node sentinel() noexcept { return {~u64_t(0), ~u64_t(0)}; }

    /** The flag-free comparison currency: all 32 ordering bits of the flipped distance. */
    __device__ __forceinline__ key_t distance_bits() const noexcept { return static_cast<u32_t>(key_ >> 32); }

    __device__ __forceinline__ distance_t distance() const noexcept {
        u32_t flipped = distance_bits();
        flipped ^= (flipped & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
        return __uint_as_float(flipped);
    }
    __device__ __forceinline__ u64_t id() const noexcept { return id_; }
    __device__ __forceinline__ bool expanded() const noexcept { return key_ & expanded_bit_k; }

    /** Lazily deletes the entry from the frontier; a no-op on the sentinel. */
    __device__ __forceinline__ void mark_expanded() noexcept { key_ |= expanded_bit_k; }
    __device__ __forceinline__ bool operator<(vram_scored_node other) const noexcept {
        return key_ < other.key_ || (key_ == other.key_ && id_ < other.id_);
    }
    __device__ __forceinline__ bool operator==(vram_scored_node other) const noexcept {
        return key_ == other.key_ && id_ == other.id_;
    }
};
static_assert(sizeof(vram_scored_node<u64_t, f32_t>) == gpu_scored_node_bytes<u64_t, f32_t>,
              "Entries shuffle as two words");
static_assert(std::is_trivially_copyable_v<vram_scored_node<u64_t, f32_t>>,
              "Lane shuffles move entries as raw words, which only a trivially-copyable entry allows");

/**
 *  @brief One traversal candidate with a 64-bit distance, an @c f64 or a @c u64_t, and a 32-bit ID,
 *      in a key and an ID ordered by key, then ID: bits [63:1] of the key order the distance and
 *      bit 0 holds the "already expanded" flag.
 *
 *  An @c f64 key is the sign-flipped distance less its lowest bit, as the 8-byte word keeps an
 *  @c f32 's; a @c u64_t key is the distance shifted up one bit, which keeps every bit of a value
 *  below 2⁶³. The all-ones key and ID are the empty slot: the key decodes to a NaN or to 2⁶³ - 1,
 *  either sorting last, and it reads as expanded. Registers hold the two fields, a lane shuffle
 *  moves both in three hardware shuffles, and memory holds keys and IDs apart, so no entry pads.
 */
template <typename distance_type_>
    requires(sizeof(distance_type_) == sizeof(u64_t))
struct vram_scored_node<u32_t, distance_type_> {
    using distance_t = distance_type_;
    using key_t = u64_t;
    inline static constexpr bool floating_k = std::is_floating_point_v<distance_t>;

    u64_t key_;
    u32_t id_;

    inline static constexpr u64_t expanded_bit_k = 1;

    /** Dispensable IDs: everything but the reserved all-ones sentinel. */
    inline static constexpr std::size_t id_capacity_k = (u64_t(1) << 32) - 1u;

    static __device__ __forceinline__ vram_scored_node make(distance_t distance, u32_t node_id) noexcept {
        if constexpr (floating_k) {
            u64_t flipped = static_cast<u64_t>(__double_as_longlong(distance));
            flipped ^= (flipped >> 63) ? ~u64_t(0) : u64_t(1) << 63;
            return {flipped & ~expanded_bit_k, node_id};
        }
        else return {static_cast<u64_t>(distance) << 1, node_id};
    }
    __device__ static constexpr vram_scored_node sentinel() noexcept { return {~u64_t(0), ~u32_t(0)}; }

    /** The flag-free comparison currency: 63 ordering bits of the distance. */
    __device__ __forceinline__ key_t distance_bits() const noexcept { return key_ >> 1; }

    /** Decoded distance, an @c f64 's truncated ordering LSB reconstructed as zero. */
    __device__ __forceinline__ distance_t distance() const noexcept {
        if constexpr (floating_k) {
            u64_t flipped = distance_bits() << 1;
            flipped ^= (flipped >> 63) ? u64_t(1) << 63 : ~u64_t(0);
            return __longlong_as_double(static_cast<long long>(flipped));
        }
        else return static_cast<distance_t>(distance_bits());
    }
    __device__ __forceinline__ u32_t id() const noexcept { return id_; }
    __device__ __forceinline__ bool expanded() const noexcept { return key_ & expanded_bit_k; }

    /** Lazily deletes the entry from the frontier; a no-op on the sentinel. */
    __device__ __forceinline__ void mark_expanded() noexcept { key_ |= expanded_bit_k; }
    __device__ __forceinline__ bool operator<(vram_scored_node other) const noexcept {
        return key_ < other.key_ || (key_ == other.key_ && id_ < other.id_);
    }
    __device__ __forceinline__ bool operator==(vram_scored_node other) const noexcept {
        return key_ == other.key_ && id_ == other.id_;
    }
};

/** Entries of @p scored_node_type_ in memory, as every buffer past the registers holds them: whole
 *  entries for @c f32 distances, and keys then IDs, each its own array, for 64-bit ones. */
template <typename scored_node_type_>
struct vram_scored_span {
    scored_node_type_* entries; // device-boundary

    /** The span of @p count entries from @p first, which the caller aligns for an entry. */
    static __device__ __forceinline__ vram_scored_span carve(byte_t* first, std::size_t) noexcept {
        return {reinterpret_cast<scored_node_type_*>(first)};
    }
    __device__ __forceinline__ vram_scored_span subspan(std::size_t offset) const noexcept {
        return {entries + offset};
    }
    __device__ __forceinline__ scored_node_type_ load(std::size_t index) const noexcept { return entries[index]; }
    __device__ __forceinline__ void store(std::size_t index, scored_node_type_ entry) const noexcept {
        entries[index] = entry;
    }
};

template <typename distance_type_>
    requires(sizeof(distance_type_) == sizeof(u64_t))
struct vram_scored_span<vram_scored_node<u32_t, distance_type_>> {
    using scored_node_t = vram_scored_node<u32_t, distance_type_>;
    u64_t* keys; // device-boundary
    u32_t* ids;  // device-boundary

    /** The span of @p count entries from @p first, keys and then IDs, which the caller aligns for a
     *  key. */
    static __device__ __forceinline__ vram_scored_span carve(byte_t* first, std::size_t count) noexcept {
        u64_t* const keys = reinterpret_cast<u64_t*>(first);
        return {keys, reinterpret_cast<u32_t*>(keys + count)};
    }
    __device__ __forceinline__ vram_scored_span subspan(std::size_t offset) const noexcept {
        return {keys + offset, ids + offset};
    }
    __device__ __forceinline__ scored_node_t load(std::size_t index) const noexcept {
        return {keys[index], ids[index]};
    }
    __device__ __forceinline__ void store(std::size_t index, scored_node_t entry) const noexcept {
        keys[index] = entry.key_, ids[index] = entry.id_;
    }
};

/** Lane shuffles have no user-type overloads - an entry shuffles its raw words. */
template <a_vram_warp warp_type_, typename node_id_type_, typename distance_type_>
__device__ __forceinline__ vram_scored_node<node_id_type_, distance_type_> shuffle_xor(
    vram_scored_node<node_id_type_, distance_type_> value, u32_t lane_mask) noexcept {
    if constexpr (std::is_same_v<distance_type_, u32_t>) return {warp_type_::shuffle_xor(value.ordered_, lane_mask)};
    else if constexpr (sizeof(value) == sizeof(u64_t)) return {warp_type_::shuffle_xor(value.bits_, lane_mask)};
    else return {warp_type_::shuffle_xor(value.key_, lane_mask), warp_type_::shuffle_xor(value.id_, lane_mask)};
}
template <a_vram_warp warp_type_, typename node_id_type_, typename distance_type_>
__device__ __forceinline__ vram_scored_node<node_id_type_, distance_type_> shuffle_from(
    vram_scored_node<node_id_type_, distance_type_> value, u32_t source_lane) noexcept {
    if constexpr (std::is_same_v<distance_type_, u32_t>) return {warp_type_::shuffle(value.ordered_, source_lane)};
    else if constexpr (sizeof(value) == sizeof(u64_t)) return {warp_type_::shuffle(value.bits_, source_lane)};
    else return {warp_type_::shuffle(value.key_, source_lane), warp_type_::shuffle(value.id_, source_lane)};
}
template <a_vram_warp warp_type_, typename node_id_type_, typename distance_type_>
__device__ __forceinline__ vram_scored_node<node_id_type_, distance_type_> shuffle_up(
    vram_scored_node<node_id_type_, distance_type_> value, u32_t delta) noexcept {
    if constexpr (std::is_same_v<distance_type_, u32_t>) return {warp_type_::shuffle_up(value.ordered_, delta)};
    else if constexpr (sizeof(value) == sizeof(u64_t)) return {warp_type_::shuffle_up(value.bits_, delta)};
    else return {warp_type_::shuffle_up(value.key_, delta), warp_type_::shuffle_up(value.id_, delta)};
}

enum class vram_order_t : u8_t { walk_k, attend_k };

/** Expanding a key must not move it behind equal-distance keys in an attention group. */
template <vram_order_t order_, typename node_id_type_, typename distance_type_>
__device__ __forceinline__ bool vram_walk_nearer(vram_scored_node<node_id_type_, distance_type_> first,
                                                 vram_scored_node<node_id_type_, distance_type_> second) noexcept {
    if constexpr (order_ == vram_order_t::attend_k) return first.walk_rank() < second.walk_rank();
    else return first < second;
}

/** Full bitonic sort of one lane-wide entry vector, ascending by lane - fifteen shuffle-exchange
 *  stages on 32 lanes, twenty-one on 64, all in registers. */
template <a_vram_warp warp_type_, vram_order_t order_ = vram_order_t::walk_k, typename node_id_type_,
          typename distance_type_>
__device__ __forceinline__ vram_scored_node<node_id_type_, distance_type_> sort_lanes(
    vram_scored_node<node_id_type_, distance_type_> value, u32_t lane) noexcept {
    using scored_node_t = vram_scored_node<node_id_type_, distance_type_>;
#pragma unroll warp_type_::width_log2_k
    for (u32_t stage = 0; stage != warp_type_::width_log2_k; ++stage)
#pragma unroll warp_type_::width_log2_k
        for (u32_t step = 0; step != warp_type_::width_log2_k; ++step) {
            // Stage `s` spans `s + 1` strides, a count that folds once the stages unroll.
            if (step > stage) continue;
            u32_t const stage_width = 2u << stage, partner_stride = 1u << (stage - step);
            scored_node_t const partner = shuffle_xor<warp_type_>(value, partner_stride);
            bool const ascending = (lane & stage_width) == 0;
            bool const lower = (lane & partner_stride) == 0;
            bool const first = vram_walk_nearer<order_>(value, partner);
            scored_node_t const nearer = first ? value : partner;
            scored_node_t const further = first ? partner : value;
            value = (ascending == lower) ? nearer : further;
        }
    return value;
}

/**
 *  @brief Warp-collective ascending candidates of @c width_k x @c slots_ scored entries - the fused
 *      results-and-frontier of one traversal, striped as rank @b r at (slot r/width, lane
 *      r%width), always sorted by @c distance_bits() with unspecified tie order.
 *
 *  Subsumes both host-side traversal containers: the sorted results buffer (the radius
 *  lives at the last rank) and the frontier heap (the nearest unexpanded entry plays
 *  @c top(), the expanded bit plays lazy deletion). Two register-residency invariants are
 *  part of the contract: every slot index is compile-time after unrolling - a single
 *  runtime-indexed access spills all of its candidates to local memory - and batch insertion
 *  goes through the fold-merge network below, never a full re-sort.
 */
template <u32_t slots_, a_vram_warp warp_type_, typename node_id_type_, typename distance_type_ = distance_t,
          vram_order_t order_ = vram_order_t::walk_k>
struct vram_sorted_candidates {
    using warp_t = warp_type_;
    using scored_node_t = vram_scored_node<node_id_type_, distance_type_>;
    scored_node_t entries_[slots_];

    inline static constexpr u32_t width_k = warp_t::width_k;
    inline static constexpr u32_t capacity_k = slots_ * width_k;
    static_assert((slots_ & (slots_ - 1)) == 0, "The fold-merge network needs a power-of-two slot count");

    __device__ __forceinline__ void clear() noexcept {
#pragma unroll slots_
        for (u32_t slot = 0; slot != slots_; ++slot) entries_[slot] = scored_node_t::sentinel();
    }

    /** Merges a lane-wide staged batch into the candidates, keeping the @c capacity_k nearest.
     *  [ascending candidates | sentinel pad | descending batch] is one bitonic sequence: a single
     *  fold absorbs the batch, log2 of @c slots_ in-lane stages plus log2 of @c width_k shuffle
     *  stages restore ascending order. */
    __device__ __forceinline__ void insert_batch(scored_node_t staged, u32_t lane) noexcept {
        (void)insert_batch_spilling(staged, lane);
    }

    /** The same fold-merge, reporting what fell out: at the fold boundary the element-wise @b max
     *  of the last slot and the descending batch is exactly the union's worst lane-width -
     *  sentinels while the candidates still have room. @return This lane's displaced entry, for the
     *  caller to spill onward or drop. */
    __device__ __forceinline__ scored_node_t insert_batch_spilling(scored_node_t staged, u32_t lane) noexcept {
        scored_node_t const descending = shuffle_xor<warp_t>(sort_lanes<warp_t, order_>(staged, lane), width_k - 1);
        bool const retained = vram_walk_nearer<order_>(entries_[slots_ - 1], descending);
        scored_node_t const displaced = retained ? descending : entries_[slots_ - 1];
        if (!retained) entries_[slots_ - 1] = descending;
#pragma unroll
        for (u32_t stride = slots_ / 2; stride >= 1; stride >>= 1)
#pragma unroll
            for (u32_t base = 0; base < slots_; ++base)
                if ((base & stride) == 0 && (base | stride) < slots_) {
                    scored_node_t const lower_entry = entries_[base];
                    scored_node_t const upper_entry = entries_[base | stride];
                    bool const ordered = vram_walk_nearer<order_>(lower_entry, upper_entry);
                    entries_[base] = ordered ? lower_entry : upper_entry;
                    entries_[base | stride] = ordered ? upper_entry : lower_entry;
                }
        // A rolled stride keeps the network's code small, while the slot loop below stays unrolled.
#pragma unroll 1
        for (u32_t partner_stride = width_k / 2; partner_stride; partner_stride >>= 1) {
            bool const lower = (lane & partner_stride) == 0;
#pragma unroll slots_
            for (u32_t slot = 0; slot != slots_; ++slot) {
                scored_node_t const partner = shuffle_xor<warp_t>(entries_[slot], partner_stride);
                entries_[slot] = lower == vram_walk_nearer<order_>(entries_[slot], partner) ? entries_[slot] : partner;
            }
        }
        return displaced;
    }

    /** The fold-merge's result for a batch of which only the @p admitted lanes can enter: each
     *  takes its rank, ranks at and past it move up one, and the last rank drops. Raw entries never
     *  tie, since the IDs of one walk are distinct, so the strict rank is exact; every slot index
     *  stays compile-time, and both guards are warp-uniform. */
    __device__ __forceinline__ void insert_each(scored_node_t staged, typename warp_t::mask_t admitted,
                                                u32_t lane) noexcept {
        while (admitted) {
            scored_node_t const value = shuffle_from<warp_t>(staged, warp_t::first(admitted));
            admitted &= admitted - 1;
            u32_t rank = 0;
#pragma unroll slots_
            for (u32_t slot = 0; slot != slots_; ++slot)
                rank += warp_t::count(warp_t::ballot(vram_walk_nearer<order_>(entries_[slot], value)));
            if (rank == capacity_k) continue; // An earlier entry of this batch already pushed the worst below it.
            // Highest slot first, so each slot's old last lane moves up before that slot
            // is rewritten.
#pragma unroll slots_
            for (u32_t step = 0; step != slots_; ++step) {
                u32_t const slot = slots_ - 1 - step;
                // Lower slots keep their ranks, and leaving skips their shuffles.
                if ((slot + 1) * width_k <= rank) break;
                scored_node_t const carried = slot ? shuffle_from<warp_t>(entries_[slot - 1], width_k - 1)
                                                   : scored_node_t::sentinel();
                scored_node_t const shifted = shuffle_up<warp_t>(entries_[slot], 1);
                u32_t const position = slot * width_k + lane;
                if (position == rank) entries_[slot] = value;
                else if (position > rank) entries_[slot] = lane ? shifted : carried;
            }
        }
    }

    /** The rank capacity. */
    __device__ __forceinline__ u32_t capacity() const noexcept { return capacity_k; }

    /** The nearest entry not yet expanded - the frontier's @c top() - or the sentinel. */
    __device__ __forceinline__ scored_node_t nearest_unexpanded() const noexcept {
#pragma unroll
        for (u32_t slot = 0; slot < slots_; ++slot) {
            typename warp_t::mask_t const mask = warp_t::ballot(!entries_[slot].expanded());
            if (mask) return shuffle_from<warp_t>(entries_[slot], warp_t::first(mask));
        }
        return scored_node_t::sentinel();
    }

    /** Lazily deletes @p entry from the frontier - the unrolled-compare spelling
     *  keeps every slot index compile-time. Duplicates cannot arise: the exact
     *  visited set admits every ID into the walk exactly once. */
    __device__ __forceinline__ void mark_expanded_at(scored_node_t entry) noexcept {
#pragma unroll slots_
        for (u32_t slot = 0; slot != slots_; ++slot)
            if (entries_[slot] == entry) entries_[slot].mark_expanded();
    }

    /** Marks @p node_id expanded wherever these candidates hold it, at whatever distance they rank
     *  it, as another query-head group's candidates rank the same node at their own. */
    __device__ __forceinline__ void mark_expanded_id(node_id_type_ node_id) noexcept {
#pragma unroll slots_
        for (u32_t slot = 0; slot != slots_; ++slot)
            if (entries_[slot].id() == node_id) entries_[slot].mark_expanded();
    }

    /** The search radius: ordering bits of the furthest kept entry. */
    __device__ __forceinline__ typename scored_node_t::key_t radius() const noexcept {
        return shuffle_from<warp_t>(entries_[slots_ - 1], width_k - 1).distance_bits();
    }

    /** True once every rank holds a real candidate - the radius becomes binding. */
    __device__ __forceinline__ bool full() const noexcept {
        return !(shuffle_from<warp_t>(entries_[slots_ - 1], width_k - 1) == scored_node_t::sentinel());
    }

    /** Kills every staged entry whose ID already resides in the candidates. The exact visited set
     *  stages every ID once until it saturates; past that, the walk and the arena frontier's final
     *  fold keep one copy of a re-scored ID. */
    __device__ __forceinline__ scored_node_t deduplicate(scored_node_t staged, u32_t lane) const noexcept {
        node_id_type_ const staged_id = staged.id();
        bool resident = false;
#pragma unroll width_k
        for (u32_t probe = 0; probe != width_k; ++probe) {
            node_id_type_ const probe_id = warp_t::shuffle(staged_id, probe);
            bool holds = false;
#pragma unroll slots_
            for (u32_t slot = 0; slot != slots_; ++slot)
                // An empty slot's all-ones ID matches only a sentinel probe, itself a sentinel.
                holds |= entries_[slot].id() == probe_id;
            if (warp_t::any(holds) && lane == probe) resident = true;
        }
        return resident ? scored_node_t::sentinel() : staged;
    }

    /** Entry at @p rank, valid on every lane. */
    __device__ __forceinline__ scored_node_t rank_entry(u32_t rank) const noexcept {
        scored_node_t result = scored_node_t::sentinel();
#pragma unroll slots_
        for (u32_t slot = 0; slot != slots_; ++slot)
            if (slot == rank / width_k) result = entries_[slot];
        return shuffle_from<warp_t>(result, rank % width_k);
    }
};

/** One warp's slice of the global traversal arena: an append-only span of scored
 *  entries spilled from the register head, consumed by refills on frontier drain.
 *  Sized ahead by the host and never grown; its frontier compacts it before it fills. */
template <a_vram_warp warp_type_, typename node_id_type_, typename distance_type_ = distance_t>
struct vram_tail_candidates {
    using warp_t = warp_type_;
    using scored_node_t = vram_scored_node<node_id_type_, distance_type_>;
    vram_scored_span<scored_node_t> entries_;
    u32_t size_ = 0;
    u32_t capacity_ = 0;

    /** Appends a lane-width, answering how many entries found no room, every lane alike. */
    __device__ __forceinline__ u32_t append(scored_node_t value, u32_t lane) noexcept {
        bool const live = !(value == scored_node_t::sentinel());
        typename warp_t::mask_t const live_mask = warp_t::ballot(live);
        u32_t const ordinal = warp_t::count(live_mask & warp_t::below(lane));
        if (live && size_ + ordinal < capacity_) entries_.store(size_ + ordinal, value);
        u32_t const grown = min_of(size_ + warp_t::count(live_mask), capacity_);
        u32_t const dropped = size_ + warp_t::count(live_mask) - grown;
        size_ = grown;
        warp_t::sync();
        return dropped;
    }
};

/** Admits entries ahead of the last live rank. Only the group's last slot can be partial. */
template <u32_t slots_, a_vram_warp warp_type_, typename node_id_type_, typename distance_type_, vram_order_t order_>
__device__ __forceinline__ void vram_admit_nearer(
    vram_sorted_candidates<slots_, warp_type_, node_id_type_, distance_type_, order_>& ranks,
    vram_scored_node<node_id_type_, distance_type_> staged, u32_t lane,
    u32_t capacity = slots_ * warp_type_::width_k) noexcept {
    using scored_node_t = vram_scored_node<node_id_type_, distance_type_>;
    constexpr u32_t few_k = 3;
    scored_node_t const worst = ranks.rank_entry(capacity - 1);
    bool const nearer = order_ == vram_order_t::attend_k ? vram_walk_nearer<order_>(staged, worst)
                                                         : staged.distance_bits() < worst.distance_bits();
    typename warp_type_::mask_t const admitted = warp_type_::ballot(nearer);
    if (!admitted) return;
    if (warp_type_::count(admitted) <= few_k) ranks.insert_each(staged, admitted, lane);
    else ranks.insert_batch(nearer ? staged : scored_node_t::sentinel(), lane);
    if ((slots_ - 1) * warp_type_::width_k + lane >= capacity) ranks.entries_[slots_ - 1] = scored_node_t::sentinel();
}

/** The register frontier: the fused results-and-frontier of a bounded walk, a thin verb layer over
 *  one set of register candidates. The CPU keeps its results buffer and frontier heap separate;
 *  registers fuse them - the expanded bit plays frontier deletion, the last rank plays the results
 *  radius - and this wrapper names the traversal verbs so one walk body serves this and the arena
 *  twin below. */
template <u32_t slots_, a_vram_warp warp_type_, typename node_id_type_, typename distance_type_ = distance_t,
          vram_order_t order_ = vram_order_t::walk_k>
struct vram_register_frontier {
    using warp_t = warp_type_;
    using scored_node_t = vram_scored_node<node_id_type_, distance_type_>;
    vram_sorted_candidates<slots_, warp_t, node_id_type_, distance_type_, order_> ranks_;

    __device__ __forceinline__ void clear(u32_t) noexcept { ranks_.clear(); }

    /** A walk over full ranks ends at their radius, so a further walk needs no budget renewed. */
    __device__ __forceinline__ void renew() noexcept {}

    /** Nothing to compact or drop: the ranks keep the nearest of every union by
     *  construction. */
    __device__ __forceinline__ u32_t compactions() const noexcept { return 0; }
    __device__ __forceinline__ u32_t dropped() const noexcept { return 0; }

    /** Whether the ranks already hold the ID @p staged_id names on this lane, every lane taking
     *  part. */
    __device__ __forceinline__ bool holds(node_id_type_ staged_id, u32_t lane) const noexcept {
        return ranks_.deduplicate(scored_node_t::make(0, staged_id), lane) == scored_node_t::sentinel();
    }

    /** The furthest kept rank, at or past whose distance nothing enters; the sentinel until every
     *  rank fills. */
    __device__ __forceinline__ scored_node_t worst() const noexcept {
        return shuffle_from<warp_t>(ranks_.entries_[slots_ - 1], warp_t::width_k - 1);
    }

    /** The nearest kept rank, expanded or not; the sentinel while the ranks are empty. */
    __device__ __forceinline__ scored_node_t nearest() const noexcept {
        return shuffle_from<warp_t>(ranks_.entries_[0], 0);
    }
    __device__ __forceinline__ void insert_batch(scored_node_t staged, u32_t lane) noexcept {
        vram_admit_nearer(ranks_, staged, lane);
    }

    /** The nearest undiscovered-from candidate, already flagged as expanded - or the
     *  sentinel when every rank is spent. */
    __device__ __forceinline__ scored_node_t pop_nearest(u32_t) noexcept {
        scored_node_t const nearest = ranks_.nearest_unexpanded();
        if (!(nearest == scored_node_t::sentinel())) ranks_.mark_expanded_at(nearest);
        return nearest;
    }

    /** After a sentinel pop: full ranks mean the walk is done, not just starved. */
    __device__ __forceinline__ bool exhausted() const noexcept { return ranks_.full(); }

    /** The classic radius test: full ranks and a candidate beyond the worst kept. */
    __device__ __forceinline__ bool beyond_radius(scored_node_t candidate) const noexcept {
        return ranks_.full() && candidate.distance_bits() > ranks_.radius();
    }

    /** Hands @p emit the nearest @p count entries ascending, at most the ranks, a warp-width
     *  per call, rank @b base+lane on each lane; ranks past the walk's are sentinels. The ranks
     *  are the container itself, so nothing is folded. */
    template <typename emit_type_>
    __device__ __forceinline__ void for_each_rank(u32_t count, u32_t lane, emit_type_&& emit) const noexcept {
        count = min_of(count, ranks_.capacity());
        // A rolled loop inlines `emit` once, and picking its slot at compile time keeps every
        // rung's candidates in registers, which indexing them by a runtime rank spills.
#pragma unroll 1
        for (u32_t base = 0; base < count; base += warp_t::width_k) {
            scored_node_t entry = scored_node_t::sentinel();
#pragma unroll slots_
            for (u32_t slot = 0; slot != slots_; ++slot)
                if (slot * warp_t::width_k == base) entry = ranks_.entries_[slot];
            emit(base + lane, entry);
        }
    }
};

/**
 *  @brief The register frontier of an attend walk on CUDA and HIP: one sorted list of memory keys
 *      per query-head group, over the walk's one visited set, so no head's region starves the
 *      others', as one frontier ranked by the best head's dot would.
 *
 *  Query head @b h belongs to group @b h mod @ref attend_head_groups_k. Each group keeps its
 *  share of the requested breadth, rounded up. Rotation keeps slot indices constant while the
 *  groups take turns expanding keys. One expansion marks the key in every group holding it.
 */
template <u32_t slots_, a_vram_warp warp_type_, typename node_id_type_, typename distance_type_ = distance_t>
struct vram_head_groups_frontier {
    using warp_t = warp_type_;
    using scored_node_t = vram_scored_node<node_id_type_, distance_type_>;
    using head_group_t = vram_sorted_candidates<slots_ / attend_head_groups_k, warp_t, node_id_type_, distance_type_,
                                                vram_order_t::attend_k>;
    inline static constexpr u32_t groups_k = attend_head_groups_k;
    static_assert(slots_ % groups_k == 0, "Every query-head group takes whole slots of the rung");
    head_group_t groups_[groups_k];

    /** The rescoring's dots of the latest batch, @b [heads,lanes], in the warp's scratch. */
    f32_t const* head_dots_ = nullptr; // device-boundary
    u32_t heads_count_ = 0;
    u32_t group_breadth_ = 0;

    /** The query-head group now in slot zero, which every rotation moves one step. */
    u32_t group_at_zero_ = 0;

    /** Points the groups at the dots the rescoring leaves for every batch of a walk over
     *  @p heads_count heads. */
    __device__ __forceinline__ void watch(f32_t const* head_dots, u32_t heads_count, u32_t expansion) noexcept {
        head_dots_ = head_dots, heads_count_ = heads_count;
        group_breadth_ = divide_round_up(expansion, groups_k);
    }

    /** Moves every group one step toward slot zero, the group in slot zero to the back. */
    __device__ __forceinline__ void rotate() noexcept {
        constexpr u32_t shifts_k = groups_k - 1;
        head_group_t const first = groups_[0];
#pragma unroll shifts_k
        for (u32_t group = 0; group != shifts_k; ++group) groups_[group] = groups_[group + 1];
        groups_[groups_k - 1] = first;
        group_at_zero_ = (group_at_zero_ + 1) % groups_k;
    }

    __device__ __forceinline__ void clear(u32_t) noexcept {
#pragma unroll groups_k
        for (u32_t group = 0; group != groups_k; ++group) groups_[group].clear();
        group_at_zero_ = 0;
    }

    /** A walk over full groups ends at their radii, so a further walk needs no budget renewed. */
    __device__ __forceinline__ void renew() noexcept {}
    __device__ __forceinline__ u32_t compactions() const noexcept { return 0; }
    __device__ __forceinline__ u32_t dropped() const noexcept { return 0; }

    /** Whether any group holds the ID @p staged_id names on this lane, every lane taking part, in
     *  one probe sweep over every slot as one ranking's. */
    __device__ __forceinline__ bool holds(node_id_type_ staged_id, u32_t lane) const noexcept {
        bool resident = false;
#pragma unroll warp_t::width_k
        for (u32_t probe = 0; probe != warp_t::width_k; ++probe) {
            node_id_type_ const probe_id = warp_t::shuffle(staged_id, probe);
            bool held = false;
#pragma unroll groups_k
            for (u32_t group = 0; group != groups_k; ++group)
#pragma unroll slots_ / groups_k
                for (u32_t slot = 0; slot != slots_ / groups_k; ++slot)
                    held |= groups_[group].entries_[slot].id() == probe_id;
            if (warp_t::any(held) && lane == probe) resident = true;
        }
        return resident;
    }

    /** The best dot of the key in @p lane among the heads of the group in slot zero, the heads
     *  @c group_at_zero_, @c group_at_zero_ + groups and on. */
    __device__ __forceinline__ f32_t best_dot_(u32_t lane) const noexcept {
        f32_t best = head_dots_[group_at_zero_ * warp_t::width_k + lane];
        for (u32_t member = group_at_zero_ + groups_k; member < heads_count_; member += groups_k)
            best = std::fmax(best, head_dots_[member * warp_t::width_k + lane]);
        return best;
    }

    /** Ranks every staged key into each group at one less the best dot among its heads; idle
     *  lanes stage the sentinel. */
    __device__ __forceinline__ void insert_batch(scored_node_t staged, u32_t lane) noexcept {
        bool const live = !(staged == scored_node_t::sentinel());
        // Rolled: each step works on the group in slot zero and rotates, so one copy of the
        // group code serves every group.
#pragma unroll 1
        for (u32_t step = 0; step != groups_k; ++step) {
            if (group_at_zero_ < heads_count_) {
                f32_t const dot = live ? best_dot_(lane) : 0;
                vram_admit_nearer(groups_[0], live ? scored_node_t::make(1 - dot, staged.id()) : staged, lane,
                                  group_breadth_);
            }
            rotate();
        }
    }

    /** The next group's nearest unexpanded key inside that group's radius, marked expanded in
     *  every group - or the sentinel once every group is spent or closed. */
    __device__ __forceinline__ scored_node_t pop_nearest(u32_t) noexcept {
        // Rolled, as in insert_batch: one copy of the group code, every group reached by rotation.
#pragma unroll 1
        for (u32_t step = 0; step != groups_k; ++step) {
            scored_node_t const open = group_at_zero_ < heads_count_ ? groups_[0].nearest_unexpanded()
                                                                     : scored_node_t::sentinel();
            rotate();
            if (open == scored_node_t::sentinel()) continue;
#pragma unroll groups_k
            for (u32_t group = 0; group != groups_k; ++group) groups_[group].mark_expanded_id(open.id());
            return open;
        }
        return scored_node_t::sentinel();
    }

    /** After a sentinel pop: every live group full means the walk is done, not just starved. */
    __device__ __forceinline__ bool exhausted() const noexcept {
        bool full = true;
#pragma unroll groups_k
        for (u32_t group = 0; group != groups_k; ++group)
            full &= (group_at_zero_ + group) % groups_k >= heads_count_ ||
                    !(groups_[group].rank_entry(group_breadth_ - 1) == scored_node_t::sentinel());
        return full;
    }

    /** Every group drops ranks beyond its breadth at insertion. */
    __device__ __forceinline__ bool beyond_radius(scored_node_t) const noexcept { return false; }

    /** Whether a group past zero holds @p entry 's key, on any lane, nearer, or as near in a group
     *  of a lower index; group zero is group @c group_at_zero_. */
    __device__ __forceinline__ bool copied_nearer_(scored_node_t entry) const noexcept {
        constexpr u32_t group_slots_k = slots_ / groups_k, other_groups_k = groups_k - 1;
        bool nearer = false;
        // Rolled over source lanes: unrolled, every group's probes would inline once per lane.
#pragma unroll 1
        for (u32_t source = 0; source != warp_t::width_k; ++source)
#pragma unroll other_groups_k
            for (u32_t other = 0; other != other_groups_k; ++other) {
                bool const earlier = (group_at_zero_ + other + 1) % groups_k < group_at_zero_;
#pragma unroll group_slots_k
                for (u32_t slot = 0; slot != group_slots_k; ++slot) {
                    scored_node_t const copy = shuffle_from<warp_t>(groups_[other + 1].entries_[slot], source);
                    nearer |= copy.id() == entry.id() && (copy.distance_bits() < entry.distance_bits() ||
                                                          (earlier && copy.distance_bits() == entry.distance_bits()));
                }
            }
        return nearer;
    }

    /** Hands @p emit the first @p count keys of the query-head groups, nearest first, each key once
     *  at its nearest group's distance: a copy that another group holds nearer, or as near in a
     *  group of a lower index, drops. */
    template <typename emit_type_>
    __device__ __forceinline__ void for_each_rank(u32_t count, u32_t lane, emit_type_&& emit) noexcept {
        using round_t = vram_sorted_candidates<2, warp_t, node_id_type_, distance_type_>;
        constexpr u32_t group_slots_k = slots_ / groups_k;
        count = min_of(count, slots_ * warp_t::width_k);
        // Rolled, as in insert_batch: one copy of the group code, every group reached by rotation.
#pragma unroll 1
        for (u32_t step = 0; step != groups_k; ++step) {
#pragma unroll group_slots_k
            for (u32_t slot = 0; slot != group_slots_k; ++slot) {
                scored_node_t& entry = groups_[0].entries_[slot];
                if (copied_nearer_(entry)) entry = scored_node_t::sentinel();
                else if (!(entry == scored_node_t::sentinel())) entry = entry.walk_rank();
            }
            rotate();
        }
        scored_node_t last = scored_node_t::sentinel();
        for (u32_t base = 0; base < count; base += round_t::capacity_k) {
            // A short round means the groups hold nothing more.
            if (base != 0 && last == scored_node_t::sentinel()) return;
            round_t round;
            round.clear();
            // Rolled, as in insert_batch.
#pragma unroll 1
            for (u32_t step = 0; step != groups_k; ++step) {
#pragma unroll group_slots_k
                for (u32_t slot = 0; slot != group_slots_k; ++slot) {
                    scored_node_t const entry = groups_[0].entries_[slot];
                    round.insert_batch(base == 0 || last < entry ? entry : scored_node_t::sentinel(), lane);
                }
                rotate();
            }
            // One call site keeps `emit` inlined once.
#pragma unroll 1
            for (u32_t half = 0; half != 2; ++half)
                emit(base + half * warp_t::width_k + lane, half ? round.entries_[1] : round.entries_[0]);
            last = round.rank_entry(round_t::capacity_k - 1);
        }
    }
};

/** The arena frontier: the de-capped twin - a register head (the exact nearest two lane-widths,
 *  absorbing every per-hop merge at constant cost) plus an arena tail taking the
 *  head's spill. The frontier refills from the tail when the head's unexpanded
 *  entries drain, so expansion follows discovery order past the head's width, and
 *  the walk retires after @c expansion_target_ expansions instead of on a radius test - the
 *  expansion budget IS the ef semantic and the horizon. */
template <a_vram_warp warp_type_, typename scan_type_, typename node_id_type_, typename distance_type_ = distance_t,
          vram_order_t order_ = vram_order_t::walk_k>
struct vram_arena_frontier {
    using warp_t = warp_type_;
    using scan_t = scan_type_;
    using scored_node_t = vram_scored_node<node_id_type_, distance_type_>;
    vram_sorted_candidates<2, warp_t, node_id_type_, distance_type_, order_> head_;
    vram_tail_candidates<warp_t, node_id_type_, distance_type_> tail_;
    u32_t expansion_target_ = 0;
    u32_t expansions_ = 0;

    /** Times a full tail kept only what can still rank among the expansion target. */
    u32_t compactions_ = 0;

    /** Entries tied at that radius a compacted tail still could not fit. */
    u32_t dropped_ = 0;

    __device__ __forceinline__ void clear(u32_t) noexcept {
        head_.clear();
        tail_.size_ = 0;
        expansions_ = 0;
    }

    /** Grants a further walk over what this frontier holds its own expansion budget. */
    __device__ __forceinline__ void renew() noexcept { expansions_ = 0; }

    __device__ __forceinline__ u32_t compactions() const noexcept { return compactions_; }
    __device__ __forceinline__ u32_t dropped() const noexcept { return dropped_; }

    /** Whether the head already holds the ID @p staged_id names on this lane, every lane taking
     *  part. */
    __device__ __forceinline__ bool holds(node_id_type_ staged_id, u32_t lane) const noexcept {
        return head_.deduplicate(scored_node_t::make(0, staged_id), lane) == scored_node_t::sentinel();
    }
    __device__ __forceinline__ void insert_batch(scored_node_t staged, u32_t lane) noexcept {
        scored_node_t const worst = head_.rank_entry(head_.capacity_k - 1);
        bool const nearer = order_ == vram_order_t::attend_k ? vram_walk_nearer<order_>(staged, worst)
                                                             : staged.distance_bits() < worst.distance_bits();
        scored_node_t const spilled = !(worst == scored_node_t::sentinel()) && !warp_t::ballot(nearer)
                                          ? staged
                                          : head_.insert_batch_spilling(staged, lane);
        spill(spilled, lane);
    }

    /** Appends a lane-width to the tail; a full tail first keeps what can still rank among the
     *  walk's expansion target - every result and every entry its remaining expansions can take -
     *  counted, as are the entries it still cannot fit. */
    __device__ __forceinline__ void spill(scored_node_t value, u32_t lane) noexcept {
        bool const full = tail_.size_ + warp_t::width_k > tail_.capacity_;
        if (full) keep_nearest(expansion_target_, lane);
        compactions_ += full;
        dropped_ += tail_.append(value, lane);
    }
    __device__ __forceinline__ scored_node_t pop_nearest(u32_t lane) noexcept {
        // A consumed expansion budget IS the frontier's edge: reporting starvation here
        // routes the walk into its drained-frontier exit, where exhausted() seals it.
        if (exhausted()) return scored_node_t::sentinel();
        scored_node_t nearest = head_.nearest_unexpanded();
        if (nearest == scored_node_t::sentinel()) {
            refill(lane);
            nearest = head_.nearest_unexpanded();
        }
        if (!(nearest == scored_node_t::sentinel())) {
            head_.mark_expanded_at(nearest);
            ++expansions_;
        }
        return nearest;
    }
    __device__ __forceinline__ bool exhausted() const noexcept { return expansions_ >= expansion_target_; }
    __device__ __forceinline__ bool beyond_radius(scored_node_t) const noexcept { return false; }

    /** The tail keeps every entry the walk scores, so no rank bounds what enters. */
    __device__ __forceinline__ scored_node_t worst() const noexcept { return scored_node_t::sentinel(); }

    /** The head's nearest entry, expanded or not; a refill spills it to the tail, so past one it is
     *  the nearest of the head's generation only. */
    __device__ __forceinline__ scored_node_t nearest() const noexcept {
        return shuffle_from<warp_t>(head_.entries_[0], 0);
    }

    /** Promotes the nearest unexpanded tail entries into the head. Every tail entry is farther
     *  than everything head-resident - that is the spill invariant - so a merge could never admit
     *  them: instead the drained head, all expanded by now, spills wholesale to the tail for the
     *  final compaction, and the champions take it over as the fresh frontier. Lane champions are
     *  not the global top lane-width, but refills recur on every drain, so promotion order only
     *  affects scheduling, never membership. */
    __device__ __forceinline__ void refill(u32_t lane) noexcept {
        scored_node_t best = scored_node_t::sentinel();
        u32_t best_index = 0;
        for (u32_t index = lane; index < tail_.size_; index += warp_t::width_k) {
            scored_node_t const entry = tail_.entries_.load(index);
            if (!entry.expanded() && entry < best) best = entry, best_index = index;
        }
        warp_t::sync();
        if (!warp_t::ballot(!(best == scored_node_t::sentinel()))) return;
        // Promotion tombstones the source slot, so every ID lives in exactly one place:
        // promoted IDs exist only in the head until the head itself re-spills them - once.
        // Each lane's best comes from its own stride residues, so the stores never clash.
        if (!(best == scored_node_t::sentinel())) tail_.entries_.store(best_index, scored_node_t::sentinel());
        spill(head_.entries_[0], lane);
        spill(head_.entries_[1], lane);
        head_.clear();
        head_.insert_batch(best, lane);
    }

    /** Drops the tail entries that cannot rank among the nearest @p count of head and tail: a radix
     *  select finds the count-th smallest distance key, eight bits a pass from the top, four passes
     *  over a 32-bit key and, for a 64-bit one, a fifth over the next eight bits of the entries
     *  tied at that 32-bit prefix. Every tail entry at or below the selected prefix stays, ties
     *  included, so the rounds still order them by full key. Each lane tallies the digits whose low
     *  bits are its own index, by ballots, so the histogram never leaves registers. */
    __device__ __forceinline__ void keep_nearest(u32_t count, u32_t lane) noexcept {
        using key_t = typename scored_node_t::key_t;
        constexpr u32_t lane_bits_k = warp_t::width_k == 64 ? 6 : 5;
        constexpr u32_t high_bits_k = 8 - lane_bits_k;
        constexpr u32_t bins_k = 1u << high_bits_k;
        constexpr u32_t key_bits_k = 8 * sizeof(key_t);
        constexpr u32_t passes_k = sizeof(key_t) == sizeof(u32_t) ? 4 : 5;
        key_t prefix = 0, prefix_mask = 0;
        u32_t rank = count;
        for (u32_t pass = 0; pass != passes_k; ++pass) {
            u32_t const shift = key_bits_k - 8 * (pass + 1);
            u32_t bins[bins_k] = {};
            // The head's two slots tally as the first two batches,
            // then the tail a warp-width at a time.
            for (u32_t base = 0; base < 2 * warp_t::width_k + tail_.size_; base += warp_t::width_k) {
                u32_t const index = base + lane - 2 * warp_t::width_k;
                scored_node_t const entry = base == 0                 ? head_.entries_[0]
                                            : base == warp_t::width_k ? head_.entries_[1]
                                            : index < tail_.size_     ? tail_.entries_.load(index)
                                                                      : scored_node_t::sentinel();
                key_t const key = entry.distance_bits();
                u32_t const digit = static_cast<u32_t>(key >> shift) & 0xFFu;
                typename warp_t::mask_t own = warp_t::ballot(!(entry == scored_node_t::sentinel()) &&
                                                             (key & prefix_mask) == prefix);
#pragma unroll lane_bits_k
                for (u32_t bit = 0; bit != lane_bits_k; ++bit) {
                    typename warp_t::mask_t const set = warp_t::ballot((digit >> bit) & 1u);
                    own &= (lane >> bit) & 1u ? set : ~set;
                }
                typename warp_t::mask_t high[high_bits_k];
#pragma unroll high_bits_k
                for (u32_t bit = 0; bit != high_bits_k; ++bit)
                    high[bit] = warp_t::ballot((digit >> (lane_bits_k + bit)) & 1u);
#pragma unroll bins_k
                for (u32_t bin = 0; bin != bins_k; ++bin) {
                    typename warp_t::mask_t matching = own;
#pragma unroll high_bits_k
                    for (u32_t bit = 0; bit != high_bits_k; ++bit)
                        matching &= (bin >> bit) & 1u ? high[bit] : ~high[bit];
                    bins[bin] += warp_t::count(matching);
                }
            }

            // Digits ascend bin-major, lane-minor;
            // the warp-uniform guard keeps every vote full-mask.
            u32_t below = 0;
            bool found = false;
#pragma unroll bins_k
            for (u32_t bin = 0; bin != bins_k; ++bin) {
                u32_t const inclusive = scan_t::warp_inclusive_sum(bins[bin], lane);
                u32_t const total = warp_t::shuffle(inclusive, warp_t::width_k - 1);
                if (!found && below + total >= rank) {
                    u32_t const owner = warp_t::first(warp_t::ballot(below + inclusive >= rank));
                    below += warp_t::shuffle(inclusive - bins[bin], owner);
                    prefix |= key_t((bin << lane_bits_k) | owner) << shift;
                    found = true;
                }
                if (!found) below += total;
            }
            if (!found) return; // The walk saw fewer than count entries, so every one ranks.
            prefix_mask |= key_t(0xFFu) << shift;
            rank -= below;
        }

        // In place: a kept entry moves to its own slot or an earlier one,
        // after the ballot over its batch's loads.
        u32_t kept = 0;
        for (u32_t base = 0; base < tail_.size_; base += warp_t::width_k) {
            u32_t const index = base + lane;
            scored_node_t const entry = index < tail_.size_ ? tail_.entries_.load(index) : scored_node_t::sentinel();
            bool const keep = !(entry == scored_node_t::sentinel()) && (entry.distance_bits() & prefix_mask) <= prefix;
            typename warp_t::mask_t const keeping = warp_t::ballot(keep);
            if (keep) tail_.entries_.store(kept + warp_t::count(keeping & warp_t::below(lane)), entry);
            kept += warp_t::count(keeping);
        }
        tail_.size_ = kept;
        warp_t::sync();
    }

    /** Hands @p emit the nearest @p count entries of everything the walk has seen - the last head
     *  generation plus every tail entry - ascending, a warp-width per call, rank @b base+lane on
     *  each lane, at most the tail's capacity and the head's; ranks past what the walk saw are
     *  sentinels. Each round folds every entry ranked after the previous round's last into a fresh
     *  two-slot candidates; past one round the tail first keeps only the entries that can rank, so
     *  the rounds scale with @p count, not the walk.
     *  Promotion tombstones its tail slot, but an ID re-scored past a visited-set saturation can
     *  sit in the tail twice, so each round keeps one copy against itself and the round before.
     *  Call once, after the walk. */
    template <typename emit_type_>
    __device__ __forceinline__ void for_each_rank(u32_t count, u32_t lane, emit_type_&& emit) noexcept {
        using round_t = vram_sorted_candidates<2, warp_t, node_id_type_, distance_type_, order_>;
        count = min_of(count, tail_.capacity_ + round_t::capacity_k);
        if (count > round_t::capacity_k) keep_nearest(count, lane);
        scored_node_t last = scored_node_t::sentinel();
        round_t previous;
        previous.clear();
        for (u32_t base = 0; base < count; base += round_t::capacity_k) {
            round_t round;
            round.clear();
            auto const fold = [&](scored_node_t entry) noexcept {
                entry = base == 0 || vram_walk_nearer<order_>(last, entry) ? entry : scored_node_t::sentinel();
                round.insert_batch(round.deduplicate(previous.deduplicate(entry, lane), lane), lane);
            };
            // A short round means the walk saw nothing more: every later rank is a sentinel.
            if (base == 0 || !(last == scored_node_t::sentinel())) {
                fold(head_.entries_[0]);
                fold(head_.entries_[1]);
                for (u32_t tail_base = 0; tail_base < tail_.size_; tail_base += warp_t::width_k) {
                    u32_t const index = tail_base + lane;
                    fold(index < tail_.size_ ? tail_.entries_.load(index) : scored_node_t::sentinel());
                }
            }
            // One call site keeps `emit` inlined once.
#pragma unroll 1
            for (u32_t half = 0; half != 2; ++half)
                emit(base + half * warp_t::width_k + lane, half ? round.entries_[1] : round.entries_[0]);
            last = round.rank_entry(round_t::capacity_k - 1);
            previous = round;
        }
    }
};

/**
 *  @brief Exact visited set over a warp-private arena span: all-ones empty sentinel, multiplicative
 *      hash, linear probing - the CPU growing hash set's discipline, with the capacity sized ahead
 *      by the host so it never grows.
 *
 *  The @b only kind of membership structure this codebase allows: lossy variants are banned
 *  outright, their false negatives silently invert the recall-vs-expansion curve.
 *
 *  Lanes holding the same ID in one call collapse to their lowest lane via value matching, so a
 *  batch can never stage intra-batch duplicates; the compare-exchange only arbitrates two distinct
 *  IDs claiming one empty slot - scratch bookkeeping, not part of the graph's all-RMW protocol. A
 *  saturated set - the probe budget exhausted on a full neighborhood - reports the ID fresh, so it
 *  re-scores rather than starving the walk, counts every such claim as the receipt the telemetry
 *  reports, and leaves the walk to skip IDs its frontier already holds.
 */
template <a_vram_warp warp_type_, typename node_id_type_>
struct vram_visited_set {
    using warp_t = warp_type_;

    /** Packed @b {epoch,ID} slots: an entry is live only when its epoch matches this walk's, so
     *  "resetting" is bumping one register - the host zeroes the arena once per launch batch, and
     *  epoch zero marks never-used. 16-byte aligned, since a probe loads the aligned pair of slots
     *  it claims at once. A @c u64_t ID takes a slot of two words, the epoch and then the ID, and
     *  a probe loads that one slot. */
    u64_t* slots_;

    /** One field holds the whole shape: the slot count is a power of two by
     *  construction in @c arena_shape_for, so the probe mask derives as
     *  @b 0xFFFFFFFF>>hash_shift_ and no capacity is stored. */
    u32_t hash_shift_;
    u32_t epoch_;

    /** Claims that ran out of probes and re-scored; warp-uniform, so lane zero reports it. */
    u32_t saturations_ = 0;

    /** Probe rounds before a claim counts as saturated: log2 of the slots, the expected longest
     *  probe of linear probing at the half load the host sizes the set for; a round reads an
     *  aligned pair of slots, so a claim scans up to twice as many. */
    __device__ __forceinline__ u32_t probe_budget() const noexcept { return 32 - hash_shift_; }

    /** Marks @p node_id visited; @c true when it was fresh. A lane with nothing to claim passes the
     *  sentinel, which no walk visits. */
    __device__ __forceinline__ bool test_and_set(node_id_type_ node_id, u32_t lane) noexcept {
        constexpr node_id_type_ unknown_k = (std::numeric_limits<node_id_type_>::max)();
        bool const active = node_id != unknown_k;
        // Warp-uniform: an idle call skips the matching votes, a ballot per distinct value on HIP.
        if (!warp_t::any(active)) return false;
        typename warp_t::mask_t const peers = warp_t::match_any(active ? node_id : unknown_k ^ lane);
        bool fresh = active && (peers & warp_t::below(lane)) == 0;
        bool probing = fresh;
        u32_t const mask = 0xFFFFFFFFu >> hash_shift_;
        // The slice is warp-private, so the only contention is two lanes of THIS warp
        // claiming one empty slot in the same round - arbitrated in registers, no
        // atomics: the lowest rival lane stores, the warp barrier publishes the store,
        // and losers re-read the slot, see a foreign epoch-current ID, and probe on.
        if constexpr (std::is_same_v<node_id_type_, u64_t>) {
            u32_t slot = static_cast<u32_t>((node_id * golden_ratio_u64_k) >> 32) >> hash_shift_;
            ulonglong2* const pairs = reinterpret_cast<ulonglong2*>(slots_);
            for (u32_t round = 0, budget = probe_budget(); warp_t::any(probing) && round != budget; ++round) {
                // One 16-byte load covers the probed slot, its epoch word and its ID word.
                ulonglong2 const pair = probing ? pairs[slot] : ulonglong2 {};
                bool claiming = false;
                if (probing) {
                    if (pair.x != epoch_) claiming = true;
                    else if (pair.y == node_id) fresh = probing = false;
                    else slot = (slot + 1) & mask;
                }
                typename warp_t::mask_t const rivals = warp_t::match_any(claiming ? slot : 0xFFFFFFFFu ^ lane);
                if (claiming && (rivals & warp_t::below(lane)) == 0)
                    pairs[slot] = make_ulonglong2(epoch_, node_id), probing = false;
                warp_t::sync();
            }
        }
        else {
            u64_t const claim = (static_cast<u64_t>(epoch_) << 32) | node_id;
            u32_t slot = (node_id * golden_ratio_u32_k) >> hash_shift_;
            ulonglong2 const* const pairs = reinterpret_cast<ulonglong2 const*>(slots_);
            for (u32_t round = 0, budget = probe_budget(); warp_t::any(probing) && round != budget; ++round) {
                // One 16-byte load covers the probed slot's aligned pair, so an even-slot collision
                // resolves this round.
                ulonglong2 const pair = probing ? pairs[slot >> 1] : ulonglong2 {};
                u64_t const observed = slot & 1 ? pair.y : pair.x;
                bool claiming = false;
                if (probing) {
                    // Visited this walk, or a stale or never-used slot to claim, then the same for
                    // the pair's odd slot.
                    if (observed == claim) fresh = probing = false;
                    else if ((observed >> 32) != epoch_) claiming = true;
                    else if (slot & 1) slot = (slot + 1) & mask;
                    else if (pair.y == claim) fresh = probing = false;
                    else if ((pair.y >> 32) != epoch_) slot |= 1, claiming = true;
                    else slot = (slot + 2) & mask;
                }
                typename warp_t::mask_t const rivals = warp_t::match_any(claiming ? slot : 0xFFFFFFFFu ^ lane);
                if (claiming && (rivals & warp_t::below(lane)) == 0) slots_[slot] = claim, probing = false;
                warp_t::sync();
            }
        }
        // Saturation: the ID re-scores as fresh, counted; the frontier keeps one copy of it.
        saturations_ += warp_t::count(warp_t::ballot(probing));
        warp_t::sync();
        return fresh;
    }
};

/**
 *  @brief Typed view over one node's neighbors - the only legal way to touch slots that
 *      concurrent warps may be reading, over the warp policy's device-scope atomics.
 *
 *  Slot 0 is the combined lock and first-neighbor word: the all-ones sentinel while unpublished
 *  or locked, the node's own ID when published empty, otherwise the first neighbor. Acquisition
 *  is one exchange that never waits - spinning against a descheduled owner warp would livelock -
 *  so a held row is revisited after other work, and an unlinked neighbor is the telemetered cost.
 */
template <a_vram_warp warp_type_, typename node_id_type_>
struct vram_neighbors_ref {
    using warp_t = warp_type_;
    node_id_type_* row_; // Non-const even for readers: device atomic references cannot bind const words pre-P3323.
    u32_t capacity_;

    __device__ __forceinline__ u32_t capacity() const noexcept { return capacity_; }

    /** Acquire read of slot @p index, pairing with the lock holder's release fence so an ID read
     *  here comes with its node's payload; slot 0 belongs to @c peek_first. */
    __device__ __forceinline__ node_id_type_ load_slot(u32_t index) const noexcept {
        return warp_t::load_acquire(row_[index]);
    }

    /** Relaxed atomic write of slot @p index - only for the unpublished owner or the current lock
     *  holder. */
    __device__ __forceinline__ void store_slot(u32_t index, node_id_type_ value) const noexcept {
        warp_t::store_relaxed(row_[index], value);
    }

    /** Acquire-load of the lock word: the sentinel means unpublished or locked, any other value is
     *  the first neighbor ID with the last unlocker's writes visible. */
    __device__ __forceinline__ node_id_type_ peek_first() const noexcept { return warp_t::load_acquire(row_[0]); }

    /** One acquisition attempt: exchanges the sentinel in with acquire order; an exchange that
     *  receives the sentinel back did @b not acquire. @return The displaced first-neighbor value,
     *  or the sentinel. */
    __device__ __forceinline__ node_id_type_ lock_if_free() const noexcept {
        return warp_t::exchange_acquire(row_[0], (std::numeric_limits<node_id_type_>::max)());
    }

    /** Release-stores @p first_value into slot 0 - unlocking and simultaneously (re)publishing the
     *  edited neighbors to every future acquiring reader. */
    __device__ __forceinline__ void unlock(node_id_type_ first_value) const noexcept {
        warp_t::store_release(row_[0], first_value);
    }
};

/** Which traversals a telemetry flush folds: seeding ones count their scores as sketched, and
 *  inserting ones also own the lock and reselection counters. */
enum class vram_traversal_t : u8_t { searching_k, seeding_k, inserting_k };

/** Per-warp register telemetry, folded into the device counters once per node; 32-bit in registers,
 *  since every counter is bounded by hops times connectivity, widened at the flush. */
struct vram_telemetry_t {
    u32_t hops = 0, scored = 0, lock_attempts = 0, lock_skips = 0, reselections = 0, restarts = 0, locked_drops = 0;
    u32_t local_scored = 0, remote_scored = 0;
    u32_t tail_compactions = 0, tail_dropped = 0, visited_saturations = 0;
    u32_t changed_nodes = 0;

    /** Folds the live counters into the device block; the search instantiation skips the lock and
     *  reselection atomics it never touches. */
    template <a_vram_warp warp_type_, vram_traversal_t traversal_>
    __device__ __forceinline__ void flush(vram_telemetry_block_t* counters, u32_t lane) noexcept {
        if (lane != 0) return;
        // Tallies alone: the drain after the launch publishes them, so every add is relaxed.
        auto const add = [](u64_t& counter, u32_t value) noexcept {
            warp_type_::fetch_add_relaxed(counter, static_cast<u64_t>(value));
        };
        add(counters->hops, hops);
        add(traversal_ == vram_traversal_t::seeding_k ? counters->sketched : counters->scored, scored);
        add(counters->restarts, restarts);
        add(counters->locked_drops, locked_drops);
        if (changed_nodes) add(counters->changed_nodes, changed_nodes);
        if (local_scored | remote_scored) {
            add(counters->local_scored, local_scored);
            add(counters->remote_scored, remote_scored);
        }
        if (tail_compactions | tail_dropped | visited_saturations) {
            add(counters->tail_compactions, tail_compactions);
            add(counters->tail_dropped, tail_dropped);
            add(counters->visited_saturations, visited_saturations);
        }
        if constexpr (traversal_ == vram_traversal_t::searching_k) return;
        add(counters->lock_attempts, lock_attempts);
        add(counters->lock_skips, lock_skips);
        add(counters->reselections, reselections);
    }
};

/** What a walk asks of its frontier, the register ladder's or the arena's: start and renew a walk,
 *  take a scored batch, return the nearest unexpanded entry, tell a staged ID it already holds,
 *  and count what its tail compacted and dropped. */
template <typename frontier_>
concept a_vram_frontier = requires(frontier_& frontier, frontier_ const& held, typename frontier_::scored_node_t entry,
                                   u32_t lane) {
    frontier.clear(lane);
    frontier.renew();
    frontier.insert_batch(entry, lane);
    { frontier.pop_nearest(lane) } -> std::same_as<typename frontier_::scored_node_t>;
    { held.holds(entry.id(), lane) } -> std::same_as<bool>;
    { held.exhausted() } -> std::same_as<bool>;
    { held.beyond_radius(entry) } -> std::same_as<bool>;
    { held.compactions() } -> std::same_as<u32_t>;
    { held.dropped() } -> std::same_as<u32_t>;
};

/** A frontier ranking every scored batch by each query's own dots, which it watches where the
 *  walk's rescoring leaves them. */
template <typename frontier_>
concept a_vram_watching_frontier = a_vram_frontier<frontier_> &&
                                   requires(frontier_& frontier, f32_t const* dots, u32_t count, u32_t expansion) {
                                       frontier.watch(dots, count, expansion);
                                   };

/** One walking warp's state: the candidates, the random stream, the running telemetry, and the
 *  shared scratch past its walk span, where a rescoring hands its fold what the fold keeps. */
template <a_vram_frontier frontier_>
struct vram_warp_context {
    frontier_ frontier;
    splitmix64_t random_generator;
    vram_telemetry_t telemetry;
    byte_t* scratch = nullptr;

    /** Nodes each round expands, from @ref walk_width; one, the plain greedy walk, for inserts and
     *  refines. */
    u32_t walk_width = 1;
};

/**
 *  @brief Expands @p first, whose lock word @p first_value the walk already read, with up to
 *      @p width - 1 further candidates inside the radius, as one round.
 *
 *  Every row's slots load in one window, the rows claim in pop order, and every @p round_rows of
 *  fresh IDs, a warp's width or more, reach @p score through the @p staged buffer, which holds
 *  @p round_rows and a warp's width more, and whose @p pending entries past them stay staged across
 *  rounds.
 *
 *  Lane @b r reads row @b r 's lock word once and the warp shuffles it, so no two lanes branch on
 *  racing reads; a locked further row is held when the walk holds none, else counted dropped.
 *  The rows' slot loads fit @c vram_max_gathers_in_flight_k per lane, which bounds the round, and a
 *  row wider than that window loads in several.
 *
 *  @return @c sated_k when a scored batch sated the fold.
 */
template <a_vram_warp warp_type_, typename node_id_type_, a_vram_frontier frontier_, typename storage_,
          typename score_type_>
__device__ __forceinline__ walk_demand_t vram_expand_round( //
    frontier_& frontier, vram_visited_set<warp_type_, node_id_type_>& visited, vram_telemetry_t& telemetry,
    storage_ const& storage, typename frontier_::scored_node_t first, node_id_type_ first_value, u32_t width,
    node_id_type_ first_invisible_id, typename frontier_::scored_node_t& held, u32_t& held_at_hop,
    node_id_type_* staged, u32_t& pending, u32_t round_rows, u32_t lane, score_type_&& score) noexcept {

    using warp_t = warp_type_;
    using scored_node_t = typename frontier_::scored_node_t;
    using row_t = vram_neighbors_ref<warp_t, node_id_type_>;
    constexpr node_id_type_ unknown_k = (std::numeric_limits<node_id_type_>::max)();
    constexpr u32_t window_k = vram_max_gathers_in_flight_k;
    u32_t const connectivity = storage.connectivity;

    // Lane `r` keeps the round's row `r`; the radius only tightens, so a popped row past it ends
    // the round.
    u32_t const rows_cap = max_of(1u, min_of(width, window_k / divide_round_up(connectivity, warp_t::width_k)));
    scored_node_t row_entry = lane == 0 ? first : scored_node_t::sentinel();
    u32_t rows = 1;
    while (rows < rows_cap) {
        scored_node_t const next = frontier.pop_nearest(lane);
        if (next == scored_node_t::sentinel() || frontier.beyond_radius(next)) break;
        if (lane == rows) row_entry = next;
        ++telemetry.hops, ++rows;
    }
    node_id_type_ const row_value = lane == 0 ? first_value
                                    : lane < rows
                                        ? row_t {storage.neighbors_for(row_entry.id()), connectivity}.peek_first()
                                        : unknown_k;
    // The lane barrier orders every lane's slot loads after the readers' acquires.
    warp_t::sync();
    typename warp_t::mask_t const locked = warp_t::ballot(lane < rows && row_value == unknown_k);
    if (locked) {
        bool const holding = held == scored_node_t::sentinel();
        if (holding) held = shuffle_from<warp_t>(row_entry, warp_t::first(locked)), held_at_hop = telemetry.hops;
        telemetry.locked_drops += warp_t::count(locked) - holding;
    }

    // Live rows after the first, walked lowest lane first; every bound and step is warp-uniform.
    typename warp_t::mask_t rows_left = warp_t::ballot(lane < rows && row_value != unknown_k) &
                                        ~typename warp_t::mask_t {1};
    u32_t row = 0, slot_base = 0;
    bool more = true;
    while (more) {
        node_id_type_ neighbor_ids[window_k];
        u32_t loads = 0;
#pragma unroll window_k
        for (u32_t load = 0; load != window_k; ++load) {
            if (!more) continue;
            node_id_type_ const owner = warp_t::shuffle(row_entry.id(), row);
            node_id_type_ const word = warp_t::shuffle(row_value, row);
            u32_t const slot = slot_base + lane;
            node_id_type_ const neighbor_id = slot == 0 ? word
                                              : slot < connectivity
                                                  ? row_t {storage.neighbors_for(owner), connectivity}.load_slot(slot)
                                                  : unknown_k;
            // A self-loop, the row published empty, links nowhere: the window holds the sentinel.
            neighbor_ids[load] = neighbor_id == owner ? unknown_k : neighbor_id;
            ++loads;
            slot_base += warp_t::width_k;
            if (slot_base < connectivity) continue;
            more = rows_left != 0;
            if (more) row = warp_t::first(rows_left), rows_left &= rows_left - 1;
            slot_base = 0;
        }
        // Rolled, so the claim and the scoring it may call inline once per walk, not once per load.
#pragma unroll 1
        for (u32_t load = 0; load != window_k; ++load) {
            if (load == loads) break;
            node_id_type_ const neighbor_id = neighbor_ids[load];
            // The bound never exceeds the ID space, so it rejects the sentinel too.
            bool const usable = neighbor_id < first_invisible_id;
            bool const claimed = visited.test_and_set(usable ? neighbor_id : unknown_k, lane);
            // Past a saturation a claim re-scores, so an ID the frontier or this staging already
            // holds stages no second copy; every lane takes part in the frontier's collective scan.
            bool repeated = visited.saturations_ && frontier.holds(neighbor_id, lane);
            for (u32_t index = 0; visited.saturations_ && index != pending; ++index)
                repeated |= staged[index] == neighbor_id;
            bool const fresh = claimed && !repeated;
            typename warp_t::mask_t const fresh_mask = warp_t::ballot(fresh);
            if (fresh) staged[pending + warp_t::count(fresh_mask & warp_t::below(lane))] = neighbor_id;
            warp_t::sync();
            pending += warp_t::count(fresh_mask);
            if (pending < round_rows) continue;
            if (score(round_rows) == walk_demand_t::sated_k) return walk_demand_t::sated_k;
            // Every lane read the scored IDs before the carry moves down over them.
            warp_t::sync();
            pending -= round_rows;
            node_id_type_ const carried = lane < pending ? staged[round_rows + lane] : unknown_k;
            warp_t::sync();
            if (lane < pending) staged[lane] = carried;
            warp_t::sync();
        }
    }
    return walk_demand_t::continue_k;
}

/** Warp-cooperative ascending buffer of scored nodes over a shared-memory span: chunks arrive
 *  pre-sorted from the lane-wide bitonic network and merge in place by the whole word, so a key in
 *  the ID bits orders distance ties, and entries past @c capacity_ drop. */
template <a_vram_warp warp_type_, typename node_id_type_, typename distance_type_ = distance_t>
struct vram_sorted_buffer {
    using warp_t = warp_type_;
    using scored_node_t = vram_scored_node<node_id_type_, distance_type_>;
    vram_scored_span<scored_node_t> entries_;
    u32_t size_ = 0;
    u32_t capacity_;

    __device__ __forceinline__ scored_node_t at(u32_t rank) const noexcept { return entries_.load(rank); }

    __device__ __forceinline__ void insert_batch(scored_node_t value, u32_t count, u32_t lane) noexcept {
        bool const incoming = lane < count;
        u32_t incoming_rank = incoming ? lane : 0;
        for (u32_t i = 0; i != size_; ++i) // Warp-uniform bound: every lane walks the span.
            incoming_rank += incoming && !(value < entries_.load(i));
        // Existing entries shift by the number of incoming values strictly ahead of them;
        // ties resolve the other way than above, so no two final positions collide. Shifts only
        // move entries up, so moving the last lane-width first never overwrites an unmoved one.
        for (u32_t batches = divide_round_up(size_, warp_t::width_k); batches; --batches) {
            u32_t const index = (batches - 1) * warp_t::width_k + lane;
            bool const active = index < size_;
            scored_node_t const moved = active ? entries_.load(index) : scored_node_t::sentinel();
            u32_t shift = 0;
            for (u32_t source = 0; source != count; ++source) // Warp-uniform: shuffles inside.
                shift += (shuffle_from<warp_t>(value, source) < moved) && active;
            // The whole lane-width is in registers before any of its writes reaches memory.
            warp_t::sync();
            if (active && index + shift < capacity_) entries_.store(index + shift, moved);
            warp_t::sync();
        }
        if (incoming && incoming_rank < capacity_) entries_.store(incoming_rank, value);
        warp_t::sync();
        size_ = min_of(size_ + count, capacity_);
    }
};

/** Spans backing one warp's neighbor re-selection, carved past a design's row cache: the selected
 *  target IDs, the ascending per-candidate scores, the kept cache positions, and the cached
 *  candidates' IDs and distances. */
template <typename node_id_type_, typename distance_type_ = distance_t>
struct vram_selection_scratch {
    using scored_node_t = vram_scored_node<node_id_type_, distance_type_>;
    inline static constexpr bool wide_k = sizeof(distance_type_) == sizeof(u64_t);
    node_id_type_* selected_ids;
    vram_scored_span<scored_node_t> scored_entries;
    u32_t* kept_positions;

    /** Each cached candidate's distance to the walk's node, by cache row, staged once so the
     *  selection loop reads memory, not register candidates it would unroll to index. */
    distance_type_* candidate_distances;

    /** The node ID each cache row holds, by cache row, which a by-reference cache resolves its rows
     *  through. */
    node_id_type_* candidate_ids = nullptr;

    /** Carves the spans of @p count entries each from @p first on, 16-byte aligned, widest
     *  alignment first: the ascending candidate scores, whole, or their keys and then the staged
     *  64-bit distances and the scores' IDs; the two node-ID spans; then the kept positions and the
     *  staged 32-bit distances. */
    static __device__ __forceinline__ vram_selection_scratch carve(byte_t* first, u32_t count) noexcept {
        if constexpr (wide_k) {
            u64_t* const keys = reinterpret_cast<u64_t*>(first);
            distance_type_* const candidate_distances = reinterpret_cast<distance_type_*>(keys + count);
            u32_t* const scored_ids = reinterpret_cast<u32_t*>(candidate_distances + count);
            node_id_type_* const selected_ids = scored_ids + count;
            node_id_type_* const candidate_ids = selected_ids + count;
            return {selected_ids, {keys, scored_ids}, candidate_ids + count, candidate_distances, candidate_ids};
        }
        else {
            scored_node_t* const scored_entries = reinterpret_cast<scored_node_t*>(first);
            node_id_type_* const selected_ids = reinterpret_cast<node_id_type_*>(scored_entries + count);
            node_id_type_* const candidate_ids = selected_ids + count;
            u32_t* const kept_positions = reinterpret_cast<u32_t*>(candidate_ids + count);
            return {selected_ids,
                    {scored_entries},
                    kept_positions,
                    reinterpret_cast<distance_type_*>(kept_positions + count),
                    candidate_ids};
        }
    }

    /** The span past the others, where a design keeps its per-candidate state. */
    __device__ __forceinline__ byte_t* end(u32_t count) const noexcept {
        if constexpr (wide_k) return reinterpret_cast<byte_t*>(kept_positions + count);
        else return reinterpret_cast<byte_t*>(candidate_distances + count);
    }
};

/** Layout of one warp's slice of the traversal arena, computed on the host and passed through the
 *  views: the exact visited set, the wide frontier's spill tail when it has one, then a builder's
 *  scratch when shared memory cannot fit its rows. Its spans are as wide as node IDs. */
struct vram_arena_shape_t {
    u32_t visited_slots;
    u32_t visited_hash_shift;
    u32_t tail_entries;

    /** Bytes of a builder's scratch - walk span, candidate cache and re-selection spans - kept
     *  here instead of dynamic shared memory, or zero when shared memory fits it. */
    u32_t scratch_bytes;

    /** Bytes of one warp's slice, a multiple of 16 so every visited span starts on the boundary its
     *  paired probes load from; the slices together may pass 4 GB, one alone never does. */
    template <typename node_id_type_, typename distance_type_ = distance_t>
    __device__ __forceinline__ u32_t slice_bytes() const noexcept {
        u32_t const bytes = visited_slots * gpu_visited_slot_bytes<node_id_type_> +
                            tail_entries * gpu_scored_node_bytes<node_id_type_, distance_type_> + scratch_bytes;
        return (bytes + 15u) & ~15u;
    }
    template <typename node_id_type_, typename distance_type_ = distance_t>
    __device__ __forceinline__ u64_t* visited_span(byte_t* base, u32_t warp_index) const noexcept {
        return reinterpret_cast<u64_t*>(vram_row(base, warp_index, slice_bytes<node_id_type_, distance_type_>()));
    }

    /** The first byte past the visited span, where the spill tail starts on a 16-byte boundary. */
    template <typename node_id_type_, typename distance_type_ = distance_t>
    __device__ __forceinline__ byte_t* tail_start(byte_t* base, u32_t warp_index) const noexcept {
        return reinterpret_cast<byte_t*>(visited_span<node_id_type_, distance_type_>(base, warp_index) +
                                         visited_slots * (gpu_visited_slot_bytes<node_id_type_> / sizeof(u64_t)));
    }
    template <typename node_id_type_, typename distance_type_ = distance_t>
    __device__ __forceinline__ vram_scored_span<vram_scored_node<node_id_type_, distance_type_>> tail_span(
        byte_t* base, u32_t warp_index) const noexcept {
        return vram_scored_span<vram_scored_node<node_id_type_, distance_type_>>::carve(
            tail_start<node_id_type_, distance_type_>(base, warp_index), tail_entries);
    }

    /** The builder's scratch past the tail, whose entry count the host rounds to a multiple of four
     *  so it starts on a 16-byte boundary for every entry width. */
    template <typename node_id_type_, typename distance_type_ = distance_t>
    __device__ __forceinline__ byte_t* scratch_span(byte_t* base, u32_t warp_index) const noexcept {
        return tail_start<node_id_type_, distance_type_>(base, warp_index) +
               tail_entries * gpu_scored_node_bytes<node_id_type_, distance_type_>;
    }
};

static_assert(sizeof(gpu_arena_shape_t) == sizeof(vram_arena_shape_t),
              "The host's arena shape reaches kernels as raw bytes, so its device twin must match it");

/** The device twin of the host's arena shape, field by field. */
constexpr vram_arena_shape_t vram_view(gpu_arena_shape_t shape) noexcept {
    return {shape.visited_slots, shape.visited_hash_shift, shape.tail_entries, shape.scratch_bytes};
}

/** One warp's slice of a launch: its coordinates, its walker's scratch - dynamic shared memory, or
 *  its arena slice's cache span when shared memory cannot fit it - its arena visited span, the
 *  shared prologue of every traversal kernel, and the scratch it scores with alone. */
struct vram_warp_slice_t {
    u32_t lane, warp, warp_index;
    byte_t* scratch;
    u64_t* visited_slots;
    vram_bytes_span_u32_t canonical_scratch;
};

/** Carves the calling warp's slice out of @p view and the block's @p dynamic_scratch, one for each
 *  of the block's @p walkers_per_block_ walkers, which share the warps it was launched with
 *  evenly; the arena base is allocation-aligned and every slice a multiple of 16 bytes, so each
 *  visited span takes paired 16-byte probes of its words. Each walker's scratch ends in a
 *  @c canonical_scratch_bytes region per warp it walks with, the calling warp taking its own. */
template <a_vram_warp warp_type_, typename node_id_type_, u32_t walkers_per_block_ = vram_warps_per_block_k,
          typename distance_type_ = distance_t, typename view_>
__device__ __forceinline__ vram_warp_slice_t vram_carve_slice(view_ const& view, byte_t* dynamic_scratch) noexcept {
    static_assert(vram_warps_per_block_k % walkers_per_block_ == 0, "A block's walkers share its warps evenly");
    u32_t const warp = threadIdx.x / warp_type_::width_k, lane = threadIdx.x % warp_type_::width_k;
    u32_t const warps_per_walker = blockDim.x / warp_type_::width_k / walkers_per_block_;
    u32_t const walker = warp / warps_per_walker;
    u32_t const warp_index = blockIdx.x * walkers_per_block_ + walker;
    bool const in_arena = view.arena_shape.scratch_bytes != 0;
    byte_t* const scratch = in_arena ? view.arena_shape.template scratch_span<node_id_type_, distance_type_>(view.arena,
                                                                                                             warp_index)
                                     : dynamic_scratch + walker * view.scratch_bytes_per_warp;
    u32_t const scratch_bytes = in_arena ? view.arena_shape.scratch_bytes : view.scratch_bytes_per_warp;
    // The dense views score with no scratch of a warp's own, so they declare none.
    constexpr bool scratching = requires { view.canonical_scratch_bytes; };
    u32_t canonical_bytes = 0;
    if constexpr (scratching) canonical_bytes = view.canonical_scratch_bytes;
    byte_t* const canonical = scratch + scratch_bytes - (warps_per_walker - warp % warps_per_walker) * canonical_bytes;
    return {lane,
            warp,
            warp_index,
            scratch,
            view.arena_shape.template visited_span<node_id_type_, distance_type_>(view.arena, warp_index),
            {canonical, canonical_bytes}};
}

#pragma region Round Steps

/** The depth a health check reached no entry at; the deepest it records is one less, past which
 *  depths saturate, as on RAM. */
inline constexpr u32_t vram_unknown_depth_k = 255;

/** Takes one of @p count 's links when another remains, as RAM's take-if-spare does. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ bool vram_take_if_spare(u32_t& count) noexcept {
    u32_t observed = warp_type_::load_relaxed(count);
    while (observed > 1 && !warp_type_::compare_exchange_relaxed(count, observed, observed - 1u))
        observed = warp_type_::load_relaxed(count);
    return observed > 1;
}

/** The sum of every lane's @p value. */
template <a_vram_warp warp_type_>
__device__ __forceinline__ u32_t vram_reduce_sum(u32_t value) noexcept {
    for (u32_t mask = warp_type_::width_k / 2; mask; mask >>= 1) value += warp_type_::shuffle_xor(value, mask);
    return value;
}

/** The nearest of @p value over the lanes that differ from this one only at lane bits from
 *  @p lowest_lane_bit_ up, the lower ID among equals. */
template <a_vram_warp warp_type_, u32_t lowest_lane_bit_ = 0, typename distance_type_>
__device__ __forceinline__ vram_scored_node<u32_t, distance_type_> vram_reduce_least(
    vram_scored_node<u32_t, distance_type_> value) noexcept {
    constexpr u32_t lane_bits_k = warp_type_::width_log2_k - lowest_lane_bit_;
#pragma unroll lane_bits_k
    for (u32_t bit = 0; bit != lane_bits_k; ++bit) {
        vram_scored_node<u32_t, distance_type_> const other = shuffle_xor<warp_type_>(value,
                                                                                      warp_type_::width_k >> (bit + 1));
        if (other < value) value = other;
    }
    return value;
}

/**
 *  @brief Puts back what the @p selected_count picks dropped of the @p live_count live links that
 *      reachability needs, exactly as RAM's @c keep_reach_ does, on one lane.
 *
 *  Picks and live links are cache positions, the live links leading them, @p candidate_ids naming
 *  each position's node and @p candidate_distances its distance. Kept back are, when no pick stands
 *  closer to the root, the nearest live member that does, then a live member whose last shallower
 *  in-link @p node_id is. A short row grows by each; a full one gives up its farthest pick that is
 *  kept by neither, a live member only once another shallower in-link keeps it. An in-link is taken
 *  only to be dropped for good, so a round that changes no row takes none and repeats alike.
 *
 *  @return The selected count.
 */
template <a_vram_warp warp_type_, typename distance_type_>
__device__ __forceinline__ u32_t vram_keep_reach(vram_health_t const& health, u32_t node_id, u32_t const* candidate_ids,
                                                 distance_type_ const* candidate_distances, u32_t live_count,
                                                 u32_t* selected, u32_t selected_count, u32_t connectivity) noexcept {
    auto depth_from_root = [&](u32_t entry) noexcept -> u32_t {
        return warp_type_::load_relaxed(health.depths_from_root[entry]);
    };
    auto depth_to_root = [&](u32_t entry) noexcept -> u32_t {
        return warp_type_::load_relaxed(health.depths_to_root[entry]);
    };
    u32_t const depth = depth_from_root(node_id), own_depth_to_root = depth_to_root(node_id);
    // The saturated depth counts no shallower in-links, so its children are never released.
    u32_t const child = depth < vram_unknown_depth_k - 1 ? depth + 1 : vram_unknown_depth_k;
    auto selected_at = [&](u32_t position) noexcept {
        u32_t at = 0;
        while (at != selected_count && selected[at] != position) ++at;
        return at;
    };
    // A pick the child rule has yet to check gives way untaken; the rule takes its in-link.
    // The live way to the root never gives way; it fits beside the live children restored.
    u32_t first_unchecked = 0, way_to_root = (std::numeric_limits<u32_t>::max)();
    auto releasable = [&](u32_t position) noexcept {
        if (position == way_to_root) return false;
        u32_t const member = candidate_ids[position];
        return child == vram_unknown_depth_k || depth_from_root(member) != child || position >= first_unchecked ||
               vram_take_if_spare<warp_type_>(health.shallower_in_links[member]);
    };
    // The kept members gather at the tail, ahead of which the farthest releasable pick gives way.
    u32_t kept = 0;
    auto keep = [&](u32_t position) noexcept {
        if (selected_at(position) != selected_count) return;
        if (selected_count < connectivity) {
            selected[selected_count++] = position;
            ++kept;
            return;
        }
        u32_t const tail = selected_count - kept;
        u32_t at = tail;
        while (at && !releasable(selected[at - 1])) --at;
        if (!at--) return;
        selected[at] = selected[tail - 1];
        selected[tail - 1] = position;
        ++kept;
    };
    // The way to the root comes first, so it never keeps a link whose in-link the row gave up.
    if (own_depth_to_root != vram_unknown_depth_k && own_depth_to_root != 0) {
        u32_t standing = 0;
        while (standing != selected_count && (selected[standing] >= live_count ||
                                              depth_to_root(candidate_ids[selected[standing]]) >= own_depth_to_root))
            ++standing;
        if (standing != selected_count) way_to_root = selected[standing];
        distance_type_ way_distance = standing != selected_count ? candidate_distances[way_to_root]
                                                                 : unbounded_radius<distance_type_>();
        for (u32_t position = 0; position != live_count && standing == selected_count; ++position)
            if (depth_to_root(candidate_ids[position]) < own_depth_to_root &&
                candidate_distances[position] < way_distance)
                way_to_root = position, way_distance = candidate_distances[position];
        if (way_to_root != (std::numeric_limits<u32_t>::max)()) keep(way_to_root);
    }
    if (child != vram_unknown_depth_k)
        for (u32_t position = 0; position != live_count; ++position) {
            first_unchecked = position + 1;
            u32_t const member = candidate_ids[position];
            if (depth_from_root(member) != child || selected_at(position) != selected_count) continue;
            if (!vram_take_if_spare<warp_type_>(health.shallower_in_links[member])) keep(position);
        }
    return selected_count;
}

#pragma endregion Round Steps

} // namespace unum::usearch::utilities
