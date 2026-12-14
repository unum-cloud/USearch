/**
 *  @file include/usearch/utilities/vram_apple_shared.hpp
 *  @author Ash Vardanian
 *  @date October 16, 2026
 *  @brief The vocabulary every Apple traversal context and its Metal kernels share: the walk's
 *      fixed extents and the counter words a launch writes its telemetry to.
 *
 *  Written in the C++ that MSL shares with every host compiler, as plain enums: the host includes
 *  it, and the dense Apple index embeds it first among the Metal sources, which cannot include, so
 *  the two sides read one definition of every word they exchange. The counters are the Metal
 *  spelling of @c vram_telemetry_block_t, each tally split in two 32-bit words.
 */
#pragma once

namespace unum::usearch::utilities {

/** The fixed extents of every Metal walk. */
enum metal_extent_t : unsigned int {

    /** Simdgroups per threadgroup, one walk each. */
    metal_simdgroups_k = 4,

    /** Lanes per simdgroup, the width every warp collective spans; every pipeline must report it
     *  as its @c threadExecutionWidth, or the device refuses it. */
    metal_simdgroup_width_k = 32,

    /** Slot loads one lane keeps in flight across a walk's round, the CUDA and HIP
     *  @c vram_max_gathers_in_flight_k. */
    metal_max_gathers_in_flight_k = 8,

    /** Query-head groups an attend walk ranks keys for, the host's @c attend_head_groups_k. */
    metal_attend_head_groups_k = 8,

};

/** Nodes a walk expands per hop, the twin of the host's @c walk_width: @p concurrent_walks, the
 *  walks the hardware runs at once, divided among the walks that need them, at least one and at
 *  most @p filling_nodes. */
constexpr unsigned int walk_width(unsigned int concurrent_walks, unsigned int live_walks, unsigned int unstarted_walks,
                                  unsigned int filling_nodes) {
    unsigned int const started = unstarted_walks < concurrent_walks ? unstarted_walks : concurrent_walks;
    unsigned int const walks = live_walks < started ? started : live_walks;
    unsigned int const share = concurrent_walks / walks ? concurrent_walks / walks : 1;
    return share < filling_nodes ? share : filling_nodes;
}

/** The counter words a launch binds: the batch's assigned entries, the walks still running, the
 *  published nodes, the changed nodes and the value-lookup miss word a walk raises at a node with
 *  no value row, then the walks' telemetry, each tally a low and a high word, so a batch's totals
 *  outgrow 32 bits as on CUDA and HIP. */
enum metal_counter_t : unsigned int {

    /** The batch's entries assigned to walks so far. */
    metal_assigned_k = 0,

    /** The walks still running. */
    metal_live_k = 1,

    /** The nodes the batch published. */
    metal_published_k = 2,

    /** The nodes the batch changed. */
    metal_changed_k = 3,

    /** The walks' hops, its low word then its high one. */
    metal_hops_k = 4,

    /** The nodes the walks scored, its low word then its high one. */
    metal_scored_k = 6,

    /** The walks' restarts, its low word then its high one. */
    metal_restarts_k = 8,

    /** The walks' lock attempts, its low word then its high one. */
    metal_lock_attempts_k = 10,

    /** The walks' lock skips, its low word then its high one. */
    metal_lock_skips_k = 12,

    /** The walks' re-selections, its low word then its high one. */
    metal_reselections_k = 14,

    /** The candidates dropped at a locked row, its low word then its high one. */
    metal_locked_drops_k = 16,

    /** The walks' saturations, its low word then its high one. */
    metal_saturations_k = 18,

    /** The walks' tail compactions, its low word then its high one. */
    metal_tail_compactions_k = 20,

    /** The candidates dropped from a tail, its low word then its high one. */
    metal_tail_dropped_k = 22,

    /** A batch's per-query counts summed on the device, its low word then its high one. */
    metal_matched_k = 24,

    /** The nodes a search's seeding walks scored by sketch, apart from @c metal_scored_k, its low
     *  word then its high one. */
    metal_sketched_k = 26,

    /** The word count, padded to an even one so whatever follows a block in staging stays 8-byte
     *  aligned. */
    metal_counter_words_k = 28,
};

} // namespace unum::usearch::utilities
