/**
 *  @file include/usearch/utilities/ram_walks.hpp
 *  @author Ash Vardanian
 *  @date October 30, 2026
 *  @brief The walks every sharded index's cursor shares: the breadth-first one, with the nodes it
 *      visited, one bit each, and the frontier it still has to expand, and the stored order; and
 *      the query-head groups' frontier the RAM and NVMe attend walks share.
 *
 *  A cursor owns one walk by value and drives it: @c breadth_first_walk::open sizes the bits to
 *  the shards' watermarks as the cursor snapshotted them, @c breadth_first_walk::visit admits a
 *  node once, and @c breadth_first_walk::expand hands the frontier back in meeting order.
 *  @c cursor_walk picks between that walk and the stored order. Neither names a shard type: the
 *  cursor seeks its shard cursors and resolves keys itself.
 */
#pragma once

#include <array>   // `std::array` - the query-head groups
#include <limits>  // `std::numeric_limits` - the lanes one word of visited bits holds
#include <span>    // `std::span` - the shards' visible counts at open, a ranked batch
#include <utility> // `std::index_sequence` - one group per index at construction

#include "usearch/utilities/types.hpp"       // `shard_node`, `u1x64_t`, `attend_group_distance`
#include "usearch/utilities/ram_buffers.hpp" // `growing_buffer` - the bits and the frontier
#include "usearch/utilities/ram_tables.hpp"  // `membership_t` - an expanded key's insertion

namespace unum::usearch::utilities {

/** How a cursor orders the entries it yields. */
enum class cursor_order_t : u32_t {

    /** Every entry as stored, shard after shard. */
    stored_k,

    /** The start entries first, then the entries they link to, breadth-first. */
    breadth_first_k,
};

/**
 *  @brief A breadth-first walk over the shards of one sharded index: the nodes it visited, one bit
 *      each, and the frontier it still has to expand, in the order it visited them.
 *
 *  The bits span each shard's watermark as it stood at @ref open; a node at or past it is never
 *  visited, so the cursor driving the walk keeps its shard cursors' snapshots unrefreshed.
 *
 *  @tparam allocator_type_ Where the bits and the frontier live.
 */
template <typename node_id_type_, typename allocator_type_>
struct breadth_first_walk {
    using node_id_t = node_id_type_;
    using allocator_t = allocator_type_;
    using shard_node_t = shard_node<node_id_type_>;

    /** Lanes one word of visited bits holds. */
    inline static constexpr std::size_t lanes_k = std::numeric_limits<u1x64_t>::digits;

    /** One bit per node of every shard, the shards' runs back to back from @c visited_bases_. */
    growing_buffer<u1x64_t, allocator_t> visited_;

    /** The first word of each shard's run in @c visited_, one more than the shards. */
    growing_buffer<std::size_t, allocator_t> visited_bases_;

    /** The nodes visited and not yet expanded, in visiting order; @c expanded_ of them are behind
     *  the walk. */
    growing_buffer<shard_node_t, allocator_t> frontier_;
    std::size_t expanded_ = 0;

    explicit breadth_first_walk(allocator_t allocator) noexcept
        : visited_(allocator), visited_bases_(allocator), frontier_(allocator) {}

    /**
     *  @brief Opens the walk over the shards whose watermarks @p visible_per_shard names, every bit
     *      clear and the frontier empty.
     *
     *  @par Statuses:
     *  - @c out_of_memory_k The bits or their bases found no memory.
     */
    status_t open(std::span<std::size_t const> visible_per_shard) noexcept {
        return open(visible_per_shard.size(), [&](std::size_t shard) noexcept { return visible_per_shard[shard]; });
    }

    /** Opens the walk over @p shards_count shards, shard @c s visiting the @p visible_of(s) nodes
     *  below its watermark, as @ref open over their counts does. */
    template <typename visible_of_type_>
    status_t open(std::size_t shards_count, visible_of_type_&& visible_of) noexcept {
        frontier_.clear();
        expanded_ = 0;
        if (failed(visited_bases_.resize(shards_count + 1))) return status_code_t::out_of_memory_k;
        for (std::size_t shard = 0; shard != shards_count; ++shard)
            visited_bases_[shard + 1] = visited_bases_[shard] +
                                        divide_round_up<std::size_t>(visible_of(shard), lanes_k);
        return visited_.resize(visited_bases_.back());
    }

    /**
     *  @brief Marks @p node of @p shard visited and appends it to the frontier; a node visited
     *      before stays where it is.
     *
     *  @par Statuses:
     *  - @c out_of_memory_k The frontier could not grow; the node stays unvisited.
     */
    status_t visit(u32_t shard, node_id_t node) noexcept {
        u1x64_t& word = visited_[visited_bases_[shard] + node / lanes_k];
        u1x64_t const bit = u1x64_t {1} << (node % lanes_k);
        if (word & bit) return status_code_t::success_k;
        if (status_t const queued = frontier_.push_back({shard, node}); failed(queued)) return queued;
        word |= bit;
        return status_code_t::success_k;
    }

    /** Takes the next unexpanded frontier node into @p next, answering false once none remain. */
    bool expand(shard_node_t& next) noexcept {
        if (expanded_ == frontier_.size()) return false;
        next = frontier_[expanded_++];
        return true;
    }
};

/**
 *  @brief Where a cursor stands in its walk over the shards of one sharded index: the
 *      breadth-first walk, whose opening picks that order, or the next stored entry.
 *
 *  The cursor names the shards and how to enter one; a stored walk enters each shard once, as it
 *  reaches the shard's first node, so a cursor over live shards refreshes a shard's watermark
 *  then, and the walk yields the nodes below the count entering answered.
 *
 *  @tparam allocator_type_ Where a breadth-first walk's bits and frontier live.
 */
template <typename node_id_type_, typename allocator_type_>
struct cursor_walk {
    using node_id_t = node_id_type_;
    using allocator_t = allocator_type_;
    using shard_node_t = shard_node<node_id_type_>;

    explicit cursor_walk(allocator_t allocator) noexcept : breadth_first_(allocator) {}

    /**
     *  @brief Turns the walk breadth-first over @p shards_count shards, shard @c s visiting the
     *      @p visible_of(s) nodes below its watermark; the starts follow through @ref visit.
     *
     *  @par Statuses:
     *  - @c out_of_memory_k The visited bits or their bases found no memory.
     */
    template <typename visible_of_type_>
    status_t open_breadth_first(std::size_t shards_count, visible_of_type_&& visible_of) noexcept {
        return breadth_first_.open(shards_count, visible_of);
    }

    /** Whether the walk runs breadth-first, so every link it meets is a node to visit: opening
     *  sized the visited bits' bases, which a stored walk never does. */
    bool breadth_first() const noexcept { return !breadth_first_.visited_bases_.empty(); }

    /** Visits @p node of @p shard in a breadth-first walk; see @c breadth_first_walk::visit. */
    status_t visit(u32_t shard, node_id_t node) noexcept { return breadth_first_.visit(shard, node); }

    /**
     *  @brief Takes the next entry into @p entry, answering false once the walk ran out.
     *
     *  A stored walk runs over @p shards_count shards, entering each through @p enter, as
     *  <tt>enter(shard) noexcept → nodes</tt>, once, as it reaches it.
     */
    template <typename enter_type_>
    bool next(shard_node_t& entry, std::size_t shards_count, enter_type_&& enter) noexcept {
        if (breadth_first()) return breadth_first_.expand(entry);
        for (; next_stored_.shard != shards_count; next_stored_ = {next_stored_.shard + 1, 0}) {
            // The walk only moves forward, so it stands on a shard's first node once, on arriving.
            if (!next_stored_.node) stored_nodes_ = enter(next_stored_.shard);
            if (next_stored_.node == stored_nodes_) continue;
            entry = next_stored_;
            ++next_stored_.node;
            return true;
        }
        return false;
    }

  private:
    /** The nodes visited and the frontier of a breadth-first walk; untouched by a stored one. */
    breadth_first_walk<node_id_t, allocator_t> breadth_first_;

    /** As stored: the entry the next step takes, and the nodes its shard held when entered. */
    shard_node_t next_stored_ {};
    std::size_t stored_nodes_ = 0;
};

/**
 *  @brief The frontier of an attend walk on the CPU, the host twin of
 *      @c vram_head_groups_frontier, shared by the RAM and NVMe walks.
 *
 *  An attend walks the query heads of one token over a graph of memory keys. Query head @b h
 *  belongs to group @b h mod @p head_groups_, and each group ranks a key at
 *  @ref attend_group_distance, one less the best dot among its heads. Every group keeps two
 *  queues: its nearest keys, at most @ref attend_group_breadth of the walk's breadth, sorted
 *  nearest first, and its unexpanded keys, a heap with the nearest on top. The groups take turns
 *  expanding their nearest unexpanded key inside their own radius, and one expansion marks the
 *  key in @c expanded_keys for every group. After the walk, @ref for_each_rank hands out the
 *  groups' nearest keys, each once.
 *
 *  @tparam nearest_keys_type_ A group's nearest keys, sorted nearest first.
 *  @tparam unexpanded_keys_type_ A group's unexpanded keys, a heap with the nearest on top.
 *  @tparam expanded_keys_type_ The set of keys some group already expanded.
 *  @tparam head_groups_ Query-head groups, by default @ref attend_head_groups_k.
 */
template <typename nearest_keys_type_, typename unexpanded_keys_type_, typename expanded_keys_type_,
          u32_t head_groups_ = attend_head_groups_k>
struct ram_head_groups_frontier {
    static_assert(head_groups_ > 0, "Query head h joins group h mod the group count, so at least one group must exist");
    using scored_node_t = typename nearest_keys_type_::value_type;
    using closer_t = typename nearest_keys_type_::comparator_t;

    /** One query-head group's keys. */
    struct head_group_t {
        nearest_keys_type_ nearest_keys;
        unexpanded_keys_type_ unexpanded_keys;
    };

    std::array<head_group_t, head_groups_> groups;

    /** Keys some group already expanded, so no other group expands one again. */
    expanded_keys_type_ expanded_keys;

    /** Groups the current token ranks for: one per head, at most @p head_groups_. */
    std::size_t groups_count = 0;

    /** Keys each group keeps for the current walk. */
    std::size_t group_breadth = 0;

    /** The group whose turn it is to expand. */
    std::size_t next_group = 0;

    template <typename candidates_allocator_type_, typename visited_allocator_type_>
    ram_head_groups_frontier(candidates_allocator_type_ candidates, visited_allocator_type_ visited) noexcept
        : ram_head_groups_frontier(candidates, visited, std::make_index_sequence<head_groups_> {}) {}

    /** Reserves every group for @p sizes, one group's queue sizes, and the expanded keys for
     *  @p expanded_count keys. */
    template <typename sizes_type_>
    status_t reserve(sizes_type_ const& sizes, std::size_t expanded_count) noexcept {
        for (head_group_t& group : groups)
            if (failed(group.nearest_keys.reserve(sizes.results)) ||
                failed(group.unexpanded_keys.reserve(sizes.frontier)))
                return status_code_t::out_of_memory_k;
        if (failed(expanded_keys.reserve(expanded_count))) return status_code_t::out_of_memory_k;
        return status_code_t::success_k;
    }

    /** Empties every group and the expanded keys for a token of @p heads_count query heads walking
     *  at breadth @p expansion. */
    void clear(std::size_t heads_count, std::size_t expansion) noexcept {
        for (head_group_t& group : groups) group.nearest_keys.clear(), group.unexpanded_keys.clear();
        expanded_keys.clear();
        groups_count = attend_groups_count<head_groups_>(heads_count);
        group_breadth = attend_group_breadth<head_groups_>(expansion);
        next_group = 0;
    }

    /** Ranks every key of @p scored into each group at @ref attend_group_distance of @p dots,
     *  @b [heads,lanes], and each key a group keeps into its unexpanded keys; a full group first
     *  sheds the unexpanded keys past its radius when the batch would not fit. */
    template <typename dots_type_>
    status_t rank(std::span<scored_node_t const> scored, dots_type_ const& dots) noexcept {
        if (scored.empty()) return status_code_t::success_k;
        if (!groups_count || !group_breadth || attend_groups_count<head_groups_>(dots.extent(0)) != groups_count ||
            dots.extent(1) < scored.size())
            return status_code_t::config_mismatch_k;
        for (std::size_t group_index = 0; group_index != groups_count; ++group_index) {
            head_group_t& group = groups[group_index];
            if (group.nearest_keys.size() == group_breadth &&
                group.unexpanded_keys.capacity() - group.unexpanded_keys.size() < scored.size())
                group.unexpanded_keys.erase_below(scored_node_t::furthest_at(group.nearest_keys.top().distance));
            for (std::size_t lane = 0; lane != scored.size(); ++lane) {
                scored_node_t const key(scored[lane].node_id,
                                        attend_group_distance<head_groups_>(dots, group_index, lane));
                if (!group.nearest_keys.insert(scored_node_t(key), group_breadth)) continue;
                if (status_t const queued = group.unexpanded_keys.insert(scored_node_t(key)); failed(queued))
                    return queued;
            }
        }
        return status_code_t::success_k;
    }

    /** The next group in turn whose nearest unexpanded key lies inside its radius, with the turn
     *  moved past it; null once no group has one. */
    head_group_t* next_open_group() noexcept {
        for (std::size_t passed = 0; passed != groups_count; ++passed) {
            head_group_t& group = groups[next_group];
            next_group = next_group + 1 == groups_count ? 0 : next_group + 1;
            while (!group.unexpanded_keys.empty() && expanded_keys.contains(group.unexpanded_keys.top().node_id))
                group.unexpanded_keys.pop();
            if (group.unexpanded_keys.empty()) continue;
            if (group.nearest_keys.size() == group_breadth &&
                compare_distances(group.nearest_keys.top().distance, group.unexpanded_keys.top().distance) < 0)
                continue;
            return &group;
        }
        return nullptr;
    }

    /** Pops the nearest unexpanded key of @p group and marks it expanded for every group,
     *  reserving first, so a refusal keeps the key. */
    status_t expand(head_group_t& group) noexcept {
        if (status_t const reserved = expanded_keys.reserve(expanded_keys.size() + 1); failed(reserved))
            return reserved;
        scored_node_t const key = group.unexpanded_keys.top();
        group.unexpanded_keys.pop();
        [[maybe_unused]] membership_t const membership = expanded_keys.insert(key.node_id);
        return status_code_t::success_k;
    }

    /** Whether every group keeps its whole breadth, so a walk no group can go on ends rather than
     *  re-seeds. */
    bool every_group_full() const noexcept {
        for (std::size_t group_index = 0; group_index != groups_count; ++group_index)
            if (groups[group_index].nearest_keys.size() != group_breadth) return false;
        return true;
    }

    /** Hands @p emit the groups' nearest keys, nearest first, each key once at its nearest group's
     *  distance, while @p emit answers true: a copy that another group holds nearer, or as near in
     *  a group of a lower index, drops, as in @c vram_head_groups_frontier::for_each_rank. */
    template <typename emit_type_>
    void for_each_rank(emit_type_&& emit) const noexcept {
        std::array<std::size_t, head_groups_> cursors {};
        while (true) {
            std::size_t nearest = groups_count;
            for (std::size_t group_index = 0; group_index != groups_count; ++group_index)
                if (cursors[group_index] != groups[group_index].nearest_keys.size() &&
                    (nearest == groups_count || closer_t {}(groups[group_index].nearest_keys[cursors[group_index]],
                                                            groups[nearest].nearest_keys[cursors[nearest]])))
                    nearest = group_index;
            if (nearest == groups_count) return;
            scored_node_t const key = groups[nearest].nearest_keys[cursors[nearest]++];
            if (copied_nearer_(key, nearest)) continue;
            if (!emit(key)) return;
        }
    }

  private:
    template <typename candidates_allocator_type_, typename visited_allocator_type_, std::size_t... groups_>
    ram_head_groups_frontier(candidates_allocator_type_ candidates, visited_allocator_type_ visited,
                             std::index_sequence<groups_...>) noexcept
        : groups {head_group_t {nearest_keys_type_((static_cast<void>(groups_), candidates)),
                                unexpanded_keys_type_(candidates)}...},
          expanded_keys(visited) {}

    /** Whether another group than @p group_index holds @p key nearer, or as near at a lower one, in
     *  the nearest keys' own order, which ranks every NaN alike, so exactly one copy survives. */
    bool copied_nearer_(scored_node_t key, std::size_t group_index) const noexcept {
        for (std::size_t other = 0; other != groups_count; ++other) {
            if (other == group_index) continue;
            for (scored_node_t const& copy : groups[other].nearest_keys)
                if (copy.node_id == key.node_id && closer_ranked(copy.distance, other, key.distance, group_index))
                    return true;
        }
        return false;
    }
};

} // namespace unum::usearch::utilities
