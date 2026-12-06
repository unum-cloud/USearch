/**
 *  @file include/usearch/basic/nvme_index.hpp
 *  @author Ash Vardanian
 *  @date October 14, 2026
 *  @brief Similarity Search over one pre-constructed read-only basic graph on block storage: ragged
 *      values under caller-supplied metrics, walked by the storage walk the dense tier drives.
 *
 *  An index opens one part on one medium from the @c persisted_columns_t any producer of a format
 *  fills, and keeps its columns' offsets and a directory of every ragged column's row starts: an
 *  Elias-Fano sequence of a few bits per row, so a walk locates any value or neighbors row in RAM
 *  and reads it with one covering read, as the dense tier reads its fixed rows. The directories are
 *  built at the opening by streaming each prefix sums column in chunks, and the widest rows, which
 *  size the staging buffers, come from the same pass. A fixed-degree neighbors column needs no
 *  directory. The walks live in @c nvme_parts_catalog, a component over spans of the media and
 *  parts its owner holds, so @c nvme_index over one part and @c nvme_indexes over many run the same
 *  code.
 *
 *  A search keeps one metric per query slot, built by the caller's factory on the slot's arena,
 *  since every walk of a query shares it, and hands it each finished value as the codec's viewed
 *  @c view. A caller's relation reads the same views before the flights recycle, so a relation
 *  tested on stored values needs no second read. Key lookups scan the key columns, and @c get reads
 *  the value rows of the keys it found.
 */
#pragma once

#include <cstring> // `std::memcmp`, `std::memset`

#include <array>       // `std::array` - a quad's distances, scored rows and verdicts
#include <concepts>    // `std::same_as`
#include <limits>      // `std::numeric_limits` - the node ID ceiling
#include <memory>      // `std::destroy_n` - the listing shares
#include <span>        // `std::span`
#include <string_view> // `std::string_view`
#include <type_traits> // `std::remove_cvref_t`, `std::invoke_result_t`, `std::is_same_v`, `std::is_constructible_v`
#include <utility>     // `std::move`

#include <forkunion/atomics.hpp>               // `fu::standard_atomic_ref` - the default reference
#include <forkunion/types.hpp>                 // `fu::limited_array` - a quad's staged lanes
#include <smashtable/immutable_elias_fano.hpp> // `st::immutable_elias_fano` - the row directories

#include "usearch/utilities/types.hpp"
#include "usearch/utilities/nvme_device.hpp"       // `nvme_executor`, `file_medium_t`, `io_request_t`
#include "usearch/utilities/nvme_walks.hpp"        // `query_walker`, `nvme_begin_call`, `nvme_sample_rows`
#include "usearch/utilities/ram_buffers.hpp"       // `growing_buffer`, `sorted_buffer`, `arena_allocator`
#include "usearch/utilities/ram_device.hpp"        // `forkunion_allocator`
#include "usearch/utilities/ram_sorts.hpp"         // `network_sort`
#include "usearch/utilities/ram_tables.hpp"        // `growing_hash_set`
#include "usearch/utilities/safegraphs_format.hpp" // `safegraphs_node_id_dtype`, `safegraphs_widened_key`
#include "usearch/utilities/sample.hpp"            // `sample_plan` - the SAMPLE verb's roots, paths & regions
#include "usearch/basic/ram_index.hpp"             // `scored_node`, `metric_staging_t`, `unbounded_radius`

namespace unum::usearch::basic {

template <typename indexes_type_>
struct nvme_indexes_cursor;

/**
 *  @brief The walks, scans and key lookups of basic graphs over parts on block storage, as one
 *      component over spans of the media and the parts its owner holds: @c nvme_index owns one
 *      part, @c nvme_indexes many, and each hands its own spans to a catalog for the call.
 *
 *  A catalog walks every part of a query on one thread, merging the parts' rankings by key; it owns
 *  nothing, so it lives no longer than the call its owner builds it for.
 *
 *  @tparam codec_type_ The value codec the parts were saved with, whose @c view views a fetched
 *      row.
 *  @tparam key_type_ The caller-visible identity, read from every part's key column.
 *  @tparam node_id_type_ Identity within one part, as wide as the neighbor IDs the parts were saved
 *      with; @c u32_t or @c u64_t.
 *  @tparam distance_type_ The distance the metrics drain and the walks rank by.
 *  @tparam queue_type_ The I/O queue every executor thread drives.
 *  @tparam threads_type_ The pool the executor's threads come from.
 */
template <typename codec_type_, typename key_type_ = uuid128_t, typename node_id_type_ = u32_t,
          typename distance_type_ = f64_t, typename queue_type_ = default_io_queue<dummy_waiter_t>,
          typename threads_type_ = fu::dummy_pool_t, typename row_kit_type_ = st::serial_row_kit_t,
          template <typename> class atomic_ref_template_ = fu::standard_atomic_ref,
          typename wait_type_ = dummy_waiter_t>
    requires std::same_as<node_id_type_, u32_t> || std::same_as<node_id_type_, u64_t>
class nvme_parts_catalog {
    template <typename, typename, typename>
    friend class util::query_walker;

  public:
    using codec_t = codec_type_;
    using key_t = key_type_;
    using distance_t = distance_type_;
    using queue_t = queue_type_;
    using executor_t = nvme_executor<queue_t, threads_type_>;
    using medium_t = typename queue_t::medium_t;
    using arena_t = typename executor_t::arena_t;

    /** The CPU class's reference over the words one call's threads share, and its waiter, as
     *  @c src/ picked them. */
    template <typename word_type_>
    using atomic_ref = atomic_ref_template_<word_type_>;
    using wait_t = wait_type_;

    /** Node identifier within one part. */
    using node_id_t = node_id_type_;
    using scored_node_t = scored_node<node_id_t, distance_t>;

    /** Where an entry lives among the parts: its part and its node there. */
    using shard_node_t = shard_node<node_id_t>;

    /** The key table a view may hold in RAM, which every key lookup probes; its nodes pack into 32
     *  bits beside their fingerprints whatever the parts' node IDs. */
    using resident_keys_t = nvme_resident_keys<key_t, u32_t, atomic_ref_template_>;

    /** What a scan hands an aggregating predicate beside each key: the entry within its run. */
    using scan_payload_t = u32_t;

    /** What a walk hands an aggregating predicate beside each key it gathers. */
    using walk_payload_t = nvme_walk_payload<node_id_t, distance_t>;

    /** Per-search knobs; zero derives from the parts' connectivity. */
    struct search_config_t {

        /** How many candidates each walk keeps; defaults to twice the widest neighbors row. */
        std::size_t expansion_factor = 0;
    };

    /** Telemetry of one batched call; matches go to the caller's spans. */
    struct [[nodiscard]] search_result_t {

        /** Matches written across the batch. */
        std::size_t count = 0;

        /** Frontier candidates whose neighbors rows were read & expanded. */
        std::size_t visited_members = 0;

        /** Distances the metrics drained across the batch. */
        std::size_t computed_distances = 0;

        /** Re-seedings after a frontier drained before its candidates filled. */
        std::size_t restarts = 0;

        /** Walks a scratch or staging refusal ended early, their rankings short. */
        std::size_t saturated_walks = 0;

        /** Of @c computed_distances, those the seeding walks drained by their seeding metric. */
        std::size_t computed_distances_in_seeding = 0;

        /** Neighbors rows read to expand frontiers. */
        nvme_reads_t neighbor_reads;

        /** Value rows read to score. */
        nvme_reads_t value_reads;

        /** Key rows read to resolve written outputs. */
        nvme_reads_t key_reads;

        /** Submit-and-wait cycles of the queues, counted once for every query in flight through
         *  each. */
        std::size_t round_trips = 0;
    };

    /** Parts the catalog walks. */
    std::size_t shards_count() const noexcept { return parts_.size(); }

    /** Entries across every shard. */
    std::size_t size() const noexcept {
        std::size_t total = 0;
        for (part_t const& part : parts_) total += part.nodes;
        return total;
    }

    /** Value elements across every part, in the units the value columns count: bytes of strings,
     *  or three coordinates a point of clouds. */
    std::size_t value_elements() const noexcept {
        std::size_t total = 0;
        for (part_t const& part : parts_)
            total += part.value_starts.empty() ? part.nodes * (part.value_row_bytes / part.value_element_bytes)
                                               : part.value_starts.select(part.nodes);
        return total;
    }

    /** Neighbor IDs of the widest neighbors row across every part. */
    std::size_t connectivity() const noexcept {
        std::size_t widest = 0;
        for (part_t const& part : parts_) widest = max_of<std::size_t>(widest, part.connectivity);
        return widest;
    }

    /** The walk breadth @p config asks for, or twice the widest neighbors row when it asks for
     *  none. */
    std::size_t non_zero_expansion_factor(search_config_t const& config) const noexcept {
        return config.expansion_factor ? config.expansion_factor : default_expansion_factor(connectivity());
    }

    /**
     *  @brief Finds the nearest entries of @p count queries across every shard, the walks of many
     *      queries in flight on every thread of @p executor, and gathers each query's rankings by
     *      key.
     *
     *  @param[in] count The queries in the batch.
     *  @param[in] make_metric Builds the metric of one query slot, as
     *      <tt>make_metric(scratch_allocator, staging) noexcept → expected<metric></tt>, placing it
     *      on the slot's arena and staging at least @p staging candidates a round.
     *  @param[in] query_of Builds the query of one batch query, as <tt>query_of(query,
     *      scratch_allocator) noexcept → expected<query></tt>, anything it needs placed on the
     *      slot's arena, which outlives the query; every walk of the query reopens the metric's
     *      round on it.
     *  @param[out] keys @b [count,wanted] rankings by key, as many matches per query as their
     *      width.
     *  @param[out] distances The same rankings' distances, ascending per query, cast to
     *      @p score_type_.
     *  @param[out] counts Matches written per query.
     *  @param[in] config The per-shard walk breadth, applied uniformly.
     *  @param[in,out] executor The threads, their queues and their scratch; held for the call.
     *
     *  The relation hears only entries that could still enter their walk's admitted set, and a walk
     *  stops once that set fills; the query then holds the nearest entries both admitted, merged
     *  over all of its walks.
     *
     *  An aggregating predicate gathers over each completion batch: every scored entry's key is
     *  fetched beside its value, rejected entries still route the walks, and only what it admits
     *  enters the query's ranking.
     *
     *  A failed read stops the call, which answers @c io_k; a refused query or metric answers its
     *  own status, its matches left short.
     *
     *  @par Statuses:
     *  - @c uninitialized_k No part is viewed, or @p executor holds no threads or pool workers.
     *  - @c config_mismatch_k @p counts is not @p count long, @p keys and @p distances differ in
     *    length or do not split into @p count queries, or a medium the queues cannot read.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows.
     */
    template <typename make_metric_type_, typename query_of_type_, typename score_type_>
    expected<search_result_t> search(std::size_t count, make_metric_type_&& make_metric, query_of_type_&& query_of,
                                     std::span<key_t> keys, std::span<score_type_> distances,
                                     std::span<std::size_t> counts, search_config_t config,
                                     executor_t& executor) noexcept {
        return search(count, make_metric, query_of, keys, distances, counts, config, dummy_predicate_t {},
                      dummy_predicate_t {}, executor);
    }

    /** @ref search, every walk first walking by the metric @p make_seeding builds, as
     *  @p make_metric does, unfiltered and from the sketch its @c sketch_of writes for the query,
     *  then by the query's own metric from the nearest nodes it found, one landmark batch;
     *  @c unseeded_factory_t walks once. */
    template <typename make_metric_type_, typename query_of_type_, typename score_type_, typename predicate_type_,
              typename relation_type_, typename make_seeding_type_ = unseeded_factory_t>
    expected<search_result_t> search(std::size_t count, make_metric_type_&& make_metric, query_of_type_&& query_of,
                                     std::span<key_t> keys, std::span<score_type_> distances,
                                     std::span<std::size_t> counts, search_config_t config, predicate_type_&& predicate,
                                     relation_type_&& relation, executor_t& executor,
                                     make_seeding_type_&& make_seeding = {}) noexcept {
        static_assert(!an_aggregating_predicate<std::remove_cvref_t<predicate_type_>, key_t, walk_payload_t> ||
                          a_per_thread_predicate_family<std::remove_cvref_t<predicate_type_>>,
                      "A queue driving its own threads takes an aggregating predicate per thread");
        if (parts_.empty()) return {{}, status_code_t::uninitialized_k};
        if (counts.size() != count || keys.size() != distances.size() || (count && keys.size() % count))
            return {{}, status_code_t::config_mismatch_k};
        if (!count) return {{}, status_code_t::success_k};
        using query_t =
            search_query<std::remove_reference_t<make_metric_type_>, std::remove_reference_t<query_of_type_>,
                         std::remove_reference_t<predicate_type_>, std::remove_reference_t<relation_type_>, score_type_,
                         std::remove_reference_t<make_seeding_type_>>;
        std::size_t const wanted = keys.size() / count, expansion_factor = non_zero_expansion_factor(config);
        typename query_t::inputs_t const inputs {&make_metric, &query_of, &predicate, &relation, wanted,
                                                 wanted,       keys,      distances,  counts,    &make_seeding};
        return walk_queries_<query_t>(to_span(media_), media_list_key_, to_span(parts_), executor, count,
                                      expansion_factor, inputs, counts);
    }

    /**
     *  @brief The exact sibling of @c search: every entry read once and scored against every
     *      query, each thread keeping its own nearest entries of every query until they merge and
     *      their keys resolve.
     *
     *  The threads take chunks of entries and read each chunk's value rows, and its key rows when
     *  @p predicate hears keys, as one run apiece. Takes what @ref search takes but a breadth.
     *  @p predicate hears an entry once, when it would enter some query's ranking on the reading
     *  thread, and @p relation then hears it for each query it would enter, so a query holds the
     *  nearest entries both admit. A failed read stops the call, which answers @c io_k.
     *
     *  @par Statuses:
     *  - @c uninitialized_k No part is viewed, or @p executor holds no threads or pool workers.
     *  - @c config_mismatch_k @p counts is not @p count long, @p keys and @p distances differ in
     *    length or do not split into @p count queries, or a medium the queues cannot read.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read finds its queue
     *    full.
     */
    template <typename make_metric_type_, typename query_of_type_, typename score_type_>
    expected<search_result_t> scan(std::size_t count, make_metric_type_&& make_metric, query_of_type_&& query_of,
                                   std::span<key_t> keys, std::span<score_type_> distances,
                                   std::span<std::size_t> counts, executor_t& executor) noexcept {
        return scan(count, make_metric, query_of, keys, distances, counts, dummy_predicate_t {}, dummy_predicate_t {},
                    executor);
    }

    template <typename make_metric_type_, typename query_of_type_, typename score_type_, typename predicate_type_,
              typename relation_type_>
    expected<search_result_t> scan(std::size_t count, make_metric_type_&& make_metric, query_of_type_&& query_of,
                                   std::span<key_t> keys, std::span<score_type_> distances,
                                   std::span<std::size_t> counts, predicate_type_&& predicate,
                                   relation_type_&& relation, executor_t& executor) noexcept {
        static_assert(!an_aggregating_predicate<std::remove_cvref_t<predicate_type_>, key_t, scan_payload_t> ||
                          a_per_thread_predicate_family<std::remove_cvref_t<predicate_type_>>,
                      "A queue driving its own threads takes an aggregating predicate per thread");
        using query_t =
            typename std::invoke_result_t<query_of_type_&, std::size_t, scratch_allocator_t const&>::value_t;
        constexpr bool filtered_k = !std::is_same_v<std::remove_cvref_t<predicate_type_>, dummy_predicate_t>;
        constexpr nvme_key_reads_t key_reads_k = filtered_k ? nvme_key_reads_t::scored_k : nvme_key_reads_t::outputs_k;
        if (parts_.empty()) return {{}, status_code_t::uninitialized_k};
        if (counts.size() != count || keys.size() != distances.size() || (count && keys.size() % count))
            return {{}, status_code_t::config_mismatch_k};
        std::memset(counts.data(), 0, counts.size_bytes());
        std::size_t const wanted = count ? keys.size() / count : 0;
        if (!count || !wanted || !size()) return {{}, status_code_t::success_k};

        // Every round of a run scores all queries, and an entry that would enter some query's
        // ranking is asked of the predicate once.
        auto rank_round = [&](std::size_t thread, scan_share_t& share, scan_round_t const& round,
                              std::span<query_t const> queries) noexcept {
            auto&& admits = thread_predicate(predicate, thread);
            std::size_t const round_rows = round.end_row - round.first_row;
            auto distance_of = [&](std::size_t query, std::size_t row) noexcept {
                return share.round_distances[query * round_rows + row - round.first_row];
            };
            auto keep_entry = [&](scan_payload_t entry) noexcept {
                value_view_t const view = round(entry);
                for (std::size_t query = 0; query != count; ++query) {
                    distance_t const distance = distance_of(query, entry);
                    if (!(distance < share.thresholds[query])) continue;
                    admission_t related = admission_t::admit_k;
                    thread_predicate(relation, thread)(queries[query], std::span<value_view_t const, 1>(&view, 1),
                                                       std::span<admission_t, 1>(&related, 1));
                    if (related == admission_t::admit_k)
                        keep_ranked(share.kept_locators_of(query, wanted), share.kept_distances_of(query, wanted),
                                    share.kept_counts[query], share.thresholds[query], round.locator_of(entry),
                                    distance);
                }
            };
            quad<scan_payload_t> contenders;
            quad<key_t> contender_keys;
            std::size_t filled = 0;
            for (std::size_t row = round.first_row; row != round.end_row; ++row) {
                bool contends = false;
                for (std::size_t query = 0; query != count && !contends; ++query)
                    contends = distance_of(query, row) < share.thresholds[query];
                if (!contends) continue;
                contenders[filled] = static_cast<scan_payload_t>(row);
                if (filtered_k) contender_keys[filled] = round.key_of(row);
                if (++filled != quad_lanes_k) continue;
                ask_quad(admits, std::span<key_t const, quad_lanes_k>(contender_keys),
                         std::span<scan_payload_t const, quad_lanes_k>(contenders), keep_entry);
                filled = 0;
            }
            with_static_extent<quad_lanes_k>(filled, [&]<std::size_t extent_>() noexcept {
                ask_quad(admits, std::span<key_t const, extent_>(contender_keys.data(), extent_),
                         std::span<scan_payload_t const, extent_>(contenders.data(), extent_), keep_entry);
            });
            settle_predicate(admits, keep_entry);
        };

        // Every query merges the threads' rankings into its ranking, the nearest kept, ascending,
        // and each kept entry then reads its key.
        std::size_t found = 0;
        auto merge_shares = [&](std::span<scan_share_t const> shares) noexcept -> status_t {
            growing_buffer<shard_node_t, scratch_allocator_t> ranked {scratch_allocator_t {executor.arena(0)}};
            if (failed(ranked.resize_uninitialized(count * wanted))) return status_code_t::out_of_memory_k;
            for (std::size_t query = 0; query != count; ++query) {
                shard_node_t* const query_locators = ranked.data() + query * wanted;
                score_type_* const query_distances = distances.data() + query * wanted;
                std::size_t written = 0;
                for (scan_share_t const& share : shares)
                    for (std::size_t slot = query * wanted; slot != query * wanted + share.kept_counts[query]; ++slot)
                        written = merge_ranked(std::span<shard_node_t>(query_locators, wanted),
                                               std::span<score_type_>(query_distances, wanted), written,
                                               share.kept_locators[slot],
                                               static_cast<score_type_>(share.kept_distances[slot]));
                counts[query] = written;
                found += written;
            }
            status_t resolved = status_code_t::success_k;
            auto resolve_key = [&](std::size_t match, std::size_t thread, std::size_t) noexcept {
                if (match % wanted >= counts[match / wanted]) return;
                if (failed(atomic_ref<status_code_t>(resolved.code).load(std::memory_order_relaxed))) return;
                shard_node_t const locator = ranked[match];
                part_t const& part = parts_[locator.shard];
                auto const [key_row, key_status] = read_(executor, thread, locator.shard,
                                                         row_offset_(part, nvme_purpose_t::key_k, locator.node),
                                                         part.key_row_bytes);
                if (succeeded(key_status)) {
                    keys[match] = safegraphs_widened_key<key_t>(key_row, part.key_dtype);
                    return;
                }
                keep_first_failure<atomic_ref>(resolved, key_status);
            };
            if (status_t const fanned = executor.for_tasks(count * wanted, resolve_key); failed(fanned)) return fanned;
            return resolved;
        };
        status_t const scanned = scan_runs_<key_reads_k>(count, wanted, {}, predicate, make_metric, query_of, executor,
                                                         rank_round, merge_shares);
        if (failed(scanned)) return {{}, scanned};
        search_result_t result;
        result.count = found;
        result.computed_distances = size() * count;
        return {result, status_code_t::success_k};
    }

    /**
     *  @brief The containment sibling of @c scan: every entry read once beside its key and scored
     *      against every query, each entry strictly closer to a query than its reach handed to
     *      @p outputs on the reading thread instead of ranked.
     *
     *  Takes what @ref scan takes but the rankings and the filters, which @p outputs applies.
     *
     *  @param[in] reaches Every query's exclusive distance bound, one per query.
     *  @param[in] make_metric Builds the metric of one query slot, as @ref scan takes it.
     *  @param[in] query_of Builds the query of one batch query, as @ref scan takes it.
     *  @param[in] outputs Takes a quad of one query's entries within reach as <tt>outputs(thread,
     *      query, keys, values, distances) noexcept</tt>, three spans of one static extent in run
     *      order, the codec's views read only during the call alone.
     *  @param[in,out] executor The threads, their queues and their scratch; held for the call.
     *
     *  A failed read stops the call, which answers @c io_k.
     *
     *  @par Statuses:
     *  - @c uninitialized_k No part is viewed, or @p executor holds no threads or pool workers.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read finds its queue
     *    full.
     *  - @c config_mismatch_k A medium the queues cannot read.
     */
    template <typename make_metric_type_, typename query_of_type_, typename outputs_type_>
    expected<search_result_t> scan_within(std::span<distance_t const> reaches, make_metric_type_&& make_metric,
                                          query_of_type_&& query_of, outputs_type_&& outputs,
                                          executor_t& executor) noexcept {
        using query_t =
            typename std::invoke_result_t<query_of_type_&, std::size_t, scratch_allocator_t const&>::value_t;
        std::size_t const count = reaches.size();
        if (parts_.empty()) return {{}, status_code_t::uninitialized_k};
        if (!count || !size()) return {{}, status_code_t::success_k};

        // Every query's entries within reach of a round go out a quad at a time.
        auto output_round = [&](std::size_t thread, scan_share_t& share, scan_round_t const& round,
                                std::span<query_t const>) noexcept {
            std::size_t const round_rows = round.end_row - round.first_row;
            for (std::size_t query = 0; query != count; ++query) {
                std::span<distance_t const> const distances =
                    to_span(share.round_distances).subspan(query * round_rows, round_rows);
                quad<key_t> within_keys;
                quad<value_view_t> within_values;
                quad<distance_t> within_distances;
                std::size_t filled = 0;
                auto output_quad = [&]<std::size_t extent_>() noexcept {
                    outputs(thread, query, std::span<key_t const, extent_>(within_keys.data(), extent_),
                            std::span<value_view_t const, extent_>(within_values.data(), extent_),
                            std::span<distance_t const, extent_>(within_distances.data(), extent_));
                };
                for (std::size_t row = 0; row != round_rows; ++row) {
                    if (!(distances[row] < reaches[query])) continue;
                    within_keys[filled] = round.key_of(round.first_row + row);
                    within_values[filled] = round(round.first_row + row);
                    within_distances[filled] = distances[row];
                    if (++filled != quad_lanes_k) continue;
                    output_quad.template operator()<quad_lanes_k>();
                    filled = 0;
                }
                with_static_extent<quad_lanes_k>(filled, output_quad);
            }
        };
        auto merge_nothing = [](std::span<scan_share_t const>) noexcept { return status_code_t::success_k; };
        dummy_predicate_t unfiltered;
        status_t const scanned = scan_runs_<nvme_key_reads_t::scored_k>(
            count, 0, reaches, unfiltered, make_metric, query_of, executor, output_round, merge_nothing);
        if (failed(scanned)) return {{}, scanned};
        search_result_t result;
        result.computed_distances = size() * count;
        return {result, status_code_t::success_k};
    }

    /**
     *  @brief Files every part's keys into @p resident_keys, reserved for them first, through one
     *      scan of every part's key column; a failure leaves it empty.
     *
     *  @par Statuses:
     *  - @c out_of_memory_k A table could not be allocated.
     *  - @c uninitialized_k @p executor holds no threads or pool workers.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c config_mismatch_k A medium the queues cannot read.
     *  - @c overflow_k A part holds more entries than 32-bit nodes reach, a staging region's byte
     *    count overflows, or a read finds its queue full.
     */
    status_t hold_keys(resident_keys_t& resident_keys, executor_t& executor) const noexcept {
        if constexpr (!std::same_as<node_id_t, u32_t>)
            for (part_t const& part : parts_)
                if (part.nodes > (std::numeric_limits<u32_t>::max)()) return status_code_t::overflow_k;
        if (status_t const reserved = resident_keys.reserve(parts_); failed(reserved)) return reserved;
        auto [call, call_status] = begin_scans_(executor);
        status_t failure = call_status;
        std::size_t tasks = 0;
        for (part_t const& part : parts_) tasks += divide_round_up<std::size_t>(part.nodes, run_rows_(part));
        auto scan_run = [&](std::size_t task, std::size_t thread, std::size_t) noexcept {
            if (failed(atomic_ref<status_code_t>(failure.code).load(std::memory_order_relaxed))) return;
            u32_t shard = 0;
            while (task >= divide_round_up<std::size_t>(parts_[shard].nodes, run_rows_(parts_[shard])))
                task -= divide_round_up<std::size_t>(parts_[shard].nodes, run_rows_(parts_[shard])), ++shard;
            part_t const& part = parts_[shard];
            std::size_t const first = task * run_rows_(part),
                              rows = min_of<std::size_t>(run_rows_(part), part.nodes - first);
            auto const [bytes, read_status] = read_(
                executor, thread, shard, row_offset_(part, nvme_purpose_t::key_k, static_cast<node_id_t>(first)),
                u64_t(rows) * part.key_row_bytes);
            if (failed(read_status)) return keep_first_failure<atomic_ref>(failure, read_status);
            for (std::size_t row = 0; row != rows; ++row)
                resident_keys.insert(shard,
                                     safegraphs_widened_key<key_t>(bytes + row * part.key_row_bytes, part.key_dtype),
                                     static_cast<u32_t>(first + row));
        };
        if (succeeded(failure))
            if (status_t const fanned = executor.for_tasks(tasks, scan_run); failed(fanned)) failure = fanned;
        if (failed(failure)) resident_keys.reset();
        return failure;
    }

    /**
     *  @brief The entries stored under every key of @p keys, probed in the key table and confirmed
     *      by one key read apiece.
     *
     *  @param[in] keys The keys to count, repeats and absent ones included.
     *  @param[out] entries The entries under each key, parallel to @p keys; zero means absent.
     *  @param[in,out] executor The threads, their queues and their scratch; held for the call.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k @p entries and @p keys differ in length, or a medium the queues
     *    cannot read.
     *  - @c unsupported_k No key table is held.
     *  - @c uninitialized_k No part is viewed, or @p executor holds no threads or pool workers.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read finds its queue
     *    full.
     */
    status_t count(std::span<key_t const> keys, std::span<std::size_t> entries, executor_t& executor) const noexcept {
        if (entries.size() != keys.size()) return status_code_t::config_mismatch_k;
        if (parts_.empty()) return status_code_t::uninitialized_k;
        std::memset(entries.data(), 0, entries.size_bytes());
        if (keys.empty()) return status_code_t::success_k;
        auto [call, call_status] = begin_located_reads_(executor);
        if (failed(call_status)) return call_status;
        return lookup_keys_(keys, executor, [&](std::size_t, std::size_t position, shard_node_t) noexcept {
            atomic_ref<std::size_t>(entries[position]).store_add(1, std::memory_order_relaxed);
        });
    }

    /**
     *  @brief The batched @ref count reduced to one in @p entries where a key of @p keys holds any
     *      entry, zero where it holds none.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k @p entries and @p keys differ in length, or a medium the queues
     *    cannot read.
     *  - @c unsupported_k No key table is held.
     *  - @c uninitialized_k No part is viewed, or @p executor holds no threads or pool workers.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read finds its queue
     *    full.
     */
    status_t contains(std::span<key_t const> keys, std::span<std::size_t> entries,
                      executor_t& executor) const noexcept {
        if (status_t const counted = count(keys, entries, executor); failed(counted)) return counted;
        for (std::size_t& entry : entries) entry = entry ? 1 : 0;
        return status_code_t::success_k;
    }

    /**
     *  @brief Up to @p wanted values of every key of @p keys, and every key's true total: one
     *      lookup as @ref count takes it, then one value-row read per kept entry.
     *
     *  @param[in] keys The keys to export, repeats and absent ones included.
     *  @param[out] entries The true total under each key, parallel to @p keys; above @p wanted when
     *      its values truncated, zero when absent.
     *  @param[in] wanted Values kept per key, a key holding more keeping its earliest ones, in
     *      shard and node order.
     *  @param[in,out] executor The threads, their queues and their scratch; held for the call.
     *  @param[in] on_value Takes every kept value as <tt>on_value(position, rank, thread,
     *      view)</tt>, the codec's view read only during the call alone, on the executor thread
     *      that read it, in no particular order.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k @p entries and @p keys differ in length, or a medium the queues
     *    cannot read.
     *  - @c unsupported_k No key table is held.
     *  - @c uninitialized_k No part is viewed, or @p executor holds no threads or pool workers.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read finds its queue
     *    full.
     */
    template <typename on_value_type_>
    status_t get(std::span<key_t const> keys, std::span<std::size_t> entries, std::size_t wanted, executor_t& executor,
                 on_value_type_&& on_value) const noexcept {
        if (entries.size() != keys.size()) return status_code_t::config_mismatch_k;
        if (parts_.empty()) return status_code_t::uninitialized_k;
        std::memset(entries.data(), 0, entries.size_bytes());
        if (keys.empty()) return status_code_t::success_k;
        auto [call, call_status] = begin_located_reads_(executor);
        if (failed(call_status)) return call_status;

        // The entries of every key, listed in part and node order, so the earliest come first.
        scratch_allocator_t const scratch {executor.arena(0)};
        growing_buffer<std::size_t, scratch_allocator_t> starts {scratch};
        growing_buffer<shard_node_t, scratch_allocator_t> listed {scratch};
        if (failed(starts.resize(keys.size() + 1))) return status_code_t::out_of_memory_k;
        if (status_t const scanned = nvme_list_entries(keys, to_writable_span(starts), listed, executor,
                                                       [&](std::span<key_t const> scanned, auto&& on_hit) noexcept {
                                                           return lookup_keys_(scanned, executor, on_hit);
                                                       });
            failed(scanned))
            return scanned;
        for (std::size_t position = 0; position != keys.size(); ++position)
            entries[position] = starts[position + 1] - starts[position];

        status_t failure = status_code_t::success_k;
        auto read_value = [&](std::size_t read, std::size_t thread, std::size_t) noexcept {
            std::size_t const position = read / wanted, rank = read % wanted;
            if (rank >= min_of(entries[position], wanted)) return;
            if (failed(atomic_ref<status_code_t>(failure.code).load(std::memory_order_relaxed))) return;
            shard_node_t const locator = listed[starts[position] + rank];
            part_t const& part = parts_[locator.shard];
            std::size_t const bytes = static_cast<std::size_t>(
                row_length_(part, nvme_purpose_t::score_k, locator.node));
            auto const [fetched, read_status] = read_(executor, thread, locator.shard,
                                                      row_offset_(part, nvme_purpose_t::score_k, locator.node), bytes);
            if (succeeded(read_status)) {
                on_value(position, rank, thread, codec_t {}.view(bytes_view_t {fetched, bytes}));
                return;
            }
            keep_first_failure<atomic_ref>(failure, read_status);
        };
        if (status_t const fanned = executor.for_tasks(keys.size() * wanted, read_value); failed(fanned)) return fanned;
        return failure;
    }

    /**
     *  @brief The keys and values of @p keys.size() entries from entry @p first on, numbered across
     *      the parts in part and node order: one key-row and one value-row read per entry, spread
     *      over the executor's threads.
     *
     *  @param[in] first The first entry read; every entry read must lie before @ref size.
     *  @param[out] keys The key of every entry read, in entry order.
     *  @param[in,out] executor The threads, their queues and their scratch; held for the call.
     *  @param[in] on_value Takes every entry's value as <tt>on_value(entry, thread, view)</tt>,
     *      @c entry counted from @p first, the codec's view read only during the call, on the
     *      executor thread that read it, in no particular order.
     *
     *  @par Statuses:
     *  - @c uninitialized_k No part is viewed, or @p executor holds no threads or pool workers.
     *  - @c config_mismatch_k The entries run past @ref size, or a medium the queues cannot read.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read finds its queue
     *    full.
     */
    template <typename on_value_type_>
    status_t read_entries(std::size_t first, std::span<key_t> keys, executor_t& executor,
                          on_value_type_&& on_value) const noexcept {
        if (parts_.empty()) return status_code_t::uninitialized_k;
        if (first + keys.size() > size()) return status_code_t::config_mismatch_k;
        if (keys.empty()) return status_code_t::success_k;
        auto [call, call_status] = begin_scans_(executor);
        if (failed(call_status)) return call_status;
        status_t failure = status_code_t::success_k;
        auto read_entry = [&](std::size_t entry, std::size_t thread, std::size_t) noexcept {
            if (failed(atomic_ref<status_code_t>(failure.code).load(std::memory_order_relaxed))) return;
            u32_t shard = 0;
            std::size_t node = first + entry;
            while (node >= parts_[shard].nodes) node -= parts_[shard].nodes, ++shard;
            part_t const& part = parts_[shard];
            node_id_t const id = static_cast<node_id_t>(node);
            auto const [key_bytes, key_status] = read_(
                executor, thread, shard, row_offset_(part, nvme_purpose_t::key_k, id), part.key_row_bytes);
            status_t read_status = key_status;
            if (succeeded(read_status)) {
                keys[entry] = safegraphs_widened_key<key_t>(key_bytes, part.key_dtype);
                std::size_t const bytes = static_cast<std::size_t>(row_length_(part, nvme_purpose_t::score_k, id));
                auto const [fetched, value_status] = read_(executor, thread, shard,
                                                           row_offset_(part, nvme_purpose_t::score_k, id), bytes);
                read_status = value_status;
                if (succeeded(read_status)) {
                    on_value(entry, thread, codec_t {}.view(bytes_view_t {fetched, bytes}));
                    return;
                }
            }
            keep_first_failure<atomic_ref>(failure, read_status);
        };
        if (status_t const fanned = executor.for_tasks(keys.size(), read_entry); failed(fanned)) return fanned;
        return failure;
    }

#pragma region Cursor Reads

    /** Entries part @p part holds, its node IDs below it. */
    node_id_t part_size(std::size_t part) const noexcept { return parts_[part].nodes; }

    /**
     *  @brief The earliest entry of every key of @p keys, in part then node order as @ref get
     *      orders them, through one lookup as @ref count takes it.
     *
     *  @param[in] keys The keys to locate, repeats and absent ones included.
     *  @param[out] locators The earliest entry under each key, parallel to @p keys; a key held
     *      nowhere gets the part @ref shards_count.
     *  @param[in,out] executor The threads, their queues and their scratch; held for the call.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k @p locators and @p keys differ in length, or a medium the queues
     *    cannot read.
     *  - @c unsupported_k No key table is held.
     *  - @c uninitialized_k No part is viewed, or @p executor holds no threads or pool workers.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read overfills its queue's
     *    queue of reads.
     */
    status_t find_first(std::span<key_t const> keys, std::span<shard_node_t> locators,
                        executor_t& executor) const noexcept {
        if (locators.size() != keys.size()) return status_code_t::config_mismatch_k;
        if (parts_.empty()) return status_code_t::uninitialized_k;
        if (keys.empty()) return status_code_t::success_k;
        auto [call, call_status] = begin_located_reads_(executor);
        if (failed(call_status)) return call_status;
        return nvme_find_first<atomic_ref>(keys, locators, parts_, executor,
                                           [&](std::span<key_t const> scanned, auto&& on_hit) noexcept {
                                               return lookup_keys_(scanned, executor, on_hit);
                                           });
    }

    /**
     *  @brief The keys of the entries @p nodes locates, in any order and with repeats: the key rows
     *      sorted by locator, rows whose blocks touch merged into one read of at most a staging
     *      buffer, as many in flight as the queues hold.
     *
     *  @param[in] nodes The entries to read, each below its part's @ref part_size.
     *  @param[out] keys The key of every entry, parallel to @p nodes.
     *  @param[in,out] executor The threads, their queues and their scratch; held for the call.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k @p keys and @p nodes differ in length, or a medium the queues cannot
     *    read.
     *  - @c uninitialized_k No part is viewed, or @p executor holds no threads or pool workers.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read overfills its queue's
     *    queue of reads.
     *  - @c io_k A key read came back short.
     */
    status_t read_keys(std::span<shard_node_t const> nodes, std::span<key_t> keys,
                       executor_t& executor) const noexcept {
        if (keys.size() != nodes.size()) return status_code_t::config_mismatch_k;
        if (parts_.empty()) return status_code_t::uninitialized_k;
        if (nodes.empty()) return status_code_t::success_k;
        auto [call, call_status] = begin_located_reads_(executor);
        if (failed(call_status)) return call_status;
        return nvme_read_located<atomic_ref>(
            executor, media_, staging_bytes_(media_, parts_), nodes,
            [&](std::size_t position) noexcept { return row_extent_(nodes[position], nvme_purpose_t::key_k); },
            [&](std::size_t, std::size_t position, bytes_view_t row) noexcept {
                keys[position] = safegraphs_widened_key<key_t>(row.data(), parts_[nodes[position].shard].key_dtype);
            });
    }

    /**
     *  @brief The neighbors rows of the entries @p entries locates, read as @ref read_keys reads
     *      keys, every row's run placed from the directories alone, with no I/O.
     *
     *  Each thread writes its rows' fixed runs, so the runs stay in entry order.
     *
     *  @param[in] entries The entries to expand, each below its part's @ref part_size.
     *  @param[out] offsets The prefix sums of the rows' lengths, one more than @p entries: where
     *      each entry's run starts in @p neighbors, then the end of the last.
     *  @param[out] neighbors Every entry's neighbor IDs end to end, resized to the last offset;
     *      an ID at or past its part's @ref part_size is a sentinel.
     *  @param[in,out] executor The threads, their queues and their scratch; held for the call.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k @p offsets is not one longer than @p entries, or a medium the queues
     *    cannot read.
     *  - @c uninitialized_k No part is viewed, or @p executor holds no threads or pool workers.
     *  - @c out_of_memory_k @p neighbors could not grow.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read overfills its queue's
     *    queue of reads.
     *  - @c io_k A neighbors read came back short.
     */
    template <typename neighbors_allocator_type_>
    status_t read_neighbors(std::span<shard_node_t const> entries, std::span<std::size_t> offsets,
                            growing_buffer<node_id_t, neighbors_allocator_type_>& neighbors,
                            executor_t& executor) const noexcept {
        if (offsets.size() != entries.size() + 1) return status_code_t::config_mismatch_k;
        if (parts_.empty()) return status_code_t::uninitialized_k;
        offsets[0] = 0;
        for (std::size_t position = 0; position != entries.size(); ++position)
            offsets[position + 1] = offsets[position] +
                                    static_cast<std::size_t>(row_length_(parts_[entries[position].shard],
                                                                         nvme_purpose_t::expand_k,
                                                                         entries[position].node) /
                                                             sizeof(node_id_t));
        if (failed(neighbors.resize_uninitialized(offsets.back()))) return status_code_t::out_of_memory_k;
        if (!offsets.back()) return status_code_t::success_k;
        auto [call, call_status] = begin_located_reads_(executor);
        if (failed(call_status)) return call_status;
        return nvme_read_located<atomic_ref>(
            executor, media_, staging_bytes_(media_, parts_), entries,
            [&](std::size_t position) noexcept { return row_extent_(entries[position], nvme_purpose_t::expand_k); },
            [&](std::size_t, std::size_t position, bytes_view_t row) noexcept {
                std::memcpy(neighbors.data() + offsets[position], row.data(), row.size());
            });
    }

#pragma endregion Cursor Reads

#pragma region Health

    using reachability_t = util::reachability_t;

    /**
     *  @brief Reachability of every part from one drawn root each, the root's strong component
     *      and the islands outside it, as @c nvme_audit_reachability audits a part.
     *
     *  A part of N rows holds four byte columns and three bitsets of N bits from the first thread's
     *  arena, the widest part's reused by every part. A level reads its rows' neighbors in ID
     *  order, rows whose blocks touch merged into one read of at most a staging buffer, as many in
     *  flight as the queues hold, each row located through the neighbors directory.
     *
     *  @param[in,out] executor The threads, their queues and their scratch; held for the call.
     *
     *  @par Statuses:
     *  - @c uninitialized_k No part is viewed, or @p executor holds no threads or pool workers.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read finds its queue
     *    full.
     *  - @c config_mismatch_k A medium the queues cannot read.
     *  - @c io_k A neighbors read came back short.
     */
    expected<reachability_t> health(executor_t& executor) const noexcept {
        if (parts_.empty()) return {{}, status_code_t::uninitialized_k};
        node_id_t widest = 0;
        for (part_t const& part : parts_) widest = max_of(widest, part.nodes);
        auto [call, call_status] = begin_located_reads_(executor);
        if (failed(call_status)) return {{}, call_status};
        audit_columns_t const columns = audit_columns_t::carve(executor.arena(0), widest);
        if (!columns.bitset_words) return {{}, status_code_t::out_of_memory_k};
        reachability_t result;
        for (u32_t shard = 0; shard != parts_.size(); ++shard) {
            part_t const& part = parts_[shard];
            // A task spans a scan chunk of the widest rows, enough for the threads to balance.
            std::size_t const run_nodes = max_of<std::size_t>(
                scan_chunk_bytes_k / (std::size_t {part.connectivity} * sizeof(node_id_t)), 1);
            auto neighbors_extent = [&](std::size_t node) noexcept {
                return row_extent_({shard, static_cast<node_id_t>(node)}, nvme_purpose_t::expand_k);
            };
            auto const [audited, status] = nvme_audit_reachability<node_id_t, atomic_ref>(
                executor, media_, staging_bytes_(media_, parts_), columns, part.nodes, part.connectivity, run_nodes,
                neighbors_extent);
            if (failed(status)) return {{}, status};
            result += audited;
        }
        return {result, status_code_t::success_k};
    }

#pragma endregion Health

#pragma region Sample

    /**
     *  @brief Draws up to @p outputs' length entries around the focus keys, or across every part
     *      without any, and assigns them three coordinates among the shown points of @p inputs, as
     *      the RAM index samples the graph the parts were saved from.
     *
     *  The plan draws and places on executor thread zero, the pool thread its queue answers,
     *  inside one call holding the media, and every verb of its source blocks until its round
     *  lands. One key lookup lists the entries of the shown and focus keys before the plan, and one
     *  more counts each draw's ordinal after it. Scoring reads one round per @ref connectivity
     *  nodes: the query's value, then a value and a key per node, so most keys a later draw wants
     *  arrive with its distance.
     *
     *  @param[in] inputs The shown points, their coordinates and the focus keys.
     *  @param[out] outputs The draws, as many as its keys hold.
     *  @param[in] config The seed and the regions' breadth.
     *  @param[in] make_metric Builds the call's metric, as @ref search takes it.
     *  @param[in] query_of Turns a stored value into a query, as <tt>query_of(view,
     *      scratch_allocator) noexcept → expected<query></tt>.
     *  @param[in,out] executor The threads, their queues and their scratch; held for the call.
     *  @param[in] coordinates_of Writes a stored value's fixed coordinates from its view into
     *      three floats, or is @c no_fixed_coordinates_t, so they are solved from distances.
     *  @param[in] make_seeding Builds the metric whose sketches every greedy walk follows first,
     *      as @ref search takes it, before the call's metric walks on from where it stopped.
     *
     *  @par Statuses:
     *  - @c uninitialized_k No part is viewed, or @p executor holds no threads or pool workers.
     *  - @c shape_mismatch_k An output's or the shown coordinates' length disagrees.
     *  - @c out_of_memory_k The arenas cannot hold the scratch.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c config_mismatch_k A medium the queues cannot read.
     *  - @c unsupported_k Shown or focus keys, or draws, while no key table is held.
     *  - @c io_k A read came back short; the draws written stand, their later reads unscored.
     */
    template <typename make_metric_type_, typename query_of_type_, typename coordinates_type_ = no_fixed_coordinates_t,
              typename make_seeding_type_ = unseeded_factory_t>
        requires std::same_as<node_id_type_, u32_t>
    expected<sample_result_t> sample(sample_inputs<key_t> inputs, sample_outputs<key_t> outputs, sample_config_t config,
                                     make_metric_type_&& make_metric, query_of_type_&& query_of, executor_t& executor,
                                     coordinates_type_ const& coordinates_of = {},
                                     make_seeding_type_&& make_seeding = {}) const noexcept {
        using metric_t =
            typename std::invoke_result_t<make_metric_type_&, scratch_allocator_t const&, std::size_t>::value_t;
        using seeding_metric_t =
            typename std::invoke_result_t<make_seeding_type_&, scratch_allocator_t const&, std::size_t>::value_t;
        using source_t =
            nvme_sample_source<metric_t, std::remove_reference_t<query_of_type_>, coordinates_type_, seeding_metric_t>;
        using rows_t = typename source_t::rows_t;
        std::size_t const width = connectivity();
        auto draw = [&](rows_t const& rows) noexcept -> expected<sample_result_t> {
            scratch_allocator_t const scratch {executor.arena(0)};
            auto [metric, metric_status] = make_metric(scratch, width);
            if (failed(metric_status)) return {{}, metric_status};
            auto [seeding_metric, seeding_status] = make_seeding(scratch, width);
            if (failed(seeding_status)) return {{}, seeding_status};
            growing_buffer<distance_t, scratch_allocator_t> drained {scratch};
            if (failed(drained.resize_uninitialized(width))) return {{}, status_code_t::out_of_memory_k};
            source_t const source {
                *this, executor, metric, query_of, coordinates_of, rows, to_writable_span(drained), &seeding_metric};
            return nvme_draw_sample(source, inputs, outputs, config, executor, *rows.failure);
        };
        return nvme_sample<key_t, node_id_t>(
            executor, media_, media_list_key_, parts_, width, scan_buffer_bytes_(), inputs, outputs.keys.size(), config,
            [&](std::span<key_t const> scanned, auto&& on_hit) noexcept {
                return lookup_keys_(scanned, executor, on_hit);
            },
            draw);
    }

#pragma endregion Sample

  private:
    using scratch_allocator_t = arena_allocator<byte_t, forkunion_allocator_t>;

    /** One thread's part of an exact scan, on its own arena: every query's ranking, a max-heap of
     *  locators beside their distances, how many each holds and its farthest once full, and one
     *  round's @b [queries,rows] distances. */
    struct scan_share_t {
        growing_buffer<shard_node_t, scratch_allocator_t> kept_locators;
        growing_buffer<distance_t, scratch_allocator_t> kept_distances;
        growing_buffer<u32_t, scratch_allocator_t> kept_counts;
        growing_buffer<distance_t, scratch_allocator_t> thresholds;
        growing_buffer<distance_t, scratch_allocator_t> round_distances;
        status_t failure = status_code_t::success_k;

        explicit scan_share_t(scratch_allocator_t const& allocator) noexcept
            : kept_locators(allocator), kept_distances(allocator), kept_counts(allocator), thresholds(allocator),
              round_distances(allocator) {}

        /** Sizes rankings of @p wanted for @p queries, every one empty, and rounds of @p rows. */
        status_t reserve(std::size_t queries, std::size_t wanted, std::size_t rows) noexcept {
            if (failed(kept_locators.resize_uninitialized(queries * wanted)) ||
                failed(kept_distances.resize_uninitialized(queries * wanted)) || failed(kept_counts.resize(queries)) ||
                failed(thresholds.resize_uninitialized(queries)) ||
                failed(round_distances.resize_uninitialized(queries * rows)))
                return status_code_t::out_of_memory_k;
            for (distance_t& threshold : thresholds) threshold = unbounded_radius<distance_t>();
            return status_code_t::success_k;
        }

        /** Query @p query 's ranking of @p wanted, as @ref keep_ranked keeps it. */
        std::span<shard_node_t> kept_locators_of(std::size_t query, std::size_t wanted) noexcept {
            return {kept_locators.data() + query * wanted, wanted};
        }
        std::span<distance_t> kept_distances_of(std::size_t query, std::size_t wanted) noexcept {
            return {kept_distances.data() + query * wanted, wanted};
        }
    };

    using candidates_allocator_t = arena_allocator<scored_node_t, forkunion_allocator_t>;
    using results_array_t = sorted_buffer<scored_node_t, typename scored_node_t::closer_t, candidates_allocator_t>;

    /** What the codec's @c view views a fetched value row as. */
    using value_view_t = typename codec_t::view_t;

    /** 8-ary: eight scored nodes of the narrowest distances fill one cache line per level scan. */
    using frontier_queue_t = max_heap_dary<8, scored_node_t, typename scored_node_t::further_t, candidates_allocator_t>;
    using visited_set_t = growing_hash_set<node_id_t, std::hash<node_id_t>, scratch_allocator_t>;

    /** A ragged column's row starts in its own elements, then its end, a few bits a row. */
    using directory_t = st::immutable_elias_fano<u64_t, forkunion_allocator<u64_t>, row_kit_type_>;

  public:

    /** Bytes of the key rows one scan read covers, and of the offsets one directory chunk
     *  streams. */
    inline static constexpr std::size_t scan_chunk_bytes_k = std::size_t {1} << 20;

#pragma region Parts

    /** Where one part keeps its columns, its ragged ones located through directories of their row
     *  starts. */
    struct part_t {

        /** Rows the part holds; neighbor IDs at or past it are sentinels. */
        node_id_t nodes = 0;

        /** Neighbor IDs of the widest neighbors row, at least one: a fixed-degree column's width,
         *  or the longest ragged row. */
        u32_t connectivity = 0;

        /** Bytes of one key row. */
        u32_t key_row_bytes = 0;

        /** The key column's dtype, which @ref safegraphs_widened_key reads each row as. */
        dtype_t key_dtype = dtype_t::unknown_k;

        /** Bytes of one value element, the unit the value directory counts in. */
        u32_t value_element_bytes = 0;

        /** Bytes of the widest value row, or of every one when the codec's values are fixed. */
        u64_t value_row_bytes = 0;

        /** Where row zero of the key column starts, in bytes from the part's own start. */
        u64_t keys_begin = 0;

        /** Where row zero of the value column starts. */
        u64_t values_begin = 0;

        /** Where row zero of the neighbors column starts. */
        u64_t neighbors_begin = 0;

        /** Every value row's start in elements, then the column's end; empty when the values are
         *  fixed. */
        directory_t value_starts;

        /** Every neighbors row's start in IDs, then the column's end; empty for a fixed-degree
         *  column. */
        directory_t neighbor_starts;
    };

    /** Where row @p node of the column @p purpose reads starts in @p part, from the part's own
     *  start. */
    static u64_t row_offset_(part_t const& part, nvme_purpose_t purpose, node_id_t node) noexcept {
        switch (purpose) {
        case nvme_purpose_t::score_k:
            return part.values_begin + (part.value_starts.empty()
                                            ? u64_t(node) * part.value_row_bytes
                                            : part.value_starts.select(node) * part.value_element_bytes);
        case nvme_purpose_t::expand_k:
            return part.neighbors_begin + (part.neighbor_starts.empty() ? u64_t(node) * part.connectivity
                                                                        : part.neighbor_starts.select(node)) *
                                              sizeof(node_id_t);
        case nvme_purpose_t::key_k:
        case nvme_purpose_t::confirm_k: return part.keys_begin + u64_t(node) * part.key_row_bytes;
        }
        return 0;
    }

    /** Bytes of row @p node of the column @p purpose reads in @p part. */
    static u64_t row_length_(part_t const& part, nvme_purpose_t purpose, node_id_t node) noexcept {
        switch (purpose) {
        case nvme_purpose_t::score_k:
            return part.value_starts.empty() ? part.value_row_bytes
                                             : (part.value_starts.select(node + 1) - part.value_starts.select(node)) *
                                                   part.value_element_bytes;
        case nvme_purpose_t::expand_k:
            return (part.neighbor_starts.empty()
                        ? u64_t(part.connectivity)
                        : part.neighbor_starts.select(node + 1) - part.neighbor_starts.select(node)) *
                   sizeof(node_id_t);
        case nvme_purpose_t::key_k:
        case nvme_purpose_t::confirm_k: return part.key_row_bytes;
        }
        return 0;
    }

    /** The walker's spelling of @ref row_offset_, for the row @p flight reads. */
    static u64_t row_offset_(part_t const& part, nvme_purpose_t purpose,
                             nvme_flight<node_id_t> const& flight) noexcept {
        return row_offset_(part, purpose, flight.node);
    }

    /** The walker's spelling of @ref row_length_, for the row @p flight reads. */
    static u64_t row_length_(part_t const& part, nvme_purpose_t purpose,
                             nvme_flight<node_id_t> const& flight) noexcept {
        return row_length_(part, purpose, flight.node);
    }

    /** The read of @p node 's row in the column @p purpose reads, empty for an empty row. */
    nvme_extent_t row_extent_(shard_node_t node, nvme_purpose_t purpose) const noexcept {
        part_t const& part = parts_[node.shard];
        return {row_offset_(part, purpose, node.node), static_cast<u32_t>(row_length_(part, purpose, node.node)),
                static_cast<io_medium_id_t>(node.shard)};
    }

#pragma endregion Parts

  private:

#pragma region Walks

    /** One walk of one query over one shard: its candidates, its admitted set, its visited set, and
     *  the flights it waits on. */
    struct walk_t {

        /** Nodes scored so far, the best ascending. */
        results_array_t results;

        /** Nodes its query admitted so far, the best ascending; empty unless the query admits. */
        results_array_t admitted;

        /** Nodes worth expanding next. */
        frontier_queue_t frontier;

        /** Nodes already read for scoring; exact by design. */
        visited_set_t visited;

        /** Fetched score flights awaiting the next quad. */
        fu::limited_array<u32_t, quad_lanes_k> staged;

        /** Draws this walk's landmarks. */
        splitmix64_t random_generator;

        /** One landmark slot per seed it may take, carved with the walk: as many as it draws
         *  landmarks. */
        std::span<nvme_seed<node_id_t>> seed_slots;

        /** The seeds still to take ahead of its draws, front first: the nearest nodes its seeding
         *  walk found. */
        std::span<nvme_seed<node_id_t>> seeds;

        /** The shard walked, positional among the call's shards. */
        u32_t shard = 0;

        /** The query slot this walk belongs to. */
        u32_t query_slot = 0;

        /** Where the walk stands. */
        nvme_walk_stage_t stage = nvme_walk_stage_t::finished_k;

        /** What the walk scores by: the seeding metric first, where its query has one, and then
         *  the query's own metric from the seeds. */
        score_role_t role = score_role_t::search_k;

        explicit walk_t(scratch_allocator_t allocator) noexcept
            : results(candidates_allocator_t(allocator)), admitted(candidates_allocator_t(allocator)),
              frontier(candidates_allocator_t(allocator)), visited(allocator) {}
    };

    /** The sizes and shared words every thread of one call reads. */
    struct walk_shape_t {

        /** Queries of the batch. */
        std::size_t queries_count = 0;

        /** How many candidates each walk keeps. */
        std::size_t expansion_factor = 0;

        /** The queue sizes every walk starts from, at that breadth over the widest part's rows. */
        nvme_queue_sizes_t queue_sizes {};

        /** Flights one walk ever holds at once: its landmarks or one expansion and every neighbor
         *  it scores, and one expansion and its neighbors more per further hop in flight. */
        std::size_t walk_flights = 0;

        /** Queries a thread keeps in flight. */
        std::size_t queries_per_thread = 0;

        /** Hops each walk keeps in flight: the queue depth its thread's queries leave idle, one for
         *  a full batch. */
        std::size_t hops_per_walk = 1;

        /** Hop slots each walk's span holds: its own @c hops_per_walk, and past the batch's end the
         *  shares of every other query slot of its thread, which then sit idle. */
        std::size_t hop_slots = 1;

        /** Buffers per flight: two when keys are fetched beside values. */
        std::size_t buffers_per_flight = 1;

        /** Bytes every thread's arena carves for its walks, queries and flights. */
        std::size_t scratch_bytes = 0;

        /** Staging buffers every queue holds: @c buffers_per_flight per flight. */
        std::size_t buffers = 0;

        /** Bytes of one staging buffer: the covering read of the widest row any part holds. */
        std::size_t buffer_bytes = 0;

        /** The next query any thread takes. */
        std::size_t* cursor = nullptr;

        /** The first failure any thread hit, which stops every thread priming queries. */
        status_t* failure = nullptr;

        /** Nanoseconds per query from its first primed walk to its final write; empty collects
         *  none. */
        std::span<u64_t> latencies;
    };

    /** Bytes of one staging buffer over every part in @p parts: the covering read of the widest row
     *  any part holds. */
    static std::size_t staging_bytes_(std::span<medium_t const> media, std::span<part_t const> parts) noexcept {
        u64_t bytes = 0;
        for (std::size_t part = 0; part != parts.size(); ++part) {
            u64_t const block = block_bytes_of(media[part]);
            u64_t const neighbors_bytes = parts[part].connectivity * sizeof(node_id_t);
            bytes = max_of(bytes, max_of(max_of(nvme_covering_bytes(parts[part].value_row_bytes, block),
                                                nvme_covering_bytes(parts[part].key_row_bytes, block)),
                                         nvme_covering_bytes(neighbors_bytes, block)));
        }
        return static_cast<std::size_t>(bytes);
    }

    /** The shape of a walk of @p queries_count queries of @p query_type_ over every part in
     *  @p parts, each walk @p expansion_factor wide, on @p threads queues @p queue_depth reads
     *  deep, every query in flight staging @p staged_bytes. */
    template <typename query_type_>
    static walk_shape_t walk_shape_(std::span<medium_t const> media, std::span<part_t const> parts,
                                    std::size_t queue_depth, std::size_t threads, std::size_t queries_count,
                                    std::size_t expansion_factor, std::size_t staged_bytes) noexcept {
        using slice_t = arena_allocator<byte_t>;
        // Parts differ in their widest rows, so the widest of all sizes every walk.
        std::size_t const connectivity = nvme_widest_row(parts);
        walk_shape_t shape;
        shape.queries_count = queries_count;
        shape.expansion_factor = expansion_factor;
        shape.queue_sizes = nvme_queue_sizes(expansion_factor, connectivity);
        shape.buffers_per_flight = query_type_::key_reads_k == nvme_key_reads_t::scored_k ? 2 : 1;
        std::size_t const first_hop = nvme_first_hop(connectivity);
        std::size_t const hop_depth = parts.size() * first_hop * shape.buffers_per_flight;
        shape.queries_per_thread = min_of(max_of<std::size_t>(1, queue_depth / hop_depth),
                                          max_of<std::size_t>(1, divide_round_up(queries_count, threads)));
        shape.hops_per_walk = max_of<std::size_t>(1, queue_depth / (shape.queries_per_thread * hop_depth));
        shape.walk_flights = first_hop + (shape.hops_per_walk - 1) * (connectivity + 1);
        // Past the batch's end a walk inherits the flights of the query slots that went idle.
        shape.hop_slots = shape.hops_per_walk +
                          (shape.queries_per_thread - 1) * shape.walk_flights / (connectivity + 1);
        std::size_t const queries = shape.queries_per_thread, walks = queries * parts.size();
        std::size_t const flights = walks * shape.walk_flights;
        shape.buffers = flights * shape.buffers_per_flight;
        // What `query_walker::reserve` carves, slice by slice, after padding to the first boundary.
        std::size_t const results_bytes = slice_t::reserved_bytes(
            results_array_t::memory_usage(shape.queue_sizes.results));
        std::size_t const per_walk = results_bytes + (query_type_::admitting_k ? results_bytes : 0) +
                                     slice_t::reserved_bytes(
                                         frontier_queue_t::memory_usage(shape.queue_sizes.frontier)) +
                                     slice_t::reserved_bytes(visited_set_t::memory_usage(shape.queue_sizes.visited)) +
                                     slice_t::reserved_bytes(max_of(nvme_landmarks(connectivity), expansion_factor) *
                                                             sizeof(nvme_seed<node_id_t>));
        shape.scratch_bytes = walks * per_walk + slice_t::reserved_bytes(walks * sizeof(walk_t)) +
                              slice_t::reserved_bytes(queries * sizeof(query_type_)) +
                              queries * slice_t::reserved_bytes(staged_bytes) +
                              slice_t::reserved_bytes(queries * sizeof(nvme_query_slot_t)) +
                              slice_t::reserved_bytes(flights * sizeof(nvme_flight<node_id_t>)) +
                              slice_t::reserved_bytes(flights * sizeof(u32_t)) +
                              slice_t::reserved_bytes(walks * shape.hop_slots * sizeof(u32_t)) +
                              slice_t::reserved_bytes(shape.buffers * sizeof(io_request_t)) +
                              slice_t::reserved_bytes(shape.buffers * sizeof(io_completion_t)) + default_alignment_k;
        shape.buffer_bytes = staging_bytes_(media, parts);
        return shape;
    }

    /** Walks @p queries_count queries of @p query_type_, each @p expansion_factor wide, over every
     *  part in @p parts on @p media, the list of @p media_list_key, inside a call of its own. */
    template <typename query_type_>
    static expected<search_result_t> walk_queries_(std::span<medium_t const> media, media_list_key_t media_list_key,
                                                   std::span<part_t const> parts, executor_t& executor,
                                                   std::size_t queries_count, std::size_t expansion_factor,
                                                   typename query_type_::inputs_t const& inputs,
                                                   std::span<std::size_t const> counts) noexcept {
        std::size_t const queue_depth = nvme_call_depth(executor, media, parts);
        walk_shape_t const shape = walk_shape_<query_type_>(media, parts, queue_depth, executor.size(), queries_count,
                                                            expansion_factor, query_type_::staged_bytes(inputs));
        auto [call, call_status] = nvme_begin_call(executor, media, media_list_key, queue_depth, shape.scratch_bytes,
                                                   shape.buffers, shape.buffer_bytes);
        if (failed(call_status)) return {{}, call_status};
        if constexpr (query_type_::admitting_k)
            if (status_t const opened = open_predicate(*inputs.predicate, executor); failed(opened))
                return {{}, opened};
        return query_walker<nvme_parts_catalog, query_type_>::run_walks(media, parts, executor, shape, inputs, counts,
                                                                        {});
    }

    /** Opens the round of a primed @p query on its prepared query, which every walk of it then
     *  reuses, and its seeding round on the sketch of it. */
    template <typename query_type_>
    static void prime_scoring_(walk_shape_t const&, query_type_& query) noexcept {
        if (failed(query.status)) return;
        query.metric.reset(query.prepared);
        if constexpr (query_type_::seeded_k) query.seeding.reset(query.seeding.sketch_of(query.prepared));
    }

    /** Starts every walk of a seeded @p query by its seeding metric. */
    template <typename query_type_>
    static void prime_walk_(query_type_ const&, walk_t& walk) noexcept {
        walk.role = query_type_::seeded_k ? score_role_t::build_k : score_role_t::search_k;
    }

    /** The codec's view of the value fetched for the score @p flight of @p walker. */
    template <typename walker_type_>
    static value_view_t fetched_value_(walker_type_& walker, u32_t flight) noexcept {
        return codec_t {}.view(bytes_view_t {
            walker.fetched_row_(flight, nvme_purpose_t::score_k, flight),
            static_cast<std::size_t>(walker.row_bytes_(walker.flights_[flight], nvme_purpose_t::score_k))});
    }

    /** Hands the staged flights of @p walk to its query's metric as the codec's views of their
     *  fetched values, drains them within the stopping candidates' radius, at a refusal and once
     *  all are staged, lets an admitting query test them, releases them and ranks them through
     *  @p walker; a metric refusing a lone value saturates the walk. A seeding walk scores by the
     *  query's seeding metric and admits nothing. */
    template <typename walker_type_>
    [[gnu::always_inline]] static void score_staged_(walker_type_& walker, walk_t& walk) noexcept {
        using query_t = typename walker_type_::query_t;
        query_t& query = walker.queries_[walk.query_slot];
        if constexpr (query_t::seeded_k)
            if (walk.role == score_role_t::build_k) {
                std::size_t const scored_before = walker.telemetry_.computed_distances;
                score_staged_by_(walker, walk, query.seeding, std::false_type {});
                walker.telemetry_.computed_distances_in_seeding += walker.telemetry_.computed_distances - scored_before;
                return;
            }
        score_staged_by_(walker, walk, query.metric, std::bool_constant<query_t::admitting_k> {});
    }

    /** The body of @ref score_staged_ under @p metric, admitting through an admitting query where
     *  @p admitting_type_ holds. */
    template <typename walker_type_, typename metric_type_, typename admitting_type_>
    [[gnu::always_inline]] static void score_staged_by_(walker_type_& walker, walk_t& walk, metric_type_& metric,
                                                        admitting_type_) noexcept {
        using query_t = typename walker_type_::query_t;
        query_t& query = walker.queries_[walk.query_slot];
        // Full stopping candidates only take what beats their furthest member, so that member's
        // distance is the radius, and every distance an admitting query keeps stays exact.
        results_array_t const& stopping = query.stopping_candidates(walk);
        distance_t const radius = stopping.size() == walker.shape_.expansion_factor ? stopping.top().distance
                                                                                    : unbounded_radius<distance_t>();
        quad<distance_t> distances;
        std::size_t staged = 0, drained = 0;
        auto drain = [&]() noexcept {
            metric.drain(std::span<distance_t>(distances).subspan(drained, staged - drained), radius);
            drained = staged;
        };
        for (u32_t const flight : walk.staged) {
            if (metric.push(fetched_value_(walker, flight)) == metric_staging_t::refused_k) {
                drain();
                if (metric.push(fetched_value_(walker, flight)) == metric_staging_t::refused_k) break;
            }
            ++staged;
        }
        if (staged != drained) drain();
        walker.telemetry_.computed_distances += staged;
        quad<scored_node_t> scored_batch;
        for (std::size_t lane = 0; lane != staged; ++lane)
            scored_batch[lane] = scored_node_t {walker.flights_[walk.staged[lane]].node, distances[lane]};
        if constexpr (admitting_type_::value) walker.admit_scored_(walk, std::span(scored_batch).first(staged));
        bool const refused = staged != walk.staged.size();
        for (u32_t const flight : walk.staged) walker.release_flight_(flight);
        walk.staged.clear();
        std::span<scored_node_t> const scored = std::span(scored_batch).first(staged);
        network_sort(scored, typename scored_node_t::closer_t {});
        walker.rank_(walk, scored);
        if (refused) walker.saturate_(walk);
    }

    /** A query without a relation admits every contender. */
    template <typename walker_type_, std::size_t extent_>
    static void ask_relation_(walker_type_&, walk_t const&, std::span<u32_t const, extent_>,
                              std::span<admission_t, extent_> related) noexcept {
        for (admission_t& admission : related) admission = admission_t::admit_k;
    }

    /** Asks the walker's thread's relation about the values fetched for @p flights against the
     *  prepared query of the query behind @p walk, read straight from their buffers before they
     *  recycle. */
    template <typename walker_type_, std::size_t extent_>
        requires walker_type_::query_t::related_k
    static void ask_relation_(walker_type_& walker, walk_t const& walk, std::span<u32_t const, extent_> flights,
                              std::span<admission_t, extent_> related) noexcept {
        typename walker_type_::query_t& query = walker.queries_[walk.query_slot];
        std::array<value_view_t, extent_> values;
        for (std::size_t lane = 0; lane != extent_; ++lane) values[lane] = fetched_value_(walker, flights[lane]);
        for (admission_t& admission : related) admission = admission_t::admit_k;
        thread_predicate(*query.inputs.relation, walker.thread_)(
            query.prepared, std::span<value_view_t const, extent_>(values), related);
    }

#pragma endregion Walks

#pragma region Queries

    /** The queries of a batched search across the shards: each walk's candidates, or with a
     *  relation or a predicate its admitted set, merge into the query's ranking by locator, and the
     *  ranked locators resolve into keys once every walk finished. Each slot keeps one metric from
     *  the caller's factory and the prepared query of its current batch query. */
    template <typename make_metric_type_, typename query_of_type_, typename predicate_type_, typename relation_type_,
              typename score_type_, typename make_seeding_type_ = unseeded_factory_t>
    struct search_query {
        using key_t = key_type_;
        using metric_t =
            typename std::invoke_result_t<make_metric_type_&, scratch_allocator_t const&, std::size_t>::value_t;
        using seeding_metric_t =
            typename std::invoke_result_t<make_seeding_type_&, scratch_allocator_t const&, std::size_t>::value_t;
        inline static constexpr bool seeded_k = !std::is_same_v<seeding_metric_t, unseeded_t>;
        using query_t =
            typename std::invoke_result_t<query_of_type_&, std::size_t, scratch_allocator_t const&>::value_t;
        inline static constexpr bool related_k = !std::is_same_v<std::remove_cv_t<relation_type_>, dummy_predicate_t>;
        inline static constexpr bool filtered_k = !std::is_same_v<std::remove_cv_t<predicate_type_>, dummy_predicate_t>;

        /** A filtered query admits as it scores, so every scored entry's key is fetched beside its
         *  value. */
        inline static constexpr nvme_key_reads_t key_reads_k = filtered_k ? nvme_key_reads_t::scored_k
                                                                          : nvme_key_reads_t::outputs_k;
        inline static constexpr bool admitting_k = related_k || filtered_k;

        /** Candidates a metric stages per round: one quad of fetched values. */
        inline static constexpr std::size_t staging_k = 4;

        /** The batch every query of the call reads and writes. */
        struct inputs_t {
            make_metric_type_* make_metric = nullptr;
            query_of_type_* query_of = nullptr;
            predicate_type_* predicate = nullptr;
            relation_type_* relation = nullptr;
            std::size_t ranked = 0;
            std::size_t wanted = 0;
            std::span<key_t> keys;
            std::span<score_type_> distances;
            std::span<std::size_t> counts;
            make_seeding_type_* make_seeding = nullptr;
        };

        inputs_t const& inputs;
        scratch_allocator_t allocator;
        metric_t metric;
        seeding_metric_t seeding;
        query_t prepared {};
        status_t status = status_code_t::success_k;
        growing_buffer<shard_node_t, scratch_allocator_t> locators;
        growing_buffer<distance_t, scratch_allocator_t> ranked_distances;
        growing_buffer<key_t, scratch_allocator_t> resolved;
        std::size_t query_index = 0;
        std::size_t found = 0;

        search_query(inputs_t const& inputs, scratch_allocator_t allocator) noexcept
            : search_query(inputs, allocator, (*inputs.make_metric)(allocator, staging_k),
                           (*inputs.make_seeding)(allocator, staging_k)) {}

        /** Bytes one slot stages beyond the query itself: its ranking, distances and resolved
         *  keys. */
        static std::size_t staged_bytes(inputs_t const& inputs) noexcept {
            using slice_t = arena_allocator<byte_t>;
            return slice_t::reserved_bytes(inputs.ranked * sizeof(shard_node_t)) +
                   slice_t::reserved_bytes(inputs.ranked * sizeof(distance_t)) +
                   slice_t::reserved_bytes(inputs.ranked * sizeof(key_t));
        }

        status_t reserve(std::size_t, std::size_t) noexcept {
            if (failed(status)) return status;
            if (failed(locators.resize_uninitialized(inputs.ranked)) ||
                failed(ranked_distances.resize_uninitialized(inputs.ranked)) ||
                failed(resolved.resize_uninitialized(inputs.ranked)))
                return status_code_t::out_of_memory_k;
            return status_code_t::success_k;
        }
        void prime_query(std::size_t new_query_index) noexcept {
            query_index = new_query_index;
            found = 0;
            inputs.counts[query_index] = 0;
            auto [made, made_status] = (*inputs.query_of)(query_index, allocator);
            prepared = std::move(made);
            status = made_status;
        }
        results_array_t const& stopping_candidates(walk_t const& walk) const noexcept { return walk.results; }

        /** An admitting walk stops on what its query admitted, so the admitted set fills before it
         *  stops; a seeding walk admits nothing and stops on its candidates. */
        results_array_t const& stopping_candidates(walk_t const& walk) const noexcept
            requires admitting_k
        {
            return walk.role == score_role_t::build_k ? walk.results : walk.admitted;
        }
        void finish_walk(walk_t const& walk) noexcept {
            found = merge_search_results(to_span(stopping_candidates(walk)),
                                         nvme_shard_locators<node_id_t> {walk.shard}, to_writable_span(locators),
                                         to_writable_span(ranked_distances), found);
        }
        std::size_t output_count() const noexcept { return found; }
        shard_node_t output_locator(std::size_t output) const noexcept { return locators[output]; }
        void resolve_output_key(std::size_t output, key_t const& key) noexcept { resolved[output] = key; }
        status_t finish_query() noexcept {
            std::span<key_t> const keys = inputs.keys.subspan(query_index * inputs.wanted, inputs.wanted);
            std::span<score_type_> const distances = inputs.distances.subspan(query_index * inputs.wanted,
                                                                              inputs.wanted);
            std::size_t const written = min_of(found, inputs.wanted);
            for (std::size_t match = 0; match != written; ++match) {
                keys[match] = resolved[match];
                distances[match] = static_cast<score_type_>(ranked_distances[match]);
            }
            inputs.counts[query_index] = written;
            return status;
        }

      private:
        search_query(inputs_t const& inputs, scratch_allocator_t allocator, expected<metric_t>&& made,
                     expected<seeding_metric_t>&& seeding_made) noexcept
            : inputs(inputs), allocator(allocator), metric(std::move(made.value)),
              seeding(std::move(seeding_made.value)), status(failed(made.status) ? made.status : seeding_made.status),
              locators(allocator), ranked_distances(allocator), resolved(allocator) {}
    };

#pragma endregion Queries

#pragma region Scans

    /** Bytes of one staging buffer of a scan: a scan chunk's covering read, and any row a walk
     *  reads. */
    std::size_t scan_buffer_bytes_() const noexcept {
        u64_t bytes = staging_bytes_(to_span(media_), to_span(parts_));
        for (medium_t const& medium : media_)
            bytes = max_of(bytes, nvme_covering_bytes(scan_chunk_bytes_k, block_bytes_of(medium)));
        return static_cast<std::size_t>(bytes);
    }

    /** Begins a call of scans over every shard: one staging buffer per queue, read one at a
     *  time. */
    expected<nvme_call<executor_t>> begin_scans_(executor_t& executor) const noexcept {
        return nvme_begin_call(executor, to_span(media_), media_list_key_,
                               nvme_call_depth(executor, to_span(media_), to_span(parts_)), 0, 1, scan_buffer_bytes_());
    }

    /** Begins a call of located reads over every shard, as @ref nvme_read_located and the
     *  reachability audit read: a staging buffer per read in flight, each as wide as a walk's. */
    expected<nvme_call<executor_t>> begin_located_reads_(executor_t& executor) const noexcept {
        return nvme_begin_scans(executor, media_, media_list_key_, nvme_call_depth(executor, media_, parts_), 1, 0, 0,
                                staging_bytes_(media_, parts_));
    }

    /** Reads the @p bytes at @p begin of part @p part through thread @p thread 's queue into its
     *  staging @p buffer, blocking, and answers where they start in it; a short read answers
     *  @c io_k. */
    expected<byte_t const*> read_(executor_t& executor, std::size_t thread, u32_t part, u64_t begin, u64_t bytes,
                                  io_buffer_id_t buffer = 0) const noexcept {
        queue_t& queue = executor.queue(thread);
        medium_t const& medium = media_[part];
        u64_t const absolute = byte_base_of(medium) + begin;
        io_request_t const request = nvme_covering_read(absolute, bytes, block_bytes_of(medium), part, buffer, 0);
        if (status_t const enqueued = queue.enqueue_read(request); failed(enqueued)) return {nullptr, enqueued};
        if (status_t const submitted = queue.submit(io_wait_t::blocking_k); failed(submitted))
            return {nullptr, submitted};
        std::array<io_completion_t, 1> completions;
        u64_t const skipped = absolute - request.offset;
        if (!queue.poll_completions(completions) || completions[0].result < 0 ||
            static_cast<u64_t>(completions[0].result) < skipped + bytes)
            return {nullptr, status_code_t::io_k};
        return {queue.buffer(buffer) + skipped, status_code_t::success_k};
    }

    /** One round of rows a scan scores together: rows @c first_row up to @c end_row of a run of
     *  part @c shard from node @c first, whose value rows were fetched to @c values from the part's
     *  byte @c values_begin, and whose key rows, when read, were fetched to @c key_rows. */
    struct scan_round_t {
        part_t const& part;
        u32_t shard = 0;
        node_id_t first = 0;
        u64_t values_begin = 0;
        byte_t const* values = nullptr;
        byte_t const* key_rows = nullptr;
        std::size_t first_row = 0;
        std::size_t end_row = 0;

        /** The codec's view of row @p row of the run, as @ref score_queries reads it. */
        value_view_t operator()(std::size_t row) const noexcept {
            node_id_t const node = static_cast<node_id_t>(first + row);
            u64_t const offset = row_offset_(part, nvme_purpose_t::score_k, node) - values_begin;
            return codec_t {}.view(bytes_view_t {
                values + offset, static_cast<std::size_t>(row_length_(part, nvme_purpose_t::score_k, node))});
        }

        /** The key read beside row @p row of the run. */
        key_t key_of(std::size_t row) const noexcept {
            return safegraphs_widened_key<key_t>(key_rows + row * part.key_row_bytes, part.key_dtype);
        }

        /** Where row @p row of the run lives among the call's shards. */
        shard_node_t locator_of(std::size_t row) const noexcept { return {shard, static_cast<node_id_t>(first + row)}; }
    };

    /**
     *  @brief Reads every entry of every part once, in runs taken by the threads of @p executor,
     *      and scores each staged round of a run against all @p count queries into its thread's
     *      share, handed to @p on_round as <tt>on_round(thread, share, round, queries)</tt>.
     *
     *  Each share ranks @p wanted entries a query under thresholds starting at @p reaches, or
     *  unbounded when it is empty, and reserves the thread's @p predicate for a run's entries; key
     *  rows are fetched beside value rows only for @c scored_k. @p on_shares reads every share as
     *  <tt>on_shares(shares) noexcept → status_t</tt> while the call still holds the media, before
     *  they release. A failed read stops the call, which answers @c io_k.
     */
    template <nvme_key_reads_t key_reads_, typename predicate_type_, typename make_metric_type_,
              typename query_of_type_, typename on_round_type_, typename on_shares_type_>
    status_t scan_runs_(std::size_t count, std::size_t wanted, std::span<distance_t const> reaches,
                        predicate_type_& predicate, make_metric_type_& make_metric, query_of_type_& query_of,
                        executor_t& executor, on_round_type_&& on_round, on_shares_type_&& on_shares) const noexcept {
        using metric_t =
            typename std::invoke_result_t<make_metric_type_&, scratch_allocator_t const&, std::size_t>::value_t;
        using query_t =
            typename std::invoke_result_t<query_of_type_&, std::size_t, scratch_allocator_t const&>::value_t;
        std::size_t const entries = size(), threads = executor.size();
        // A chunk holds as many entries as a walk's default candidates.
        std::size_t const chunk_entries = default_expansion_factor(connectivity());
        auto [call, call_status] = nvme_begin_call(executor, to_span(media_), media_list_key_,
                                                   nvme_call_depth(executor, to_span(media_), to_span(parts_)), 0, 2,
                                                   scan_buffer_bytes_());
        if (failed(call_status)) return call_status;
        if (status_t const opened = open_predicate(predicate, executor); failed(opened)) return opened;

        // The queries build once and every thread reads them; a metric and a share belong to each
        // thread, on its own arena.
        arena_t& first_arena = executor.arena(0);
        query_t* const queries = arena_allocator<query_t, forkunion_allocator_t> {first_arena}.allocate(count);
        metric_t* const metrics = arena_allocator<metric_t, forkunion_allocator_t> {first_arena}.allocate(threads);
        scan_share_t* const shares = arena_allocator<scan_share_t, forkunion_allocator_t> {first_arena}.allocate(
            threads);
        if (!queries || !metrics || !shares) return status_code_t::out_of_memory_k;
        std::span<query_t const> const batch {queries, count};
        std::size_t built_queries = 0, built_metrics = 0, built_shares = 0;
        auto release = [&]() noexcept {
            std::destroy_n(queries, built_queries);
            std::destroy_n(metrics, built_metrics);
            std::destroy_n(shares, built_shares);
        };
        status_t built = status_code_t::success_k;
        for (; succeeded(built) && built_queries != count; ++built_queries) {
            auto [query, query_status] = query_of(built_queries, scratch_allocator_t {first_arena});
            new (queries + built_queries) query_t(std::move(query));
            built = query_status;
        }
        for (; succeeded(built) && built_metrics != threads; ++built_metrics) {
            auto [metric, metric_status] = make_metric(scratch_allocator_t {executor.arena(built_metrics)},
                                                       chunk_entries);
            new (metrics + built_metrics) metric_t(std::move(metric));
            built = metric_status;
        }
        for (; succeeded(built) && built_shares != threads; ++built_shares) {
            scan_share_t& share = *new (shares + built_shares)
                                      scan_share_t {scratch_allocator_t {executor.arena(built_shares)}};
            built = share.reserve(count, wanted, chunk_entries);
            if (succeeded(built) && !reaches.empty())
                std::memcpy(share.thresholds.data(), reaches.data(), reaches.size_bytes());
            if (succeeded(built)) built = reserve_predicate(thread_predicate(predicate, built_shares), chunk_entries);
            open_queries(metrics[built_shares], batch);
        }
        if (failed(built)) {
            release();
            return built;
        }

        // Reads one run of entries that fits a staging buffer, its value rows in buffer zero and
        // its key rows in buffer one, and scores it a staged round at a time.
        auto score_run = [&](std::size_t thread, u32_t shard, node_id_t first, node_id_t end) noexcept -> status_t {
            part_t const& part = parts_[shard];
            scan_share_t& share = shares[thread];
            std::size_t const staged = end - first;
            scan_round_t round {part, shard, first, row_offset_(part, nvme_purpose_t::score_k, first)};
            u64_t const values_end = row_offset_(part, nvme_purpose_t::score_k, end - 1) +
                                     row_length_(part, nvme_purpose_t::score_k, end - 1);
            auto const [values, values_status] = read_(executor, thread, shard, round.values_begin,
                                                       values_end - round.values_begin, 0);
            if (failed(values_status)) return values_status;
            round.values = values;
            if constexpr (key_reads_ == nvme_key_reads_t::scored_k) {
                auto const [key_rows, keys_status] = read_(executor, thread, shard,
                                                           row_offset_(part, nvme_purpose_t::key_k, first),
                                                           staged * part.key_row_bytes, 1);
                if (failed(keys_status)) return keys_status;
                round.key_rows = key_rows;
            }
            for (; round.first_row != staged; round.first_row = round.end_row) {
                round.end_row = score_queries(metrics[thread], batch, round, round.first_row, staged,
                                              to_span(share.thresholds), to_writable_span(share.round_distances));
                if (round.end_row == round.first_row) return status_code_t::out_of_memory_k;
                on_round(thread, share, round, batch);
            }
            return status_code_t::success_k;
        };

        // A chunk splits into runs at part ends and wherever its value bytes would outgrow a scan
        // read, every run holding at least one entry, which a staging buffer always fits.
        auto score_chunk = [&](std::size_t chunk, std::size_t thread, std::size_t) noexcept {
            scan_share_t& share = shares[thread];
            if (failed(share.failure)) return;
            std::size_t global = chunk * chunk_entries, shard = 0;
            std::size_t const chunk_end = min_of(global + chunk_entries, entries);
            std::size_t node = global;
            while (node >= parts_[shard].nodes) node -= parts_[shard].nodes, ++shard;
            while (global != chunk_end) {
                part_t const& part = parts_[shard];
                std::size_t const part_end = min_of<std::size_t>(part.nodes, node + chunk_end - global);
                u64_t const begin = row_offset_(part, nvme_purpose_t::score_k, static_cast<node_id_t>(node));
                std::size_t end = node + 1;
                for (; end != part_end; ++end) {
                    node_id_t const next = static_cast<node_id_t>(end);
                    u64_t const run_end = row_offset_(part, nvme_purpose_t::score_k, next) +
                                          row_length_(part, nvme_purpose_t::score_k, next);
                    if (run_end - begin > scan_chunk_bytes_k) break;
                }
                share.failure = score_run(thread, static_cast<u32_t>(shard), static_cast<node_id_t>(node),
                                          static_cast<node_id_t>(end));
                if (failed(share.failure)) return;
                global += end - node, node = end;
                if (node == part.nodes) node = 0, ++shard;
            }
        };
        status_t scanned = executor.for_tasks(divide_round_up(entries, chunk_entries), score_chunk);
        for (std::size_t thread = 0; succeeded(scanned) && thread != threads; ++thread)
            scanned = shares[thread].failure;
        if (succeeded(scanned)) scanned = on_shares(std::span<scan_share_t const>(shares, threads));
        release();
        return scanned;
    }

    /** Key rows of part @p part one scan read covers. */
    static std::size_t run_rows_(part_t const& part) noexcept {
        return max_of<std::size_t>(scan_chunk_bytes_k / part.key_row_bytes, 1);
    }

    /** Whether two keys are the same, by their bytes, whatever their type. */
    static bool same_key_(key_t const& first, key_t const& second) noexcept {
        return std::memcmp(&first, &second, sizeof(key_t)) == 0;
    }

    /**
     *  @brief Every entry under every key of @p keys, repeats included, as
     *      <tt>on_hit(thread, position, locator)</tt>, probed in the key table and confirmed by
     *      one key read apiece.
     *
     *  Runs inside a call that began located reads, its candidates in thread zero's arena.
     *
     *  @par Statuses:
     *  - @c unsupported_k No key table is held.
     *  - @c out_of_memory_k Thread zero's arena could not hold the candidates.
     *  - @c io_k A key read came back short.
     */
    template <typename on_hit_type_>
    status_t lookup_keys_(std::span<key_t const> keys, executor_t& executor, on_hit_type_&& on_hit) const noexcept {
        if (!resident_keys_ || resident_keys_->empty()) return status_code_t::unsupported_k;
        scratch_allocator_t const scratch {executor.arena(0)};
        growing_buffer<shard_node_t, scratch_allocator_t> candidates {scratch};
        growing_buffer<std::size_t, scratch_allocator_t> positions {scratch};
        bool refused = false;
        for (std::size_t position = 0; position != keys.size(); ++position)
            for (u32_t part = 0; part != parts_.size(); ++part)
                resident_keys_->find_each(part, keys[position], [&](node_id_t node) noexcept {
                    refused = refused || failed(candidates.push_back(shard_node_t {part, node})) ||
                              failed(positions.push_back(position));
                });
        if (refused) return status_code_t::out_of_memory_k;
        return nvme_read_located<atomic_ref>(
            executor, media_, staging_bytes_(media_, parts_), to_span(candidates),
            [&](std::size_t candidate) noexcept { return row_extent_(candidates[candidate], nvme_purpose_t::key_k); },
            [&](std::size_t thread, std::size_t candidate, bytes_view_t row) noexcept {
                shard_node_t const locator = candidates[candidate];
                key_t const stored = safegraphs_widened_key<key_t>(row.data(), parts_[locator.shard].key_dtype);
                if (same_key_(stored, keys[positions[candidate]])) on_hit(thread, positions[candidate], locator);
            });
    }

#pragma endregion Scans

#pragma region Sampling

    /** The query a seeding walk scores with: the sketch @c metric writes of a stored sequence as it
     *  lands. */
    template <typename seeding_metric_type_>
    struct sketch_query_of {
        seeding_metric_type_& metric;

        expected<typename seeding_metric_type_::query_view_t> operator()(value_view_t stored,
                                                                         scratch_allocator_t const&) const noexcept {
            return {metric.sketch_of(stored), status_code_t::success_k};
        }
    };

    /** Every part as SAMPLE reads it, each verb a blocking read on thread zero's queue, walked
     *  first by the sketches of @c seeding_metric where a call brings one, as @c a_sample_source
     *  has it. A failed read lands in @c rows.failure, and its verb answers nothing. */
    template <typename metric_type_, typename query_of_type_, typename coordinates_type_,
              typename seeding_metric_type_ = unseeded_t>
    struct nvme_sample_source {
        using key_t = key_type_;
        using node_id_t = node_id_type_;
        using shard_node_t = shard_node<node_id_t>;
        using rows_t = nvme_sample_rows<part_t, key_t, node_id_t, queue_t>;

        nvme_parts_catalog const& catalog;
        executor_t& executor;
        metric_type_& metric;
        query_of_type_& query_of;
        coordinates_type_ const& fixed_coordinates_of;
        rows_t rows;
        std::span<distance_t> drained;
        seeding_metric_type_* seeding_metric;

        std::span<node_id_t const> watermarks() const noexcept { return rows.watermarks_snapshot; }

        key_t key_of(shard_node_t node) const noexcept { return rows.key_of(node); }

        template <typename callback_type_>
        void nodes_of(key_t const& key, callback_type_&& callback) const noexcept {
            rows.nodes_of(key, callback);
        }

        template <typename callback_type_>
        void neighbors(shard_node_t node, callback_type_&& callback) const noexcept {
            for (node_id_t const next : rows.neighbors_row(catalog.row_extent_(node, nvme_purpose_t::expand_k)))
                if (next < rows.watermarks_snapshot[node.shard]) callback(shard_node_t {node.shard, next});
        }

        /** Scores in rounds of a neighbors row's width, each reading the query's value beside the
         *  nodes' values and keys, and reopening the metric on it. */
        void distance(shard_node_t from, std::span<shard_node_t const> nodes,
                      std::span<f32_t> distances) const noexcept {
            std::size_t const width = drained.size();
            for (std::size_t first = 0; first < nodes.size(); first += width) {
                std::size_t const count = min_of(width, nodes.size() - first);
                std::span<shard_node_t const> const round = nodes.subspan(first, count);
                std::span<f32_t> const round_distances = distances.subspan(first, count);
                rows.round_extents[0] = extent_of_(from, nvme_purpose_t::score_k);
                for (std::size_t lane = 0; lane != count; ++lane)
                    rows.round_extents[1 + lane] = extent_of_(round[lane], nvme_purpose_t::score_k);
                if (failed(rows.read_round(round, round_distances))) continue;
                auto [query, query_status] = query_of(view_of_(from, rows.round_bytes[0]),
                                                      scratch_allocator_t {executor.arena(0)});
                if (failed(query_status)) {
                    rows.fail(query_status, round_distances);
                    continue;
                }
                rows.remember_keys(round);
                std::size_t staged = 0, done = 0;
                auto const drain = [&]() noexcept {
                    if (!staged) return;
                    metric.drain(drained.first(staged), unbounded_radius<distance_t>());
                    for (std::size_t lane = 0; lane != staged; ++lane)
                        round_distances[done + lane] = static_cast<f32_t>(drained[lane]);
                    done += staged, staged = 0;
                };
                for (std::size_t lane = 0; lane != count; ++lane) {
                    value_view_t const value = view_of_(round[lane], rows.round_bytes[1 + lane]);
                    if (!staged) metric.reset(query);
                    if (metric.push(value) == metric_staging_t::refused_k) {
                        drain();
                        metric.reset(query);
                        metric.push(value);
                    }
                    ++staged;
                }
                drain();
            }
        }

        /** A greedy walk by the seeding metric, where the call brings one, then on by the exact
         *  metric from where it stopped, as a seeded search walks twice. */
        std::size_t walk(shard_node_t from, shard_node_t toward, std::span<shard_node_t> chain) const noexcept {
            std::size_t seeded = 0;
            if constexpr (!std::is_same_v<seeding_metric_type_, unseeded_t>) {
                sketch_query_of<seeding_metric_type_> sketch_of {*seeding_metric};
                nvme_sample_source<seeding_metric_type_, sketch_query_of<seeding_metric_type_>, coordinates_type_> const
                    sketches {catalog, executor, *seeding_metric, sketch_of, fixed_coordinates_of,
                              rows,    drained,  nullptr};
                seeded = sample_greedy_walk(sketches, from, toward, chain);
                if (seeded) from = chain[seeded - 1];
            }
            return seeded + sample_greedy_walk(*this, from, toward, chain.subspan(seeded));
        }

        void coordinates_of(shard_node_t node, std::span<f32_t, 3> xyz) const noexcept
            requires a_coordinates_provider<coordinates_type_>
        {
            bytes_view_t const row = rows.read_row(catalog.row_extent_(node, nvme_purpose_t::score_k));
            if (succeeded(*rows.failure)) fixed_coordinates_of(codec_t {}.view(row), xyz);
            else xyz[0] = xyz[1] = xyz[2] = 0;
        }

        /** Counts, for every draw, its key's entries before it in @ref get order, in one lookup. */
        status_t ordinals_of(std::span<key_t const> keys, std::span<shard_node_t const> nodes,
                             std::span<std::size_t> ordinals) const noexcept {
            std::memset(ordinals.data(), 0, ordinals.size_bytes());
            if (keys.empty()) return *rows.failure;
            status_t const scanned = catalog.lookup_keys_(
                keys, executor, [&](std::size_t, std::size_t position, shard_node_t locator) noexcept {
                    if (locator < nodes[position])
                        atomic_ref<std::size_t>(ordinals[position]).store_add(1, std::memory_order_relaxed);
                });
            return failed(scanned) ? scanned : *rows.failure;
        }

      private:
        /** As @ref row_extent_, but an empty row reads the first byte of the part's key column
         *  instead, so every extent of a round keeps a buffer. */
        nvme_extent_t extent_of_(shard_node_t node, nvme_purpose_t purpose) const noexcept {
            nvme_extent_t const extent = catalog.row_extent_(node, purpose);
            if (extent.length) return extent;
            return {catalog.parts_[node.shard].keys_begin, 1, extent.medium};
        }

        /** The codec's view of @p node 's value, which a round landed at @p fetched. */
        value_view_t view_of_(shard_node_t node, byte_t const* fetched) const noexcept {
            part_t const& part = catalog.parts_[node.shard];
            return codec_t {}.view(bytes_view_t {
                fetched, static_cast<std::size_t>(row_length_(part, nvme_purpose_t::score_k, node.node))});
        }
    };

#pragma endregion Sampling

  public:
#pragma region Opening

    /** The USearch status of a SmashTable one, as a directory build answers it. */
    static status_t status_of_(st::status_t status) noexcept {
        switch (status) {
        case st::status_t::success_k: return status_code_t::success_k;
        case st::status_t::out_of_memory_heap_k: return status_code_t::out_of_memory_k;
        case st::status_t::input_output_k: return status_code_t::io_k;
        case st::status_t::invalid_argument_k: return status_code_t::malformed_k;
        default: return status_code_t::internal_k;
        }
    }

    /** Builds @p directory over the @p rows + 1 prefix sums of the ragged @p column of the part
     *  @p medium holds, streamed through @p chunk, and answers the widest row they delimit in
     *  @p widest. No sum may pass the elements the column holds. */
    template <typename chunk_allocator_type_>
    static status_t build_row_directory_(file_medium_t const& medium, persisted_column_t const& column,
                                         std::size_t rows, growing_buffer<u64_t, chunk_allocator_type_>& chunk,
                                         forkunion_allocator_t allocator, directory_t& directory,
                                         u64_t& widest) noexcept {
        prefix_sums_t const& sums = *column.offsets;
        std::size_t const sum_bytes = dtype_bytes(sums.dtype);
        std::size_t const element_bytes = dtype_bytes(column.dtype);
        if ((sums.dtype != dtype_t::u64_k && sums.dtype != dtype_t::u32_k) || !element_bytes)
            return status_code_t::config_mismatch_k;
        if (sums.bytes.size() != (rows + 1) * sum_bytes) return status_code_t::malformed_k;
        u64_t const sums_begin = sums.bytes.first;
        u64_t const extent = column.data.size() / element_bytes;
        // Reads `count` sums from `first` on into the chunk's front, widening narrower ones back to
        // front so no sum is overwritten before it widened.
        auto read_sums = [&](std::size_t first, std::size_t count) noexcept -> status_t {
            bytes_span_t const target = bytes_of(chunk.data(), count).first(count * sum_bytes);
            if (status_t const read = medium.read_at(sums_begin + first * sum_bytes, target); failed(read)) return read;
            if (sum_bytes == sizeof(u64_t))
                for (std::size_t index = 0; index != count; ++index) chunk[index] = little_endian(chunk[index]);
            else
                for (std::size_t index = count; index-- != 0;) {
                    u32_t narrow;
                    std::memcpy(&narrow, target.data() + index * sizeof(u32_t), sizeof(narrow));
                    chunk[index] = little_endian(narrow);
                }
            return status_code_t::success_k;
        };
        if (status_t const read = read_sums(rows, 1); failed(read)) return read;
        u64_t const universe = chunk[0];
        if (universe > extent) return status_code_t::malformed_k;
        u64_t previous = 0;
        widest = 0;
        auto fill = [&](std::size_t first) noexcept -> st::expected<std::span<u64_t const>> {
            std::size_t const count = min_of(chunk.size(), rows + 1 - first);
            if (failed(read_sums(first, count))) return st::status_t::input_output_k;
            for (std::size_t index = 0; index != count; ++index) {
                if (first + index && chunk[index] >= previous) widest = max_of(widest, chunk[index] - previous);
                previous = chunk[index];
            }
            return st::expected<std::span<u64_t const>>(std::span<u64_t const>(chunk.data(), count));
        };
        auto made = directory_t::make(rows + 1, universe, fill, forkunion_allocator<u64_t>(allocator));
        if (!made) return status_of_(made.status());
        directory = std::move(*made);
        return status_code_t::success_k;
    }

    /** Opens the part @p file holds as @p columns locate its rows: the directories of its ragged
     *  columns, built through blocking reads of @p file and streamed through @p chunk, then the
     *  file as the queues' medium. */
    template <typename chunk_allocator_type_>
    static status_t open_part_(file_medium_t&& file, persisted_columns_t const& columns,
                               growing_buffer<u64_t, chunk_allocator_type_>& chunk, forkunion_allocator_t allocator,
                               medium_t& medium, part_t& part) noexcept {
        if constexpr (!std::is_constructible_v<medium_t, file_medium_t&&>) return status_code_t::config_mismatch_k;
        else {
            persisted_column_t const& keys = columns.keys;
            persisted_column_t const& values = columns.values;
            persisted_column_t const& neighbors = columns.neighbors;
            std::size_t const key_bytes = keys.row_bytes;
            std::size_t const value_element_bytes = dtype_bytes(values.dtype);
            if (neighbors.dtype != safegraphs_node_id_dtype<node_id_t>() || !key_bytes || keys.offsets ||
                keys.row_width != 1 || !value_element_bytes || columns.nodes >= (std::numeric_limits<node_id_t>::max)())
                return status_code_t::config_mismatch_k;
            part.nodes = static_cast<node_id_t>(columns.nodes);
            part.key_row_bytes = static_cast<u32_t>(key_bytes);
            part.key_dtype = keys.dtype;
            part.value_element_bytes = static_cast<u32_t>(value_element_bytes);
            part.keys_begin = keys.data.first;
            part.values_begin = values.data.first;
            part.neighbors_begin = neighbors.data.first;
            if (!values.offsets) part.value_row_bytes = values.row_bytes;
            else {
                u64_t widest = 0;
                if (status_t const built = build_row_directory_(file, values, columns.nodes, chunk, allocator,
                                                                part.value_starts, widest);
                    failed(built))
                    return built;
                part.value_row_bytes = widest * value_element_bytes;
            }
            if (!neighbors.offsets) part.connectivity = static_cast<u32_t>(neighbors.row_width);
            else {
                u64_t widest = 0;
                if (status_t const built = build_row_directory_(file, neighbors, columns.nodes, chunk, allocator,
                                                                part.neighbor_starts, widest);
                    failed(built))
                    return built;
                // A part whose nodes hold no neighbors still seeds its walks from one landmark at
                // least.
                part.connectivity = static_cast<u32_t>(max_of<u64_t>(widest, 1));
            }
            medium = medium_t {std::move(file)};
            return status_code_t::success_k;
        }
    }

#pragma endregion Opening

    /** A catalog walking the parts @p parts locates on the media @p media, the list of
     *  @p media_list_key, in part order, its key lookups probing @p resident_keys. */
    nvme_parts_catalog(std::span<medium_t const> media, media_list_key_t media_list_key, std::span<part_t const> parts,
                       resident_keys_t const* resident_keys) noexcept
        : media_(media), media_list_key_(media_list_key), parts_(parts), resident_keys_(resident_keys) {}

  private:

    /** The media every verb walks, in part order. */
    std::span<medium_t const> media_;

    /** The list the media form, as their owner keyed it, which the rings' file tables hold. */
    media_list_key_t media_list_key_;

    /** Where every part keeps its columns and its row directories, parallel to @c media_. */
    std::span<part_t const> parts_;

    /** The key table the key lookups probe; @c nullptr or an empty one refuses them. */
    resident_keys_t const* resident_keys_;
};

/**
 *  @brief Similarity Search over one part a basic graph was saved as, on block storage, read-only.
 *
 *  The class is a frozen directory of one part: its medium, its columns' offsets and the
 *  directories of its ragged columns, and nothing per node beyond those few bits a row. Every call
 *  uses an executor, attaches the medium to its queues for its own duration, and carves its walks
 *  from the executor's arenas, all through a @c nvme_parts_catalog over its one part.
 *
 *  It stands alone as the RAM index does: any key type and either node-ID width the part was saved
 *  with serve, and only the compiled library narrows the choice, to the 32-bit IDs that its own
 *  sharded indexes write.
 *
 *  @tparam codec_type_ The value codec the part was saved with, whose @c view views each fetched
 *      row as is.
 *  @tparam key_type_ The caller-visible identity, read from the part's key column.
 *  @tparam node_id_type_ Identity within the part, as wide as the neighbor IDs it was saved with;
 *      @c u32_t or @c u64_t.
 *  @tparam distance_type_ The distance the metrics drain and the walks rank by.
 *  @tparam queue_type_ The I/O queue every executor thread drives.
 *  @tparam threads_type_ The pool the executor's threads come from.
 */
template <typename codec_type_, typename key_type_ = uuid128_t, typename node_id_type_ = u32_t,
          typename distance_type_ = f64_t, typename queue_type_ = default_io_queue<dummy_waiter_t>,
          typename threads_type_ = fu::dummy_pool_t, typename row_kit_type_ = st::serial_row_kit_t,
          template <typename> class atomic_ref_template_ = fu::standard_atomic_ref,
          typename wait_type_ = dummy_waiter_t>
    requires std::same_as<node_id_type_, u32_t> || std::same_as<node_id_type_, u64_t>
class nvme_index {
    template <typename>
    friend struct nvme_indexes_cursor;

  public:

    /** The walks every verb runs over this index's one part. */
    using catalog_t = nvme_parts_catalog<codec_type_, key_type_, node_id_type_, distance_type_, queue_type_,
                                         threads_type_, row_kit_type_, atomic_ref_template_, wait_type_>;

    using codec_t = typename catalog_t::codec_t;
    using key_t = typename catalog_t::key_t;
    using distance_t = typename catalog_t::distance_t;
    using queue_t = typename catalog_t::queue_t;
    using executor_t = typename catalog_t::executor_t;
    using medium_t = typename catalog_t::medium_t;
    using arena_t = typename catalog_t::arena_t;
    using node_id_t = typename catalog_t::node_id_t;
    using scored_node_t = typename catalog_t::scored_node_t;
    using scan_payload_t = typename catalog_t::scan_payload_t;
    using walk_payload_t = typename catalog_t::walk_payload_t;
    using search_config_t = typename catalog_t::search_config_t;
    using search_result_t = typename catalog_t::search_result_t;
    using reachability_t = typename catalog_t::reachability_t;
    using shard_node_t = typename catalog_t::shard_node_t;

    /** The reader's walk over the entries, as stored or breadth-first from start keys. */
    using cursor_t = nvme_indexes_cursor<nvme_index>;

    nvme_index() = delete;
    explicit nvme_index(forkunion_allocator_t allocator) noexcept : allocator_(allocator) {}
    nvme_index(nvme_index&&) noexcept = default;
    nvme_index& operator=(nvme_index&&) noexcept = default;
    nvme_index(nvme_index const&) = delete;
    nvme_index& operator=(nvme_index const&) = delete;

    /**
     *  @brief Opens the part file at @p path, a file or a device, as @p columns locate its rows,
     *      with the directories of its ragged columns built through blocking reads. A failed
     *      opening leaves the index empty.
     *
     *  @param[in] path The part file, or the device holding it.
     *  @param[in] columns The part's columns, as any producer of its format fills them, such as
     *      @c safegraphs_persisted_part over a SafeGraphs monolith's header.
     *
     *  @par Statuses:
     *  - @c invalid_argument_k @p path names no location, its base or namespace is unreadable, or
     *    the base is off the medium's block.
     *  - @c config_mismatch_k The queues read no files, or @p columns lay out keys, neighbors or
     *    node counts this instantiation cannot walk.
     *  - @c malformed_k A row directory's prefix sums do not cover the part's rows.
     *  - @c overflow_k A row directory read spans more than one read can move.
     */
    status_t open(std::string_view path, persisted_columns_t const& columns) noexcept {
        medium_ = medium_t {};
        part_ = part_t {};
        auto [file, open_status] = file_medium_t::open(path);
        if (failed(open_status)) return open_status;
        growing_buffer<u64_t, forkunion_allocator_t> chunk {allocator_};
        status_t opened = chunk.resize_uninitialized(catalog_t::scan_chunk_bytes_k / sizeof(u64_t));
        if (succeeded(opened))
            opened = catalog_t::open_part_(std::move(file), columns, chunk, allocator_, medium_, part_);
        if (failed(opened)) medium_ = medium_t {}, part_ = part_t {};
        return opened;
    }

    /** Parts the index walks: one once opened, none before. */
    std::size_t shards_count() const noexcept { return catalog_().shards_count(); }

    /** Entries the part holds. */
    std::size_t size() const noexcept { return catalog_().size(); }

    /** Entries the index hosts, which are exactly those its part holds, since it never grows. */
    std::size_t capacity() const noexcept { return size(); }

    /** Value elements the part holds, as @ref nvme_parts_catalog::value_elements counts them. */
    std::size_t value_elements() const noexcept { return catalog_().value_elements(); }

    /** Neighbor IDs of the widest neighbors row. */
    std::size_t connectivity() const noexcept { return catalog_().connectivity(); }

    /** Bytes the index occupies: the directory and the row directories, a few bits a row. */
    std::size_t memory_usage() const noexcept {
        return sizeof(nvme_index) + part_.value_starts.size_bytes() + part_.neighbor_starts.size_bytes();
    }

    /** The walk breadth @p config asks for, or twice the widest neighbors row when it asks for
     *  none. */
    std::size_t non_zero_expansion_factor(search_config_t const& config) const noexcept {
        return catalog_().non_zero_expansion_factor(config);
    }

    /**
     *  @ref nvme_parts_catalog::search over the part.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is opened, or the executor holds no threads or pool workers.
     *  - @c config_mismatch_k The counts are not one per query, the keys and distances differ in
     *    length or do not split into one run per query, or a medium the queues cannot read.
     *  - @c contended_k Another call holds the executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows.
     */
    template <typename... arguments_type_>
    expected<search_result_t> search(arguments_type_&&... arguments) noexcept {
        return catalog_().search(std::forward<arguments_type_>(arguments)...);
    }

    /**
     *  @ref nvme_parts_catalog::scan over the part.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is opened, or the executor holds no threads or pool workers.
     *  - @c config_mismatch_k The counts are not one per query, the keys and distances differ in
     *    length or do not split into one run per query, or a medium the queues cannot read.
     *  - @c contended_k Another call holds the executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read finds its queue
     *    full.
     */
    template <typename... arguments_type_>
    expected<search_result_t> scan(arguments_type_&&... arguments) noexcept {
        return catalog_().scan(std::forward<arguments_type_>(arguments)...);
    }

    /**
     *  @ref nvme_parts_catalog::scan_within over the part.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is opened, or the executor holds no threads or pool workers.
     *  - @c contended_k Another call holds the executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read finds its queue
     *    full.
     *  - @c config_mismatch_k A medium the queues cannot read.
     */
    template <typename... arguments_type_>
    expected<search_result_t> scan_within(arguments_type_&&... arguments) noexcept {
        return catalog_().scan_within(std::forward<arguments_type_>(arguments)...);
    }

    /**
     *  @ref nvme_parts_catalog::count over the part.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k @p entries and @p keys differ in length, or a medium the queues
     *    cannot read.
     *  - @c uninitialized_k Nothing is opened, or @p executor holds no threads or pool workers.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read finds its queue
     *    full.
     */
    status_t count(std::span<key_t const> keys, std::span<std::size_t> entries, executor_t& executor) const noexcept {
        return catalog_().count(keys, entries, executor);
    }

    /**
     *  @ref nvme_parts_catalog::contains over the part.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The entries and the keys differ in length, or a medium the queues
     *    cannot read.
     *  - @c uninitialized_k Nothing is opened, or the executor holds no threads or pool workers.
     *  - @c contended_k Another call holds the executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read finds its queue
     *    full.
     */
    template <typename... arguments_type_>
    status_t contains(arguments_type_&&... arguments) const noexcept {
        return catalog_().contains(std::forward<arguments_type_>(arguments)...);
    }

    /**
     *  @ref nvme_parts_catalog::get over the part.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The entries and the keys differ in length, or a medium the queues
     *    cannot read.
     *  - @c uninitialized_k Nothing is opened, or the executor holds no threads or pool workers.
     *  - @c contended_k Another call holds the executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read finds its queue
     *    full.
     */
    template <typename... arguments_type_>
    status_t get(arguments_type_&&... arguments) const noexcept {
        return catalog_().get(std::forward<arguments_type_>(arguments)...);
    }

    /**
     *  @ref nvme_parts_catalog::read_entries over the part.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is opened, or the executor holds no threads or pool workers.
     *  - @c config_mismatch_k The entries run past @ref size, or a medium the queues cannot read.
     *  - @c contended_k Another call holds the executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read finds its queue
     *    full.
     */
    template <typename... arguments_type_>
    status_t read_entries(arguments_type_&&... arguments) const noexcept {
        return catalog_().read_entries(std::forward<arguments_type_>(arguments)...);
    }

    /**
     *  @ref nvme_parts_catalog::health over the part: a forward sweep from as many landmarks as
     *  one search draws, so @c depth_to_root stays zero.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is opened, or @p executor holds no threads or pool workers.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows, or a read finds its queue
     *    full.
     *  - @c config_mismatch_k A medium the queues cannot read.
     *  - @c io_k A neighbors read came back short.
     */
    expected<reachability_t> health(executor_t& executor) const noexcept { return catalog_().health(executor); }

    /**
     *  @ref nvme_parts_catalog::sample over the part, for 32-bit node IDs.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is opened, or the executor holds no threads or pool workers.
     *  - @c shape_mismatch_k An output's or the shown coordinates' length disagrees.
     *  - @c out_of_memory_k The arenas cannot hold the scratch.
     *  - @c contended_k Another call holds the executor, or its pool is running another dispatch.
     *  - @c config_mismatch_k A medium the queues cannot read.
     *  - @c io_k A read came back short.
     */
    template <typename... arguments_type_>
    expected<sample_result_t> sample(arguments_type_&&... arguments) const noexcept {
        return catalog_().sample(std::forward<arguments_type_>(arguments)...);
    }

  private:
    using part_t = typename catalog_t::part_t;

    /** The catalog over this index's part and medium: one once opened, none before. */
    catalog_t catalog_() const noexcept {
        std::size_t const opened = part_.connectivity ? 1 : 0;
        return catalog_t {std::span<medium_t const>(&medium_, opened), std::span<part_t const>(&part_, opened)};
    }

    /** The part's file, open for the queues. */
    medium_t medium_ {};

    /** Where the part keeps its columns and its row directories; a zero connectivity until
     *  opened. */
    part_t part_ {};

    /** The host allocator behind the row directories. */
    forkunion_allocator_t allocator_;
};

} // namespace unum::usearch::basic
