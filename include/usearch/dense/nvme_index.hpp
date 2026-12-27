/**
 *  @file include/usearch/dense/nvme_index.hpp
 *  @author Ash Vardanian
 *  @date July 22, 2026
 *  @brief Vector Search index for pre-constructed read-only graphs on block storage.
 *
 *  Unlike the mutation-oriented in-memory design, this header is built around one idea: a single
 *  graph walk is a chain of dependent reads, each bounded by device latency, so throughput comes
 *  from keeping many independent walks in flight. The walk logic is therefore a pure state machine
 *  that never performs I/O itself: it only emits read requests and consumes completions, and the
 *  queues of @c utilities/nvme_device.hpp submit those requests through whatever asynchronous
 *  interface the platform offers.
 *
 *  @section dense_nvme_format Storage Format
 *
 *  A part is a SafeGraphs monolith, exactly as @c ram_indexes and @c vram_nvidia_indexes save it: a
 *  key column, a value column, a fixed-width neighbors column, and the producer's norms. The index
 *  reads the header once, at @c view, and keeps only the columns' offsets, so its memory never
 *  grows with the node count. Expanding a node costs one covering read of its neighbors row, and
 *  scoring one costs a covering read of its value row, each rounded out to the medium's block;
 *  norms are recomputed from the arrived row, so the norms column is never read.
 *
 *  @section dense_nvme_tiering Hot Working Set & Cold Storage
 *
 *  Block storage is not the bottom of the hierarchy here; it is the hot working area. A shard lives
 *  long-term wherever it is cheapest to keep, such as a shared filesystem or an object bucket
 *  behind a FUSE mount, and is staged onto the local NVMe or High-Bandwidth-Flash the handle names
 *  when it is loaded, because a walk at device latency cannot run against a ranged @c GET that
 *  answers a thousand times slower. Nothing in this header decides when a shard moves or which
 *  shards stay warm; that policy belongs above it. What this header guarantees is the interface
 *  that policy needs: a shard is opened by path and addressed by a medium ID, so one that was
 *  staged from a bucket onto a drive, or evicted and staged again elsewhere, is re-attached without
 *  the state machine learning it moved.
 *
 *  @section dense_nvme_concurrency Concurrency
 *
 *  The graph is immutable, so the index object holds no atomics, no locks, and no compare-and-swap
 *  loops. Its mutable state, the walks, the rows and the reads in flight, is carved per call from
 *  the arena of the executor thread that drives it, and every queue belongs to one thread, so no
 *  two threads ever share either. The only spinning in the design is the queue-side completion
 *  wait, delegated to the same ForkUnion monitor-waiter vocabulary the in-memory index uses for
 *  lock sentinels.
 */
#pragma once

#include <array>       // `std::array` - an attend's hits per head group
#include <optional>    // `std::optional` - a token's fold, open from its first walk to its last
#include <span>        // `std::span` - the caller's nodes, distances & counts
#include <string_view> // `std::string_view` - the path of a part
#include <type_traits> // `std::is_same_v` - whether a walk filters

#include <forkunion/atomics.hpp> // `fu::standard_atomic_ref` - the default over plain counters
#include <forkunion/types.hpp>   // `fu::limited_array` - a quad staged for one score
#include <numkong/tensor.hpp>    // `nk::matrix_view`, `nk::matrix_span` - query batches & their outputs

#include "usearch/utilities/types.hpp"             // `status_t`, `expected`, `quad` - what every verb answers & scores
#include "usearch/utilities/nvme_device.hpp"       // `nvme_executor`, `file_medium_t` - the drive's reads
#include "usearch/utilities/nvme_walks.hpp"        // `query_walker`, `nvme_begin_call` - the shared walk
#include "usearch/utilities/ram_buffers.hpp"       // `growing_buffer`, `sorted_buffer` - a call's scratch
#include "usearch/utilities/ram_sorts.hpp"         // `network_sort`, `partial_sort`, `push_farthest` - the hits' order
#include "usearch/utilities/ram_tables.hpp"        // `growing_hash_set` - the rows a walk visited
#include "usearch/utilities/safegraphs_format.hpp" // `safegraphs_persisted_part` - a part's columns
#include "usearch/dense/types.hpp"                 // `search_config_t` - the reading verbs' arguments
#include "usearch/dense/ram_metric.hpp"            // `dot_result_t`, `kernel_supported` - scores of the rows read
#include "usearch/dense/ram_index.hpp"             // `multiply_fold` - a product's running sums

namespace unum::usearch::dense {

/** Where one dense part keeps its fixed-width columns, derived once from its persisted columns:
 *  what a walk needs to address any row, and nothing per node. */
struct nvme_part_t {

    /** Rows the part holds; neighbor IDs at or past it are sentinels. */
    u32_t nodes = 0;

    /** Logical dimensions of one value row. */
    u32_t dimensions = 0;

    /** Neighbor IDs one neighbors row holds. */
    u32_t connectivity = 0;

    /** Bytes of one key row. */
    u32_t key_row_bytes = 0;

    /** The key column's dtype, which @ref safegraphs_widened_key reads each row as. */
    dtype_t key_dtype = dtype_t::unknown_k;

    /** Bytes of one value row. */
    u32_t value_row_bytes = 0;

    /** Where row zero of the key column starts, in bytes from the part's own start. */
    u64_t keys_begin = 0;

    /** Where row zero of the value column starts. */
    u64_t values_begin = 0;

    /** Where row zero of the neighbors column starts. */
    u64_t neighbors_begin = 0;
};

#pragma region Index

/**
 *  @brief Vector Search index over one pre-constructed read-only SafeGraphs part on block storage.
 *
 *  The class itself is a thin frozen directory: the part's medium and its columns' offsets. Every
 *  verb comes in two forms. The latency form walks one query on the caller's own
 *  @c traversal_context_t, one queue and one arena on the calling thread, so many threads walk one
 *  view at once, each through its own. The batch form fans its rows over an executor's threads.
 *  Either attaches the medium to its queues for the call alone and carves its walks from its
 *  arenas, so any runner serves any view.
 *
 *  @section dense_nvme_index_walk Walk Shape
 *
 *  A walk is the in-memory index's best-first walk, cut at every read: a hop issues one read of the
 *  expanded node's neighbors row, then one read of every unvisited neighbor's value row, and the
 *  arrived rows are scored four at a time. Across the walks of a thread, everything overlaps. Rows
 *  fill a queue first; whatever depth a short batch leaves idle lets each walk keep several hops in
 *  flight, expanding the next closest frontier nodes inside its candidates' radius before earlier
 *  hops arrive, so a full batch walks hop by hop and a lone query takes the queue.
 *  Hops score in the order they were issued, whichever order their reads land in.
 */
template <                                                                    //
    typename quads_kit_type_ = bf16_serial_quads_kit_t,                       //
    typename elementwise_kit_type_ = serial_elementwise_kit_t,                //
    typename rmscast_kit_type_ = no_rmscast_kit_t,                            //
    typename visits_kit_type_ = serial_visits_hash_set_kit_t,                 //
    typename queue_type_ = default_io_queue<dummy_waiter_t>,                  //
    typename threads_type_ = fu::dummy_pool_t,                                //
    template <typename> class atomic_ref_template_ = fu::standard_atomic_ref, //
    typename wait_type_ = dummy_waiter_t                                      //
    >
struct nvme_index {

    // The sharded index walks every part of a row on one thread, through the walk machinery below.
    template <typename, typename, typename, typename, typename, typename, typename, typename,
              template <typename> class indexes_atomic_ref_template_, typename>
    friend struct nvme_indexes;
    template <typename, typename, typename>
    friend class util::query_walker;
    template <typename>
    friend struct nvme_reshard_plan;

    using scalar_t = typename quads_kit_type_::scalar_t;
    inline static constexpr nk_dtype_t vector_dtype_k = scalar_t::dtype();

    using queue_t = queue_type_;
    using executor_t = nvme_executor<queue_t, threads_type_>;

    /** The calling thread's own queue and walk arena, which every latency form walks one query on,
     *  so many threads each walk the part through their own at once. */
    using traversal_context_t = nvme_executor<queue_t, fu::dummy_pool_t>;
    using medium_t = typename queue_t::medium_t;
    using arena_t = typename executor_t::arena_t;

    /** The CPU class's reference over the words one call's threads share, and its waiter, as
     *  @c src/ picked them. */
    template <typename word_type_>
    using atomic_ref = atomic_ref_template_<word_type_>;
    using wait_t = wait_type_;

    using dot_result_t = typename scalar_t::dot_result_t;
    using distance_t = f32_t;

    /** Default integer type to use for loops and indexing at sub-index scale. */
    using candidates_count_t = u32_t;

    /** Node identifier within this part, the class-local spelling of @c dense::node_id_t. */
    using node_id_t = dense::node_id_t;

    /** What a walk hands an aggregating predicate beside each key it gathers. */
    using walk_payload_t = nvme_walk_payload<node_id_t, distance_t>;

    using vector_view_t = nk::vector_view<scalar_t>;
    using vectors_view_t = nk::matrix_view<scalar_t>;
    using vector_norms_t = vector_norms<scalar_t>;

    /** The kits @c src/ picked: distances, and the casts importing rows of another scalar. */
    using quads_kit_t = quads_kit_type_;
    using elementwise_kit_t = elementwise_kit_type_;
    using rmscast_kit_t = rmscast_kit_type_;

    /** The strongest @c synchronization_t contract this design honors: the payload is immutable, so
     *  arbitrary readers share one instance with no fences at all. */
    inline static constexpr synchronization_t synchronization_ceiling_k = synchronization_t::immutable_k;

    /** The walks' knobs every residency shares; the graph is immutable, so @c synchronization
     *  plays no part. */
    using search_config_t = dense::search_config_t;

    /** Telemetry of one call, leading with every field of @c dense::search_result_t; matches go to
     *  the caller's outputs. */
    struct [[nodiscard]] search_result_t {

        /** Matches written across the batch, or what the verb counts instead. */
        std::size_t count = 0;

        /** Frontier candidates whose neighbors rows were read & expanded. */
        std::size_t visited_members = 0;

        /** Total distance computations across the batch, padding lanes excluded. */
        std::size_t computed_distances = 0;

        /** Re-seedings after a frontier drained before its candidates filled. */
        std::size_t restarts = 0;

        /** Walks a scratch refusal ended early, their rankings short. */
        std::size_t saturated_walks = 0;

        /** Hint keys no shard held a row under. */
        std::size_t missing_hints = 0;

        /** Zero on block storage, which never compacts a tail or saturates a visited set. */
        std::size_t tail_compactions = 0;
        std::size_t tail_dropped = 0;
        std::size_t visited_saturations = 0;

        /** Steady-clock nanoseconds of the slowest query, or query row, from its first primed walk
         *  to its final write, and of all of them summed. */
        u64_t latency_ns_max = 0;
        u64_t latency_ns_total = 0;

        /** Neighbors rows read to expand frontiers. */
        nvme_reads_t neighbor_reads;

        /** Value rows read to score. */
        nvme_reads_t value_reads;

        /** Key rows read, beside scored rows under a keyed fold or to resolve written outputs. */
        nvme_reads_t key_reads;

        /** Runs of whole rows a bulk scan of a column read. */
        nvme_reads_t scan_reads;

        /** Submit-and-wait cycles of the queues, counted once for every row in flight through
         *  each. */
        std::size_t round_trips = 0;
    };

    /** An empty index ranking by @p kernel once it views a part; a kernel the dtype's kits cannot
     *  finalize is refused at @ref view. */
    explicit nvme_index(nk_kernel_kind_t kernel = nk_kernel_angular_k) noexcept : kernel_(kernel) {}
    nvme_index(nvme_index&&) noexcept = default;
    nvme_index& operator=(nvme_index&&) noexcept = default;
    nvme_index(nvme_index const&) = delete;
    nvme_index& operator=(nvme_index const&) = delete;

    /** The distance kind every search ranks by, fixed at construction. */
    nk_kernel_kind_t kernel() const noexcept { return kernel_; }

    /** Whether the kernel reads rows' norms: every metric but a dot, and a dot whose kit
     *  compensates. */
    bool stores_norms() const noexcept { return stores_norms_(kernel_); }

    /** The norms of @p row the kernel reads, or none when it reads none. */
    vector_norms_t norms(vector_view_t row) const noexcept { return norms_(kernel_, row); }

    /**
     *  @brief Opens the SafeGraphs monolith at @p path: its header, vetted against this
     *      instantiation and its kernel, and its medium for the queues.
     *
     *  The path names a file, a device or, in SPDK builds, a transport ID with optional @c ns and
     *  @c base keys. A failed view leaves the index empty.
     *
     *  @par Statuses:
     *  - @c unknown_kind_k A kernel the dtype's kits cannot finalize.
     *  - @c unsupported_k A transport ID in a build without SPDK.
     *  - @c invalid_argument_k @p path names no location, its base or namespace is unreadable, or
     *    the base is off the medium's block; in SPDK builds also an inactive namespace or an
     *    unparsable transport ID.
     *  - @c malformed_k No monolith starts there, its header does not parse or cannot be read, or
     *    its columns have no width or too many rows.
     *  - @c config_mismatch_k The queues read no such medium, the header names another metric,
     *    or its columns are not fixed rows of this scalar with @c u32 neighbors and one key per
     *    row.
     *  - @c io_k The system refused entropy for the medium's identity.
     */
    status_t view(std::string_view path) noexcept {
        release();
        if (!kernel_supported<quads_kit_t>(kernel_)) return status_code_t::unknown_kind_k;
        auto const [identity, identity_status] = media_identity_from_entropy();
        if (failed(identity_status)) return identity_status;
        media_identity_ = identity;
        return open_part_(path, dtype_t::unknown_k, kernel_, forkunion_allocator_t {}, medium_, part_);
    }

    /** Empties the view, giving back the controller an SPDK namespace holds, which must precede
     *  its death. */
    void release() noexcept {
        release_medium<wait_t>(medium_);
        medium_ = medium_t {};
        part_ = {};
    }

    /** Rows the part holds. */
    std::size_t size() const noexcept { return part_.nodes; }

    /** Logical dimensions per value row. */
    std::size_t dimensions() const noexcept { return part_.dimensions; }

    /** Neighbor IDs per row. */
    std::size_t connectivity() const noexcept { return part_.connectivity; }

    /** Bytes the index occupies: the directory alone, whatever the node count. */
    std::size_t memory_usage() const noexcept { return sizeof(nvme_index); }

    /** The walk breadth @p config asks for, or twice the connectivity when it asks for none. */
    template <typename config_type_>
    std::size_t non_zero_expansion_factor(config_type_ const& config) const noexcept {
        return config.expansion_factor ? config.expansion_factor : default_expansion_factor(connectivity());
    }

    /**
     *  @brief Finds the nearest rows of @p query; the latency form, safe from many threads at once,
     *      one @p context each, as no state outside it changes.
     *
     *  @param[in] query The query, in the part's stored scalar type.
     *  @param[out] node_ids The matches' node IDs, nearest first, as many as fit.
     *  @param[out] distances Their distances, parallel to @p node_ids, or empty to skip them.
     *  @param[in] config The walk breadth, widened to the outputs' length; a scan is refused, as
     *      exact scans run over @c nvme_indexes, which views a monolith as one shard.
     *  @param[in,out] context The calling thread's own queue and arena.
     *  @return The matches written in @c count.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is viewed.
     *  - @c config_mismatch_k The outputs differ in length, the query is not as wide as the rows,
     *    or a medium the queue cannot read.
     *  - @c unsupported_layout_k @p query is not contiguous.
     *  - @c unsupported_k @p config asks for a scan.
     *  - @c contended_k Another call holds @p context.
     *  - @c overflow_k A staging region's byte count overflows.
     *  - @c out_of_memory_k The arena cannot hold the walk.
     *  - @c io_k A read failed; the queue drains and the call stops.
     */
    expected<search_result_t> search(vector_view_t query, std::span<node_id_t> node_ids,
                                     std::span<distance_t> distances, search_config_t config,
                                     traversal_context_t& context) noexcept {
        if (!dimensions()) return {{}, status_code_t::uninitialized_k};
        if ((distances.size() && distances.size() != node_ids.size()) || query.size() != dimensions())
            return {{}, status_code_t::config_mismatch_k};
        if (!query.is_contiguous()) return {{}, status_code_t::unsupported_layout_k};
        if (config.traversal != traversal_t::walk_k) return {{}, status_code_t::unsupported_k};
        dummy_predicate_t predicate;
        return search_rows_(vectors_view_t {query.data(), 1u, query.size()}, dummy_heads_t {},
                            {node_ids.data(), 1u, node_ids.size()}, {distances.data(), 1u, distances.size()}, {},
                            config, predicate, context);
    }

    /**
     *  @brief Finds the nearest rows of every query in @p queries; the batch form, fanning the rows
     *      over @p executor, walks of many queries overlapping on every thread.
     *
     *  @param[in] queries One query per row, in any scalar NumKong casts into the stored one; every
     *      row slot imports its own.
     *  @param[out] node_ids Rankings by node ID, one query per row, as many matches as its width.
     *  @param[out] distances Distances of the same rankings, ascending per row; empty skips them.
     *  @param[out] counts Matches written per query, or empty to skip them.
     *  @param[in] config The walk breadth, widened to the rankings' width; a scan is refused.
     *  @param[in,out] executor The threads, their queues and their scratch; held for the call.
     *  @param[in] completion Ignored: the call finishes inline.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is viewed, or @p executor holds no threads or pool workers.
     *  - @c config_mismatch_k @p counts, @p node_ids or @p distances disagree with the batch or
     *    each other, the queries are not as wide as the rows, or a medium the queues cannot read.
     *  - @c unsupported_layout_k @p node_ids or @p distances are not packed along their rows.
     *  - @c unsupported_k @p config asks for a scan.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows.
     *  - @c out_of_memory_k An arena cannot hold its walks.
     *  - @c io_k A read failed; the queues drain and the call stops.
     */
    expected<search_result_t> search(rows_view_t queries, nk::matrix_span<node_id_t> node_ids,
                                     nk::matrix_span<distance_t> distances, std::span<u32_t> counts,
                                     search_config_t config, executor_t& executor,
                                     [[maybe_unused]] completion_t completion = completion_t::blocking_k) noexcept {
        std::size_t const queries_count = queries.rows;
        if (!dimensions()) return {{}, status_code_t::uninitialized_k};
        if ((counts.size() && counts.size() != queries_count) || node_ids.extent(0) != queries_count ||
            (distances.extent(0) &&
             (distances.extent(0) != queries_count || distances.extent(1) != node_ids.extent(1))) ||
            (queries_count && queries.columns != dimensions()))
            return {{}, status_code_t::config_mismatch_k};
        if ((node_ids.extent(0) && node_ids.stride_bytes(1) != sizeof(node_id_t)) ||
            (distances.extent(0) && distances.stride_bytes(1) != sizeof(distance_t)))
            return {{}, status_code_t::unsupported_layout_k};
        if (config.traversal != traversal_t::walk_k) return {{}, status_code_t::unsupported_k};
        dummy_predicate_t predicate;
        return search_rows_(queries, dummy_heads_t {}, node_ids, distances, counts, config, predicate, executor);
    }

    /**
     *  @brief Finds the nearest rows of @p query by a lightning indexer, every distance 1 − its
     *      node's indexer score against @p indexer; the latency form, safe from many threads at
     *      once, one @p context each.
     *
     *  @param[in] query The query the walk navigates by, in the part's stored scalar type.
     *  @param[in] indexer The query's indexer heads and their weights, one query row of them.
     *  @param[out] node_ids The matches' node IDs, nearest first.
     *  @param[out] distances Their distances, parallel to @p node_ids.
     *  @param[in] config The walk breadth; a scan is refused.
     *  @param[in,out] context The calling thread's own queue and arena.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is viewed.
     *  - @c config_mismatch_k The part does not rank by dot, the outputs differ in length, the
     *    query is not as wide as the rows, or a medium the queue cannot read.
     *  - @c unsupported_layout_k @p query is not contiguous.
     *  - @c unsupported_k @p config asks for a scan.
     *  - @c contended_k Another call holds @p context.
     *  - @c overflow_k A staging region's byte count overflows.
     *  - @c out_of_memory_k The arena cannot hold the walk.
     *  - @c io_k A read failed.
     */
    expected<search_result_t> search(vector_view_t query, indexer_heads<scalar_t> const& indexer,
                                     std::span<node_id_t> node_ids, std::span<distance_t> distances,
                                     search_config_t config, traversal_context_t& context) noexcept
        requires a_floating_scalar<scalar_t>
    {
        if (!dimensions()) return {{}, status_code_t::uninitialized_k};
        if (kernel_ != nk_kernel_dot_k || (distances.size() && distances.size() != node_ids.size()) ||
            query.size() != dimensions())
            return {{}, status_code_t::config_mismatch_k};
        if (!query.is_contiguous()) return {{}, status_code_t::unsupported_layout_k};
        if (config.traversal != traversal_t::walk_k) return {{}, status_code_t::unsupported_k};
        dummy_predicate_t predicate;
        return search_rows_(vectors_view_t {query.data(), 1u, query.size()}, indexer,
                            {node_ids.data(), 1u, node_ids.size()}, {distances.data(), 1u, distances.size()}, {},
                            config, predicate, context);
    }

    /**
     *  @brief Finds the nearest rows of every query by a lightning indexer, every distance 1 − its
     *      node's indexer score against its query row's heads; the batch form, fanning the rows
     *      over @p executor.
     *
     *  @param[in] queries The batch, one query the walk navigates by per row.
     *  @param[in] indexer The indexer heads and their weights of every query row.
     *  @param[out] node_ids Rankings by node ID, as the batch @ref search writes them.
     *  @param[out] distances The same matches' distances, parallel to @p node_ids.
     *  @param[out] counts Matches written per query.
     *  @param[in] config The walk breadth; a scan is refused.
     *  @param[in,out] executor The threads, their queues and their scratch; held for the call.
     *  @param[in] completion Ignored: the call finishes inline.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is viewed, or @p executor holds no threads or pool workers.
     *  - @c config_mismatch_k The part does not rank by dot, the outputs disagree with the batch
     *    or each other, the queries are not as wide as the rows, or a medium the queues cannot
     *    read.
     *  - @c unsupported_layout_k @p node_ids or @p distances are not packed along their rows.
     *  - @c unsupported_k @p config asks for a scan.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows.
     *  - @c out_of_memory_k An arena cannot hold its walks.
     *  - @c io_k A read failed.
     */
    expected<search_result_t> search(rows_view_t queries, indexer_heads<scalar_t> const& indexer,
                                     nk::matrix_span<node_id_t> node_ids, nk::matrix_span<distance_t> distances,
                                     std::span<u32_t> counts, search_config_t config, executor_t& executor,
                                     [[maybe_unused]] completion_t completion = completion_t::blocking_k) noexcept
        requires a_floating_scalar<scalar_t>
    {
        std::size_t const queries_count = queries.rows;
        if (!dimensions()) return {{}, status_code_t::uninitialized_k};
        if (kernel_ != nk_kernel_dot_k || (counts.size() && counts.size() != queries_count) ||
            node_ids.extent(0) != queries_count ||
            (distances.extent(0) &&
             (distances.extent(0) != queries_count || distances.extent(1) != node_ids.extent(1))) ||
            (queries_count && queries.columns != dimensions()))
            return {{}, status_code_t::config_mismatch_k};
        if ((node_ids.extent(0) && node_ids.stride_bytes(1) != sizeof(node_id_t)) ||
            (distances.extent(0) && distances.stride_bytes(1) != sizeof(distance_t)))
            return {{}, status_code_t::unsupported_layout_k};
        if (config.traversal != traversal_t::walk_k) return {{}, status_code_t::unsupported_k};
        dummy_predicate_t predicate;
        return search_rows_(queries, indexer, node_ids, distances, counts, config, predicate, executor);
    }

    /**
     *  @brief Finds the nearest rows of @p query that @p predicate admits; the latency form, safe
     *      from many threads at once, one @p context each.
     *
     *  Rejected rows still score and route the walk, while only admitted ones rank, and the walk
     *  stops on the admitted ranking once it fills.
     *
     *  @param[in] query The query, in the part's stored scalar type.
     *  @param[out] node_ids The admitted matches' node IDs, nearest first.
     *  @param[out] distances Their distances, parallel to @p node_ids.
     *  @param[in] config The walk breadth; a scan is refused.
     *  @param[in] predicate The per-node admission filter, asked about node IDs, a scored quad at a
     *      time or one at a time.
     *  @param[in,out] context The calling thread's own queue and arena.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is viewed.
     *  - @c config_mismatch_k The outputs differ in length, the query is not as wide as the rows,
     *    or a medium the queue cannot read.
     *  - @c unsupported_layout_k @p query is not contiguous.
     *  - @c unsupported_k @p config asks for a scan.
     *  - @c contended_k Another call holds @p context.
     *  - @c overflow_k A staging region's byte count overflows.
     *  - @c out_of_memory_k The arena cannot hold the walk.
     *  - @c io_k A read failed.
     */
    template <typename predicate_type_>
    expected<search_result_t> search_if(vector_view_t query, std::span<node_id_t> node_ids,
                                        std::span<distance_t> distances, search_config_t config,
                                        predicate_type_&& predicate, traversal_context_t& context) noexcept {
        if (!dimensions()) return {{}, status_code_t::uninitialized_k};
        if ((distances.size() && distances.size() != node_ids.size()) || query.size() != dimensions())
            return {{}, status_code_t::config_mismatch_k};
        if (!query.is_contiguous()) return {{}, status_code_t::unsupported_layout_k};
        if (config.traversal != traversal_t::walk_k) return {{}, status_code_t::unsupported_k};
        return search_rows_(vectors_view_t {query.data(), 1u, query.size()}, dummy_heads_t {},
                            {node_ids.data(), 1u, node_ids.size()}, {distances.data(), 1u, distances.size()}, {},
                            config, predicate, context);
    }

    /**
     *  @brief Finds the nearest rows of every query that @p predicate admits, as the latency
     *      @ref search_if does; the batch form, fanning the rows over @p executor.
     *
     *  @param[in] queries One query per row, in any scalar NumKong casts into the stored one.
     *  @param[out] node_ids Rankings of admitted node IDs, one query per row.
     *  @param[out] distances Distances of the same rankings, ascending per row.
     *  @param[out] counts Matches written per query.
     *  @param[in] config The walk breadth; a scan is refused.
     *  @param[in] predicate The per-node admission filter; an aggregating one comes as a family
     *      of one per thread.
     *  @param[in,out] executor The threads, their queues and their scratch; held for the call.
     *  @param[in] completion Ignored: the call finishes inline.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is viewed, or @p executor holds no threads or pool workers.
     *  - @c config_mismatch_k The outputs disagree with the batch or each other, the queries are
     *    not as wide as the rows, or a medium the queues cannot read.
     *  - @c unsupported_layout_k @p node_ids or @p distances are not packed along their rows.
     *  - @c unsupported_k @p config asks for a scan.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows.
     *  - @c out_of_memory_k An arena cannot hold its walks.
     *  - @c io_k A read failed.
     */
    template <typename predicate_type_>
    expected<search_result_t> search_if(rows_view_t queries, nk::matrix_span<node_id_t> node_ids,
                                        nk::matrix_span<distance_t> distances, std::span<u32_t> counts,
                                        search_config_t config, predicate_type_&& predicate, executor_t& executor,
                                        [[maybe_unused]] completion_t completion = completion_t::blocking_k) noexcept {
        static_assert(!an_aggregating_predicate<std::remove_cvref_t<predicate_type_>, node_id_t, walk_payload_t> ||
                          a_per_thread_predicate_family<std::remove_cvref_t<predicate_type_>>,
                      "A queue driving its own threads takes an aggregating predicate per thread");
        std::size_t const queries_count = queries.rows;
        if (!dimensions()) return {{}, status_code_t::uninitialized_k};
        if ((counts.size() && counts.size() != queries_count) || node_ids.extent(0) != queries_count ||
            (distances.extent(0) &&
             (distances.extent(0) != queries_count || distances.extent(1) != node_ids.extent(1))) ||
            (queries_count && queries.columns != dimensions()))
            return {{}, status_code_t::config_mismatch_k};
        if ((node_ids.extent(0) && node_ids.stride_bytes(1) != sizeof(node_id_t)) ||
            (distances.extent(0) && distances.stride_bytes(1) != sizeof(distance_t)))
            return {{}, status_code_t::unsupported_layout_k};
        if (config.traversal != traversal_t::walk_k) return {{}, status_code_t::unsupported_k};
        return search_rows_(queries, dummy_heads_t {}, node_ids, distances, counts, config, predicate, executor);
    }

    /**
     *  @brief Keeps the graph products of one left-hand row: every pair the walk scores, node IDs
     *      beside native dots, written until the spans fill; the latency form, safe from many
     *      threads at once, one @p context each.
     *
     *  @param[in] left The left-hand row, in the part's stored scalar type.
     *  @param[out] node_ids The node ID of each kept pair, in walk order: the order the queue
     *      completes the walk's reads, so an asynchronous queue may keep a different prefix of
     *      the same pairs from one call to the next.
     *  @param[out] products The dot of each kept pair, parallel to @p node_ids.
     *  @param[in] config The walk breadth; a scan is refused.
     *  @param[in,out] context The calling thread's own queue and arena.
     *  @return The pairs scored in @c count, above the spans' length when they truncated.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is viewed.
     *  - @c config_mismatch_k The part does not rank by dot, the outputs differ in length, the row
     *    is not as wide as the stored ones, or a medium the queue cannot read.
     *  - @c unsupported_layout_k @p left is not contiguous.
     *  - @c unsupported_k @p config asks for a scan.
     *  - @c contended_k Another call holds @p context.
     *  - @c overflow_k A staging region's byte count overflows.
     *  - @c out_of_memory_k The arena cannot hold the walk.
     *  - @c io_k A read failed.
     */
    expected<search_result_t> multiply(vector_view_t left, std::span<node_id_t> node_ids,
                                       std::span<dot_result_t> products, search_config_t config,
                                       traversal_context_t& context) noexcept {
        if (!dimensions()) return {{}, status_code_t::uninitialized_k};
        if (kernel_ != nk_kernel_dot_k || node_ids.size() != products.size() || left.size() != dimensions())
            return {{}, status_code_t::config_mismatch_k};
        if (!left.is_contiguous()) return {{}, status_code_t::unsupported_layout_k};
        if (config.traversal != traversal_t::walk_k) return {{}, status_code_t::unsupported_k};
        return multiply_rows_(vectors_view_t {left.data(), 1u, left.size()}, {node_ids.data(), 1u, node_ids.size()},
                              {products.data(), 1u, products.size()}, {}, config, context);
    }

    /**
     *  @brief Keeps the graph products of every left-hand row, as the latency @ref multiply keeps
     *      them; the batch form, fanning the rows over @p executor.
     *
     *  @param[in] left The left-hand rows, in any scalar NumKong casts into the stored one.
     *  @param[out] node_ids The node IDs of each row's kept pairs, in walk order; a truncated row
     *      on an asynchronous queue may keep a different prefix than the latency form.
     *  @param[out] products Their dots, parallel to @p node_ids.
     *  @param[out] counts The pairs each row scored, above the width when its row truncated, or
     *      empty to skip them.
     *  @param[in] config The walk breadth; a scan is refused.
     *  @param[in,out] executor The threads, their queues and their scratch; held for the call.
     *  @param[in] completion Ignored: the call finishes inline.
     *  @return The pairs scored across the batch in @c count.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is viewed, or @p executor holds no threads or pool workers.
     *  - @c config_mismatch_k The part does not rank by dot, the outputs disagree with the batch
     *    or each other, the rows are not as wide as the stored ones, or a medium the queues cannot
     *    read.
     *  - @c unsupported_layout_k @p node_ids or @p products are not packed along their rows.
     *  - @c unsupported_k @p config asks for a scan.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows.
     *  - @c out_of_memory_k An arena cannot hold its walks.
     *  - @c io_k A read failed.
     */
    expected<search_result_t> multiply(rows_view_t left, nk::matrix_span<node_id_t> node_ids,
                                       nk::matrix_span<dot_result_t> products, std::span<u32_t> counts,
                                       search_config_t config, executor_t& executor,
                                       [[maybe_unused]] completion_t completion = completion_t::blocking_k) noexcept {
        std::size_t const rows_count = left.rows;
        if (!dimensions()) return {{}, status_code_t::uninitialized_k};
        if (kernel_ != nk_kernel_dot_k || (counts.size() && counts.size() != rows_count) ||
            node_ids.extent(0) != rows_count || products.extent(0) != rows_count ||
            products.extent(1) != node_ids.extent(1) || (rows_count && left.columns != dimensions()))
            return {{}, status_code_t::config_mismatch_k};
        if (rows_count &&
            (node_ids.stride_bytes(1) != sizeof(node_id_t) || products.stride_bytes(1) != sizeof(dot_result_t)))
            return {{}, status_code_t::unsupported_layout_k};
        if (config.traversal != traversal_t::walk_k) return {{}, status_code_t::unsupported_k};
        return multiply_rows_(left, node_ids, products, counts, config, executor);
    }

    /**
     *  @brief Walks for one token's query @p heads at once, a node ranking by its best head, while
     *      @p sink folds every scored batch with each head's dots; the latency form, safe from many
     *      threads at once, one @p context each.
     *
     *  @param[in] heads The token's query heads, one row each, in the part's stored scalar type.
     *  @param[in] sink Opens the token's fold over its scratch, which absorbs every scored batch,
     *      and closes it once the walk ends - see @c a_host_attend_sink.
     *  @param[in] config The walk breadth; a scan is refused.
     *  @param[in,out] context The calling thread's own queue and arena.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is viewed.
     *  - @c config_mismatch_k The part does not rank by dot, the heads are not as wide as the
     *    rows, or a medium the queue cannot read.
     *  - @c unsupported_layout_k The heads are not packed along their rows.
     *  - @c unsupported_k @p config asks for a scan.
     *  - @c shape_mismatch_k No heads.
     *  - @c contended_k Another call holds @p context.
     *  - @c overflow_k A staging region's byte count overflows.
     *  - @c out_of_memory_k The arena cannot hold the walk, the heads' dots or the sink's scratch.
     *  - @c io_k A read failed.
     */
    template <a_host_attend_sink<dot_result_t> sink_type_>
    expected<search_result_t> attend(vectors_view_t heads, sink_type_ const& sink, search_config_t config,
                                     traversal_context_t& context) noexcept {
        std::size_t const heads_count = heads.extent(0);
        if (!dimensions()) return {{}, status_code_t::uninitialized_k};
        if (kernel_ != nk_kernel_dot_k || heads.extent(1) != dimensions())
            return {{}, status_code_t::config_mismatch_k};
        if (heads_count && heads.stride_bytes(1) != sizeof(scalar_t)) return {{}, status_code_t::unsupported_layout_k};
        if (config.traversal != traversal_t::walk_k) return {{}, status_code_t::unsupported_k};
        if (!heads_count) return {{}, status_code_t::shape_mismatch_k};
        return attend_rows_(heads, heads_count, sink, config, context);
    }

    /**
     *  @brief Walks every token of @p queries, @p heads_count rows each, as the latency @ref attend
     *      walks one; the batch form, fanning the tokens over @p executor.
     *
     *  @param[in] queries Row t · @p heads_count + h is head h of token t, in any scalar NumKong
     *      casts into the stored one; every row slot imports its token's heads.
     *  @param[in] heads_count Query heads per token; it must divide the rows.
     *  @param[in] sink Opens each token's fold, as the latency @ref attend takes it; tokens open
     *      and close on any thread of @p executor, several at once.
     *  @param[in] config The walk breadth; a scan is refused.
     *  @param[in,out] executor The threads, their queues and their scratch; held for the call.
     *  @param[in] completion Ignored: the call finishes inline.
     *
     *  @par Statuses:
     *  - @c uninitialized_k Nothing is viewed, or @p executor holds no threads or pool workers.
     *  - @c config_mismatch_k The part does not rank by dot, the queries are not as wide as the
     *    rows, or a medium the queues cannot read.
     *  - @c unsupported_k @p config asks for a scan.
     *  - @c shape_mismatch_k No heads, or heads that do not divide the rows.
     *  - @c contended_k Another call holds @p executor, or its pool is running another dispatch.
     *  - @c overflow_k A staging region's byte count overflows.
     *  - @c out_of_memory_k An arena cannot hold its walks, the heads' dots or the sink's scratch.
     *  - @c io_k A read failed.
     */
    template <a_host_attend_sink<dot_result_t> sink_type_>
    expected<search_result_t> attend(rows_view_t queries, std::size_t heads_count, sink_type_ const& sink,
                                     search_config_t config, executor_t& executor,
                                     [[maybe_unused]] completion_t completion = completion_t::blocking_k) noexcept {
        if (!dimensions()) return {{}, status_code_t::uninitialized_k};
        if (kernel_ != nk_kernel_dot_k || (queries.rows && queries.columns != dimensions()))
            return {{}, status_code_t::config_mismatch_k};
        if (config.traversal != traversal_t::walk_k) return {{}, status_code_t::unsupported_k};
        if (!heads_count || queries.rows % heads_count) return {{}, status_code_t::shape_mismatch_k};
        return attend_rows_(queries, heads_count, sink, config, executor);
    }

  private:
    using scratch_allocator_t = arena_allocator<byte_t, forkunion_allocator_t>;
    using candidates_allocator_t = arena_allocator<scored_node_t, forkunion_allocator_t>;
    using results_array_t = sorted_buffer<scored_node_t, closer_scored_node_t, candidates_allocator_t>;

    /** 8-ary: eight 8-byte scored nodes fill one cache line per level scan. */
    using frontier_queue_t = max_heap_dary<8, scored_node_t, further_scored_node_t, candidates_allocator_t>;
    using visited_set_t = growing_hash_set<node_id_t, std::hash<node_id_t>, scratch_allocator_t, visits_kit_type_>;

    /** Where a part keeps its columns: every row of a column as wide as the next. */
    using part_t = nvme_part_t;

    /** Where the row of @p flight starts in the column @p purpose reads of @p part, from the part's
     *  own start. */
    static u64_t row_offset_(nvme_part_t const& part, nvme_purpose_t purpose,
                             nvme_flight<u32_t> const& flight) noexcept {
        switch (purpose) {
        case nvme_purpose_t::score_k: return part.values_begin + u64_t(flight.node) * part.value_row_bytes;
        case nvme_purpose_t::expand_k:
            return part.neighbors_begin + u64_t(flight.node) * part.connectivity * sizeof(node_id_t);
        case nvme_purpose_t::key_k:
        case nvme_purpose_t::confirm_k: return part.keys_begin + u64_t(flight.node) * part.key_row_bytes;
        }
        return 0;
    }

    /** Bytes of any row of the column @p purpose reads in @p part. */
    static u64_t row_length_(nvme_part_t const& part, nvme_purpose_t purpose, nvme_flight<u32_t> const&) noexcept {
        switch (purpose) {
        case nvme_purpose_t::score_k: return part.value_row_bytes;
        case nvme_purpose_t::expand_k: return part.connectivity * sizeof(node_id_t);
        case nvme_purpose_t::key_k:
        case nvme_purpose_t::confirm_k: return part.key_row_bytes;
        }
        return 0;
    }

    /** Whether @p kernel reads rows' norms, as @ref stores_norms answers for this index's own. */
    static bool stores_norms_(nk_kernel_kind_t kernel) noexcept {
        return kernel != nk_kernel_dot_k || quads_compensated<quads_kit_t>;
    }

    /** The norms of @p row that @p kernel reads, or none, so a plain dot never sums a fetched
     *  row. */
    static vector_norms_t norms_(nk_kernel_kind_t kernel, vector_view_t row) noexcept {
        return stores_norms_(kernel) ? dense::norms<quads_kit_t>(row) : vector_norms_t {};
    }

#pragma region Opening

    /** Opens the part at @p path, a file or device or, in SPDK builds, a transport ID: its medium
     *  for the queues, and its header vetted against this instantiation, against @p kernel unless
     *  it is @c nk_kernel_unknown_k, which then takes the metric the header names, and, unless
     *  @p key_dtype is @c unknown_k, for a key column no wider than it. The header comes through
     *  the medium itself, in blocking block-aligned reads. */
    template <typename allocator_type_>
    static status_t open_part_(std::string_view path, dtype_t key_dtype, nk_kernel_kind_t& kernel,
                               allocator_type_ allocator, medium_t& medium, nvme_part_t& part) noexcept {
#if USEARCH_WITH_LINUX_SPDK
        if constexpr (std::is_constructible_v<medium_t, spdk_medium_t&&>)
            if (names_transport_id(path)) {
                auto [name_space, open_status] = spdk_medium_t::open<wait_t>(path);
                if (failed(open_status)) return open_status;
                if (status_t const read = read_part_(name_space, key_dtype, kernel, allocator, part); failed(read))
                    return name_space.template release<wait_t>(), read;
                medium = medium_t {std::move(name_space)};
                return status_code_t::success_k;
            }
#endif
        if (names_transport_id(path)) return status_code_t::unsupported_k;
        if constexpr (!std::is_constructible_v<medium_t, file_medium_t&&>) return status_code_t::config_mismatch_k;
        else {
            auto [file, open_status] = file_medium_t::open(path);
            if (failed(open_status)) return open_status;
            if (status_t const read = read_part_(file, key_dtype, kernel, allocator, part); failed(read)) return read;
            medium = medium_t {std::move(file)};
            return status_code_t::success_k;
        }
    }

    /** Reads a part's header through @p source, any reader with <tt>read_at(offset, bytes)</tt>,
     *  into @p part, vetted as @c open_part_ promises. */
    template <typename source_type_, typename allocator_type_>
    static status_t read_part_(source_type_ const& source, dtype_t key_dtype, nk_kernel_kind_t& kernel,
                               allocator_type_ allocator, nvme_part_t& part) noexcept {
        growing_buffer<byte_t, allocator_type_> header_bytes {allocator};
        if (status_t const read = nvme_read_header(source, header_bytes); failed(read)) return read;
        auto const [persisted, persisted_status] = safegraphs_persisted_part(to_span(header_bytes), allocator);
        if (failed(persisted_status)) return persisted_status;
        safegraphs_name_t const& metric = persisted.metric;
        nk_kernel_kind_t const named = metric.empty() ? kernel
                                                      : nk_kernel_named(metric.characters, metric.view().size());
        if (kernel != nk_kernel_unknown_k && named != kernel) return status_code_t::config_mismatch_k;
        if (status_t const derived = part_of_columns_(persisted.columns, key_dtype, part); failed(derived))
            return derived;
        kernel = named;
        return status_code_t::success_k;
    }

    /** Derives @p part from the persisted @p columns of a dense part: values of this index's scalar
     *  in fixed rows, @c u32 neighbor IDs of a fixed degree, and one key per row, which must widen
     *  into @p key_dtype unless it is @c unknown_k. */
    static status_t part_of_columns_(persisted_columns_t const& columns, dtype_t key_dtype,
                                     nvme_part_t& part) noexcept {
        persisted_column_t const& keys = columns.keys;
        persisted_column_t const& values = columns.values;
        persisted_column_t const& neighbors = columns.neighbors;
        if (keys.offsets || values.offsets || neighbors.offsets || keys.row_width != 1 || !keys.row_bytes ||
            values.dtype != dtype_of(scalar_t::dtype()) || neighbors.dtype != dtype_t::u32_k)
            return status_code_t::config_mismatch_k;
        if (key_dtype != dtype_t::unknown_k && !safegraphs_key_widens(keys.dtype, key_dtype))
            return status_code_t::config_mismatch_k;
        // Sub-byte rows fill whole storage values, as at a RAM shard's growth.
        if (!values.row_width || values.row_width % nk::dimensions_per_value<scalar_t>() || !neighbors.row_width ||
            columns.nodes >= node_id_unknown_k)
            return status_code_t::malformed_k;
        part.nodes = static_cast<u32_t>(columns.nodes);
        part.dimensions = static_cast<u32_t>(values.row_width);
        part.connectivity = static_cast<u32_t>(neighbors.row_width);
        part.key_row_bytes = static_cast<u32_t>(keys.row_bytes);
        part.key_dtype = keys.dtype;
        part.value_row_bytes = static_cast<u32_t>(values.row_bytes);
        part.keys_begin = keys.data.first;
        part.values_begin = values.data.first;
        part.neighbors_begin = neighbors.data.first;
        return status_code_t::success_k;
    }

#pragma endregion Opening

#pragma region Walks

    /** One walk of one row over one shard: its candidates, its admitted set, its visited set, and
     *  the flights it waits on. */
    struct walk_t {

        /** Nodes scored so far, the best ascending. */
        results_array_t results;

        /** Nodes its row admitted so far, the best ascending; empty unless the row admits. */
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

        /** The seeds still to take ahead of its draws, front first: its hints' candidates while
         *  they confirm, then the confirmed ones. */
        std::span<nvme_seed<node_id_t>> seeds;

        /** The shard walked, positional among the call's shards. */
        u32_t shard = 0;

        /** The row slot this walk belongs to. */
        u32_t query_slot = 0;

        /** Hops it issued, hop h taking hop slot h modulo the hops it keeps. */
        u32_t issued_hops = 0;

        /** Hops whose neighbors rows it read, in issue order. */
        u32_t read_hops = 0;

        /** Hops it retired, in issue order, each scoring the rows it fetched. */
        u32_t retired_hops = 0;

        /** Where the walk stands. */
        nvme_walk_stage_t stage = nvme_walk_stage_t::finished_k;

        explicit walk_t(scratch_allocator_t allocator) noexcept
            : results(candidates_allocator_t(allocator)), admitted(candidates_allocator_t(allocator)),
              frontier(candidates_allocator_t(allocator)), visited(allocator) {}
    };

    /** The sizes and shared words every thread of one call reads. */
    struct walk_shape_t {

        /** The distance kind every walk ranks by. */
        nk_kernel_kind_t kernel = nk_kernel_unknown_k;

        /** Rows of the batch. */
        std::size_t queries_count = 0;

        /** Each walk's candidate breadth. */
        std::size_t expansion_factor = 0;

        /** The queue sizes every walk starts from, at that breadth over the widest part's rows. */
        nvme_queue_sizes_t queue_sizes {};

        /** Flights one walk ever holds at once: its landmarks or one expansion and every neighbor
         *  it scores, and one expansion and its neighbors more per further hop in flight. */
        std::size_t walk_flights = 0;

        /** Rows a thread keeps in flight. */
        std::size_t queries_per_thread = 0;

        /** Hops each walk keeps in flight: the queue depth its thread's rows leave idle, one for a
         *  full batch. */
        std::size_t hops_per_walk = 1;

        /** Buffers per flight: two when keys arrive beside values. */
        std::size_t buffers_per_flight = 1;

        /** Bytes every thread's arena carves for its walks, rows and flights. */
        std::size_t scratch_bytes = 0;

        /** Staging buffers every queue holds: @c buffers_per_flight per flight. */
        std::size_t buffers = 0;

        /** Bytes of one staging buffer: the covering read of the widest row any part holds. */
        std::size_t buffer_bytes = 0;

        /** The next row any thread takes. */
        std::size_t* cursor = nullptr;

        /** The first failure any thread hit, which stops every thread priming rows. */
        status_t* failure = nullptr;
    };

    /** Bytes of one staging buffer over every part in @p parts: the covering read of the widest row
     *  any part holds, which walks and scans alike read into. */
    static std::size_t staging_bytes_(std::span<medium_t const> media, std::span<nvme_part_t const> parts) noexcept {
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
     *  @p parts, each walk @p expansion_factor wide and ranking by @p kernel, on @p threads
     *  queues @p queue_depth reads deep, every row in flight staging @p staged_bytes of imported
     *  queries. */
    template <typename query_type_>
    static walk_shape_t walk_shape_(std::span<medium_t const> media, std::span<nvme_part_t const> parts,
                                    nk_kernel_kind_t kernel, std::size_t queue_depth, std::size_t threads,
                                    std::size_t queries_count, std::size_t expansion_factor,
                                    std::size_t staged_bytes) noexcept {
        using slice_t = arena_allocator<byte_t>;
        std::size_t const connectivity = nvme_widest_row(parts);
        walk_shape_t shape;
        shape.kernel = kernel;
        shape.queries_count = queries_count;
        shape.expansion_factor = expansion_factor;
        shape.queue_sizes = nvme_queue_sizes(expansion_factor, connectivity);
        shape.buffers_per_flight = query_type_::key_reads_k == nvme_key_reads_t::scored_k ? 2 : 1;
        std::size_t const first_hop = nvme_first_hop(connectivity);
        std::size_t const hop_depth = parts.size() * first_hop * shape.buffers_per_flight;
        // Rows fill the queue first, since a row costs no speculation; depth a short batch leaves
        // idle widens walks.
        shape.queries_per_thread = min_of(max_of<std::size_t>(1, queue_depth / hop_depth),
                                          max_of<std::size_t>(1, divide_round_up(queries_count, threads)));
        shape.hops_per_walk = max_of<std::size_t>(1, queue_depth / (shape.queries_per_thread * hop_depth));
        shape.walk_flights = first_hop + (shape.hops_per_walk - 1) * (connectivity + 1);
        std::size_t const queries = shape.queries_per_thread, walks = queries * parts.size();
        std::size_t const flights = walks * shape.walk_flights;
        shape.buffers = flights * shape.buffers_per_flight;
        // What `query_walker::reserve` carves, slice by slice, after padding to the first boundary.
        std::size_t const results_bytes = slice_t::reserved_bytes(
            results_array_t::memory_usage(shape.queue_sizes.results));
        std::size_t per_walk = results_bytes + (query_type_::admitting_k ? results_bytes : 0) +
                               slice_t::reserved_bytes(frontier_queue_t::memory_usage(shape.queue_sizes.frontier)) +
                               slice_t::reserved_bytes(visited_set_t::memory_usage(shape.queue_sizes.visited));
        // A walk that ranks heads also carves its query-head groups' frontier: every group's
        // queues and the expanded keys.
        if constexpr (a_ranking_heads_query<query_type_>) {
            nvme_queue_sizes_t const group_sizes = nvme_queue_sizes(attend_group_breadth(expansion_factor),
                                                                    connectivity);
            per_walk += attend_head_groups_k *
                            (slice_t::reserved_bytes(results_array_t::memory_usage(group_sizes.results)) +
                             slice_t::reserved_bytes(frontier_queue_t::memory_usage(group_sizes.frontier))) +
                        slice_t::reserved_bytes(visited_set_t::memory_usage(shape.queue_sizes.results)) +
                        sizeof(ram_head_groups_frontier<results_array_t, frontier_queue_t, visited_set_t>) +
                        default_alignment_k;
        }
        shape.scratch_bytes =
            walks * per_walk + slice_t::reserved_bytes(walks * sizeof(walk_t)) +
            walks * slice_t::reserved_bytes(nvme_landmarks(connectivity) * sizeof(nvme_seed<node_id_t>)) +
            slice_t::reserved_bytes(queries * sizeof(query_type_)) + queries * slice_t::reserved_bytes(staged_bytes) +
            slice_t::reserved_bytes(queries * sizeof(nvme_query_slot_t)) +
            slice_t::reserved_bytes(flights * sizeof(nvme_flight<u32_t>)) +
            slice_t::reserved_bytes(flights * sizeof(u32_t)) +
            3 * slice_t::reserved_bytes(walks * shape.hops_per_walk * sizeof(u32_t)) +
            slice_t::reserved_bytes(walks * shape.hops_per_walk * nvme_landmarks(connectivity) * sizeof(u32_t)) +
            slice_t::reserved_bytes(shape.buffers * sizeof(io_request_t)) +
            slice_t::reserved_bytes(shape.buffers * sizeof(io_completion_t)) + default_alignment_k;
        shape.buffer_bytes = staging_bytes_(media, parts);
        return shape;
    }

    /** Prepares the query of a primed @p row: the norms the call's kernel reads of it. */
    template <typename query_type_>
    static void prime_scoring_(walk_shape_t const& shape, query_type_& row) noexcept {
        row.query_norms = norms_(shape.kernel, row.query);
    }

    /** Scores the staged flights of @p walk as one quad, rescores them through its row, lets an
     *  admitting row test them, folds them, and merges them into its candidates through @p walker;
     *  short tails replicate lane zero, and only real lanes reach the candidates or telemetry. */
    template <typename walker_type_>
    [[gnu::always_inline]] static void score_staged_(walker_type_& walker, walk_t& walk) noexcept {
        using query_t = typename walker_type_::query_t;
        using key_t = typename walker_type_::key_t;
        std::size_t const fill = walk.staged.size();
        constexpr bool keyed = query_t::key_reads_k == nvme_key_reads_t::scored_k;
        query_t& row = walker.queries_[walk.query_slot];
        nvme_part_t const& part = walker.parts_[walk.shard];
        quad<node_id_t> ids;
        quad<vector_view_t> vectors;
        quad<vector_norms_t> norms;
        quad<key_t> keys {};
        for (std::size_t lane = 0; lane != 4; ++lane) {
            u32_t const source = walk.staged[min_of<std::size_t>(lane, fill - 1)];
            ids[lane] = walker.flights_[source].node;
            vectors[lane] = vector_view_t {
                reinterpret_cast<scalar_t const*>(walker.fetched_row_(source, nvme_purpose_t::score_k, source)),
                part.dimensions};
            norms[lane] = norms_(walker.shape_.kernel, vectors[lane]);
            if constexpr (keyed) keys[lane] = walker.fetched_key_(source);
        }
        std::span<key_t const> const lane_keys = std::span<key_t const>(keys).first(keyed ? fill : 0);
        scores_result<dot_result_t> scores = dense::scores<quads_kit_t>(walker.shape_.kernel, row.query,
                                                                        row.query_norms, vectors, norms);
        row.rescore_quad(ids, vectors, norms, scores, fill, lane_keys);
        walker.telemetry_.computed_distances += fill;
        quad<scored_node_t> scored_batch;
        for (std::size_t lane = 0; lane != fill; ++lane)
            scored_batch[lane] = scored_node_t {ids[lane], scores.distances[lane]};
        std::span<scored_node_t> const scored = std::span(scored_batch).first(fill);
        nk::matrix_view<dot_result_t> const dots = scored_head_dots(row, scores, fill);
        if constexpr (query_t::admitting_k) walker.admit_scored_(walk, scored);
        walk_demand_t const demand = row.fold_of_walk(walk).absorb(scored, dots);
        for (u32_t const flight : walk.staged) walker.release_flight_(flight);
        walk.staged.clear();
        if (demand == walk_demand_t::sated_k) {
            walk.stage = nvme_walk_stage_t::draining_k;
            return;
        }
        if constexpr (walker_type_::ranks_heads_k) walker.rank_head_groups_(walk, scored, dots);
        network_sort(scored, closer_scored_node_t {});
        walker.rank_(walk, scored);
    }

    /** A dense row relates nothing, so every contender goes on to its predicate. */
    template <typename walker_type_, std::size_t extent_>
    static void ask_relation_(walker_type_&, walk_t const&, std::span<u32_t const, extent_>,
                              std::span<admission_t, extent_> related) noexcept {
        for (admission_t& admission : related) admission = admission_t::admit_k;
    }

    /** The batch @ref query_walker::run_walks walks on @p executor, a batch's executor or a latency
     *  form's context, inside a call of its own: @p queries_count queries over every part in
     *  @p parts on @p media, the list of @p media_list_key, each walk @p expansion_factor wide and
     *  ranking by @p kernel, and each row staging @p staged_bytes of the queries it imports. */
    template <typename query_type_, typename executor_type_>
    static expected<search_result_t> walk_queries_(std::span<medium_t const> media, media_list_key_t media_list_key,
                                                   std::span<nvme_part_t const> parts, nk_kernel_kind_t kernel,
                                                   executor_type_& executor, std::size_t queries_count,
                                                   std::size_t expansion_factor,
                                                   typename query_type_::inputs_t const& inputs,
                                                   std::size_t staged_bytes,
                                                   std::span<std::size_t const> counts) noexcept {
        if (parts.empty()) return {{}, status_code_t::uninitialized_k};
        if (!queries_count) return {{}, status_code_t::success_k};
        std::size_t const queue_depth = nvme_call_depth(executor, media, parts);
        walk_shape_t const shape = walk_shape_<query_type_>(media, parts, kernel, queue_depth, executor.size(),
                                                            queries_count, expansion_factor, staged_bytes);
        auto [call, call_status] = nvme_begin_call(executor, media, media_list_key, queue_depth, shape.scratch_bytes,
                                                   shape.buffers, shape.buffer_bytes);
        if (failed(call_status)) return {{}, call_status};
        if constexpr (query_type_::admitting_k)
            if (status_t const opened = open_predicate(*inputs.predicate, executor); failed(opened))
                return {{}, opened};
        return query_walker<nvme_index, query_type_>::run_walks(media, parts, executor, shape, inputs, counts);
    }

#pragma endregion Walks

#pragma region Rows

    /** The rows of a search over this one part, ranked by node ID, so no key resolves: each slot
     *  imports its query into its own staging. A filtered row admits by node ID as it scores, and
     *  ranks and stops on what it admitted. */
    template <typename heads_type_, typename predicate_type_>
    struct node_search_query {
        using key_t = node_id_t;
        using fold_t = dummy_fold_t;
        inline static constexpr nvme_key_reads_t key_reads_k = nvme_key_reads_t::outputs_k;
        inline static constexpr bool admitting_k =
            !std::is_same_v<std::remove_cv_t<predicate_type_>, dummy_predicate_t>;

        /** The batch every row of the call reads and writes, and the matches summed over it. */
        struct inputs_t {
            rows_view_t queries;
            nk_kernel_kind_t kernel = nk_kernel_unknown_k;
            heads_type_ const& heads;
            predicate_type_* predicate = nullptr;
            nk::matrix_span<node_id_t> node_ids;
            nk::matrix_span<distance_t> distances;
            std::span<u32_t> counts;
            std::size_t& found;
        };

        inputs_t const& inputs;
        [[no_unique_address]] scratch_allocator_t allocator;
        bytes_span_t staged;
        std::size_t row = 0;
        vector_view_t query;
        vector_norms_t query_norms {};

        /** Bytes a slot stages: its query, imported. */
        static std::size_t staged_bytes(std::size_t columns) noexcept {
            return staged_rows_bytes(vector_dtype_k, 1, columns);
        }

        node_search_query(inputs_t const& inputs, scratch_allocator_t allocator) noexcept
            : inputs(inputs), allocator(allocator) {}
        status_t reserve(std::size_t, std::size_t) noexcept {
            std::size_t const bytes = staged_bytes(inputs.queries.columns);
            byte_t* const allocated = allocator.allocate(bytes);
            if (!allocated) return status_code_t::out_of_memory_k;
            staged = {allocated, bytes};
            return status_code_t::success_k;
        }
        void prime_query(std::size_t new_query_index) noexcept {
            row = new_query_index;
            query = import_staged_rows<elementwise_kit_t, rmscast_kit_t, scalar_t>(inputs.queries, row, 1,
                                                                                   inputs.kernel, staged.data())
                        .row(0)
                        .as_vector();
        }
        void rescore_quad(quad<node_id_t> const& ids, quad<vector_view_t> const& vectors,
                          quad<vector_norms_t> const& norms, scores_result<dot_result_t>& scores, std::size_t count,
                          std::span<key_t const>) const noexcept {
            if constexpr (!std::is_same_v<heads_type_, dummy_heads_t>)
                indexer_rescoring<quads_kit_t> {inputs.heads.row(row)}(ids, vectors, norms, scores, count);
        }
        fold_t fold_of_walk(walk_t const&) const noexcept { return {}; }
        results_array_t const& stopping_candidates(walk_t const& walk) const noexcept { return walk.results; }

        /** A filtered walk stops on what its row admitted, so the admitted set fills before it
         *  stops. */
        results_array_t const& stopping_candidates(walk_t const& walk) const noexcept
            requires admitting_k
        {
            return walk.admitted;
        }
        void finish_walk(walk_t const& walk) noexcept {
            results_array_t const& ranked = stopping_candidates(walk);
            std::size_t const kept = min_of(ranked.size(), inputs.node_ids.extent(1));
            bool const keeps_distances = inputs.distances.extent(1) != 0;
            for (std::size_t rank = 0; rank != kept; ++rank) {
                inputs.node_ids[row, rank] = ranked[rank].node_id;
                if (keeps_distances) inputs.distances[row, rank] = ranked[rank].distance;
            }
            if (!inputs.counts.empty()) inputs.counts[row] = static_cast<u32_t>(kept);
            atomic_ref<std::size_t>(inputs.found).store_add(kept, std::memory_order_relaxed);
        }
        std::size_t output_count() const noexcept { return 0; }
        shard_node_t output_locator(std::size_t) const noexcept { return {}; }
        void resolve_output_key(std::size_t, key_t const&) noexcept {}
        status_t finish_query() noexcept { return status_code_t::success_k; }
    };

    /** The rows of graph products over this one part: one fold per slot appends every scored pair
     *  to its row of the outputs until the row fills, counting past it. Each slot imports its
     *  left-hand row into its own staging. */
    struct node_multiply_query_t {
        using key_t = node_id_t;
        using fold_t = multiply_fold<node_id_t, dot_result_t>;
        inline static constexpr nvme_key_reads_t key_reads_k = nvme_key_reads_t::outputs_k;
        inline static constexpr bool admitting_k = false;

        /** The batch every row of the call reads and writes, and the pairs scored over it. */
        struct inputs_t {
            rows_view_t left;
            nk::matrix_span<node_id_t> node_ids;
            nk::matrix_span<dot_result_t> products;
            std::span<u32_t> counts;
            std::size_t& scored;
        };

        inputs_t const& inputs;
        [[no_unique_address]] scratch_allocator_t allocator;
        bytes_span_t staged;
        fold_t pairs;
        std::size_t row = 0;
        vector_view_t query;
        vector_norms_t query_norms {};

        /** Bytes a slot stages: its left-hand row, imported. */
        static std::size_t staged_bytes(std::size_t columns) noexcept {
            return staged_rows_bytes(vector_dtype_k, 1, columns);
        }

        node_multiply_query_t(inputs_t const& inputs, scratch_allocator_t allocator) noexcept
            : inputs(inputs), allocator(allocator) {}
        status_t reserve(std::size_t, std::size_t) noexcept {
            std::size_t const bytes = staged_bytes(inputs.left.columns);
            byte_t* const allocated = allocator.allocate(bytes);
            if (!allocated) return status_code_t::out_of_memory_k;
            staged = {allocated, bytes};
            return status_code_t::success_k;
        }
        void prime_query(std::size_t new_query_index) noexcept {
            row = new_query_index;
            // A product walks by dot, which never narrows at unit RMS.
            query = import_staged_rows<elementwise_kit_t, rmscast_kit_t, scalar_t>(inputs.left, row, 1, nk_kernel_dot_k,
                                                                                   staged.data())
                        .row(0)
                        .as_vector();
            pairs = fold_t {to_span(inputs.node_ids.row(row).as_vector()),
                            to_span(inputs.products.row(row).as_vector())};
        }
        void rescore_quad(quad<node_id_t> const&, quad<vector_view_t> const&, quad<vector_norms_t> const&,
                          scores_result<dot_result_t>&, std::size_t, std::span<key_t const>) const noexcept {}
        fold_t& fold_of_walk(walk_t const&) noexcept { return pairs; }
        results_array_t const& stopping_candidates(walk_t const& walk) const noexcept { return walk.results; }
        void finish_walk(walk_t const&) noexcept {}
        std::size_t output_count() const noexcept { return 0; }
        shard_node_t output_locator(std::size_t) const noexcept { return {}; }
        void resolve_output_key(std::size_t, key_t const&) noexcept {}
        status_t finish_query() noexcept {
            if (!inputs.counts.empty()) inputs.counts[row] = static_cast<u32_t>(pairs.scored);
            atomic_ref<std::size_t>(inputs.scored).store_add(pairs.scored, std::memory_order_relaxed);
            return status_code_t::success_k;
        }
    };

    /** The tokens of an @c attend: each slot imports its token's heads, which rescore every
     *  scored quad, a node ranking by its best head, and keeps every head's dots of the latest
     *  quad beside the scratch of the token's fold, which @p sink_type_ opens as the token primes
     *  and closes once its walk ends. A @c a_final_ranks_sink folds none of the walk's quads:
     *  the slot keeps each query-head group's nearest keys it scored, each with every head's
     *  dots, and folds them nearest first before the close, so no row is read twice. */
    template <typename sink_type_>
    struct node_attend_query {
        using key_t = node_id_t;
        using fold_t = typename sink_type_::fold_t;
        using rescoring_t = attend_heads_rescoring<quads_kit_t>;
        inline static constexpr nvme_key_reads_t key_reads_k = nvme_key_reads_t::outputs_k;
        inline static constexpr bool admitting_k = false;
        inline static constexpr bool ranks_heads_k = true;

        /** The tokens every slot of the call reads, the caller's sink, and the keys a final-ranks
         *  token keeps per query-head group, each group's breadth, zero for any other sink. */
        struct inputs_t {
            rows_view_t queries;
            std::size_t heads_count = 0;
            sink_type_ const& sink;
            std::size_t group_breadth = 0;
        };

        inputs_t const& inputs;
        [[no_unique_address]] scratch_allocator_t allocator;
        bytes_span_t staged;
        rescoring_t rescoring;
        std::optional<fold_t> fold;
        std::size_t token = 0;
        vector_view_t query;
        vector_norms_t query_norms {};

        /** The keys each query-head group of a final-ranks token ranks, as the walk's groups rank
         *  them, by slot, @c inputs.group_breadth slots a group; @c final_slots orders each group's
         *  as a heap, furthest first, and @c final_dots holds every head's dots of each key, one
         *  row per slot. */
        std::span<scored_node_t> final_nodes;
        std::span<u32_t> final_slots;
        nk::matrix_span<dot_result_t> final_dots;
        std::array<std::size_t, attend_head_groups_k> final_counts {};

        /** Bytes a slot stages: its token's heads imported, every head's dots of a quad, then the
         *  scratch the sink asks for, and for a final-ranks token the keys it keeps. */
        static std::size_t staged_bytes(inputs_t const& inputs) noexcept {
            using slice_t = arena_allocator<byte_t>;
            std::size_t const heads_count = inputs.heads_count,
                              kept = attend_groups_count(heads_count) * inputs.group_breadth;
            std::size_t const folding_bytes = staged_rows_bytes(vector_dtype_k, heads_count, inputs.queries.columns) +
                                              slice_t::reserved_bytes(rescoring_t::head_dots_bytes(heads_count)) +
                                              inputs.sink.scratch_bytes(heads_count);
            if constexpr (!a_final_ranks_sink<sink_type_>) return folding_bytes;
            return slice_t::reserved_bytes(folding_bytes) + slice_t::reserved_bytes(kept * sizeof(scored_node_t)) +
                   slice_t::reserved_bytes(kept * sizeof(u32_t)) + kept * heads_count * sizeof(dot_result_t);
        }

        node_attend_query(inputs_t const& inputs, scratch_allocator_t allocator) noexcept
            : inputs(inputs), allocator(allocator) {}
        status_t reserve(std::size_t, std::size_t) noexcept {
            std::size_t const bytes = staged_bytes(inputs);
            byte_t* const allocated = allocator.allocate(bytes);
            if (!allocated) return status_code_t::out_of_memory_k;
            staged = {allocated, bytes};
            std::size_t const heads_bytes = staged_rows_bytes(vector_dtype_k, inputs.heads_count,
                                                              inputs.queries.columns);
            rescoring.head_dots = rescoring_t::head_dots_of(
                staged.subspan(heads_bytes, rescoring_t::head_dots_bytes(inputs.heads_count)));
            using slice_t = arena_allocator<byte_t>;
            std::size_t const kept = attend_groups_count(inputs.heads_count) * inputs.group_breadth;
            byte_t* const kept_begin = staged.data() +
                                       slice_t::reserved_bytes(
                                           heads_bytes +
                                           slice_t::reserved_bytes(rescoring_t::head_dots_bytes(inputs.heads_count)) +
                                           inputs.sink.scratch_bytes(inputs.heads_count));
            byte_t* const slots_begin = kept_begin + slice_t::reserved_bytes(kept * sizeof(scored_node_t));
            byte_t* const dots_begin = slots_begin + slice_t::reserved_bytes(kept * sizeof(u32_t));
            final_nodes = {reinterpret_cast<scored_node_t*>(kept_begin), kept};
            final_slots = {reinterpret_cast<u32_t*>(slots_begin), kept};
            final_dots = {reinterpret_cast<dot_result_t*>(dots_begin), kept, inputs.heads_count};
            return status_code_t::success_k;
        }
        void prime_query(std::size_t new_token) noexcept {
            using slice_t = arena_allocator<byte_t>;
            token = new_token;
            std::size_t const heads_count = inputs.heads_count;
            // Attention walks by dot, which never narrows at unit RMS.
            rescoring.heads = import_staged_rows<elementwise_kit_t, rmscast_kit_t, scalar_t>(
                inputs.queries, token * heads_count, heads_count, nk_kernel_dot_k, staged.data());
            query = rescoring.heads.row(0).as_vector();
            std::size_t const scratch_offset = staged_rows_bytes(vector_dtype_k, heads_count, inputs.queries.columns) +
                                               slice_t::reserved_bytes(rescoring_t::head_dots_bytes(heads_count));
            fold.emplace(
                inputs.sink.open(token, staged.subspan(scratch_offset, inputs.sink.scratch_bytes(heads_count))));
            final_counts.fill(0);
        }
        void rescore_quad(quad<node_id_t> const& ids, quad<vector_view_t> const& vectors,
                          quad<vector_norms_t> const& norms, scores_result<dot_result_t>& scores, std::size_t count,
                          std::span<key_t const>) const noexcept {
            rescoring(ids, vectors, norms, scores, count);
        }
        fold_t& fold_of_walk(walk_t const&) noexcept { return *fold; }
        node_attend_query& fold_of_walk(walk_t const&) noexcept
            requires a_final_ranks_sink<sink_type_>
        {
            return *this;
        }

        /** Ranks the keys of a scored quad into every query-head group as the walk's groups rank
         *  them, at @ref attend_group_distance of @p dots, keeping each with every head's dots. */
        walk_demand_t absorb(std::span<scored_node_t const> scored, nk::matrix_view<dot_result_t> dots) noexcept
            requires a_final_ranks_sink<sink_type_>
        {
            for (std::size_t group = 0; group != attend_groups_count(inputs.heads_count); ++group)
                for (std::size_t lane = 0; lane != scored.size(); ++lane)
                    keep_final_(group, scored_node_t(scored[lane].node_id, attend_group_distance(dots, group, lane)),
                                dots, lane);
            return walk_demand_t::continue_k;
        }

        /** Keeps @p entry in query-head group @p group, with lane @p lane of every head's @p dots,
         *  unless the group is full of nearer keys; a full group evicts its furthest. */
        void keep_final_(std::size_t group, scored_node_t entry, nk::matrix_view<dot_result_t> dots,
                         std::size_t lane) noexcept {
            std::size_t const breadth = inputs.group_breadth;
            std::size_t& count = final_counts[group];
            u32_t* const heap = final_slots.data() + group * breadth;
            // Furthest first, so the heap's top is the furthest kept, which a nearer key evicts.
            auto const further = [&](u32_t left, u32_t right) noexcept {
                return further_scored_node_t {}(final_nodes[left], final_nodes[right]);
            };
            bool const full = count == breadth;
            if (full && (!breadth || !closer_scored_node_t {}(entry, final_nodes[heap[0]]))) return;
            u32_t const slot = full ? heap[0] : static_cast<u32_t>(group * breadth + count);
            final_nodes[slot] = entry;
            for (std::size_t head = 0; head != dots.extent(0); ++head) final_dots[slot, head] = dots[head, lane];
            if (full) {
                replace_farthest(std::span<u32_t>(heap, count), slot, further);
                return;
            }
            heap[count++] = slot;
            push_farthest(std::span<u32_t>(heap, count), further);
        }
        results_array_t const& stopping_candidates(walk_t const& walk) const noexcept { return walk.results; }
        std::size_t heads_count() const noexcept { return inputs.heads_count; }
        void finish_walk(walk_t const&) noexcept {}
        std::size_t output_count() const noexcept { return 0; }
        shard_node_t output_locator(std::size_t) const noexcept { return {}; }
        void resolve_output_key(std::size_t, key_t const&) noexcept {}
        status_t finish_query() noexcept {
            if constexpr (a_final_ranks_sink<sink_type_>) fold_final_ranks_();
            inputs.sink.close(*fold, token);
            return status_code_t::success_k;
        }

        /** Folds the nearest @c wanted distinct keys the query-head groups kept, by their best dot,
         *  a quad at a time, their dots staged where a scored quad's would be. */
        void fold_final_ranks_() noexcept {
            std::size_t kept = 0;
            for (std::size_t group = 0; group != attend_groups_count(inputs.heads_count); ++group)
                for (std::size_t index = 0; index != final_counts[group]; ++index)
                    final_slots[kept++] = final_slots[group * inputs.group_breadth + index];
            auto const nearer = [&](u32_t left, u32_t right) noexcept {
                return closer_scored_node_t {}(final_nodes[left], final_nodes[right]);
            };
            // By key, nearest copy first, so each key keeps one slot; then nearest first.
            partial_sort(final_slots.first(kept), kept, [&](u32_t left, u32_t right) noexcept {
                return final_nodes[left].node_id != final_nodes[right].node_id
                           ? final_nodes[left].node_id < final_nodes[right].node_id
                           : nearer(left, right);
            });
            std::size_t distinct = 0;
            for (std::size_t index = 0; index != kept; ++index)
                if (!distinct ||
                    final_nodes[final_slots[index]].node_id != final_nodes[final_slots[distinct - 1]].node_id)
                    final_slots[distinct++] = final_slots[index];
            std::size_t const folded = min_of<std::size_t>(distinct, inputs.sink.wanted());
            partial_sort(final_slots.first(distinct), folded, nearer);
            for (std::size_t first = 0; first < folded; first += quad_lanes_k) {
                std::size_t const count = min_of(folded - first, quad_lanes_k);
                quad<scored_node_t> scored_batch;
                for (std::size_t lane = 0; lane != count; ++lane) {
                    u32_t const slot = final_slots[first + lane];
                    dot_result_t best = final_dots[slot, 0];
                    for (std::size_t head = 0; head != inputs.heads_count; ++head) {
                        rescoring.head_dots[head, lane] = final_dots[slot, head];
                        best = attend_best_dot(best, final_dots[slot, head]);
                    }
                    scored_batch[lane] = scored_node_t(final_nodes[slot].node_id, 1 - static_cast<distance_t>(best));
                }
                nk::matrix_view<dot_result_t> const dots =
                    rescoring.head_dots[nk::all, nk::range(std::size_t {0}, count), nk::slice];
                if (fold->absorb(std::span(scored_batch).first(count), dots) == walk_demand_t::sated_k) return;
            }
        }

        /** Every head's dots of a scored quad, one row per head. */
        friend nk::matrix_view<dot_result_t> scored_head_dots(node_attend_query const& row,
                                                              scores_result<dot_result_t> const& scores,
                                                              std::size_t count) noexcept {
            return scored_head_dots(row.rescoring, scores, count);
        }
    };

    /** Walks every row of @p queries on @p executor, a batch's executor or a latency form's
     *  context, under @p heads and @p predicate, each walk as wide as @p config asks or as the
     *  rankings, whichever is wider. */
    template <typename heads_type_, typename predicate_type_, typename executor_type_>
    expected<search_result_t> search_rows_(rows_view_t queries, heads_type_ const& heads,
                                           nk::matrix_span<node_id_t> node_ids, nk::matrix_span<distance_t> distances,
                                           std::span<u32_t> counts, search_config_t config, predicate_type_& predicate,
                                           executor_type_& executor) noexcept {
        using query_t = node_search_query<heads_type_, predicate_type_>;
        std::size_t found = 0;
        typename query_t::inputs_t const inputs {queries,  kernel_,   heads,  &predicate,
                                                 node_ids, distances, counts, found};
        std::size_t const expansion_factor = max_of(non_zero_expansion_factor(config), node_ids.extent(1));
        auto [walked, status] = walk_queries_<query_t>(
            std::span<medium_t const>(&medium_, 1), media_list_key_t {media_identity_, 0},
            std::span<nvme_part_t const>(&part_, 1), kernel_, executor, queries.rows, expansion_factor, inputs,
            query_t::staged_bytes(queries.columns), {});
        walked.count = found;
        return {walked, status};
    }

    /** Walks every left-hand row of @p left on @p executor, keeping each row's scored pairs. */
    template <typename executor_type_>
    expected<search_result_t> multiply_rows_(rows_view_t left, nk::matrix_span<node_id_t> node_ids,
                                             nk::matrix_span<dot_result_t> products, std::span<u32_t> counts,
                                             search_config_t config, executor_type_& executor) noexcept {
        using query_t = node_multiply_query_t;
        std::size_t scored = 0;
        typename query_t::inputs_t const inputs {left, node_ids, products, counts, scored};
        auto [walked, status] = walk_queries_<query_t>(
            std::span<medium_t const>(&medium_, 1), media_list_key_t {media_identity_, 0},
            std::span<nvme_part_t const>(&part_, 1), kernel_, executor, left.rows, non_zero_expansion_factor(config),
            inputs, query_t::staged_bytes(left.columns), {});
        walked.count = scored;
        return {walked, status};
    }

    /** Walks every token of @p queries, @p heads_count rows each, on @p executor into @p sink. */
    template <typename sink_type_, typename executor_type_>
    expected<search_result_t> attend_rows_(rows_view_t queries, std::size_t heads_count, sink_type_ const& sink,
                                           search_config_t config, executor_type_& executor) noexcept {
        using query_t = node_attend_query<sink_type_>;
        std::size_t const expansion_factor = non_zero_expansion_factor(config);
        std::size_t group_breadth = 0;
        if constexpr (a_final_ranks_sink<sink_type_>) group_breadth = attend_group_breadth(expansion_factor);
        typename query_t::inputs_t const inputs {queries, heads_count, sink, group_breadth};
        return walk_queries_<query_t>(std::span<medium_t const>(&medium_, 1), media_list_key_t {media_identity_, 0},
                                      std::span<nvme_part_t const>(&part_, 1), kernel_, executor,
                                      queries.rows / heads_count, expansion_factor, inputs,
                                      query_t::staged_bytes(inputs), {});
    }

#pragma endregion Rows

    /** The part's file or device, open for the queues. */
    medium_t medium_;

    /** The identity @ref view drew for the medium, which keys the rings' file tables; a view never
     *  swaps, so its epoch stays zero. */
    u64_t media_identity_ = 0;

    /** Where the part keeps its columns. */
    nvme_part_t part_;

    /** The distance kind every search ranks by. */
    nk_kernel_kind_t kernel_ = nk_kernel_angular_k;
};

#pragma endregion Index

} // namespace unum::usearch::dense
