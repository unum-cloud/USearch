/**
 *  @file include/usearch/dense/types.hpp
 *  @author Ash Vardanian
 *  @date September 27, 2026
 *  @brief The dense tier's vocabulary, shared by its RAM, VRAM & NVMe indexes.
 */
#pragma once

#include <cstring> // `std::memcmp` - keys compare by their bytes, whatever their type

#include <bit>         // `std::bit_cast` - the sign of an integer `1 - dot`
#include <concepts>    // `std::same_as` - the attend sinks' and the sharded indexes' verb shapes
#include <limits>      // `std::numeric_limits` - the reducer's hit ceiling & unscored rows
#include <memory>      // `std::allocator_traits` - a block-scaled scalar's scales table
#include <span>        // `std::span` - the reducer's rankings & outputs
#include <type_traits> // `std::is_trivially_copyable_v` - an attend sink travels as bytes
#include <variant>     // `std::monostate` - the scales table of a scalar without block scales

#include <numkong/tensor.hpp> // `nk::matrix_view` - the indexer heads

#include "usearch/utilities/types.hpp"
#include "usearch/utilities/ram_buffers.hpp" // `growing_buffer` - the reducer's staging
#include "usearch/utilities/ram_sorts.hpp"   // `radix_group`, `partial_sort` - the reducer's grouping & selection

namespace unum::usearch::dense {
using namespace unum::usearch::utilities;

/** Graph node identifier within one dense shard - 32 bits, the 4-billion ceiling every dense tower
 *  and the C ABI share. */
using node_id_t = u32_t;

/** Reserved all-ones value, never a valid node ID within a shard; the lock & empty-slot sentinel
 *  of every dense neighbor list. */
inline constexpr node_id_t node_id_unknown_k = node_id_limits<node_id_t>::unknown_k;

/** Rows one dense shard may ever host: the 32-bit ID space less the sentinel, which also marks a
 *  closed claim word, so no count reaches it. */
inline constexpr std::size_t node_capacity_k = std::size_t {node_id_unknown_k} - 1;

/** The form every dense tower names its entries by. */
using shard_node_t = shard_node<node_id_t>;
static_assert(sizeof(shard_node_t) == 8,
              "A shard node is an 8-byte hot entry of every sharded walk, a power of two that never straddles a line");

/** Capability cascade for every scalar, shared by all its metrics: each capability group - the
 *  CPU's in @c ram_metric.hpp, NVIDIA's in @c vram_nvidia_metric.cuh - specializes it under a
 *  constraint on @p caps_. Reading order is the priority order; the first kit this build compiled
 *  whose @c capability_k @p caps_ admits wins, else the fallback does. */
template <nk::a_numeric_dtype scalar_, nk_capability_t caps_>
struct quads_ladder;

/** The tiles, values, RMS-cast and visited-set cascades, which @c ram_metric.hpp defines, declared
 *  here so a kit pick can be named without the CPU kits. */
template <nk::a_numeric_dtype scalar_, nk_capability_t caps_>
struct tiles_ladder;
template <nk_capability_t caps_>
struct elementwise_ladder;
template <typename scalar_type_, nk_capability_t caps_>
struct rmscast_ladder;
template <nk_capability_t caps_>
struct visits_hash_set_ladder;

/** The GPU kernels only dense indexes launch, the first template argument of each vendor's dense
 *  kernel template - @c cuda_dense_kernel and @c amd_dense_kernel - and the words of Apple's dense
 *  exported names; the walks basic graphs share stay in @c util::vram_kernel_t. A vendor sizes its
 *  table of loaded dense kernels by @c count_k. */
enum class vram_dense_kernel_t : u32_t {

    /** A search rescoring its candidates through the indexer heads. */
    search_indexer_k,

    /** Scores every visible row against each query, without walking the graph. */
    scan_k,

    /** Merges each query's matches across the row ranges a scan split its rows into. */
    merge_ranges_k,

    /** A walk keeping every scored pair, rather than ranked matches. */
    multiply_k,

    /** A walk handing every batch it scores, with each query head's dots, to the caller's sink. */
    attend_k,

    /** Re-selects each row of a fold bin's shard from its members and its cross results, or merges
     *  the picks other shards of the bin made of it into its row. */
    fold_k,

    /** Rebuilds the norms column from the stored vectors. */
    derive_norms_k,

    /** Ranks a walk's matches into the queries' rankings. */
    resolve_matches_k,

    /** Merges the rankings of several shards' walks per query. */
    merge_matches_k,

    /** Casts rows into the stored scalar, scaled to unit RMS. */
    rmscast_k,

    /** Moves every node's vector, norms and key into its part's target, a split's last pass. */
    split_nodes_k,

    /** Copies listed nodes' rows into a caller's matrix, cast into its scalar. */
    gather_vectors_k,

    /** Resolves one shard's walked products into keys through its device key column. */
    resolve_products_k,

    /** Collects every query's distinct keys across its token rows and the shards. */
    nominate_keys_k,

    /** Takes one shard's best dot of every nominee per token row of its query. */
    maxsim_rescore_k,

    /** Takes the best of every shard's dots per token row, summed over the rows. */
    maxsim_fold_k,

    /** Appends every query's best-scoring nominees to a tape. */
    top_k_k,

    /** The number of kernels, sizing the tables of loaded kernels. */
    count_k,
};

/** The Itanium spelling of @ref vram_dense_kernel_t inside a dense kernel's own scope, @c S1_, as
 *  @c vram_kernel_symbol documents. */
constexpr char const* kernel_enum_mangling(vram_dense_kernel_t) noexcept { return "NS1_19vram_dense_kernel_tE"; }

/** The breadth a GPU insert walks, @p expansion_factor or, when it asks for none, a measured 128:
 *  on SIFT-10M u8 at connectivity 32, inserting at the 64 of @ref default_expansion_factor instead
 *  dropped recall@10 at search breadths 64, 128 and 1024 from 0.9302, 0.9717 and 0.9989 to 0.9158,
 *  0.9610 and 0.9978. */
constexpr std::size_t vram_insert_expansion(std::size_t expansion_factor) noexcept {
    return expansion_factor ? expansion_factor : 128;
}

/** The NumKong dtype a column of @p dtype stores, or @c nk_dtype_unknown_k where NumKong has
 *  none. */
constexpr nk_dtype_t nk_dtype_of(dtype_t dtype) noexcept {
    switch (dtype) {
    case dtype_t::f64_k: return nk_f64_k;
    case dtype_t::f32_k: return nk_f32_k;
    case dtype_t::bf16_k: return nk_bf16_k;
    case dtype_t::f16_k: return nk_f16_k;
    case dtype_t::e5m2_k: return nk_e5m2_k;
    case dtype_t::e4m3_k: return nk_e4m3_k;
    case dtype_t::e3m2_k: return nk_e3m2_k;
    case dtype_t::e2m3_k: return nk_e2m3_k;
    case dtype_t::nvfp4_k: return nk_nvfp4_k;
    case dtype_t::i64_k: return nk_i64_k;
    case dtype_t::i32_k: return nk_i32_k;
    case dtype_t::i16_k: return nk_i16_k;
    case dtype_t::i8_k: return nk_i8_k;
    case dtype_t::i4x2_k: return nk_i4_k;
    case dtype_t::u64_k: return nk_u64_k;
    case dtype_t::u32_k: return nk_u32_k;
    case dtype_t::u16_k: return nk_u16_k;
    case dtype_t::u8_k: return nk_u8_k;
    case dtype_t::u4x2_k: return nk_u4_k;
    case dtype_t::u1x8_k: return nk_u1_k;
    default: return nk_dtype_unknown_k;
    }
}

/** The column dtype storing NumKong's @p dtype, or @c dtype_t::unknown_k where SafeGraphs has no
 *  token. */
constexpr dtype_t dtype_of(nk_dtype_t dtype) noexcept {
    switch (dtype) {
    case nk_f64_k: return dtype_t::f64_k;
    case nk_f32_k: return dtype_t::f32_k;
    case nk_bf16_k: return dtype_t::bf16_k;
    case nk_f16_k: return dtype_t::f16_k;
    case nk_e5m2_k: return dtype_t::e5m2_k;
    case nk_e4m3_k: return dtype_t::e4m3_k;
    case nk_e3m2_k: return dtype_t::e3m2_k;
    case nk_e2m3_k: return dtype_t::e2m3_k;
    case nk_nvfp4_k: return dtype_t::nvfp4_k;
    case nk_i64_k: return dtype_t::i64_k;
    case nk_i32_k: return dtype_t::i32_k;
    case nk_i16_k: return dtype_t::i16_k;
    case nk_i8_k: return dtype_t::i8_k;
    case nk_i4_k: return dtype_t::i4x2_k;
    case nk_u64_k: return dtype_t::u64_k;
    case nk_u32_k: return dtype_t::u32_k;
    case nk_u16_k: return dtype_t::u16_k;
    case nk_u8_k: return dtype_t::u8_k;
    case nk_u4_k: return dtype_t::u4x2_k;
    case nk_u1_k: return dtype_t::u1x8_k;
    default: return dtype_t::unknown_k;
    }
}

/** Orders scored nodes nearest-first, equal distances by node ID, so ties rank alike whatever order
 *  their reads land in; the comparator of the sorted result candidates. */
struct closer_scored_node_t {
    static bool operator()(scored_node_t first, scored_node_t second) noexcept {
        return closer_ranked(first.distance, first.node_id, second.distance, second.node_id);
    }
};

/** Orders scored nodes furthest-first, the exact reverse of @ref closer_scored_node_t; the
 *  comparator of the max-heap frontier. */
struct further_scored_node_t {
    static bool operator()(scored_node_t first, scored_node_t second) noexcept {
        return closer_scored_node_t {}(second, first);
    }
};

/** Vector dimensions and neighbor slots per node, fixed when a dense index is constructed. */
struct geometry_t {
    std::size_t dimensions = 0;
    connectivity_t connectivity {};
    bool operator==(geometry_t const&) const noexcept = default;
};

/** The breadth every graph engine counts its candidates in. */
using candidates_count_t = u32_t;

/** Requested capacity for a @c reserve() call, on every residency that writes. */
struct reserve_capacity_t {

    /** Entries the index must be able to host. */
    std::size_t capacity = 0;

    /** Rows the index may ever host, clamped to @ref node_capacity_k; past it every claim answers
     *  @c overflow_k. A RAM reservation only lowers it, a GPU's first growth fixes it. */
    std::size_t ceiling = node_capacity_k;

    /** A request for @p entries; the ceiling is set by name only, so no positional field binds to
     *  it. */
    reserve_capacity_t(std::size_t entries = 0) noexcept : capacity(entries) {}
};

/** Optional tuning knobs for an insertion's walks; zeros mean "derive from connectivity". */
struct insert_config_t {

    /** How many candidates a walk keeps during wiring; zero takes twice the connectivity on a CPU
     *  and @ref vram_insert_expansion on a GPU, whose walks round it up to their register rungs. */
    candidates_count_t expansion_factor = 0;
};

/** Telemetry of one @c insert() batch on every residency that writes; a batch is atomic, so a
 *  failed status leaves no partial count to report. */
struct [[nodiscard]] insert_result_t {

    /** Index size visible after this batch fully published; a rejected batch reports the size it
     *  left untouched. */
    std::size_t new_size = 0;

    /** The first of the batch's contiguous IDs, @b [first_id,first_id+rows) in the order of its
     *  rows. */
    node_id_t first_id = node_id_unknown_k;

    /** Frontier candidates expanded across all per-node walks of the batch. */
    std::size_t visited_members = 0;

    /** Total distance computations, with padding lanes excluded. */
    std::size_t computed_distances = 0;

    /** Subset of @c computed_distances spent in insertion-side diversity selection; zero on a GPU,
     *  which folds it into @c computed_distances. */
    std::size_t computed_distances_in_refines = 0;

    /** Subset of @c computed_distances spent re-selecting a full neighbor set while back-linking;
     *  zero on a GPU, which folds it the same way. */
    std::size_t computed_distances_in_reverse_refines = 0;

    /** Starvation restarts across the batch - a graph-connectivity health signal. */
    std::size_t restarts = 0;

    /** Walks a scratch refusal ended early, their nodes short of neighbors - CPU-only. */
    std::size_t saturated_walks = 0;

    /** Appended nodes no back-link reached, past what one re-selection weighs - GPU-only. */
    std::size_t unlinked_neighbors = 0;

    /** Frontier tails compacted to what can still rank - GPU-only. */
    std::size_t tail_compactions = 0;

    /** Entries tied at that radius a compacted tail still could not fit - GPU-only. */
    std::size_t tail_dropped = 0;

    /** Visited-set claims that ran out of probes and re-scored - GPU-only. */
    std::size_t visited_saturations = 0;

    /** Folds another shard's or launch's spend in; the IDs and the size stay this batch's. */
    insert_result_t& operator+=(insert_result_t const& other) noexcept {
        visited_members += other.visited_members;
        computed_distances += other.computed_distances;
        computed_distances_in_refines += other.computed_distances_in_refines;
        computed_distances_in_reverse_refines += other.computed_distances_in_reverse_refines;
        restarts += other.restarts;
        saturated_walks += other.saturated_walks;
        unlinked_neighbors += other.unlinked_neighbors;
        tail_compactions += other.tail_compactions;
        tail_dropped += other.tail_dropped;
        visited_saturations += other.visited_saturations;
        return *this;
    }
};

/** Optional tuning knobs for a refinement's re-selection walks; zeros mean "derive from
 *  connectivity". */
struct refine_config_t {

    /** How many candidates a re-selection keeps; defaults to twice the connectivity, like every
     *  walk. */
    candidates_count_t expansion_factor = 0;

    /** Bytes the whole pass may hold beyond the index: the audit and a bit per row held across
     *  tiles, then tiles of contiguous rows at 8 B per neighbor slot plus 4 B each, as many rows as
     *  fit, or on VRAM at 4 B per slot past the walks' arena too. Zero walks one storage chunk per
     *  tile, or on VRAM every walked row in one tile. */
    std::size_t memory_limit = 0;

    /** Bytes of cache each core keeps to itself: a round sizes its hubs and its neighborhood
     *  capacity from it, a core's cache on RAM and a block's shared memory per multiprocessor on a
     *  GPU. A sharded index takes zero as its executor's cache per core; a RAM mono-index takes it
     *  as one storage chunk, a VRAM mono-index as its device's figure. A GPU never takes more than
     *  its device grants. */
    std::size_t cache_bytes = 0;
};

/** What a reshard targets: the rounds linking the moved entries in, the most rows any target shard
 *  may hold, and the seed picking a split's part roots, so equal seeds split equal graphs alike. */
struct reshard_config_t {

    /** The knobs of every target's rounds; zeros mean "derive from connectivity". */
    refine_config_t refine {};

    /** Rows one target shard may hold; zero, or anything past the 32-bit ID space, means 2^32 - 2.
     *  A source shard larger than this is cut, so a smaller capacity redistributes. */
    std::size_t shard_capacity = 0;

    /** What picks the roots a split grows its parts from. */
    u64_t seed = 0;
};

/** Outcome of a reshard, whatever its residencies. */
struct [[nodiscard]] reshard_report_t {

    /** Shards the sources held, and shards the targets hold after. */
    std::size_t source_shards = 0, target_shards = 0;

    /** Rows that changed shard, and edges dropped because a cut by ID range separated their ends,
     *  as NVMe cuts parts; a split growing its parts over the links counts none, its rounds
     *  linking the parts back in. */
    std::size_t moved_entries = 0, cut_edges = 0;

    /** The rounds over every target, counted as every refine counts them. */
    refine_report_t graph;
};

/** Optional tuning knobs for every ranking walk on every residency; zeros mean "derive from
 *  connectivity". */
struct search_config_t {

    /** How many candidates a walk keeps; defaults to twice the connectivity, and widens to the
     *  outputs' width where it is narrower. Raise it to trade latency for recall, which the
     *  caller reranks anyway. */
    candidates_count_t expansion_factor = 0;

    /** Reader contract; @c immutable_k - or stronger - drops every atomic in a RAM traversal when
     *  the caller certifies no concurrent mutators. NVMe is immutable and GPU walks are
     *  insert-safe by protocol, so both ignore it. */
    synchronization_t synchronization = synchronization_t::concurrent_k;

    /** How entries are reached; @c scan_k scores every published entry exactly, keeping the
     *  breadth's nearest, on every residency. */
    traversal_t traversal = traversal_t::walk_k;

    /** Bytes of cache each core keeps to itself: a RAM scan streams its rows in blocks that stay
     *  there while every pack of its queries scores them, an NVMe scan scores each run against
     *  blocks of its queries kept there. Zero takes a sharded RAM executor's cache per core,
     *  streams every chunk whole on a RAM mono-index, and scores every query as one on NVMe;
     *  every GPU ignores the field. */
    std::size_t cache_bytes = 0;
};

/** Telemetry of one @c search(), @c multiply() or @c attend() on every residency but NVMe, whose
 *  own result leads with the same fields; matches go to the caller's outputs. */
struct [[nodiscard]] search_result_t {

    /** Matches written across the batch, or what the verb counts instead; zero on a GPU until a
     *  deferred call drains. */
    std::size_t count = 0;

    /** Frontier candidates expanded. */
    std::size_t visited_members = 0;

    /** Total distance computations, with padding lanes excluded. */
    std::size_t computed_distances = 0;

    /** Starvation restarts - a graph-connectivity health signal. */
    std::size_t restarts = 0;

    /** Walks a scratch refusal ended early, their rankings short - CPU-only. */
    std::size_t saturated_walks = 0;

    /** Hint keys no shard held a node under. */
    std::size_t missing_hints = 0;

    /** Frontier tails compacted to what can still rank - GPU-only. */
    std::size_t tail_compactions = 0;

    /** Entries tied at that radius a compacted tail still could not fit - GPU-only. */
    std::size_t tail_dropped = 0;

    /** Visited-set claims that ran out of probes and re-scored - GPU-only. */
    std::size_t visited_saturations = 0;

    /** Folds another window's, shard's or launch's spend in. */
    search_result_t& operator+=(search_result_t const& other) noexcept {
        count += other.count;
        visited_members += other.visited_members;
        computed_distances += other.computed_distances;
        restarts += other.restarts;
        saturated_walks += other.saturated_walks;
        missing_hints += other.missing_hints;
        tail_compactions += other.tail_compactions;
        tail_dropped += other.tail_dropped;
        visited_saturations += other.visited_saturations;
        return *this;
    }
};

/** What a residency whose towers keep their own walk state takes where RAM takes the caller's
 *  contexts. */
struct no_traversals_t {};

/** A MaxSim's knobs: its walks', and how many keys each query keeps. */
struct maxsim_config_t {

    /** The knobs of every walk the MaxSim runs. */
    search_config_t search {};

    /** Keys each query keeps; zero keeps every key it scored. */
    std::size_t wanted = 0;
};

/** Where a ranking writes: up to as many keys and scores per query as the matrices are wide, and
 *  how many each query kept. */
template <typename key_type_, typename score_type_>
struct ranked_matches_span {
    nk::matrix_span<key_type_> keys;
    nk::matrix_span<score_type_> scores;
    std::span<std::size_t> counts;
};

/** The keys each query's walk starts from ahead of its random landmarks: up to as many per query
 *  as the matrix is wide, and how many each query holds. It is the read-only half of a ranking, so
 *  one search's matches hint the next. Empty counts hint nothing. */
template <typename key_type_>
struct ranked_hints_view {
    nk::matrix_view<key_type_> keys;
    std::span<std::size_t const> counts;
};

/** The hints of query @p query: the first @c counts[query] keys of its row, or none when @p hints
 *  is empty. */
template <typename key_type_>
std::span<key_type_ const> hints_of(ranked_hints_view<key_type_> const& hints, std::size_t query) noexcept {
    if (hints.counts.empty()) return {};
    return to_span(hints.keys.row(query).as_vector()).first(hints.counts[query]);
}

/** Share of the nodes already below it a dense insert wave admits, as a negative power of two,
 *  measured: a wave as wide as those nodes, which its back-links splice in before the next wave
 *  walks, against @c vram_basic_admission_share_log2_k's quarter for a basic wave. */
inline constexpr u32_t vram_dense_admission_share_log2_k = 0;

/** Bits of the fixed-point reciprocal of a row's fragments, the ceiling of 2^shift over them, which
 *  splits a flat fragment index into its row and offset without a division on every device. */
inline constexpr u32_t vram_fragment_reciprocal_shift_k = 31;

/** Bytes of the sink an @c attend passes to its GPU kernels. */
inline constexpr std::size_t vram_attend_sink_capacity_k = 64;

/**
 *  @brief What a caller folds a GPU @c attend walk into: bytes the kernels take by value, and the
 *      warp scratch it asks for past the heads' dots.
 *
 *  On the device it answers @c open with its @c fold_t over a token, the keys' storage, its scratch
 *  and the lane, the keys' kit and warp as template arguments; the fold's @c absorb takes the
 *  scored nodes of every batch the walk scores, each with its ID and distance, and each head's
 *  dots, @b [heads,lanes], and answers a @c walk_demand_t; @c close ends the token. Both take the
 *  warp as their template argument too, so a sink's device bodies stay templates a host compiler
 *  parses. Its type spells itself into the CUDA and HIP attend kernels' names through an
 *  @c append_itanium_argument overload beside it; an Apple sink brings its MSL instead, see
 *  @c a_metal_attend_sink.
 */
template <typename sink_type_>
concept an_attend_sink = std::is_trivially_copyable_v<sink_type_> &&
                         sizeof(sink_type_) <= vram_attend_sink_capacity_k &&
                         requires(sink_type_ const& sink, std::size_t heads_count) {
                             { sink.scratch_bytes(heads_count) } noexcept -> std::same_as<std::size_t>;
                         };

/** An attend sink folding only the walk's nearest @c wanted keys, each once, after the walk ends,
 *  instead of every batch the walk scores: read per call, so a caller changes it with no rebuild,
 *  and answered on the device too by a GPU sink. A tier folds at most the ranks its walk keeps. */
template <typename sink_type_>
concept a_final_ranks_sink = requires(sink_type_ const& sink) {
    { sink.wanted() } noexcept -> std::same_as<u32_t>;
};

/** What a RAM or NVMe @c attend folds into: a sink whose host @c open answers the token's fold
 *  over its scratch, whose fold absorbs every scored batch with each head's dots,
 *  @b [heads,lanes], and whose @c close ends the token. */
template <typename sink_type_, typename dot_result_type_>
concept a_host_attend_sink = an_attend_sink<sink_type_> &&
                             requires(sink_type_ const& sink, std::size_t token, bytes_span_t scratch,
                                      typename sink_type_::fold_t& fold, std::span<scored_node_t const> scored,
                                      nk::matrix_view<dot_result_type_> dots) {
                                 { sink.open(token, scratch) } noexcept -> std::same_as<typename sink_type_::fold_t>;
                                 { fold.absorb(scored, dots) } noexcept -> std::same_as<walk_demand_t>;
                                 { sink.close(fold, token) } noexcept;
                             };

/** Whether the @p slots rung of the register ladder splits into @ref attend_head_groups_k equal
 *  shares of whole slots, so an attend on it ranks every query-head group in a ranking of its own;
 *  the arena frontier, rung zero, never does. */
constexpr bool vram_rung_fits_head_groups(u32_t slots) noexcept { return slots && slots % attend_head_groups_k == 0; }

/**
 *  @brief Where a product or MaxSim writes, in host or device memory: each query's keys and
 *      scores back to back from its offset, one more offset than queries, the first offset
 *      written by the caller.
 *
 *  The offsets index the keys and scores, so a window of a batch keeps the whole keys and scores
 *  and cuts its own offsets, the first holding where the window before it ended. A host tower
 *  stages every query's run at @ref staging_of, each thread owning whole queries, and
 *  @c publish_runs lays the window out once the threads are done; a device tower appends on the
 *  device from the first offset.
 */
template <typename key_type_, typename score_type_>
struct products_tape {
    std::span<key_type_> keys;
    std::span<score_type_> scores;
    std::span<std::size_t> offsets;

    /** Room per query in the keys and scores: how many pairs a query keeps at most. */
    std::size_t stride = 0;

    /** The queries the window cuts. */
    std::size_t count() const noexcept { return offsets.empty() ? 0 : offsets.size() - 1; }

    /** Where query @p query 's run stages on a host tape before @c publish_runs: its stride past
     *  the window's first offset, which the runs of a window published fit under. */
    std::size_t staging_of(std::size_t query) const noexcept { return offsets.front() + query * stride; }

    /**
     *  @brief Why the window cannot take @p queries queries counted in @p scored.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The offsets or @p scored are not one per query, or the scores hold
     *    less room than the keys.
     */
    status_t refusal(std::size_t queries, std::span<std::size_t const> scored) const noexcept {
        if (count() != queries || scored.size() != queries || scores.size() < keys.size())
            return status_code_t::config_mismatch_k;
        return status_code_t::success_k;
    }

    /** Publishes every offset after the first from the one before it, each query keeping the
     *  @p scored pairs it ranked, at most @p wanted when bounded and a stride always. Each run
     *  then moves from its staging down to its offset in query order, so a move only ever
     *  overwrites runs that already moved. */
    void publish_runs(std::span<std::size_t const> scored, std::size_t wanted = 0) const noexcept {
        std::size_t const room = wanted ? min_of(wanted, stride) : stride;
        for (std::size_t query = 0; query != count(); ++query) {
            std::size_t const kept = min_of(scored[query], room), start = offsets[query];
            std::size_t const staged = staging_of(query);
            offsets[query + 1] = start + kept;
            if (!kept || start == staged) continue;
            std::memmove(keys.data() + start, keys.data() + staged, kept * sizeof(key_type_));
            std::memmove(scores.data() + start, scores.data() + staged, kept * sizeof(score_type_));
        }
    }
};

/** Fixed 32-byte descriptor fronting every serialized dense index payload - volatile in-RAM
 *  snapshots, GPU-resident uploads, and persisted on-NVMe layouts alike. It describes the graph &
 *  its geometry, never the residency: what sections follow and how they are laid out is the
 *  per-storage contract versioned by @c version_k. */
struct index_header_t {

    /** The expected @c magic contents: "usearch3" read as a little-endian word. */
    inline static constexpr u64_t magic_k = usearch_magic_k;

    /** The layout revision this implementation writes and understands. */
    inline static constexpr u32_t version_k = 1;

    /** Identifies USearch dense index payloads; must equal @c magic_k. */
    u64_t magic;

    /** Layout revision of the sections that follow. */
    u32_t version;

    /** The stored @c nk_dtype_t; must match the loading instantiation. */
    u32_t dtype;

    /** The @c nk_kernel_kind_t metric; must match the loading index's kernel. */
    u32_t kernel;

    /** Scalar dimensions per vector - one half of the geometry. */
    u32_t dimensions;

    /** Neighbor IDs per node - the other half of the geometry. */
    u32_t connectivity;

    /** Published nodes in the payload; the chunk layout re-derives from it. */
    u32_t node_count;
};
static_assert(sizeof(index_header_t) == 32 && std::is_trivially_copyable_v<index_header_t>,
              "Index files store the header as its 32 raw bytes, read back with a plain copy");

/** Whether @p scalar_type_ stores real numbers, as indexer scoring needs of its keys. */
template <typename scalar_type_>
concept a_floating_scalar = !nk::is_integral_dtype<scalar_type_>();

/** A lightning indexer, as DeepSeek V4 and GLM 5 pick sparse-attention keys: a node scores <tt>Σₕ
 *  wₕ·ReLU(qₕ·k)</tt> against these heads, and its distance is <tt>1 − score</tt>, while the walk
 *  navigates by the query rows, conventionally <tt>Σₕ wₕ·qₕ</tt>. */
template <typename scalar_type_>
struct indexer_heads {

    /** Every query's heads back to back, @b [queries·heads,dimensions], in the index's own dtype. */
    nk::matrix_view<scalar_type_> heads;

    /** The signed head weights with the model's scale folded in, @b [queries,heads]. */
    nk::matrix_view<f32_t> weights;

    /** The heads of query row @p query alone. */
    indexer_heads row(std::size_t query) const noexcept {
        std::size_t const heads_count = weights.extent(1);
        return {heads[nk::range(query * heads_count, (query + 1) * heads_count), nk::slice],
                weights[nk::range(query, query + 1), nk::slice]};
    }
};

/** A stored vector's sum and sum of squares, in the raw values of the scalar's dot and squared-norm
 *  types, which the compensated finalizes subtract and the norms column persists; trivial, so
 *  device kernels keep it in shared memory. */
template <nk::a_numeric_dtype scalar_type_>
struct vector_norms {
    typename scalar_type_::dot_result_t::raw_t sum;
    typename scalar_type_::squared_norm_t::raw_t sumsq;
};

/** One less @p dot, rounded once: the 32-bit magnitude of 1 - dot, negated by the sign bit when the
 *  dot passes one, which holds 1 - dot exactly for every U32 and I32 dot. */
template <std::integral dot_type_>
    requires(sizeof(dot_type_) == sizeof(u32_t))
constexpr distance_t inner_product_distance(dot_type_ dot) noexcept {
    u32_t const above = dot > dot_type_ {1}, mask = above - 1u;
    u32_t const magnitude = ((static_cast<u32_t>(dot) - 1u) ^ mask) - mask;
    return std::bit_cast<f32_t>(std::bit_cast<u32_t>(static_cast<f32_t>(magnitude)) | above << 31);
}

/** One less a floating @p dot, which needs no widening. */
constexpr distance_t inner_product_distance(f32_t dot) noexcept { return 1.0f - dot; }

/** The table a block-scaled scalar's scales are copied into for one block of rows, through
 *  @p allocator_type_; nothing for other scalars. */
template <typename scalar_type_, typename allocator_type_ = std::allocator<byte_t>>
struct block_scales_of {
    using tensor_t = std::monostate;
    using span_t = std::monostate;
};

template <nk::a_block_scaled_dtype scalar_type_, typename allocator_type_>
struct block_scales_of<scalar_type_, allocator_type_> {
    using scale_t = typename scalar_type_::scale_t;
    using allocator_t = typename std::allocator_traits<allocator_type_>::template rebind_alloc<scale_t>;
    using tensor_t = nk::tensor<scale_t, allocator_t, 2>;
    using span_t = nk::matrix_span<scale_t>;
};

template <typename scalar_type_>
using block_scales_span = typename block_scales_of<scalar_type_>::span_t;

/** The walks' default: no heads, so every node scores as the kit scored it. */
struct dummy_heads_t {
    dummy_heads_t row(std::size_t) const noexcept { return {}; }
};

/** Runs @p window over every @p window_rows rows of a batch of @p rows in order, as
 *  <tt>window(first, taking)</tt>, summing what each reports; each window writes its own rows'
 *  counts, wherever they live, and the first refusal stops the batch, keeping every window already
 *  written and leaving the rows past it unwritten. */
template <typename search_result_type_, typename window_type_>
expected<search_result_type_> for_each_window(std::size_t rows, std::size_t window_rows,
                                              window_type_&& window) noexcept {
    search_result_type_ total;
    for (std::size_t first = 0; first < rows; first += window_rows) {
        auto const [searched, status] = window(first, min_of(window_rows, rows - first));
        total += searched;
        if (failed(status)) return {total, status};
    }
    return {total, status_code_t::success_k};
}

/** Whether @p first and @p second walk by one kernel over one geometry, as two shards of a sharded
 *  index or the two sides of a copy between indexes must. */
template <typename index_type_>
bool same_geometry(index_type_ const& first, index_type_ const& second) noexcept {
    return first.kernel() == second.kernel() && first.geometry() == second.geometry();
}

/** Bytes @p dimensions of @p dtype span packed back to back, a block-scaled dtype's scales
 *  included. */
inline std::size_t packed_bytes(nk_dtype_t dtype, std::size_t dimensions) noexcept {
    // NumKong counts a block-scaled dtype's bits over its whole block, scales included.
    std::size_t const block_values = nk_dtype_is_block_scaled(dtype) ? nk_dimensions_per_value(dtype) : 1;
    return divide_round_up<std::size_t>(nk_dtype_bits(dtype) * dimensions, 8 * block_values);
}

/** Bytes from the start of a row of @p dimensions of @p dtype to its block scales: its codes
 *  alone, or the whole packed row for a dtype without scales. */
inline std::size_t scales_offset(nk_dtype_t dtype, std::size_t dimensions) noexcept {
    return packed_bytes(nk_dtype_element(dtype), dimensions);
}

/** Bytes of a walk's query span: @p code_fragments_per_row steps of @p step_bytes each, as a kit
 *  widens a query, in whole @p fragment_bytes fragments. */
inline u32_t query_span_bytes_of(u32_t code_fragments_per_row, std::size_t step_bytes,
                                 std::size_t fragment_bytes) noexcept {
    return static_cast<u32_t>(round_up_to_multiple(code_fragments_per_row * step_bytes, fragment_bytes));
}

/** One strided matrix's rank-2 shape: NumKong counts the last extent in logical dimensions, so a
 *  packed row is as wide as @p columns; a zero @p stride means packed rows. */
template <typename scalar_type_>
nk::shape_storage_<2> rows_shape_of(std::size_t rows, std::size_t stride, std::size_t columns) noexcept {
    std::size_t const row_values = divide_round_up<std::size_t>(columns, nk::dimensions_per_value<scalar_type_>());
    std::ptrdiff_t const row_bytes = static_cast<std::ptrdiff_t>(stride ? stride : row_values * sizeof(scalar_type_));
    return {{rows, columns}, {row_bytes, static_cast<std::ptrdiff_t>(sizeof(scalar_type_))}, 2};
}

/** A scalar rows may hold: a NumKong scalar, or a builtin float the engines keep as their own. */
template <typename scalar_type_>
concept a_row_scalar = nk::a_numeric_dtype<scalar_type_> || std::is_same_v<scalar_type_, f32_t> ||
                       std::is_same_v<scalar_type_, f64_t>;

/** The NumKong dtype rows of @p scalar_type_ hold. */
template <a_row_scalar scalar_type_>
constexpr nk_dtype_t dtype_of() noexcept {
    if constexpr (std::is_same_v<scalar_type_, f32_t>) return nk_f32_k;
    else if constexpr (std::is_same_v<scalar_type_, f64_t>) return nk_f64_k;
    else return scalar_type_::dtype();
}

/**
 *  @brief Rows in any scalar NumKong casts, @b [rows,columns] in logical values, @c stride bytes
 *      apart; a zero stride repeats the first row.
 *
 *  Every verb takes its input rows this way and imports them into its variant's scalar per
 *  thread, so a typed view converts and passes untouched when it already holds that scalar.
 *  Sub-byte rows fill whole bytes, as NumKong casts them and sub-byte indexes store them.
 */
struct rows_view_t {
    byte_t const* start = nullptr;
    std::size_t rows = 0;
    std::size_t columns = 0;
    std::size_t stride = 0;
    nk_dtype_t dtype = nk_dtype_unknown_k;

    rows_view_t() = default;
    rows_view_t(byte_t const* start, std::size_t rows, std::size_t columns, std::size_t stride,
                nk_dtype_t dtype) noexcept
        : start(start), rows(rows), columns(columns), stride(stride), dtype(dtype) {}
    template <a_row_scalar scalar_type_>
    rows_view_t(nk::matrix_view<scalar_type_> typed) noexcept
        : start(reinterpret_cast<byte_t const*>(typed.byte_data())), rows(typed.extent(0)), columns(typed.extent(1)),
          stride(static_cast<std::size_t>(typed.stride_bytes(0))), dtype(dtype_of<scalar_type_>()) {}
    template <a_row_scalar scalar_type_>
    rows_view_t(nk::matrix_span<scalar_type_> typed) noexcept : rows_view_t(nk::matrix_view<scalar_type_>(typed)) {}

    byte_t const* row(std::size_t row) const noexcept { return start + row * stride; }

    /** Rows @b [first,first+count). */
    rows_view_t slice(std::size_t first, std::size_t count) const noexcept {
        return {row(first), count, columns, stride, dtype};
    }

    /** Whether the rows can be viewed as @p scalar_type_ in place: that scalar, not repeated. */
    template <a_row_scalar scalar_type_>
    bool holds() const noexcept {
        return dtype == dtype_of<scalar_type_>() && stride;
    }

    /** The rows as @p scalar_type_, which they must @ref holds. */
    template <a_row_scalar scalar_type_>
    nk::matrix_view<scalar_type_> as() const noexcept {
        return {reinterpret_cast<nk::byte_t const*>(start), rows_shape_of<scalar_type_>(rows, stride, columns)};
    }
};

/** Rows a verb writes out in the caller's scalar, the writable twin of @c rows_view_t: packed
 *  within a row, filling whole bytes, @c stride bytes apart. */
struct rows_span_t {
    byte_t* start = nullptr;
    std::size_t rows = 0;
    std::size_t columns = 0;
    std::size_t stride = 0;
    nk_dtype_t dtype = nk_dtype_unknown_k;

    rows_span_t() = default;
    rows_span_t(byte_t* start, std::size_t rows, std::size_t columns, std::size_t stride, nk_dtype_t dtype) noexcept
        : start(start), rows(rows), columns(columns), stride(stride), dtype(dtype) {}
    template <a_row_scalar scalar_type_>
    rows_span_t(nk::matrix_span<scalar_type_> typed) noexcept
        : start(reinterpret_cast<byte_t*>(typed.byte_data())), rows(typed.extent(0)), columns(typed.extent(1)),
          stride(static_cast<std::size_t>(typed.stride_bytes(0))), dtype(dtype_of<scalar_type_>()) {}

    byte_t* row(std::size_t row) const noexcept { return start + row * stride; }

    /** Rows @b [first,first+count). */
    rows_span_t slice(std::size_t first, std::size_t count) const noexcept {
        return {row(first), count, columns, stride, dtype};
    }

    /** Whether the rows already are @p scalar_type_, so a verb may write them in place. */
    template <a_row_scalar scalar_type_>
    bool holds() const noexcept {
        return dtype == dtype_of<scalar_type_>();
    }

    /** The rows as @p scalar_type_, which they must @ref holds. */
    template <a_row_scalar scalar_type_>
    nk::matrix_span<scalar_type_> as() const noexcept {
        return {reinterpret_cast<nk::byte_t*>(start), rows_shape_of<scalar_type_>(rows, stride, columns)};
    }
};

/** One candidate a MaxSim query ranks: its position among the plan's candidates and the sum of its
 *  per-query-row maxima, in NumKong's aggregation type for the stored scalar. */
template <typename total_type_>
struct maxsim_ranked {

    /** The candidate's position among the plan's candidates. */
    u32_t candidate = 0;

    /** Its summed maxima. */
    total_type_ total {};
};

static_assert(sizeof(maxsim_ranked<nk::f32_t>) == 8 && sizeof(maxsim_ranked<nk::i64_t>) == 16 &&
                  sizeof(maxsim_ranked<nk::u64_t>) == 16,
              "Ranked candidates fill a hot array per query, so each stays an 8- or 16-byte power of two");

/** One ranked hit while @c maxsim_reducer folds a query, then one document's summed maxima. */
template <typename key_type_>
struct maxsim_entry {

    /** The document the ranked token belongs to. */
    key_type_ key;

    /** The query row that ranked it, counted within its query. */
    u32_t row;

    /** Its dot against that row, then the document's summed per-row maxima once the query folds. */
    f64_t score;
};

/**
 *  @brief Late-interaction scores from per-row rankings: each row's best dot per key, summed per
 *      key over its query, the largest an output row holds written largest first.
 *
 *  Every row is one query token's ranking under the inner kind, where a distance is @c 1 @c - @c dot, so a
 *  key a row never ranked adds nothing for that row. The staging is sized once by @c reserve, and both the
 *  grouping and the selection run in place, so a reduction never allocates.
 */
template <typename key_type_, typename distance_type_, typename allocator_type_>
class maxsim_reducer {
  public:
    using key_t = key_type_;
    using distance_t = distance_type_;
    using entry_t = maxsim_entry<key_t>;

    explicit maxsim_reducer(allocator_type_ allocator) noexcept : staged_(allocator), row_best_(allocator) {}

    /**
     *  Sizes the staging for queries of @p rows_per_query rankings, each @p width hits wide; a
     *  query wider than @c u32_t hits refuses with @c config_mismatch_k.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k A query holds more hits than @c u32_t counts.
     */
    status_t reserve(std::size_t rows_per_query, std::size_t width) noexcept {
        std::size_t const hits = rows_per_query * width;
        if (hits > (std::numeric_limits<u32_t>::max)()) return status_code_t::config_mismatch_k;
        rows_per_query_ = rows_per_query;
        if (status_t const sized = staged_.resize_uninitialized(hits); failed(sized)) return sized;
        if (status_t const sized = row_best_.resize_uninitialized(rows_per_query); failed(sized)) return sized;
        for (std::size_t row = 0; row != rows_per_query; ++row) row_best_[row] = unscored_k;
        return status_code_t::success_k;
    }

    /**
     *  @param[in] row_keys Keys of every row's ranking, one ranking per row, at most the reserved
     *      width.
     *  @param[in] row_distances Distances of the same rankings, parallel to @p row_keys.
     *  @param[in] row_counts Hits ranked per row.
     *  @param[out] keys The best keys of each query, one query per row, as many as its width.
     *  @param[out] scores Their summed maxima as @p score_type_, largest first, parallel to
     *      @p keys.
     *  @param[out] counts Keys written per query, one per query.
     *  @param[out] scored Keys scored per query, before the width of @p keys cut any.
     *  @return The keys written over every query.
     */
    template <typename score_type_>
    std::size_t operator()(nk::matrix_view<key_t> row_keys, nk::matrix_view<distance_t> row_distances,
                           std::span<std::size_t const> row_counts, nk::matrix_span<key_t> keys,
                           nk::matrix_span<score_type_> scores, std::span<std::size_t> counts,
                           std::span<std::size_t> scored) noexcept {
        entry_t* const staged = staged_.data();
        std::size_t written = 0;
        for (std::size_t query = 0; query != counts.size(); ++query) {
            std::size_t ranked = 0;
            for (std::size_t row = 0; row != rows_per_query_; ++row) {
                std::size_t const ranking = query * rows_per_query_ + row;
                for (std::size_t hit = 0; hit != row_counts[ranking]; ++hit)
                    staged[ranked++] = {row_keys[ranking, hit], static_cast<u32_t>(row),
                                        1 - static_cast<f64_t>(row_distances[ranking, hit])};
            }

            // Grouped by key in place, each key's run adds every row's best dot once, restoring the row slots.
            radix_group(to_writable_span(staged_).first(ranked), &entry_t::key);
            std::size_t unique = 0;
            for (std::size_t run = 0, end = 0; run != ranked; run = end) {
                while (end != ranked && same_key_(staged[end].key, staged[run].key)) ++end;
                for (std::size_t hit = run; hit != end; ++hit)
                    row_best_[staged[hit].row] = max_of(row_best_[staged[hit].row], staged[hit].score);
                f64_t sum = 0;
                for (std::size_t hit = run; hit != end; ++hit)
                    if (f64_t& best = row_best_[staged[hit].row]; best != unscored_k) sum += best, best = unscored_k;
                staged[unique++] = {staged[run].key, 0, sum};
            }

            std::size_t const kept = min_of(keys.extent(1), unique);
            partial_sort(to_writable_span(staged_).first(unique), kept, better_);
            for (std::size_t rank = 0; rank != kept; ++rank)
                keys[query, rank] = staged[rank].key,
                            scores[query, rank] = static_cast<score_type_>(staged[rank].score);
            counts[query] = kept;
            scored[query] = unique;
            written += kept;
        }
        return written;
    }

  private:

    /** Marks a row slot no hit of the current key has scored yet. */
    static constexpr f64_t unscored_k = std::numeric_limits<f64_t>::lowest();

    static bool same_key_(key_t const& first, key_t const& second) noexcept {
        return std::memcmp(&first, &second, sizeof(key_t)) == 0;
    }

    /** Larger scores first, ties broken by key so equal scores rank reproducibly. */
    static bool better_(entry_t const& first, entry_t const& second) noexcept {
        if (first.score != second.score) return first.score > second.score;
        return std::memcmp(&first.key, &second.key, sizeof(key_t)) < 0;
    }

    growing_buffer<entry_t, allocator_type_> staged_;
    growing_buffer<f64_t, allocator_type_> row_best_;
    std::size_t rows_per_query_ = 0;
};

/**
 *  @brief A sharded dense index whose reading verbs take the one order every residency shares:
 *      inputs, outputs, config, predicate, executor, traversals, hints.
 *
 *  Only the runners' types differ by residency: @c row_executor_t runs one query, @c executor_t
 *  with @c traversals_t a batch. Every residency writes products and MaxSim scores as @c f64_t.
 */
template <typename indexes_type_>
concept a_sharded_dense_index =
    std::same_as<typename indexes_type_::search_config_t, search_config_t> &&
    requires(indexes_type_& indexes, indexes_type_ const& immutable_indexes,
             typename indexes_type_::vector_view_t query, std::span<typename indexes_type_::key_t> nearest_keys,
             std::span<distance_t> nearest_distances, rows_view_t queries,
             ranked_matches_span<typename indexes_type_::key_t, distance_t> matches,
             products_tape<typename indexes_type_::key_t, f64_t> products, std::span<std::size_t> scored,
             std::span<std::size_t const> query_offsets, search_config_t config, maxsim_config_t maxsim_config,
             typename indexes_type_::row_executor_t& row_executor, typename indexes_type_::executor_t& executor,
             typename indexes_type_::traversals_t traversals, ranked_hints_view<typename indexes_type_::key_t> hints,
             typename indexes_type_::key_t const& key, std::span<typename indexes_type_::key_t const> keys,
             rows_span_t rows, std::span<std::size_t> entries, std::size_t wanted) {
        {
            indexes.search(query, nearest_keys, nearest_distances, config, row_executor)
        } noexcept -> std::same_as<expected<typename indexes_type_::search_result_t>>;
        {
            indexes.search(queries, matches, config, executor, traversals, hints)
        } noexcept -> std::same_as<expected<typename indexes_type_::search_result_t>>;
        {
            indexes.search(queries, matches, config, executor, traversals)
        } noexcept -> std::same_as<expected<typename indexes_type_::search_result_t>>;
        {
            indexes.search_if(queries, matches, config, dummy_predicate_t {}, executor, traversals, hints)
        } noexcept -> std::same_as<expected<typename indexes_type_::search_result_t>>;
        {
            indexes.multiply(queries, products, scored, config, executor, traversals)
        } noexcept -> std::same_as<expected<typename indexes_type_::search_result_t>>;
        {
            indexes.multiply_if(queries, products, scored, config, dummy_predicate_t {}, executor, traversals)
        } noexcept -> std::same_as<expected<typename indexes_type_::search_result_t>>;
        {
            indexes.maxsim(queries, query_offsets, products, scored, maxsim_config, executor, traversals, hints)
        } noexcept -> std::same_as<expected<typename indexes_type_::search_result_t>>;
        {
            indexes.maxsim(queries, query_offsets, products, scored, maxsim_config, executor, traversals)
        } noexcept -> std::same_as<expected<typename indexes_type_::search_result_t>>;
        {
            indexes.maxsim_if(queries, query_offsets, products, scored, maxsim_config, dummy_predicate_t {}, executor,
                              traversals, hints)
        } noexcept -> std::same_as<expected<typename indexes_type_::search_result_t>>;
        { immutable_indexes.get(key, rows, wanted, executor) } noexcept -> std::same_as<std::size_t>;
        { immutable_indexes.get(keys, rows, entries, wanted, executor) } noexcept -> std::same_as<status_t>;
        {
            immutable_indexes.health(executor)
        } noexcept -> std::same_as<expected<typename indexes_type_::reachability_t>>;
        requires !a_floating_scalar<typename indexes_type_::scalar_t> ||
                     requires(indexer_heads<typename indexes_type_::scalar_t> const& heads) {
                         {
                             indexes.search(queries, heads, matches, config, executor, traversals)
                         } noexcept -> std::same_as<expected<typename indexes_type_::search_result_t>>;
                     };
    };

/** A sharded dense index that also takes writes, in the same order: inputs, config, runner. */
template <typename indexes_type_>
concept a_writable_sharded_dense_index =
    a_sharded_dense_index<indexes_type_> && std::same_as<typename indexes_type_::insert_config_t, insert_config_t> &&
    std::same_as<typename indexes_type_::insert_result_t, insert_result_t> &&
    std::same_as<typename indexes_type_::reserve_capacity_t, reserve_capacity_t> &&
    requires(indexes_type_& indexes, typename indexes_type_::key_t const& key,
             typename indexes_type_::vector_view_t row, std::span<typename indexes_type_::key_t const> keys,
             rows_view_t rows, insert_config_t config, reserve_capacity_t capacity,
             typename indexes_type_::row_executor_t& row_executor, typename indexes_type_::executor_t& executor) {
        { indexes.insert(key, row, config, row_executor) } noexcept -> std::same_as<expected<insert_result_t>>;
        { indexes.insert(keys, rows, config, executor) } noexcept -> std::same_as<expected<insert_result_t>>;
        { indexes.reserve(capacity) } noexcept -> std::same_as<expected<std::size_t>>;
    };

} // namespace unum::usearch::dense
