/**
 *  @file include/usearch/dense/vram_apple_indexes.hpp
 *  @author Ash Vardanian
 *  @date October 11, 2026
 *  @brief The sharded index over Apple-resident dense shards - any number per device - with
 *      rotation-balanced insertion, merged cross-shard search, and SafeGraphs checkpoints.
 *
 *  The Apple twin of @c vram_nvidia_indexes: same-geometry shards, each owned and pinned to one
 *  Apple GPU, viewed as one index. Insertions rotate across the shards so they fill evenly and each
 *  holds a representative sample; searches submit to every shard's stream before awaiting any and
 *  gather through @ref unum::usearch::utilities::merge_search_results as each finishes, resolving
 *  matches into the caller's keys. Memory is unified, so the keys live on the host alone, a reshard
 *  crosses as host copies, and a submission writes its own results. The shards and their keys are a
 *  @c shard_set and checkpoints ride @c shard_save_plan and @c shard_load_plan; the fan-out and the
 *  drivers are this tower's own.
 *
 *  Beyond the executor's claim, each shard's claim word admits one batch or load at a time and
 *  closes around a refine, a reshard, a checkpoint load or a save, which refuse with
 *  @c contended_k while a batch is in flight; a shard's kept failure refuses every later mutation,
 *  and the commit sequence word lets a reader spanning the shards see each batch whole or not at
 *  all. Mutators hold one gate's shared side per call, and the destructive windows - a clear, each
 *  close, and a reshard emptying its source in place - take its unique side or answer
 *  @c contended_k. Readers bracket each call with the shard set's epoch, retry once when a window
 *  overlapped them, and answer @c contended_k when a second one did; emptied shards keep their
 *  storage until the index dies.
 */
#pragma once

#include <cstring> // `std::memcmp` - keys compare by their bytes, whatever their type

#include <mutex>        // `std::unique_lock` - the windows' hold on the gate
#include <shared_mutex> // `std::shared_lock` - the mutators' hold on the gate
#include <span>         // `std::span` - the caller's keys & the merged ranking
#include <string_view>  // `std::string_view` - the checkpoint paths
#include <type_traits>  // `std::invoke_result_t`, `std::is_same_v` - what a bracketed read answers
#include <utility>      // `std::move`, `std::exchange`, `std::swap` - moved indexes & plans

#include <forkunion/atomics.hpp> // `fu::standard_atomic_ref` - the shard set's words

#include "usearch/utilities/types.hpp"             // `status_t`, `expected` - what every verb answers
#include "usearch/utilities/ram_buffers.hpp"       // `growing_buffer` - the plans' state & the moves
#include "usearch/utilities/ram_device.hpp"        // `forkunion_allocator` - the host columns' placement
#include "usearch/utilities/safegraphs_format.hpp" // `save_config_t`, `load_config_t` - checkpoints
#include "usearch/utilities/ram_shards.hpp"        // `shard_set` - the shards, their keys & routing
#include "usearch/utilities/vram_shards.hpp"       // `stream_of` - the pairing lookup
#include "usearch/utilities/ram_sorts.hpp"         // `radix_group`, `partial_sort` - the nominees' grouping & ranking
#include "usearch/utilities/ram_walks.hpp"         // `cursor_walk` - the cursor's walk
#include "usearch/dense/types.hpp"                 // `search_result_t`, `rows_view_t` - what the verbs take & fill
#include "usearch/dense/shard_checkpoints.hpp"     // `shard_save_plan`, `shard_load_plan` - a checkpoint shard by shard
#include "usearch/dense/vram_apple_index.hpp"      // `vram_apple_index` - one shard

namespace unum::usearch::dense {

template <typename indexes_type_>
struct vram_apple_indexes_cursor;

/**
 *  @brief Opens a reshard of @p sources into @p targets on the devices @p executor drives: several
 *      sources into one target, or any sources into several targets.
 *
 *  Into one target, every source but the target moves in, one after another: source shards,
 *  largest first, each append to the target shard with the fewest rows that keeps it under its
 *  shard capacity, one on its own device on ties, with its edges rebased and its keys beside it,
 *  as a part of its own; no shard generation opens here. Each source is appended through one plan
 *  that does every fallible thing first: the source's gate, and a load claiming all the rows each
 *  receiving shard takes. A source shard then crosses as one host copy per column, its keys
 *  beside them; every part goes before any shard publishes. The source then forgets its rows in
 *  place inside its window, keeping its shards and their storage, reopens empty, and its shards go
 *  among the receiving shards' parts, so at most one source's nodes are ever held twice. Once the
 *  last source was appended, every target shard runs one round: the appended parts are islands its
 *  heal links without a distance, and its gather and restitch mix them with the rest.
 *
 *  Into several targets, every other source first appends into the first one as into one target,
 *  with no round, and the first source then partitions every shard breadth-first into one part per
 *  target, and part @c r of shard @c s goes to shard @c s of target @c r, on the same device, which
 *  must hold as many shards and be no source. Unverified on Linux. Every shard's split opens at
 *  planning, sized for the rows the appends leave it, queuing its partition; the plan's phases then
 *  scatter every shard's nodes, keys included, publish the targets' shards, and run one round in
 *  each, its heal linking what the cut left apart, the parts' roots picked under @p config.seed, so
 *  equal seeds over equal graphs split alike. Every source empties and keeps its shards.
 *
 *  The plan copies both lists, and every index closes here, each under its own gate, so the packing
 *  never goes stale: the target or targets stay closed while the plan lives and each source until
 *  it moves out, a batch, load or save in flight on any of them refuses the plan with
 *  @c contended_k, and an insertion arriving meanwhile is refused. Searches of a target may not
 *  overlap the rounds, whose heal and restitch rewrite neighbors in place; searches of a source
 *  that moves in run throughout, retrying once around the window that empties it.
 *
 *  @par Statuses:
 *  - @c invalid_argument_k No sources or no targets, a null index, or one named twice within a
 *    list.
 *  - @c unsupported_k A nonzero @c shard_capacity, or a source shard past the target's shard
 *    capacity.
 *  - @c uninitialized_k A target with no shards, or an index keeping it, as its @c status says.
 *  - @c config_mismatch_k Another metric or geometry, a device the @p executor does not drive, a
 *    split's source among its targets, or a split target of another shard count or device.
 *  - @c contended_k A call, batch, load or save in flight on an index, or another plan holding one.
 *  - @c overflow_k No target shard has room for a source shard.
 */
template <typename indexes_type_>
expected<typename indexes_type_::reshard_plan_t> plan_reshard(std::span<indexes_type_* const> sources,
                                                              std::span<indexes_type_* const> targets,
                                                              metal_executor_t& executor,
                                                              reshard_config_t const& config = {}) noexcept;

/**
 *  @brief The one-shot @ref unum::usearch::dense::plan_reshard, then @c run and @c finish;
 *      @p on_visited answers as in @c reshard_plan_t::run, and a cancel still closes the rounds and
 *      reports @c cancelled_k.
 *
 *  @par Statuses:
 *  - Those of @ref unum::usearch::dense::plan_reshard, or of the plan's @c run and @c finish.
 */
template <typename indexes_type_, typename progress_type_ = dummy_progress_t>
expected<reshard_report_t> reshard(std::span<indexes_type_* const> sources, std::span<indexes_type_* const> targets,
                                   metal_executor_t& executor, reshard_config_t const& config = {},
                                   progress_type_&& on_visited = {}) noexcept;

/**
 *  @brief The sharded index: same-geometry Apple-resident shards viewed as one.
 *
 *  It owns its shards outright, so a destructor, a consuming merge and @ref clear are expressible.
 *  Each shard's keys live on the host alone: unified memory lets a walk resolve them in place, so
 *  no device twin is kept.
 *
 *  @tparam wait_type_ What a reader spanning the shards waits through while a commit is in flight.
 */
template <                                //
    typename key_type_,                   //
    nk_dtype_t vector_dtype_,             //
    nk_capability_t capability_,          //
    typename wait_type_ = dummy_waiter_t, //
    typename key_hash_type_ = std::hash<key_type_>>
struct vram_apple_indexes {
    template <typename indexes_type_>
    friend expected<typename indexes_type_::reshard_plan_t> plan_reshard(std::span<indexes_type_* const>,
                                                                         std::span<indexes_type_* const>,
                                                                         metal_executor_t&,
                                                                         reshard_config_t const&) noexcept;

    /** A reader's walk over every shard's published entries: as stored in placement order, or
     *  breadth-first from the entries it opens on, each with the keys it links to. */
    using cursor_t = vram_apple_indexes_cursor<vram_apple_indexes>;

    /** The shard type - geometry parameters in the shard's own order, so the two never disagree. */
    using index_t = vram_apple_index<vector_dtype_, capability_, wait_type_, metal_unified_allocator_t,
                                     metal_unified_allocator_t, metal_unified_allocator_t, key_type_, key_hash_type_>;

    /** The caller-visible identity of every entry, which each shard files beside its own nodes. */
    using key_t = key_type_;

    /** The shards, the rotation that routes new rows, and the commit word a reader spanning the
     *  shards snapshots by. */
    using shards_t = shard_set<index_t, fu::standard_atomic_ref, wait_type_, forkunion_allocator_t>;
    using shard_t = typename shards_t::shard_t;
    using index_ptr_t = typename shards_t::index_ptr_t;

    /** The streams and their scratch every bulk verb runs on, paired positionally with the
     *  shards; a one-row verb runs on it too, since a context never reaches past its device. */
    using executor_t = metal_executor_t;
    using row_executor_t = executor_t;
    using traversal_context_t = typename index_t::traversal_context_t;

    /** What RAM's carved contexts stand in for: each fan-out opens its own per shard. */
    using traversals_t = no_traversals_t;

    /* Scalars and Views */
    using distance_t = typename index_t::distance_t;
    using scalar_t = typename index_t::scalar_t;
    using dot_result_t = typename scalar_t::dot_result_t;

    /** NumKong's aggregation over the stored scalar's dots, what a MaxSim total sums in. */
    using total_t = typename scalar_t::reduce_moments_sum_t;
    using vector_view_t = typename index_t::vector_view_t;
    using vectors_view_t = typename index_t::vectors_view_t;

    /* Configs and Results */
    using search_config_t = typename index_t::search_config_t;
    using insert_config_t = typename index_t::insert_config_t;
    using reserve_capacity_t = typename index_t::reserve_capacity_t;
    using geometry_t = typename index_t::geometry_t;
    using insert_result_t = typename index_t::insert_result_t;
    using search_result_t = typename index_t::search_result_t;
    using refine_config_t = typename index_t::refine_config_t;
    using maxsim_config_t = dense::maxsim_config_t;
    using refine_report_t = typename index_t::refine_report_t;
    using reachability_t = typename index_t::reachability_t;
    static_assert(an_index_family<index_t>,
                  "The sharded engine reaches its shards only through the index family concept");

    /** The stored scalar vocabulary, re-exported for dispatchers gating crossing rows. */
    inline static constexpr nk_dtype_t vector_dtype_k = vector_dtype_;

    /** The Apple capabilities the kernels compiled under. */
    inline static constexpr nk_capability_t capability_k = capability_;

    /** The vendor whose devices the shards sit on, beside the vendors' twins of this index. */
    inline static constexpr gpu_vendor_t vendor_k = gpu_vendor_t::apple_k;

    /** Rows one window of a batch verb stages on a shard at most, so a batch of any size crosses
     *  in bounded staging. */
    inline static constexpr std::size_t window_rows_k = power_of_two<std::size_t>(window_rows_log2_k);

#pragma region Placement

    /** Every index names the metric its shards score by, the geometry every shard keeps, and the
     *  host allocator its shard table, its shards' keys and checkpoint catalogs sit on; nothing is
     *  placed by default. */
    vram_apple_indexes() = delete;
    explicit vram_apple_indexes(nk_kernel_kind_t kernel, geometry_t geometry, forkunion_allocator_t allocator) noexcept
        : shards_(allocator), kernel_(kernel), geometry_(geometry) {}
    vram_apple_indexes(vram_apple_indexes&& other) noexcept
        : shards_(std::move(other.shards_)), kernel_(other.kernel_), geometry_(other.geometry_) {}
    vram_apple_indexes& operator=(vram_apple_indexes&& other) noexcept { return swap(other), *this; }
    vram_apple_indexes(vram_apple_indexes const&) = delete;
    vram_apple_indexes& operator=(vram_apple_indexes const&) = delete;

    /** Every member is RAII, so the shards die with the index and nothing leaks. */
    ~vram_apple_indexes() noexcept = default;

    /** Exchanges two indexes whole; a move implies the caller holds both exclusively. */
    void swap(vram_apple_indexes& other) noexcept {
        shards_.swap(other.shards_);
        std::swap(kernel_, other.kernel_);
        std::swap(geometry_, other.geometry_);
    }

    /** Bounds every shard at @p rows, clamped to the ID space; zero means the ID space. Past it, an
     *  insertion opens another shard generation on the same placements. Ignored once storage
     *  exists. */
    void bound_shards(std::size_t rows) noexcept { shards_.bound_shards(rows); }

    /** Rows one shard may hold. */
    std::size_t shard_capacity() const noexcept { return shards_.shard_capacity(); }

    /**
     *  Appends one shard built here on the device @p stream names, for callers with none to hand
     *  over.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The set is reserved, retired shards, or has a shard generation in
     *    flight.
     */
    status_t emplace(typename executor_t::stream_t const& stream) noexcept {
        index_ptr_t shard = build_(stream);
        if (!shard) return status_code_t::out_of_memory_k;
        return emplace(std::move(shard));
    }

    /**
     *  Appends one shard the caller already built, consuming it, with its keys inside it.
     *  @ref reserve closes the shard set.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p shard is null, walks by another kernel or keeps another
     *    geometry, or is already reserved; or the set is reserved, retired shards, or has a shard
     *    generation in flight.
     */
    status_t emplace(index_ptr_t&& shard) noexcept {
        if (!shard || shard->kernel() != kernel_ || !(shard->geometry() == geometry_))
            return status_code_t::config_mismatch_k;
        return shards_.emplace(std::move(shard));
    }

    /**
     *  @brief Empties every shard in place, keeping its placement, geometry and capacity; a kept
     *      failure drops with the rows.
     *
     *  Takes the gate alone and closes every shard first; a search it overlaps is retried once.
     *
     *  @par Statuses:
     *  - @c contended_k A call in flight, a batch or load holding claims, or a plan holding the
     *    index closed.
     */
    status_t clear() noexcept {
        unique_lock_t const held {gate_, std::try_to_lock};
        if (!held) return {status_code_t::contended_k, "A call holds the index while clearing"};
        if (status_t const closed = shards_.close(); failed(closed)) return closed;
        shards_.begin_window();
        clear_();
        shards_.end_window();
        shards_.reopen();
        return status_code_t::success_k;
    }

#pragma endregion Placement

#pragma region Measures and Reservation

    /** The metric every shard scores by, fixed at construction. */
    nk_kernel_kind_t kernel() const noexcept { return kernel_; }

    /** Shards in the index, in placement order. */
    std::size_t shards_count() const noexcept { return shards_.size(); }

    /** How the last load from a path read its parts onto the devices. */
    vram_load_path_t loaded_through() const noexcept { return loaded_through_; }

    /** The shard at @p shard, in placement order. */
    index_t& shard(std::size_t shard) noexcept { return *shards_[shard].index; }

    /** The read-only shard at @p shard. */
    index_t const& shard(std::size_t shard) const noexcept { return *shards_[shard].index; }

    /** The epoch a cursor opens under; @ref still_valid tells whether a destructive window opened
     *  since. */
    u64_t read_epoch() const noexcept { return shards_.read_epoch(); }

    /** Whether no destructive window opened since @p epoch, so a cursor's reads still stand. */
    bool still_valid(u64_t epoch) const noexcept { return shards_.still_valid(epoch); }

    /** The geometry every shard keeps, fixed at construction - @ref emplace refused any other. */
    geometry_t geometry() const noexcept { return geometry_; }
    std::size_t dimensions() const noexcept { return geometry_.dimensions; }

    /** Connections per node, fixed with the geometry. */
    std::size_t connectivity() const noexcept { return geometry_.connectivity; }

    /** Entries across every shard: the watermarks of one consistent snapshot, summed, so a batch
     *  counts whole or not at all. */
    std::size_t size() const noexcept { return shards_.entries(); }

    /** Rows the shards host without growing again; they grow past it on demand. */
    std::size_t capacity() const noexcept { return shards_.capacity(); }

    /** The first shard's kept failure, or success; asked of the shards, never cached. It is the
     *  failure an insertion refused with after rows launched on a shard, kept until @ref clear. */
    status_t status() const noexcept {
        for (shard_t const& shard : shards_)
            if (status_t const kept = shard.index->status(); failed(kept)) return kept;
        return status_code_t::success_k;
    }

    /** Bytes the index occupies - every shard's storage and keys; traversal scratch is the
     *  executor's. */
    std::size_t memory_usage() const noexcept { return sizeof(vram_apple_indexes) + shards_.memory_usage(); }

    /**
     *  @brief Grows every shard ahead of @p config.capacity rows, split evenly over them, its keys
     *      with it - a hint, since all of them grow on demand.
     *
     *  @par Statuses:
     *  - @c uninitialized_k No shard is placed.
     *  - @c unknown_kind_k A shard's kits cannot score its metric.
     *  - @c config_mismatch_k The dimensions are zero, the connectivity is not a power of two,
     *    @p config names another geometry, or a shard's neighbors live on another device.
     *  - @c overflow_k A shard's share passes its ID space.
     *  - @c device_k A shard's device is not listed.
     *  - @c unsupported_k A shard's pipelines are narrower than the kernels need, or its device's
     *    registry lists no core count.
     */
    expected<std::size_t> reserve(reserve_capacity_t config) noexcept { return shards_.reserve(config); }

#pragma endregion Measures and Reservation

#pragma region Insertion

    /**
     *  @brief One batch in flight across the device shards.
     *
     *  The executor and every shard's claim over the rows it takes are held for the plan's whole
     *  life, one of the executor's persistent contexts paired per shard for the whole batch, and
     *  every shard's storage and keys grown to the rows it takes, so a task can fail only on the
     *  devices it launches on.
     *
     *  Row @c t of the batch goes to shard @c (rotation+t) mod S. Tasks run one after another on
     *  one host thread, each writing its rows' keys and launching the rows, every launch finishing
     *  before it answers; @ref finish turns every shard's watermark inside one commit, so a reader
     *  spanning the shards sees the batch whole or not at all. A failed launch publishes nothing,
     *  and neither does a plan dying unfinished: every shard holding launched rows keeps the
     *  failure, so its rows stay invisible and later mutations are refused.
     */
    struct [[nodiscard]] insert_plan_t {

        insert_plan_t() noexcept : insert_plan_t(forkunion_allocator_t {}) {}

        /** An empty plan over @p allocator; only @ref plan_insert ever fills it. */
        explicit insert_plan_t(forkunion_allocator_t allocator) noexcept : traversals_(allocator), shares_(allocator) {}
        insert_plan_t(insert_plan_t&& other) noexcept
            : traversals_(std::move(other.traversals_)), shares_(std::move(other.shares_)), config_(other.config_),
              rows_(other.rows_), rotation_(other.rotation_), result_(other.result_), status_(other.status_),
              streams_(std::move(other.streams_)), owner_(std::exchange(other.owner_, nullptr)) {}
        insert_plan_t& operator=(insert_plan_t&&) = delete;
        insert_plan_t(insert_plan_t const&) = delete;
        insert_plan_t& operator=(insert_plan_t const&) = delete;

        /** An unfinished plan keeps @c cancelled_k on every shard holding launched rows, and gives
         *  back every claim that launched nothing. */
        ~insert_plan_t() noexcept {
            if (owner_) [[maybe_unused]]
                status_t const abandoned = abandon_(status_code_t::cancelled_k);
        }

        /**
         *  @brief Launches @p rows from row @p first_row of the plan under @p keys on their shards;
         *      the rows and the keys stay live until @ref finish.
         *
         *  Mismatched arguments launch nothing, any later refusal fails the plan.
         *
         *  @par Statuses:
         *  - @c uninitialized_k The plan is empty or spent.
         *  - @c config_mismatch_k The @p keys are not one per row, the rows pass the batch or are
         *    not as wide as the index, a task overlaps rows already launched, or @ref status keeps
         *    it.
         *  - @c unsupported_layout_k Rows sit closer than one packed row apart, or @ref status
         *    keeps it.
         *  - @c cancelled_k The index keeps it, as @ref status says.
         */
        status_t insert(std::size_t first_row, nk::vector_view<key_t> keys, rows_view_t rows,
                        [[maybe_unused]] traversals_t traversals) noexcept {
            if (!owner_) return status_code_t::uninitialized_k;
            if (failed(status_)) return status_;
            shared_lock_t const held {owner_->gate_};
            std::size_t const count = rows.rows;
            if (keys.size() != count || first_row > rows_ || count > rows_ - first_row ||
                (count && rows.columns != owner_->dimensions()))
                return status_code_t::config_mismatch_k;
            if (!count) return status_code_t::success_k;
            std::size_t const shards = shares_.size();
            // Each shard takes one slab per window at most, so no launch stages more.
            std::size_t const window_rows = window_rows_k * shards;
            for (std::size_t first = 0; first < count && succeeded(status_); first += window_rows) {
                std::size_t const taking = min_of(window_rows, count - first);
                std::size_t const rotation = (rotation_ + first_row + first) % shards;
                for (std::size_t shard = 0; shard != shards && succeeded(status_); ++shard)
                    status_ = launch_(shard, shards_t::first_entry_of_shard(shard, shards, rotation),
                                      keys[nk::range(first, first + taking)], rows.slice(first, taking));
            }
            return status_;
        }

        /**
         *  @brief Publishes every row at once and reports the batch's telemetry. A plan short of
         *      rows refuses and stays whole, so the missing tasks can still be copied.
         *
         *  Any other call spends the plan, and a failed launch publishes nothing and keeps its
         *  failure on every shard holding launched rows.
         *
         *  @par Statuses:
         *  - @c uninitialized_k The plan is empty or spent.
         *  - @c config_mismatch_k The tasks launched fewer rows than the batch holds, or a task or
         *    @ref status keeps it.
         *  - @c unsupported_layout_k A task or @ref status keeps it.
         *  - @c cancelled_k The index keeps it, as @ref status says.
         */
        expected<insert_result_t> finish() noexcept {
            if (!owner_) return {{}, status_code_t::uninitialized_k};
            std::size_t launched = 0;
            for (share_t const& share : shares_) launched += share.launched;
            if (succeeded(status_) && launched != rows_) return {{owner_->size()}, status_code_t::config_mismatch_k};
            shared_lock_t const held {owner_->gate_};
            // Every launch finished before answering and reported its telemetry then.
            insert_result_t result = result_;
            status_t status = status_;
            vram_apple_indexes& owner = *owner_;
            if (failed(status)) {
                result.new_size = owner.size();
                return {result, abandon_(status)};
            }

            // Each shard's claim makes its holder the one writer of its map, and the keys file
            // ahead of the commit, so the bracket stays as short as the watermark stores.
            for (std::size_t shard = 0; shard != shares_.size(); ++shard)
                if (share_t const& share = shares_[shard]; share.launched)
                    owner.shards_[shard].index->publish_keys_(
                        {share.first_id, static_cast<node_id_t>(share.first_id + share.launched)});

            // Every shard's claim admits this batch alone, so no turn waits inside the commit.
            owner.shards_.begin_commit();
            for (std::size_t shard = 0; shard != shares_.size(); ++shard)
                if (share_t const& share = shares_[shard]; share.launched)
                    if (status_t const published = owner.shards_[shard].index->publish_(share.first_id, share.launched);
                        failed(published) && succeeded(status))
                        status = published;
            owner.shards_.end_commit();
            owner_ = nullptr;
            result.new_size = owner.size();
            return {result, status};
        }

      private:

        /** One shard's part of the batch. */
        struct share_t {

            /** The ID the part starts at: the shard's claim at planning. */
            node_id_t first_id = 0;

            /** Rows of the batch the shard takes. */
            std::size_t rows = 0;

            /** Rows launched on the shard so far, contiguous from @c first_id. */
            std::size_t launched = 0;
        };

        /** Launches the task's rows shard @p shard takes, from @p first on in strides of the shard
         *  count, under their keys. */
        status_t launch_(std::size_t shard, std::size_t first, nk::vector_view<key_t> keys, rows_view_t rows) noexcept {
            std::size_t const shards = shares_.size(), count = rows.rows;
            std::size_t const taking = shards_t::entries_from(count, first, shards);
            share_t& share = shares_[shard];
            if (!taking) return status_code_t::success_k;
            // Overlapping tasks would write keys past the cover the plan grew.
            if (share.launched + taking > share.rows) return status_code_t::config_mismatch_k;
            shard_t& slot = owner_->shards_[shard];
            node_id_t const first_node = static_cast<node_id_t>(share.first_id + share.launched);
            auto const [inserted, inserted_status] = slot.index->submit_insert_(
                keys[nk::range(first, count, shards)],
                {rows.row(first), taking, rows.columns, rows.stride * shards, rows.dtype}, first_node, {},
                *traversals_[shard], config_);
            if (failed(inserted_status)) return inserted_status;
            share.launched += taking;
            result_.visited_members += inserted.visited_members;
            result_.computed_distances += inserted.computed_distances;
            result_.restarts += inserted.restarts;
            result_.unlinked_neighbors += inserted.unlinked_neighbors;
            result_.tail_compactions += inserted.tail_compactions;
            result_.tail_dropped += inserted.tail_dropped;
            result_.visited_saturations += inserted.visited_saturations;
            return status_code_t::success_k;
        }

        /** Drains every context, keeps @p failure on every shard holding launched rows, and gives
         *  back every claim that launched none, spending the plan. */
        status_t abandon_(status_t failure) noexcept {
            // A launch refused after it queued may still be running on its stream.
            for (traversal_context_t* traversal : traversals_) [[maybe_unused]]
                status_t const drained = traversal->wait();
            for (std::size_t shard = 0; shard != shares_.size(); ++shard)
                if (shares_[shard].launched) [[maybe_unused]]
                    status_t const kept = owner_->shards_[shard].index->fail_(failure);
                else if (shares_[shard].rows)
                    owner_->shards_[shard].index->unclaim_(shares_[shard].first_id, shares_[shard].rows);
            owner_ = nullptr;
            return failure;
        }

        /** One of the executor's persistent contexts per shard, valid while the plan holds the
         *  executor: the batch's launches stay in flight on it until @ref finish. */
        growing_buffer<traversal_context_t*, forkunion_allocator_t> traversals_;

        /** One part per shard, in placement order. */
        growing_buffer<share_t, forkunion_allocator_t> shares_;

        /** The per-shard insertion configuration, applied uniformly. */
        insert_config_t config_ {};

        /** Rows in the batch. */
        std::size_t rows_ = 0;

        /** The shard row zero of the batch goes to. */
        std::size_t rotation_ = 0;

        /** The telemetry the launches reported as they returned, summed. */
        insert_result_t result_ {};

        /** The first refusal past a task's arguments, which leaves the whole batch unpublished. */
        status_t status_ = status_code_t::success_k;

        /** The executor's hold, kept for the plan's whole life, one caller at a time. */
        typename executor_t::claim_t streams_;

        /** The index inserted into; null in the empty plan a refused @ref plan_insert returns, and
         *  once spent. */
        vram_apple_indexes* owner_ = nullptr;

        friend vram_apple_indexes;
    };

    /**
     *  @brief Opens a batch of @p rows: takes the executor, pairs each shard with one of its
     *      persistent contexts, claims every shard's rows from its watermark, and grows every
     *      shard's storage and key column to them.
     *
     *  A shard with a batch, load, refine, reshard or save in flight refuses its claim, and the
     *  whole plan with @c contended_k. Every shard must fit its build launch before any row is
     *  admitted, or a mixed fleet inserts partially, so a shard that cannot refuses the whole plan
     *  with @c config_mismatch_k.
     *
     *  @param[in] rows Rows in the batch; the plan's tasks launch each exactly once, in any order.
     *  @param[in,out] executor The streams and their scratch, paired positionally with the shards.
     *  @param[in] config The per-shard insertion configuration, applied uniformly.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The index has no shards.
     *  - @c config_mismatch_k The @p executor drives no stream on some shard's device, a shard's
     *    build scratch outgrows its device or the shard refuses to grow, as its @c reserve says,
     *    or @ref status keeps it.
     *  - @c contended_k The index is sealed, another call holds the @p executor, or a shard has a
     *    batch or load in flight or its claim word closed.
     *  - @c overflow_k A shard's rows pass its ceiling, its
     *    ID space.
     *  - @c cancelled_k or @c unsupported_layout_k The index keeps it, as @ref status says.
     */
    expected<insert_plan_t> plan_insert(std::size_t rows, executor_t& executor, insert_config_t config = {}) noexcept {
        if (shards_.empty()) return {{}, status_code_t::uninitialized_k};
        if (!fanout_t::pairs_with(shards_, executor)) return {{}, status_code_t::config_mismatch_k};
        if (status_t const kept = status(); failed(kept)) return {{}, kept};
        shared_lock_t const held {gate_};
        if (shards_.sealed()) return {{}, {status_code_t::contended_k, "A plan holds the index sealed"}};
        insert_plan_t plan {shards_.allocator()};
        plan.rows_ = rows;
        plan.config_ = config;
        if (!rows) {
            plan.owner_ = this;
            return {std::move(plan), status_code_t::success_k};
        }
        // The executor's hold guards the scratch; the shards' claims keep other mutations off.
        auto [claim, claim_status] = executor.claim();
        if (failed(claim_status)) return {{}, claim_status};
        plan.streams_ = std::move(claim);

        std::size_t const shards = shards_.size();
        // Rotating by rows routed keeps a stream of small batches from drifting onto shard zero.
        plan.rotation_ = shards_.route(rows) % shards;
        if (failed(plan.shares_.reserve_exactly(shards))) return {{}, status_code_t::out_of_memory_k};
        for (std::size_t shard = 0; shard != shards; ++shard) {
            std::size_t const taking = shards_t::entries_from(
                rows, shards_t::first_entry_of_shard(shard, shards, plan.rotation_), shards);
            node_id_t first_id = 0;
            if (taking) {
                auto const [claimed_id, shard_claim_status] = shards_[shard].index->claim_(taking);
                if (failed(shard_claim_status)) {
                    for (std::size_t earlier = 0; earlier != shard; ++earlier)
                        if (plan.shares_[earlier].rows)
                            shards_[earlier].index->unclaim_(plan.shares_[earlier].first_id,
                                                             plan.shares_[earlier].rows);
                    return {{}, shard_claim_status};
                }
                first_id = claimed_id;
            }
            plan.shares_.push_back_reserved({first_id, taking, 0});
        }
        // Every claim taken, a refusal from here on dies with the plan, which gives them back.
        plan.owner_ = this;
        for (std::size_t shard = 0; shard != shards; ++shard) {
            std::size_t const claimed_entries = plan.shares_[shard].first_id + plan.shares_[shard].rows;
            if (!plan.shares_[shard].rows) continue;
            if (status_t const mapped = shards_[shard].index->map_nodes_(claimed_entries); failed(mapped))
                return {{}, mapped};
        }
        // Every shard grew, binding its pipelines, so the contexts size for what its walks hold.
        if (status_t const readied = fanout_t::pair_persistent(shards_, plan.traversals_, executor); failed(readied))
            return {{}, readied};
        for (shard_t const& shard : shards_)
            if (!shard.index->build_scratch_fits()) return {{}, status_code_t::config_mismatch_k};
        return {std::move(plan), status_code_t::success_k};
    }

    /**
     *  @brief Inserts a batch under @p keys, splitting rows across the shards round-robin from a
     *      rotating start, so they fill evenly and each sees the whole distribution:
     *      @ref plan_insert, one task over every row, and its @c finish.
     *
     *  Node IDs never cross this boundary: they are shard-local, and which shard a row went to is
     *  the index's business. The keys are what the caller gets its rows back by.
     *
     *  A shard failing past its claim keeps that failure; a shard with a batch, load, refine,
     *  reshard or save in flight refuses the call as @c contended_k.
     *
     *  @param[in] keys One caller identity per row; several rows may share one.
     *  @param[in] new_rows The batch, one row per entry, in any scalar NumKong casts.
     *  @param[in] config The per-shard insertion configuration, applied uniformly.
     *  @param[in,out] executor The streams and their scratch, paired positionally with the shards.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p keys are not one per row, the rows are not as wide as the
     *    index, the @p executor drives no stream on some shard's device, a shard's build scratch
     *    outgrows its device or the shard refuses to grow, or @ref status keeps it.
     *  - @c uninitialized_k The index has no shards.
     *  - @c contended_k The index is sealed, another call holds the @p executor, or a shard has a
     *    batch or load in flight or its claim word closed.
     *  - @c overflow_k A shard's rows pass its ceiling, its
     *    ID space.
     *  - @c unsupported_layout_k Rows sit closer than one packed row apart, or @ref status keeps
     *    it.
     *  - @c cancelled_k The index keeps it, as @ref status says.
     */
    expected<insert_result_t> insert(std::span<key_t const> keys, rows_view_t new_rows, insert_config_t config,
                                     executor_t& executor) noexcept {
        if (keys.size() != new_rows.rows) return {{size()}, status_code_t::config_mismatch_k};
        auto [plan, status] = plan_insert(new_rows.rows, executor, config);
        if (failed(status)) return {{size()}, status};
        // A refused task leaves rows short, and `finish` reports the refusal it kept or the
        // shortfall.
        [[maybe_unused]] status_t const launched = plan.insert(0, keys, new_rows, {});
        return plan.finish();
    }

    /**
     *  @brief Inserts @p new_row under @p key into whichever shard the rotation names next; the
     *      latency form, priced as the batch form: one launch on one device.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The index has no shards.
     *  - @c config_mismatch_k The @p new_row is not as wide as the index, the @p executor drives no
     *    stream on some shard's device, a shard's build scratch outgrows its device or the shard
     *    refuses to grow, or @ref status keeps it.
     *  - @c unsupported_layout_k The @p new_row is not contiguous, or @ref status keeps it.
     *  - @c contended_k The index is sealed, another call holds the @p executor, or a shard has a
     *    batch or load in flight or its claim word closed.
     *  - @c overflow_k A shard's rows pass its ceiling or its ID space.
     *  - @c cancelled_k The index keeps it, as @ref status says.
     */
    expected<insert_result_t> insert(key_t const& key, vector_view_t new_row, insert_config_t config,
                                     row_executor_t& executor) noexcept {
        if (shards_.empty()) return {{size()}, status_code_t::uninitialized_k};
        if (!fanout_t::pairs_with(shards_, executor)) return {{size()}, status_code_t::config_mismatch_k};
        if (new_row.size() != dimensions()) return {{size()}, status_code_t::config_mismatch_k};
        if (!new_row.is_contiguous()) return {{size()}, status_code_t::unsupported_layout_k};
        return insert(std::span<key_t const> {&key, 1u}, vectors_view_t {new_row.data(), 1u, new_row.size()}, config,
                      executor);
    }

#pragma endregion Insertion

#pragma region Refinement

    struct reshard_plan_t;

    /**
     *  @brief One refine in flight over every device shard, holding every claim word closed
     *      meanwhile.
     *
     *  It owns its contexts, which own their buffers, so nothing about it lives in the index; @ref
     *  run continues it after a cancel, and @ref finish closes what a stopped round leaves and
     *  reopens. Every shard's @c refine_plan_t is driven phase by phase from this thread: each
     *  phase queues on every shard's device first, then waits once per shard, so the devices work
     *  side by side.
     */
    struct [[nodiscard]] refine_plan_t {
        refine_plan_t() noexcept : refine_plan_t(forkunion_allocator_t {}) {}

        /** An empty plan over @p allocator; only @ref plan_refine and a reshard fill it. */
        explicit refine_plan_t(forkunion_allocator_t allocator) noexcept
            : traversals_(allocator), shard_plans_(allocator) {}
        refine_plan_t(refine_plan_t&& other) noexcept
            : traversals_(std::move(other.traversals_)), shard_plans_(std::move(other.shard_plans_)),
              config_(other.config_), owner_(std::exchange(other.owner_, nullptr)) {}
        refine_plan_t& operator=(refine_plan_t&&) = delete;
        refine_plan_t(refine_plan_t const&) = delete;
        refine_plan_t& operator=(refine_plan_t const&) = delete;

        /** An unfinished plan heals nothing: it reopens, and the graph is as the last phase left
         *  it. */
        ~refine_plan_t() noexcept {
            if (!owner_) return;
            shard_plans_.clear();
            release_();
        }

        /**
         *  @brief Drives the pending phases on @p executor until the pass ends or @p on_visited
         *      cancels; @c cancelled_k means a later call continues where this one stopped. The
         *      executor is held only for the call.
         *
         *  @param[in,out] executor The executor the plan was opened over.
         *  @param[in] traversals Nothing: every shard walks on the executor's own contexts.
         *  @param[in] on_visited Fires at every barrier of a round with the units its phase did so
         *      far and in all, summed over the shards; @c cancel_k stops before the next phase.
         *
         *  @par Statuses:
         *  - @c uninitialized_k The plan is empty or finished, or @ref status keeps it.
         *  - @c config_mismatch_k The @p executor drives no stream on some shard's device, or
         *    @ref status keeps it.
         *  - @c contended_k Another call holds the @p executor, or a shard has a batch or load in
         *    flight.
         *  - @c unsupported_k A shard's device lacks what the kernels need, as its @c reserve says.
         *  - @c unsupported_layout_k The index keeps it, as @ref status says.
         */
        template <typename progress_type_ = dummy_progress_t>
        status_t run(executor_t& executor, [[maybe_unused]] traversals_t traversals,
                     progress_type_&& on_visited = {}) noexcept {
            if (!owner_) return status_code_t::uninitialized_k;
            if (owner_->shards_.empty()) return status_code_t::uninitialized_k;
            if (!fanout_t::pairs_with(owner_->shards_, executor)) return status_code_t::config_mismatch_k;
            auto [claim, claim_status] = executor.claim();
            if (failed(claim_status)) return claim_status;
            if (shard_plans_.empty())
                if (status_t const opened = open_shards_(); failed(opened)) return opened;
            return drive_(shard_plans_, on_visited);
        }

        /**
         *  @brief Stops every round, running its closing health check, reopens the claim
         *      words, and reports.
         *
         *  @par Statuses:
         *  - @c uninitialized_k The plan is empty or finished, or a pass found @ref status keeping
         *    it.
         *  - @c config_mismatch_k The @p executor drives no stream on some shard's device, or a
         *    pass found @ref status keeping it.
         *  - @c contended_k Another call holds the @p executor.
         *  - @c cancelled_k, @c unsupported_k, @c unsupported_layout_k or @c overflow_k A pass
         *    found the index keeping it, as @ref status says.
         */
        expected<refine_report_t> finish(executor_t& executor, [[maybe_unused]] traversals_t traversals) noexcept {
            if (!owner_) return {{}, status_code_t::uninitialized_k};
            stop_(shard_plans_);
            return close_(executor);
        }

        /** The totals so far, summed over the shards' rounds from the counters the last phase
         *  finished: what @ref finish reports once it healed. */
        refine_report_t running() const noexcept { return running_(shard_plans_); }

        /** The phase the shards are in: the first shard still moving or rounding names it. */
        phase_t phase() const noexcept { return phase_(shard_plans_); }

        /** Where that phase sits among a round's seven; zero once every shard's round ended. */
        std::size_t ordinal() const noexcept { return ordinal_(shard_plans_); }

        /** Units of that phase done and in all, summed over the shards in that phase. */
        std::size_t completed() const noexcept { return lead_phase_units(shard_plans_).completed; }
        std::size_t total() const noexcept { return lead_phase_units(shard_plans_).total; }

        /** Opens every shard's next round once each one's ended, from the roots their closing
         *  checks kept; a no-op while any shard is mid-round. The claim words stay closed. */
        void next_round() noexcept { next_round_(shard_plans_); }

      private:
        friend vram_apple_indexes;
        friend reshard_plan_t;

        /** The shard plans' shared surface, over a refine's rounds or a split's reshards. */
        template <typename plans_type_>
        static void stop_(plans_type_& plans) noexcept {
            for (auto& plan : plans) plan.stop();
        }
        template <typename plans_type_>
        static refine_report_t running_(plans_type_ const& plans) noexcept {
            refine_report_t result;
            for (auto const& plan : plans) {
                // A shard mid-round answers cancelled_k, so the fold reads its report alone.
                [[maybe_unused]] auto const [report, report_status] = plan.finish();
                result += report;
            }
            return result;
        }
        template <typename plans_type_>
        static phase_t phase_(plans_type_ const& plans) noexcept {
            for (auto const& plan : plans)
                if (plan.moving() || plan.rounding()) return plan.phase();
            return plans.empty() ? phase_t::none_k : plans[0].phase();
        }
        template <typename plans_type_>
        static std::size_t ordinal_(plans_type_ const& plans) noexcept {
            for (auto const& plan : plans)
                if (plan.rounding()) return plan.ordinal();
            return 0;
        }
        template <typename plans_type_>
        static void next_round_(plans_type_& plans) noexcept {
            for (auto const& plan : plans)
                if (plan.moving() || plan.rounding()) return;
            for (auto& plan : plans) plan.next_round();
        }

        /** Drives what a stopped round leaves to its closing check, reopens the claim words, and
         *  reports. */
        expected<refine_report_t> close_(executor_t& executor) noexcept {
            if (owner_->shards_.empty()) return {{}, status_code_t::uninitialized_k};
            if (!fanout_t::pairs_with(owner_->shards_, executor)) return {{}, status_code_t::config_mismatch_k};
            auto [claim, claim_status] = executor.claim();
            if (failed(claim_status)) return {{}, claim_status};
            auto const [healed, healed_status] = heal_(shard_plans_);
            release_();
            return {healed, healed_status};
        }

        /** Drives what a stopped round leaves of @p plans to its closing check under the caller's
         *  claim of the executor, and reports, dropping every shard's plan. */
        template <typename plans_type_>
        expected<refine_report_t> heal_(plans_type_& plans) noexcept {
            status_t healed = status_code_t::success_k;
            if (!plans.empty()) {
                dummy_progress_t heal_alone;
                healed = drive_(plans, heal_alone);
                for (auto const& plan : plans)
                    if (status_t const kept = plan.finish().status; failed(kept) && succeeded(healed)) healed = kept;
            }
            refine_report_t const result = running_(plans);
            plans.clear();
            return {result, healed};
        }

        /** Reopens the index; the plan is unbound after. */
        void release_() noexcept { std::exchange(owner_, nullptr)->shards_.reopen(); }

        /** Opens every shard's round on its own context. */
        status_t open_shards_() noexcept {
            for (std::size_t shard = 0; shard != owner_->shards_.size(); ++shard) {
                auto [plan, status] = owner_->shards_[shard].index->plan_refine(config_, traversals_[shard]);
                if (failed(status)) return shard_plans_.clear(), status;
                shard_plans_.push_back_reserved(std::move(plan));
            }
            return status_code_t::success_k;
        }

        /** Drives every shard's pending phases of @p plans until none follows or @p on_visited
         *  cancels; a failed phase keeps its status in its plan, and the first one answers. */
        template <typename plans_type_, typename progress_type_>
        status_t drive_(plans_type_& plans, progress_type_& on_visited) noexcept {
            status_t outcome = status_code_t::success_k;
            bool cancelled = false;
            std::size_t advancing = 0;
            do {
                for (std::size_t shard = 0; shard != plans.size(); ++shard) {
                    [[maybe_unused]] status_t const queued = plans[shard].queue(traversals_[shard], config_);
                    traversals_[shard].record();
                }
                for (std::size_t shard = 0; shard != plans.size(); ++shard)
                    if (status_t const waited = plans[shard].wait(traversals_[shard]);
                        failed(waited) && succeeded(outcome))
                        outcome = waited;
                // Each barrier is heard in the lead shard's phase's units, as in the RAM drain.
                phase_units_t const units = lead_phase_units(plans);
                advancing = 0;
                for (std::size_t shard = 0; shard != plans.size(); ++shard)
                    advancing += plans[shard].advance(traversals_[shard]);
                if (succeeded(outcome) && units.total && !cancelled)
                    cancelled = on_visited(units.completed, units.total) == continuation_t::cancel_k;
                if (succeeded(outcome) && cancelled && !any_plan_moves(plans)) return status_code_t::cancelled_k;
            } while (advancing);
            return outcome;
        }

        /** One context per shard over its stream, each phase queued on it. */
        growing_buffer<traversal_context_t, forkunion_allocator_t> traversals_;

        /** Every shard's own round in placement order; none until a pack's moves ended, and none in
         *  a split, whose shards run their reshard plans instead. */
        growing_buffer<typename index_t::refine_plan_t, forkunion_allocator_t> shard_plans_;

        /** The passes' knobs. */
        refine_config_t config_ {};

        /** The index whose shards run the rounds, closed while the plan lives; null in an empty
         *  plan and once finished. */
        vram_apple_indexes* owner_ = nullptr;
    };

    /**
     *  @brief One reshard in flight between device indexes, holding every index it moves closed
     *      meanwhile, as @ref plan_reshard opens it.
     *
     *  @ref run appends the sources still pending into the one target, or drives the one source's
     *  shard reshards, which scatter its parts into the targets, then drives the target shards'
     *  rounds; a cancel pauses the rounds, and a later call continues them. @ref finish closes what
     *  a stopped round leaves, reopens every index the plan closed, and reports.
     */
    struct [[nodiscard]] reshard_plan_t {
        reshard_plan_t() noexcept : reshard_plan_t(forkunion_allocator_t {}) {}
        explicit reshard_plan_t(forkunion_allocator_t allocator) noexcept
            : rounds_(allocator), shard_splits_(allocator), moves_(allocator), sources_(allocator),
              targets_(allocator) {}
        reshard_plan_t(reshard_plan_t&& other) noexcept
            : rounds_(std::move(other.rounds_)), shard_splits_(std::move(other.shard_splits_)),
              moves_(std::move(other.moves_)), sources_(std::move(other.sources_)), targets_(std::move(other.targets_)),
              moved_sources_(other.moved_sources_), source_shards_(other.source_shards_),
              moved_entries_(other.moved_entries_) {}
        reshard_plan_t& operator=(reshard_plan_t&&) = delete;
        reshard_plan_t(reshard_plan_t const&) = delete;
        reshard_plan_t& operator=(reshard_plan_t const&) = delete;

        /** Reopens every index still closed; the graph is as the last phase left it. */
        ~reshard_plan_t() noexcept {
            if (!rounds_.owner_) return;
            rounds_.shard_plans_.clear();
            shard_splits_.clear();
            release_();
        }

        /**
         *  @brief Appends the sources still pending, then drives the pending phases on @p executor
         *      until the rounds end or @p on_visited cancels; @c cancelled_k means a later call
         *      continues where this one stopped.
         *
         *  A source failing to append stays pending and closed, with every later one, for the
         *  next call, and an appended one takes insertions again once emptied. The executor is
         *  held only for the call.
         *
         *  @par Statuses:
         *  - @c uninitialized_k The plan is empty or finished, or an index keeps it.
         *  - @c config_mismatch_k The @p executor drives no stream on some shard's device, or a
         *    source's nodes are never copied.
         *  - @c contended_k Another call holds the @p executor or a source's gate, or a shard has a
         *    batch or load in flight.
         *  - @c overflow_k The appended rows pass a shard's ceiling or key column.
         */
        template <typename progress_type_ = dummy_progress_t>
        status_t run(executor_t& executor, [[maybe_unused]] traversals_t traversals,
                     progress_type_&& on_visited = {}) noexcept {
            vram_apple_indexes* const target = rounds_.owner_;
            if (!target) return status_code_t::uninitialized_k;
            if (target->shards_.empty()) return status_code_t::uninitialized_k;
            if (!fanout_t::pairs_with(target->shards_, executor)) return status_code_t::config_mismatch_k;
            auto [claim, claim_status] = executor.claim();
            if (failed(claim_status)) return claim_status;
            for (; moved_sources_ != incoming_(); ++moved_sources_) {
                vram_apple_indexes& source = *incoming_source_(moved_sources_);
                if (status_t const moved = target->move_in_(source, moves_of_(), executor); failed(moved)) return moved;
                // Emptied, the source takes insertions again at once.
                source.shards_.reopen();
            }
            if (splitting_()) return rounds_.drive_(shard_splits_, on_visited);
            if (rounds_.shard_plans_.empty())
                if (status_t const opened = rounds_.open_shards_(); failed(opened)) return opened;
            return rounds_.drive_(rounds_.shard_plans_, on_visited);
        }

        /**
         *  @brief Stops every round, running its closing health check, reopens every index the plan
         *      closed, and reports; a plan whose sources are not all appended runs no round.
         *
         *  @par Statuses:
         *  - Those of @c refine_plan_t::finish.
         */
        expected<reshard_report_t> finish(executor_t& executor, [[maybe_unused]] traversals_t traversals) noexcept {
            reshard_report_t result;
            result.source_shards = source_shards_;
            result.moved_entries = moved_entries_;
            if (!rounds_.owner_) return {result, status_code_t::uninitialized_k};
            if (splitting_()) refine_plan_t::stop_(shard_splits_);
            else refine_plan_t::stop_(rounds_.shard_plans_);
            auto [graph, status] = close_(executor);
            result.graph = graph;
            for (vram_apple_indexes const* target : targets_)
                for (shard_t const& shard : target->shards_) result.target_shards += shard.index->size() != 0;
            return {result, status};
        }

        /** The totals so far, summed over the target shards' rounds. */
        refine_report_t running() const noexcept {
            return splitting_() ? refine_plan_t::running_(shard_splits_) : rounds_.running();
        }

        /** The phase the plan is in: the appends' while a source is pending, then the target
         *  shards', a split's partition included. */
        phase_t phase() const noexcept {
            if (moved_sources_ != incoming_()) return phase_t::copy_k;
            return splitting_() ? refine_plan_t::phase_(shard_splits_) : rounds_.phase();
        }

        /** Where the rounds' phase sits among a round's seven, and its units done and in all. */
        std::size_t ordinal() const noexcept {
            return splitting_() ? refine_plan_t::ordinal_(shard_splits_) : rounds_.ordinal();
        }
        std::size_t completed() const noexcept {
            return splitting_() ? lead_phase_units(shard_splits_).completed : rounds_.completed();
        }
        std::size_t total() const noexcept {
            return splitting_() ? lead_phase_units(shard_splits_).total : rounds_.total();
        }

        /** Opens every target shard's next round once each one's ended, a split's from its first
         *  target; a no-op mid-round. */
        void next_round() noexcept {
            if (splitting_()) refine_plan_t::next_round_(shard_splits_);
            else rounds_.next_round();
        }

        /** Whether the rows of @p index moved out and left it empty, consumed: a source appended
         *  into the target or into a split's first source, or that first source once scattered. */
        bool moved(vram_apple_indexes const* index) const noexcept {
            if (splitting_() && index == sources_[0]) return !shard_splits_.empty() && !shard_splits_[0].moving();
            for (std::size_t position = 0; position != moved_sources_; ++position)
                if (incoming_source_(position) == index) return true;
            return false;
        }

      private:
        friend vram_apple_indexes;

        /** Whether the plan splits its first source into several targets. */
        bool splitting_() const noexcept { return targets_.size() > 1; }

        /** The index the other sources append into: the one target, or a split's first source, as
         *  for a split that cleared its targets on a refusal. */
        vram_apple_indexes* receiving_() const noexcept { return targets_.size() == 1 ? targets_[0] : sources_[0]; }

        /** Sources that append into @ref receiving_, it excepted. */
        std::size_t incoming_() const noexcept {
            std::size_t count = 0;
            for (vram_apple_indexes* source : sources_) count += source != receiving_();
            return count;
        }

        /** The source at @p position among those @ref incoming_ counts. */
        vram_apple_indexes* incoming_source_(std::size_t position) const noexcept {
            for (vram_apple_indexes* source : sources_)
                if (source != receiving_() && !position--) return source;
            return nullptr;
        }

        /** The moves of the first pending source: sources are appended in order, so the shards of
         *  every later one close the moves. */
        std::span<shard_move_t const> moves_of_() const noexcept {
            std::size_t later = 0;
            for (std::size_t source = moved_sources_ + 1; source != incoming_(); ++source)
                later += incoming_source_(source)->shards_.size();
            std::size_t const count = incoming_source_(moved_sources_)->shards_.size();
            return to_span(moves_).subspan(moves_.size() - later - count, count);
        }

        /** Closes the rounds, then reopens every index the plan closed. */
        expected<refine_report_t> close_(executor_t& executor) noexcept {
            if (rounds_.owner_->shards_.empty()) return {{}, status_code_t::uninitialized_k};
            if (!fanout_t::pairs_with(rounds_.owner_->shards_, executor)) return {{}, status_code_t::config_mismatch_k};
            auto [claim, claim_status] = executor.claim();
            if (failed(claim_status)) return {{}, claim_status};
            auto const [healed, healed_status] = splitting_() ? rounds_.heal_(shard_splits_)
                                                              : rounds_.heal_(rounds_.shard_plans_);
            release_();
            return {healed, healed_status};
        }

        /** Reopens every index the plan still holds closed, the plan unbound after; a split that
         *  emptied its source drops its routing inside a window first. */
        void release_() noexcept {
            bool const splitting = splitting_();
            vram_apple_indexes& owner = *rounds_.owner_;
            if (splitting && !owner.size()) {
                owner.shards_.begin_window();
                owner.shards_.forget_entries();
                owner.shards_.end_window();
            }
            rounds_.release_();
            for (std::size_t pending = moved_sources_; pending < incoming_(); ++pending)
                incoming_source_(pending)->shards_.reopen();
            moved_sources_ = incoming_();
            if (splitting)
                for (vram_apple_indexes* target : targets_) target->shards_.reopen();
        }

        /** The rounds over the target's shards, and the contexts and knobs a split's reshards run
         *  on, the split source owning it. */
        refine_plan_t rounds_;

        /** Every source shard's own reshard into its targets' shards, in placement order; empty
         *  unless splitting. */
        growing_buffer<typename index_t::reshard_plan_t, forkunion_allocator_t> shard_splits_;

        /** One move per source shard, in move order, as the packing placed them; empty for a
         *  split. */
        growing_buffer<shard_move_t, forkunion_allocator_t> moves_;

        /** Both lists, as the caller named them. */
        growing_buffer<vram_apple_indexes*, forkunion_allocator_t> sources_;
        growing_buffer<vram_apple_indexes*, forkunion_allocator_t> targets_;

        /** Sources appended so far. */
        std::size_t moved_sources_ = 0;

        /** Shards the sources held, and rows that change shard. */
        std::size_t source_shards_ = 0, moved_entries_ = 0;
    };

    /**
     *  @brief Opens a refine of every shard: closes the claim words and builds everything the plan
     *      runs on, then opens the shards' passes.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The index has no shards, or @ref status keeps it.
     *  - @c config_mismatch_k The @p executor drives no stream on some shard's device, or
     *    @ref status keeps it.
     *  - @c unsupported_k A nonzero @c memory_limit: a round's columns sit whole in unified memory.
     *  - @c contended_k A call, batch, load or save in flight, or another plan holding the index.
     *  - @c cancelled_k, @c unsupported_layout_k or @c overflow_k The index keeps it, as
     *    @ref status says.
     */
    expected<refine_plan_t> plan_refine(refine_config_t config, executor_t& executor) noexcept {
        std::size_t const shards = shards_.size();
        if (!shards) return {{}, status_code_t::uninitialized_k};
        if (!fanout_t::pairs_with(shards_, executor)) return {{}, status_code_t::config_mismatch_k};
        if (config.memory_limit) return {{}, status_code_t::unsupported_k};
        if (status_t const kept = status(); failed(kept)) return {{}, kept};
        if (status_t const closed = close_gated_(); failed(closed)) return {{}, closed};
        refine_plan_t plan {shards_.allocator()};
        plan.owner_ = this;
        plan.config_ = config;
        // Tiles follow the devices the call runs on unless the caller overrides them, as on RAM.
        if (!plan.config_.cache_bytes) plan.config_.cache_bytes = cache_bytes_per_core(executor);
        if (failed(plan.shard_plans_.reserve_exactly(shards))) return {{}, status_code_t::out_of_memory_k};
        // A refine's contexts own their buffers, so they open as any verb's do.
        if (status_t const opened = fanout_t::reserve_traversals(shards_, plan.traversals_, executor); failed(opened))
            return {{}, opened};
        if (status_t const opened = plan.open_shards_(); failed(opened)) return {{}, opened};
        return {std::move(plan), status_code_t::success_k};
    }

    /**
     *  @brief Runs one refinement round over every shard, each healing its islands and re-stitching
     *      its neighborhoods: @ref plan_refine, then @c run and @c finish.
     *
     *  A stopped round leaves the graph correct and merely less improved. Every shard's claim word
     *  stays closed for the pass, so a batch, load or save in flight refuses it with
     *  @c contended_k, and one arriving meanwhile is refused.
     *
     *  @param[in] config Optional tuning knobs; zeros mean "derive from connectivity".
     *  @param[in,out] executor The streams and their scratch.
     *  @param[in] on_visited Fires at every barrier of a round with the units its phase did so far
     *      and in all, summed over the shards; a @c cancel_k answer stops the round at the next
     *      barrier, still runs its closing health check, and reports @c cancelled_k.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The index has no shards, or @ref status keeps it.
     *  - @c config_mismatch_k The @p executor drives no stream on some shard's device, or
     *    @ref status keeps it.
     *  - @c contended_k A call, batch, load or save in flight, another plan holding the index, or
     *    another call holding the @p executor.
     *  - @c unsupported_k, @c unsupported_layout_k or @c overflow_k The index keeps it, as
     *    @ref status says.
     */
    template <typename progress_type_ = dummy_progress_t>
    expected<refine_report_t> refine(refine_config_t config, executor_t& executor,
                                     progress_type_&& on_visited = {}) noexcept {
        auto [plan, status] = plan_refine(config, executor);
        if (failed(status)) return {{}, status};
        status_t const ran = plan.run(executor, {}, on_visited);
        auto const [result, finish_status] = plan.finish(executor, {});
        return {result, failed(finish_status) ? finish_status : ran};
    }

    /**
     *  @brief Measures how much of every shard a search can reach, shard by shard on its own
     *      device: reachable nodes summed, depth the deepest shard's. Read-only.
     *  @param[in,out] executor The streams and their scratch, one per shard.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The index has no shards, or @ref status keeps it.
     *  - @c config_mismatch_k The @p executor drives no stream on some shard's device, or
     *    @ref status keeps it.
     *  - @c contended_k Another call holds the @p executor, or a destructive window overlapped
     *    the read twice.
     *  - @c cancelled_k or @c unsupported_layout_k The index keeps it, as @ref status says.
     */
    expected<reachability_t> health(executor_t& executor) const noexcept {
        return bracketed_([&]() noexcept -> expected<reachability_t> {
            std::size_t const shards = shards_.size();
            if (!shards) return {{}, status_code_t::uninitialized_k};
            if (!fanout_t::pairs_with(shards_, executor)) return {{}, status_code_t::config_mismatch_k};
            if (status_t const kept = status(); failed(kept)) return {{}, kept};
            auto [claim, claim_status] = executor.claim();
            if (failed(claim_status)) return {{}, claim_status};

            growing_buffer<traversal_context_t*, forkunion_allocator_t> traversals {shards_.allocator()};
            if (status_t const ready = fanout_t::pair_persistent(shards_, traversals, executor); failed(ready))
                return {{}, ready};

            reachability_t result;
            for (std::size_t shard = 0; shard != traversals.size(); ++shard) {
                auto const [shard_health, status] = shards_[shard].index->health(*traversals[shard]);
                if (failed(status)) {
                    // The contexts serve the next call, so whatever this one opened finishes first.
                    for (traversal_context_t* traversal : traversals) [[maybe_unused]]
                        status_t const drained = traversal->wait();
                    return {{}, status};
                }
                result += shard_health;
            }
            return {result, status_code_t::success_k};
        });
    }

#pragma endregion Refinement

#pragma region Search

    /**
     *  @brief Scatters one query over every shard and gathers the rankings into one, ascending by
     *      distance - the end-to-end multi-shard lookup.
     *
     *  Takes the executor rather than one context: a context is pinned to the device its stream was
     *  opened on, so no single one can walk every shard. The batched search over one row, so every
     *  shard walks at once and the rankings merge as they finish. A failing shard keeps whatever
     *  the others already merged, so the reported count and the ranking always agree.
     *
     *  @param[in] query The query, in the shards' stored scalar type.
     *  @param[out] keys Keys of the merged ranking; the shorter of it and @p distances is the
     *      capacity. Resolved through the shards' key columns, so colliding ID spaces still merge
     *      into one ranking.
     *  @param[out] distances Distances of the same ranking, parallel to @p keys.
     *  @param[in] config The per-shard search configuration, applied uniformly.
     *  @param[in,out] executor The streams and their scratch, paired positionally with the shards.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The index has no shards.
     *  - @c config_mismatch_k The @p executor drives no stream on some shard's device, or the
     *    query is not as wide as the index.
     *  - @c unsupported_layout_k The @p query is not contiguous.
     *  - @c contended_k Another call holds the @p executor, or a destructive window overlapped
     *    the read twice.
     */
    expected<search_result_t> search(vector_view_t query, std::span<key_t> keys, std::span<distance_t> distances,
                                     search_config_t config, row_executor_t& executor) noexcept {
        return bracketed_([&]() noexcept -> expected<search_result_t> {
            if (shards_.empty()) return {{}, status_code_t::uninitialized_k};
            if (!fanout_t::pairs_with(shards_, executor)) return {{}, status_code_t::config_mismatch_k};
            if (query.size() != dimensions()) return {{}, status_code_t::config_mismatch_k};
            if (!query.is_contiguous()) return {{}, status_code_t::unsupported_layout_k};
            if (config.traversal != traversal_t::walk_k && config.traversal != traversal_t::scan_k)
                return {{}, status_code_t::unsupported_k};
            std::size_t const width = min_of(keys.size(), distances.size());
            if (!width) return {{}, status_code_t::success_k};
            if (config.traversal == traversal_t::scan_k && !std::in_range<u32_t>(width))
                return {{}, status_code_t::overflow_k};
            config.expansion_factor = static_cast<typename index_t::candidates_count_t>(
                shards_[0].index->non_zero_expansion_factor(config));
            fanout_t fanout {shards_, executor};
            if (status_t const begun = fanout.begin(); failed(begun)) return {{}, begun};
            std::size_t count = 0;
            auto [found, search_status] = fanout.search_shards(
                vectors_view_t {query.data(), 1u, query.size()}, config,
                nk::matrix_span<key_t> {keys.data(), 1u, width},
                nk::matrix_span<distance_t> {distances.data(), 1u, width}, std::span<std::size_t> {&count, 1u});
            found.count = count;
            return {found, search_status};
        });
    }

    /**
     *  @brief Scatters a whole matrix of queries over every shard and gathers the rankings into one
     *      per query.
     *
     *  The queries cross @c window_rows_k at a time, every shard walks each window, its matches are
     *  copied into its own columns of one host staging, and the copied columns merge query by query
     *  through the key columns.
     *
     *  @param[in] queries The batch, one query per row, in any scalar NumKong casts.
     *  @param[out] matches Merged rankings, one query per row, as many matches as its width: the
     *      keys, their distances in any score type, and per-query merged hit counts.
     *  @param[in] config The per-shard search configuration, applied uniformly.
     *  @param[in,out] executor The contexts and streams, paired positionally with the shards.
     *  @param[in] traversals Nothing: every shard walks on the executor's own contexts.
     *  @param[in] hints Refused unless empty, until device walks seed from keys.
     *  @return The merged hits summed over queries, and the telemetry summed over shards.
     *
     *  A refused shard stops the fan-out but keeps every shard and window already merged, so the
     *  rankings and the counts always agree.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The index has no shards.
     *  - @c config_mismatch_k The @p executor drives no stream on some shard's device, @p matches
     *    or the non-empty @p hints hold other than one row per query, the widths of @p matches
     *    disagree, or the queries are not as wide as the index.
     *  - @c unsupported_layout_k A row of @p matches is not contiguous, or query rows sit closer
     *    than one packed row apart.
     *  - @c unsupported_k The @p hints are not empty.
     *  - @c contended_k Another call holds the @p executor, or a destructive window overlapped the
     *    read twice.
     */
    template <typename score_type_>
    expected<search_result_t> search(rows_view_t queries, ranked_matches_span<key_t, score_type_> matches,
                                     search_config_t config, executor_t& executor,
                                     [[maybe_unused]] traversals_t traversals,
                                     ranked_hints_view<key_t> hints = {}) noexcept {
        return bracketed_([&]() noexcept -> expected<search_result_t> {
            std::size_t const queries_count = queries.rows;
            if (shards_.empty()) return {{}, status_code_t::uninitialized_k};
            if (!fanout_t::pairs_with(shards_, executor)) return {{}, status_code_t::config_mismatch_k};
            if (matches.counts.size() != queries_count || matches.keys.extent(0) != queries_count ||
                matches.scores.extent(0) != queries_count || matches.scores.extent(1) != matches.keys.extent(1) ||
                (!hints.counts.empty() &&
                 (hints.counts.size() != queries_count || hints.keys.extent(0) != queries_count)) ||
                queries.columns != dimensions())
                return {{}, status_code_t::config_mismatch_k};
            if (matches.keys.stride_bytes(1) != sizeof(key_t) ||
                matches.scores.stride_bytes(1) != sizeof(score_type_) ||
                (queries.stride && queries.stride < packed_bytes(queries.dtype, queries.columns)))
                return {{}, status_code_t::unsupported_layout_k};
            if ((config.traversal != traversal_t::walk_k && config.traversal != traversal_t::scan_k) ||
                !hints.counts.empty())
                return {{}, status_code_t::unsupported_k};
            if (!queries_count) return {{}, status_code_t::success_k};
            if (config.traversal == traversal_t::scan_k && !std::in_range<u32_t>(matches.keys.extent(1)))
                return {{}, status_code_t::overflow_k};
            fanout_t fanout {shards_, executor};
            if (status_t const begun = fanout.begin(); failed(begun)) return {{}, begun};
            auto search_window = [&](std::size_t first, std::size_t taking) noexcept {
                nk::range_t const rows = nk::range(first, first + taking);
                return fanout.search_shards(queries.slice(first, taking), config, matches.keys[rows, nk::slice],
                                            matches.scores[rows, nk::slice], matches.counts.subspan(first, taking));
            };
            return for_each_window<search_result_t>(queries_count, window_rows_k, search_window);
        });
    }

    /**
     *  @brief The batched @c search ranked by a lightning indexer: every shard walks the queries
     *      under the same @p indexer, passed to it as is, so whichever shard scored them, the
     *      merged distances are: <tt>1 − Σₕ wₕ · ReLU(qₕ · k)</tt>.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The index has no shards.
     *  - @c config_mismatch_k As the batch @c search refuses, or the index scores by another metric
     *    than dot, or the heads or weights disagree with the queries.
     *  - @c unsupported_layout_k A row of @p matches is not contiguous, or query rows sit closer
     *    than one packed row apart.
     *  - @c unsupported_k A scan is asked.
     *  - @c contended_k Another call holds the @p executor, or a destructive window overlapped
     *    the read twice.
     */
    expected<search_result_t> search(rows_view_t queries, indexer_heads<scalar_t> const& indexer,
                                     ranked_matches_span<key_t, distance_t> matches, search_config_t config,
                                     executor_t& executor, [[maybe_unused]] traversals_t traversals) noexcept
        requires a_floating_scalar<scalar_t>
    {
        return bracketed_([&]() noexcept -> expected<search_result_t> {
            std::size_t const queries_count = queries.rows, heads_count = indexer.weights.extent(1);
            if (shards_.empty()) return {{}, status_code_t::uninitialized_k};
            if (!fanout_t::pairs_with(shards_, executor)) return {{}, status_code_t::config_mismatch_k};
            if (kernel() != nk_kernel_dot_k || matches.counts.size() != queries_count ||
                matches.keys.extent(0) != queries_count || matches.scores.extent(0) != queries_count ||
                matches.scores.extent(1) != matches.keys.extent(1) || indexer.weights.extent(0) != queries_count ||
                indexer.heads.extent(0) != queries_count * heads_count || indexer.heads.extent(1) != dimensions() ||
                queries.columns != dimensions())
                return {{}, status_code_t::config_mismatch_k};
            if (matches.keys.stride_bytes(1) != sizeof(key_t) || matches.scores.stride_bytes(1) != sizeof(distance_t) ||
                (queries.stride && queries.stride < packed_bytes(queries.dtype, queries.columns)))
                return {{}, status_code_t::unsupported_layout_k};
            if (config.traversal != traversal_t::walk_k) return {{}, status_code_t::unsupported_k};
            if (!queries_count) return {{}, status_code_t::success_k};
            fanout_t fanout {shards_, executor};
            if (status_t const begun = fanout.begin(); failed(begun)) return {{}, begun};
            auto search_window = [&](std::size_t first, std::size_t taking) noexcept {
                nk::range_t const rows = nk::range(first, first + taking);
                indexer_heads<scalar_t> const window_heads {
                    indexer.heads[nk::range(first * heads_count, (first + taking) * heads_count), nk::slice],
                    indexer.weights[rows, nk::slice]};
                return fanout.search_shards(queries.slice(first, taking), config, matches.keys[rows, nk::slice],
                                            matches.scores[rows, nk::slice], matches.counts.subspan(first, taking),
                                            window_heads);
            };
            return for_each_window<search_result_t>(queries_count, window_rows_k, search_window);
        });
    }

    /**
     *  @brief Refuses a filtered search of every query row once its arguments pass, since a host
     *      predicate cannot run inside a device walk; the batch form.
     *
     *  @par Statuses:
     *  - @c uninitialized_k As the batch @c search refuses.
     *  - @c config_mismatch_k As the batch @c search refuses.
     *  - @c unsupported_layout_k As the batch @c search refuses.
     *  - @c unsupported_k Every call the checks above pass.
     */
    template <typename score_type_, typename predicate_type_>
    expected<search_result_t> search_if(rows_view_t queries, ranked_matches_span<key_t, score_type_> matches,
                                        [[maybe_unused]] search_config_t config,
                                        [[maybe_unused]] predicate_type_&& predicate, executor_t& executor,
                                        [[maybe_unused]] traversals_t traversals,
                                        ranked_hints_view<key_t> hints = {}) noexcept {
        std::size_t const queries_count = queries.rows;
        if (shards_.empty()) return {{}, status_code_t::uninitialized_k};
        if (!fanout_t::pairs_with(shards_, executor)) return {{}, status_code_t::config_mismatch_k};
        if (matches.counts.size() != queries_count || matches.keys.extent(0) != queries_count ||
            matches.scores.extent(0) != queries_count || matches.scores.extent(1) != matches.keys.extent(1) ||
            (!hints.counts.empty() &&
             (hints.counts.size() != queries_count || hints.keys.extent(0) != queries_count)) ||
            queries.columns != dimensions())
            return {{}, status_code_t::config_mismatch_k};
        if (matches.keys.stride_bytes(1) != sizeof(key_t) || matches.scores.stride_bytes(1) != sizeof(score_type_) ||
            (queries.stride && queries.stride < packed_bytes(queries.dtype, queries.columns)))
            return {{}, status_code_t::unsupported_layout_k};
        return {{}, status_code_t::unsupported_k};
    }

    /**
     *  @brief Graph products of a whole matrix of left-hand rows against every shard: each row
     *      keeps the pairs its walks scored, keys resolved and dots at their native width.
     *
     *  @param[in] left The left-hand rows, one walk per row, in any scalar NumKong casts.
     *  @param[out] products The tape the kept pairs land on, one run per left-hand row from its
     *      offset, each up to the tape's stride of pairs: each pair's key and its dot in any
     *      product type; unified memory, which the host writes.
     *  @param[out] scored The pairs scored per row across every shard, above the stride when
     *      truncated.
     *  @param[in] config The per-shard walk configuration, applied uniformly.
     *  @param[in,out] executor The contexts and streams, paired positionally with the shards.
     *  @param[in] traversals Nothing: every shard walks on the executor's own contexts.
     *
     *  Each window's rows stage their runs at their strides, and the offsets publish once every
     *  window is merged. A full row keeps whichever pairs came first. The rows cross
     *  @c window_rows_k at a time, and a refused shard stops the fan-out and leaves the tape
     *  unpublished; the first refusal is what the merged result reports.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The index has no shards.
     *  - @c config_mismatch_k The index scores by another metric than dot, the @p executor drives
     *    no stream on some shard's device, @p scored or the tape disagree with the rows, or the
     *    rows are not as wide as the index.
     *  - @c unsupported_layout_k Rows sit closer than one packed row apart.
     *  - @c unsupported_k A scan is asked.
     *  - @c contended_k Another call holds the @p executor, or a destructive window overlapped
     *    the read twice.
     */
    template <typename product_type_>
    expected<search_result_t> multiply(rows_view_t left, products_tape<key_t, product_type_> products,
                                       std::span<std::size_t> scored, search_config_t config, executor_t& executor,
                                       [[maybe_unused]] traversals_t traversals) noexcept {
        return bracketed_([&]() noexcept -> expected<search_result_t> {
            std::size_t const rows_count = left.rows, wanted = products.stride;
            std::size_t const shards = shards_.size();
            if (shards_.empty()) return {{}, status_code_t::uninitialized_k};
            if (!fanout_t::pairs_with(shards_, executor)) return {{}, status_code_t::config_mismatch_k};
            if (kernel() != nk_kernel_dot_k || failed(products.refusal(rows_count, scored)) ||
                left.columns != dimensions())
                return {{}, status_code_t::config_mismatch_k};
            if (left.stride && left.stride < packed_bytes(left.dtype, left.columns))
                return {{}, status_code_t::unsupported_layout_k};
            if (config.traversal != traversal_t::walk_k) return {{}, status_code_t::unsupported_k};
            if (!rows_count) return {{}, status_code_t::success_k};

            // Every shard copies into its own columns of one host staging, as tall as a window and
            // reused by every one.
            std::size_t const staged_rows = min_of(rows_count, window_rows_k);
            std::size_t const staged_entries = staged_rows * shards * wanted;
            growing_buffer<node_id_t, forkunion_allocator_t> ids_staging {shards_.allocator()};
            growing_buffer<dot_result_t, forkunion_allocator_t> products_outputs {shards_.allocator()};
            growing_buffer<u32_t, forkunion_allocator_t> counts_staging {shards_.allocator()};
            if (failed(ids_staging.resize_uninitialized(staged_entries)) ||
                failed(products_outputs.resize_uninitialized(staged_entries)) ||
                failed(counts_staging.resize_uninitialized(shards * staged_rows)))
                return {{}, status_code_t::out_of_memory_k};
            fanout_t fanout {shards_, executor};
            if (status_t const begun = fanout.begin(); failed(begun)) return {{}, begun};

            auto shard_columns = [&](std::size_t shard) noexcept {
                return nk::range(shard * wanted, (shard + 1) * wanted);
            };
            auto multiply_window = [&](std::size_t first, std::size_t taking) noexcept {
                // Shards add to these as they finish, on the host.
                for (std::size_t& count : scored.subspan(first, taking)) count = 0;
                rows_view_t const window_left = left.slice(first, taking);
                nk::matrix_span<node_id_t> const ids_wide {ids_staging.data(), taking, shards * wanted};
                nk::matrix_span<dot_result_t> const products_wide {products_outputs.data(), taking, shards * wanted};
                auto shard_ids = [&](std::size_t shard) noexcept {
                    return ids_wide[nk::all, shard_columns(shard), nk::slice];
                };
                auto shard_products = [&](std::size_t shard) noexcept {
                    return products_wide[nk::all, shard_columns(shard), nk::slice];
                };
                auto shard_counts = [&](std::size_t shard) noexcept {
                    return to_writable_span(counts_staging).subspan(shard * taking, taking);
                };
                auto multiply_shard = [&](std::size_t shard, traversal_context_t& traversal,
                                          std::size_t visible) noexcept {
                    return shards_[shard]
                        .index
                        ->submit_multiply_(window_left, shard_ids(shard), shard_products(shard), shard_counts(shard),
                                           config, traversal, visible)
                        .status;
                };
                // Shards append as they finish until a row's stride fills, so a full row keeps
                // whichever pairs came first.
                auto merge_shard = [&](std::size_t shard, traversal_context_t const&) noexcept {
                    nk::matrix_span<node_id_t> const ids = shard_ids(shard);
                    nk::matrix_span<dot_result_t> const dots = shard_products(shard);
                    std::span<u32_t> const scored_counts = shard_counts(shard);
                    typename index_t::keyed_t const& shard_keys = shards_[shard].index->keys();
                    for (std::size_t row = 0; row != taking; ++row) {
                        std::size_t const kept = min_of(scored[first + row], wanted);
                        std::size_t const staged = products.staging_of(first + row);
                        std::size_t const shard_scored = scored_counts[row];
                        for (std::size_t pair = 0; pair != min_of(shard_scored, wanted - kept); ++pair) {
                            products.keys[staged + kept + pair] = shard_keys[ids[row, pair]];
                            products.scores[staged + kept + pair] = dots[row, pair];
                        }
                        scored[first + row] += shard_scored;
                    }
                };
                return fanout.for_each_shard(multiply_shard, merge_shard, scored.subspan(first, taking));
            };
            auto const [multiplied, multiplied_status] = for_each_window<search_result_t>(rows_count, window_rows_k,
                                                                                          multiply_window);
            if (succeeded(multiplied_status)) products.publish_runs(scored);
            return {multiplied, multiplied_status};
        });
    }

    /**
     *  @brief Refuses filtered graph products of every left-hand row once their arguments pass,
     *      since a host predicate cannot run inside a device walk; the batch form.
     *
     *  @par Statuses:
     *  - @c uninitialized_k As @c multiply refuses.
     *  - @c config_mismatch_k As @c multiply refuses.
     *  - @c unsupported_layout_k As @c multiply refuses.
     *  - @c unsupported_k Every call the checks above pass.
     */
    template <typename product_type_, typename predicate_type_>
    expected<search_result_t> multiply_if(rows_view_t left, products_tape<key_t, product_type_> products,
                                          std::span<std::size_t> scored, [[maybe_unused]] search_config_t config,
                                          [[maybe_unused]] predicate_type_&& predicate, executor_t& executor,
                                          [[maybe_unused]] traversals_t traversals) noexcept {
        if (shards_.empty()) return {{}, status_code_t::uninitialized_k};
        if (!fanout_t::pairs_with(shards_, executor)) return {{}, status_code_t::config_mismatch_k};
        if (kernel() != nk_kernel_dot_k || failed(products.refusal(left.rows, scored)) || left.columns != dimensions())
            return {{}, status_code_t::config_mismatch_k};
        if (left.stride && left.stride < packed_bytes(left.dtype, left.columns))
            return {{}, status_code_t::unsupported_layout_k};
        return {{}, status_code_t::unsupported_k};
    }

    /**
     *  @brief Late-interaction scores of query groups against every shard: each query row takes its
     *      best dot among all of a key's tokens, and those maxima sum to that key's score.
     *
     *  @param[in] queries The token rows of every query, back to back.
     *  @param[in] query_offsets Where each query's rows start, one more than the queries, the
     *      first zero and the last the row count; every query holds as many rows as the first.
     *  @param[out] matches The tape each query's kept keys land on in rank order, their summed
     *      maxima largest first, from its offset, up to @c config.wanted of them and every scored
     *      one for zero, at most the tape's stride; unified memory, which the host writes.
     *  @param[out] scored Keys scored per query, before @c config.wanted cut any.
     *  @param[in] config The per-shard walk configuration, applied uniformly, each row ranking as
     *      many tokens as its expansion factor; and the keys kept per query.
     *  @param[in,out] executor The contexts and streams, paired positionally with the shards.
     *  @param[in] traversals Nothing: every shard walks on the executor's own contexts.
     *  @param[in] hints Refused unless empty, until device walks seed from keys.
     *
     *  Each window's queries stage their runs at their strides, and the offsets publish once every
     *  window is reduced. The walks only nominate keys: every token of a key any row ranked is then
     *  rescored, so a score is exact, though a key no row ranked goes missing. Whole queries cross
     *  @c window_rows_k rows at a time, or one query when it outgrows that, and a refused window
     *  leaves the tape unpublished.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The index has no shards.
     *  - @c config_mismatch_k The index scores by another metric than dot, the @p executor drives
     *    no stream on some shard's device, the offsets disagree with the queries or the rows,
     *    @p scored, the tape or the non-empty @p hints disagree with the queries, or the rows are
     *    not as wide as the index.
     *  - @c unsupported_layout_k Rows sit closer than one packed row apart.
     *  - @c unsupported_k A scan is asked, @p hints are not empty, or the queries hold unequal
     *    rows.
     *  - @c shape_mismatch_k A query holds no rows.
     *  - @c overflow_k A window's ranked tokens, or a shard's nominated ones, pass 32 bits.
     *  - @c out_of_memory_k The host scratch or a shard's staging cannot grow.
     *  - @c contended_k Another call holds the @p executor, or a destructive window overlapped
     *    the read twice.
     */
    template <typename score_type_>
    expected<search_result_t> maxsim(rows_view_t queries, std::span<std::size_t const> query_offsets,
                                     products_tape<key_t, score_type_> matches, std::span<std::size_t> scored,
                                     maxsim_config_t config, executor_t& executor,
                                     [[maybe_unused]] traversals_t traversals,
                                     ranked_hints_view<key_t> hints = {}) noexcept {
        return bracketed_([&]() noexcept -> expected<search_result_t> {
            std::size_t const rows_count = queries.rows, groups_count = scored.size();
            if (shards_.empty()) return {{}, status_code_t::uninitialized_k};
            if (!fanout_t::pairs_with(shards_, executor)) return {{}, status_code_t::config_mismatch_k};
            if (kernel() != nk_kernel_dot_k || query_offsets.size() != groups_count + 1 || query_offsets.front() != 0 ||
                query_offsets.back() != rows_count || failed(matches.refusal(groups_count, scored)) ||
                (!hints.counts.empty() &&
                 (hints.counts.size() != groups_count || hints.keys.extent(0) != groups_count)) ||
                queries.columns != dimensions())
                return {{}, status_code_t::config_mismatch_k};
            if (queries.stride && queries.stride < packed_bytes(queries.dtype, queries.columns))
                return {{}, status_code_t::unsupported_layout_k};
            if (config.search.traversal != traversal_t::walk_k || !hints.counts.empty())
                return {{}, status_code_t::unsupported_k};
            std::size_t const rows_per_query = groups_count ? query_offsets[1] : 0;
            for (std::size_t group = 0; group != groups_count; ++group)
                if (query_offsets[group + 1] - query_offsets[group] != rows_per_query)
                    return {{}, status_code_t::unsupported_k};
            if (groups_count && !rows_per_query) return {{}, status_code_t::shape_mismatch_k};
            if (!groups_count) return {{}, status_code_t::success_k};
            std::size_t const stride = matches.stride;
            std::size_t const kept = config.wanted ? min_of(config.wanted, stride) : stride;

            // Every token row keeps all of its ranked candidates, its keys resolved and merged
            // across the shards; a window holds whole queries, so none splits across two.
            search_config_t const rows_config = config.search;
            std::size_t const width = shards_[0].index->non_zero_expansion_factor(rows_config);
            std::size_t const window_rows = max_of<std::size_t>(window_rows_k / rows_per_query, 1) * rows_per_query;
            std::size_t const staged_rows = min_of(rows_count, window_rows);
            // The nominees of a window are grouped and listed by 32-bit positions.
            if (wraps_on_multiply(staged_rows, width) || !std::in_range<u32_t>(staged_rows * width))
                return {{}, status_code_t::overflow_k};
            fanout_t fanout {shards_, executor};
            if (status_t const begun = fanout.begin(); failed(begun)) return {{}, begun};
            scratch_allocator_t const scratch {executor.host_arena};
            growing_buffer<key_t, scratch_allocator_t> row_keys {scratch};
            growing_buffer<distance_t, scratch_allocator_t> row_distances {scratch};
            growing_buffer<std::size_t, scratch_allocator_t> row_counts {scratch};
            maxsim_scratch_t nominated {scratch};
            if (failed(row_keys.resize_uninitialized(staged_rows * width)) ||
                failed(row_distances.resize_uninitialized(staged_rows * width)) ||
                failed(row_counts.resize_uninitialized(staged_rows)))
                return {{}, status_code_t::out_of_memory_k};
            // Larger totals first, ties by key bytes, as on the CPU.
            auto better = [&](maxsim_ranked<total_t> const& first, maxsim_ranked<total_t> const& second) noexcept {
                if (first.total != second.total) return first.total > second.total;
                return std::memcmp(&nominated.nominees[first.candidate].key, &nominated.nominees[second.candidate].key,
                                   sizeof(key_t)) < 0;
            };
            auto maxsim_window = [&](std::size_t first, std::size_t taking) noexcept -> expected<search_result_t> {
                nk::matrix_span<key_t> const ranked_keys {row_keys.data(), taking, width};
                nk::matrix_span<distance_t> const ranked_distances {row_distances.data(), taking, width};
                std::span<std::size_t> const ranked_counts = to_writable_span(row_counts).first(taking);
                rows_view_t const window = queries.slice(first, taking);
                auto [ranked, status] = fanout.search_shards(window, rows_config, ranked_keys, ranked_distances,
                                                             ranked_counts);
                if (succeeded(status)) status = nominate_(ranked_keys, ranked_counts, rows_per_query, nominated);
                if (succeeded(status)) status = rescore_(fanout, window, rows_per_query, nominated);
                if (failed(status)) return {ranked, status};

                ranked.count = 0;
                std::size_t const first_group = first / rows_per_query;
                for (std::size_t group = 0, begin = 0; group != nominated.group_ends.size(); ++group) {
                    std::size_t const end = nominated.group_ends[group];
                    std::span<maxsim_ranked<total_t>> const best =
                        to_writable_span(nominated.ranked).subspan(begin, end - begin);
                    std::size_t const written = min_of(kept, best.size());
                    partial_sort(best, written, better);
                    std::size_t const first_match = matches.staging_of(first_group + group);
                    for (std::size_t rank = 0; rank != written; ++rank) {
                        matches.keys[first_match + rank] = nominated.nominees[best[rank].candidate].key;
                        matches.scores[first_match + rank] = static_cast<score_type_>(best[rank].total);
                    }
                    scored[first_group + group] = best.size();
                    ranked.count += written;
                    begin = end;
                }
                return {ranked, status};
            };
            auto const [reduced, reduced_status] = for_each_window<search_result_t>(rows_count, window_rows,
                                                                                    maxsim_window);
            if (succeeded(reduced_status)) matches.publish_runs(scored, config.wanted);
            return {reduced, reduced_status};
        });
    }

    /**
     *  @brief Refuses filtered late-interaction scores of every query once their arguments pass,
     *      since a host predicate cannot run inside a device walk; the batch form.
     *
     *  @par Statuses:
     *  - @c uninitialized_k As @c maxsim refuses.
     *  - @c config_mismatch_k As @c maxsim refuses.
     *  - @c unsupported_layout_k As @c maxsim refuses.
     *  - @c unsupported_k Every call the checks above pass.
     */
    template <typename score_type_, typename predicate_type_>
    expected<search_result_t> maxsim_if(rows_view_t queries, std::span<std::size_t const> query_offsets,
                                        products_tape<key_t, score_type_> matches, std::span<std::size_t> scored,
                                        [[maybe_unused]] maxsim_config_t config,
                                        [[maybe_unused]] predicate_type_&& predicate, executor_t& executor,
                                        [[maybe_unused]] traversals_t traversals,
                                        ranked_hints_view<key_t> hints = {}) noexcept {
        std::size_t const rows_count = queries.rows, groups_count = scored.size();
        if (shards_.empty()) return {{}, status_code_t::uninitialized_k};
        if (!fanout_t::pairs_with(shards_, executor)) return {{}, status_code_t::config_mismatch_k};
        if (kernel() != nk_kernel_dot_k || query_offsets.size() != groups_count + 1 || query_offsets.front() != 0 ||
            query_offsets.back() != rows_count || failed(matches.refusal(groups_count, scored)) ||
            (!hints.counts.empty() && (hints.counts.size() != groups_count || hints.keys.extent(0) != groups_count)) ||
            queries.columns != dimensions())
            return {{}, status_code_t::config_mismatch_k};
        if (queries.stride && queries.stride < packed_bytes(queries.dtype, queries.columns))
            return {{}, status_code_t::unsupported_layout_k};
        return {{}, status_code_t::unsupported_k};
    }

#pragma endregion Search

#pragma region Checkpoints

    /** What a device checkpoint does beyond the shared plans: it holds the executor's streams for
     *  the plan's whole life, every shard opens its own plan, the keys live in the host columns
     *  alone, and a save closes the claim words, since device storage cannot be
     *  settlement-probed. */
    struct checkpoint_residency_t {

        /** The index a load closes; a save names it too. */
        vram_apple_indexes* owner = nullptr;

        /** Records that a load from a path copies the parts through host memory, as this vendor
         *  reads no file itself. */
        status_t open_sources(std::span<mapped_file_t>) noexcept {
            owner->loaded_through_ = vram_load_path_t::host_copy_k;
            return status_code_t::success_k;
        }

        /** The executor's hold, kept for the plan's whole life, one caller at a time. */
        typename executor_t::claim_t streams;

        /**
         *  Closes every shard of the loading index under its unique side.
         *
         *  @par Statuses:
         *  - @c contended_k A call in flight, a claim outstanding, or a plan holding the index
         *    closed.
         */
        status_t close(shards_t&) noexcept { return owner->close_gated_(); }

        /**
         *  @brief Part @p part goes to a placed shard; this residency builds none past them.
         *
         *  @par Statuses:
         *  - @c overflow_k The @p part names no placed shard.
         */
        static status_t open_shard_for_part(shards_t& shards, std::size_t part) noexcept {
            return shards.retired_shards() + part < shards.size() ? status_code_t::success_k
                                                                  : status_code_t::overflow_k;
        }

        /**
         *  Opens shard @p shard 's save into @p columns.
         *
         *  @par Statuses:
         *  - @c config_mismatch_k The @p synchronization is @c concurrent_k, or @p columns are too
         *    short for the shard's rows.
         */
        static expected<typename index_t::save_plan_t> open_shard_save(shards_t& shards, std::size_t shard,
                                                                       typename index_t::columns_t const& columns,
                                                                       synchronization_t synchronization) noexcept {
            return shards[shard].index->plan_save(columns, synchronization);
        }
        static expected<typename index_t::load_plan_t> open_shard_load(shards_t& shards, std::size_t shard,
                                                                       std::size_t rows) noexcept {
            return shards[shard].index->plan_load(rows);
        }
        static void end_save(shards_t& shards) noexcept { shards.reopen(); }
    };

    /** One save in flight across every shard: one shard plan each, the parts they write into, and
     *  the tail @c finish commits - the keys, the headers, and the manifest. */
    using save_plan_t = shard_save_plan<shards_t, checkpoint_residency_t>;

    /** One load in flight across every shard: the mapped parts, one shard plan each, and the flat
     *  tasks their rows arrive in - one per part's share of one batch. */
    using load_plan_t = shard_load_plan<shards_t, checkpoint_residency_t>;

    /** Bytes a buffer @ref save under @p config writes: a lone live shard's monolith, or the
     *  manifest and every live shard's part it lists; zero for an invalid config or an unplaced
     *  index. The row counts are read now, so a buffer sized here fits a save no row enters
     *  before. A plan holding the index sealed answers @c contended_k. */
    expected<std::size_t> storage_requirements(save_config_t const& config) const noexcept {
        return shard_storage_requirements(shards_, config);
    }

    /**
     *  @brief Opens a save under @p path: a lone live shard's monolith at the path itself, or one
     *      monolith per live shard beside the manifest the path names.
     *
     *  Every part is framed, sized and mapped here, and every header is written in @c finish, so a
     *  failed or cancelled save reads as absent.
     *
     *  @param[in] path The monolith's path, or the manifest's - its parts go beside it as
     *      @c -00001-of-0000S.safegraphs after the stem.
     *  @param[in] config The alignment, certified contract and provenance; the device
     *      storage cannot be settlement-probed, so @c concurrent_k refuses.
     *  @param[in,out] executor The streams the exports ride, held until the plan dies.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p config asks for @c concurrent_k or does not validate, the
     *    @p executor drives no stream on some shard's device, a shard's columns cannot hold its
     *    rows, or @ref status keeps it.
     *  - @c uninitialized_k The index has no shards.
     *  - @c contended_k Another call holds the @p executor, or a call, batch, load or plan holds
     *    the index.
     *  - @c unknown_kind_k The stored scalar has no interchange dtype.
     *  - @c invalid_argument_k A part path does not parse.
     *  - @c overflow_k A device ends before a part does.
     *  - @c cancelled_k or @c unsupported_layout_k The index keeps it, as @ref status says.
     */
    expected<save_plan_t> plan_save(std::string_view path, save_config_t const& config, executor_t& executor) noexcept {
        auto [residency, status] = gate_save_(config, executor);
        if (failed(status)) return {{}, status};
        return save_plan_t::open(shards_, std::move(residency), path, config);
    }

    /**
     *  @brief Opens a save into @p buffer - the in-memory sibling of the path form: a lone live
     *      shard's monolith, or the manifest leading the buffer and the parts it lists. Size the
     *      bytes by @ref storage_requirements; fewer answer @c overflow_k.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p config asks for @c concurrent_k or does not validate, the
     *    @p executor drives no stream on some shard's device, a shard's columns cannot hold its
     *    rows, or @ref status keeps it.
     *  - @c uninitialized_k The index has no shards.
     *  - @c contended_k Another call holds the @p executor, or a call, batch, load or plan holds
     *    the index.
     *  - @c unknown_kind_k The stored scalar has no interchange dtype.
     *  - @c overflow_k The @p buffer is shorter than the checkpoint.
     *  - @c cancelled_k or @c unsupported_layout_k The index keeps it, as @ref status says.
     */
    expected<save_plan_t> plan_save(bytes_span_t buffer, save_config_t const& config, executor_t& executor) noexcept {
        auto [residency, status] = gate_save_(config, executor);
        if (failed(status)) return {{}, status};
        return save_plan_t::open(shards_, std::move(residency), buffer, config);
    }

    /**
     *  @brief Opens a load of the checkpoint at @p path: the content says monolith or manifest,
     *      and every part's header is vetted before a byte is written.
     *
     *  The reservation comes from @p config, and part @c p goes to live shard @c p, opened past
     *  the placed ones where the parts outnumber them. The index must be empty;
     *  the plan reports the rows it will load through @c rows().
     *
     *  @param[in] path A monolith, or the manifest whose parts sit beside it.
     *  @param[in] config The rows to reserve; zero fits the checkpoint.
     *  @param[in,out] executor The streams the imports ride, held until the plan dies.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The index has no shards.
     *  - @c config_mismatch_k The index holds entries, the @p executor drives no stream on some
     *    shard's device, the checkpoint's geometry, dtypes or metric differ from the shards', or
     *    @ref status keeps it.
     *  - @c contended_k Another call holds the @p executor, or a batch or load holds a shard's
     *    claims.
     *  - @c invalid_argument_k The checkpoint or a part path does not parse.
     *  - @c malformed_k The checkpoint lists no part, a part or its header does not parse, or its
     *    connectivity or dimensions are unusable.
     *  - @c unknown_kind_k A shard reserving for the checkpoint cannot finalize its kernel.
     *  - @c unsupported_k A shard reserving for the checkpoint finds its device lacking what the
     *    kernels need.
     *  - @c overflow_k The parts outnumber the shards, or a part passes a shard's bound or a key
     *    column.
     *  - @c cancelled_k or @c unsupported_layout_k The index keeps it, as @ref status says.
     */
    expected<load_plan_t> plan_load(std::string_view path, load_config_t const& config, executor_t& executor) noexcept {
        auto [residency, status] = gate_load_(executor);
        if (failed(status)) return {{}, status};
        return load_plan_t::open(shards_, std::move(residency), path, config);
    }

    /**
     *  @brief Opens a load of the checkpoint held in @p buffer: a lone monolith, or the manifest
     *      leading the buffer and the parts it lists.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The index has no shards.
     *  - @c config_mismatch_k The index holds entries, the @p executor drives no stream on some
     *    shard's device, the checkpoint's geometry, dtypes or metric differ from the shards', or
     *    @ref status keeps it.
     *  - @c contended_k Another call holds the @p executor, or a batch or load holds a shard's
     *    claims.
     *  - @c malformed_k The manifest lists no part, a part or its header does not parse, or its
     *    connectivity or dimensions are unusable.
     *  - @c unknown_kind_k A shard reserving for the checkpoint cannot finalize its kernel.
     *  - @c unsupported_k A shard reserving for the checkpoint finds its device lacking what the
     *    kernels need.
     *  - @c overflow_k The parts outnumber the shards, or a part passes a shard's bound or a key
     *    column.
     *  - @c cancelled_k or @c unsupported_layout_k The index keeps it, as @ref status says.
     */
    expected<load_plan_t> plan_load(bytes_view_t buffer, load_config_t const& config, executor_t& executor) noexcept {
        auto [residency, status] = gate_load_(executor);
        if (failed(status)) return {{}, status};
        return load_plan_t::open(shards_, std::move(residency), buffer, config);
    }

    /**
     *  @brief Serializes the index under @p path - the one-shot over @ref plan_save, its tasks
     *      walked from this one host thread.
     *
     *  @param[in] path The monolith's path, or the manifest's.
     *  @param[in] config The alignment, synchronization contract and provenance.
     *  @param[in,out] executor The streams the shard writes ride.
     *  @param[in] on_saved Fires per finished shard with its index; answering @c cancel_k stops
     *      the remaining shards and reports @c cancelled_k.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p config asks for @c concurrent_k or does not validate, the
     *    @p executor drives no stream on some shard's device, a shard's columns cannot hold its
     *    rows, a shard's tasks never copied all its rows, a header does not fit before its data,
     *    or @ref status keeps it.
     *  - @c uninitialized_k The index has no shards.
     *  - @c contended_k Another call holds the @p executor, or a call, batch, load or plan holds
     *    the index.
     *  - @c unknown_kind_k The stored scalar has no interchange dtype.
     *  - @c invalid_argument_k A part path or the manifest path does not parse.
     *  - @c overflow_k A device ends before a part does, a part is shorter than its header, or
     *    the manifest does not fit.
     *  - @c unsupported_layout_k The index keeps it, as @ref status says.
     */
    template <typename progress_type_ = dummy_progress_t>
    status_t save(std::string_view path, save_config_t const& config, executor_t& executor,
                  progress_type_&& on_saved = {}) noexcept {
        auto [plan, status] = plan_save(path, config, executor);
        if (failed(status)) return status;
        if (status_t const drained = drain_tasks_(plan); failed(drained)) return drained;
        return plan.finish(on_saved);
    }

    /**
     *  @brief Serializes the index into @p buffer.
     *
     *  The one-shot over the bytes form of @ref plan_save.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p config asks for @c concurrent_k or does not validate, the
     *    @p executor drives no stream on some shard's device, a shard's columns cannot hold its
     *    rows, a shard's tasks never copied all its rows, a header does not fit before its data,
     *    or @ref status keeps it.
     *  - @c uninitialized_k The index has no shards.
     *  - @c contended_k Another call holds the @p executor, or a call, batch, load or plan holds
     *    the index.
     *  - @c unknown_kind_k The stored scalar has no interchange dtype.
     *  - @c overflow_k The @p buffer is shorter than the checkpoint, a part is shorter than its
     *    header, or the manifest does not fit.
     *  - @c unsupported_layout_k The index keeps it, as @ref status says.
     */
    template <typename progress_type_ = dummy_progress_t>
    status_t save(bytes_span_t buffer, save_config_t const& config, executor_t& executor,
                  progress_type_&& on_saved = {}) noexcept {
        auto [plan, status] = plan_save(buffer, config, executor);
        if (failed(status)) return status;
        if (status_t const drained = drain_tasks_(plan); failed(drained)) return drained;
        return plan.finish(on_saved);
    }

    /**
     *  @brief Restores the checkpoint at @p path into the placed shards - the one-shot over
     *      @ref plan_load, its tasks walked from this one host thread.
     *
     *  The index must be empty, and a batch in flight refuses the load as @c contended_k, as the
     *  load refuses a batch. A cancelled or failed load clears it and reports why, so nothing is
     *  published and the next load starts clean.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The index has no shards.
     *  - @c config_mismatch_k The index holds entries, the @p executor drives no stream on some
     *    shard's device, the checkpoint's geometry, dtypes or metric differ from the shards', a
     *    task cannot write its rows, a shard's tasks never copied them, or @ref status keeps it.
     *  - @c contended_k Another call holds the @p executor, or a batch or load holds a shard's
     *    claims.
     *  - @c invalid_argument_k The checkpoint or a part path does not parse.
     *  - @c malformed_k The checkpoint lists no part, a part, its header or its key column does
     *    not parse, or its connectivity or dimensions are unusable.
     *  - @c unknown_kind_k A shard reserving for the checkpoint cannot finalize its kernel.
     *  - @c unsupported_k A shard reserving for the checkpoint finds its device lacking what the
     *    kernels need.
     *  - @c overflow_k The parts outnumber the shards, or a part passes a shard's bound or a key
     *    column.
     *  - @c unsupported_layout_k The index keeps it, as @ref status says.
     */
    template <typename progress_type_ = dummy_progress_t>
    status_t load(std::string_view path, load_config_t const& config, executor_t& executor,
                  progress_type_&& on_loaded = {}) noexcept {
        status_t settled = status_code_t::success_k;
        {
            auto [plan, status] = plan_load(path, config, executor);
            if (failed(status)) return status; // Nothing was claimed, so nothing needs undoing.
            settled = drain_tasks_(plan);
            if (succeeded(settled)) settled = plan.finish(on_loaded);
        }
        // Nothing is published by a failed or cancelled load: the shards go back to empty, once
        // the plan has died and released whatever it claimed.
        if (failed(settled)) [[maybe_unused]]
            status_t const cleared = clear();
        return settled;
    }

    /**
     *  @brief Restores the checkpoint held in @p buffer.
     *
     *  The one-shot over the bytes form of @ref plan_load.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The index has no shards.
     *  - @c config_mismatch_k The index holds entries, the @p executor drives no stream on some
     *    shard's device, the checkpoint's geometry, dtypes or metric differ from the shards', a
     *    task cannot write its rows, a shard's tasks never copied them, or @ref status keeps it.
     *  - @c contended_k Another call holds the @p executor, or a batch or load holds a shard's
     *    claims.
     *  - @c malformed_k The manifest lists no part, a part, its header or its key column does not
     *    parse, or its connectivity or dimensions are unusable.
     *  - @c unknown_kind_k A shard reserving for the checkpoint cannot finalize its kernel.
     *  - @c unsupported_k A shard reserving for the checkpoint finds its device lacking what the
     *    kernels need.
     *  - @c overflow_k The parts outnumber the shards, or a part passes a shard's bound or a key
     *    column.
     *  - @c unsupported_layout_k The index keeps it, as @ref status says.
     */
    template <typename progress_type_ = dummy_progress_t>
    status_t load(bytes_view_t buffer, load_config_t const& config, executor_t& executor,
                  progress_type_&& on_loaded = {}) noexcept {
        status_t settled = status_code_t::success_k;
        {
            auto [plan, status] = plan_load(buffer, config, executor);
            if (failed(status)) return status; // Nothing was claimed, so nothing needs undoing.
            settled = drain_tasks_(plan);
            if (succeeded(settled)) settled = plan.finish(on_loaded);
        }
        if (failed(settled)) [[maybe_unused]]
            status_t const cleared = clear();
        return settled;
    }

    /**
     *  The checkpoint's metadata without loading it - @ref safegraphs_read_metadata.
     *
     *  @par Statuses:
     *  - @c invalid_argument_k A path does not parse.
     *  - @c malformed_k The file is empty, or its manifest or header does not parse.
     */
    static expected<safegraphs_metadata_t> metadata(std::string_view path) noexcept {
        return safegraphs_read_metadata(path);
    }

    /**
     *  The metadata of one monolith held in memory.
     *
     *  @par Statuses:
     *  - @c malformed_k The manifest or the header does not parse.
     */
    static expected<safegraphs_metadata_t> metadata(bytes_view_t buffer) noexcept {
        return safegraphs_read_metadata(buffer);
    }

#pragma endregion Checkpoints

#pragma region Lookups

    /** Entries stored under @p key across every shard, exact: the epoch covers the windows and the
     *  commit sequence covers batches spanning shards, so a batch counts whole or not at all. */
    std::size_t count(key_t const& key) const noexcept { return shards_.count(key); }

    /** Whether at least one entry is stored under @p key, under the same reads as @ref count. */
    bool contains(key_t const& key) const noexcept { return shards_.contains(key); }

    /**
     *  @brief Copies up to @p wanted rows stored under @p key into @p vectors, in any scalar
     *      NumKong casts the stored one into, and reports the @b true total under that key.
     *
     *  A return above @p wanted means the copy truncated, so the caller resizes and asks again;
     *  zero means absent. Safe against concurrent insertions, which only ever add; each row is
     *  read in place from unified memory, so the @p executor rides in the signature unused.
     */
    std::size_t get(key_t const& key, rows_span_t vectors, std::size_t wanted,
                    [[maybe_unused]] executor_t& executor) const noexcept {
        return shards_.read_until_settled([&]() noexcept { return get_(key, vectors, wanted); });
    }

    /**
     *  @brief The batched @c count: the entries stored under every key of @p keys.
     *
     *  @param[in] keys The keys to count, repeats and absent ones included.
     *  @param[out] entries The entries under each key, parallel to @p keys; zero means absent.
     *  @param[in,out] executor The streams and their scratch, paired positionally with the shards.
     *
     *  The executor is unused, since every shard's key map lives on the host; it rides in the
     *  signature so a caller drives every residency alike.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p entries are not as many as the @p keys.
     */
    status_t count(std::span<key_t const> keys, std::span<std::size_t> entries,
                   [[maybe_unused]] executor_t& executor) const noexcept {
        if (entries.size() != keys.size()) return status_code_t::config_mismatch_k;
        for (std::size_t position = 0; position != keys.size(); ++position) entries[position] = count(keys[position]);
        return status_code_t::success_k;
    }

    /**
     *  The batched @c contains: one in @p entries where a key of @p keys holds any entry, zero
     *  where it holds none; the executor rides in the signature as in the batched @ref count.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p entries are not as many as the @p keys.
     */
    status_t contains(std::span<key_t const> keys, std::span<std::size_t> entries,
                      [[maybe_unused]] executor_t& executor) const noexcept {
        if (entries.size() != keys.size()) return status_code_t::config_mismatch_k;
        for (std::size_t position = 0; position != keys.size(); ++position)
            entries[position] = contains(keys[position]) ? 1 : 0;
        return status_code_t::success_k;
    }

    /**
     *  @brief The batched @c get: up to @p wanted rows of every key of @p keys, and every key's
     *      true total, read from unified memory and cast into the rows' scalar on the host.
     *
     *  @param[in] keys The keys to export, repeats and absent ones included.
     *  @param[out] vectors @b [keys·wanted,dimensions] in any scalar NumKong casts the stored one
     *      into, where row q · @p wanted + i is the i-th row of key q; refused with
     *      @c config_mismatch_k when the rows are another count or narrower than the index.
     *  @param[out] entries The true total under each key, parallel to @p keys; above @p wanted
     *      when its rows truncated, zero when absent.
     *  @param[in] wanted Rows kept per key.
     *  @param[in,out] executor The streams and their scratch, paired positionally with the shards.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p entries are not as many as the @p keys, or @p vectors hold
     *    other than @p keys · @p wanted rows or narrower ones.
     *  - @c contended_k A destructive window overlapped the read twice.
     */
    status_t get(std::span<key_t const> keys, rows_span_t vectors, std::span<std::size_t> entries, std::size_t wanted,
                 [[maybe_unused]] executor_t& executor) const noexcept {
        std::size_t const rows_count = keys.size() * wanted;
        if (entries.size() != keys.size() || vectors.rows != rows_count ||
            (rows_count && vectors.columns < dimensions()))
            return status_code_t::config_mismatch_k;
        return bracketed_([&]() noexcept -> status_t {
            for (std::size_t position = 0; position != keys.size(); ++position)
                entries[position] = shards_.read_committed(
                    [&]() noexcept { return get_(keys[position], vectors.slice(position * wanted, wanted), wanted); });
            return status_code_t::success_k;
        });
    }

#pragma endregion Lookups

  private:

    /**
     *  @brief One batched read over every shard: the executor's claim, one of its persistent
     *      contexts per shard over its device's stream, and one snapshot of the shards' visible
     *      rows, so every window reads the same rows.
     *
     *  Each context keeps the buffers its earlier calls grew, and each shard's outputs land in the
     *  fan-out's host staging, carved from the executor's host arena, once its context finished.
     */
    struct fanout_t {
        using contexts_t = growing_buffer<traversal_context_t, forkunion_allocator_t>;

        /** A fan-out of @p shards over @p executor, claimed by @c begin. */
        fanout_t(shards_t const& shards, executor_t& executor) noexcept
            : shards_(shards), executor_(executor),
              traversals_(arena_allocator<traversal_context_t*, forkunion_allocator_t> {executor.host_arena}),
              visible_(arena_allocator<node_id_t, forkunion_allocator_t> {executor.host_arena}),
              shard_ids_(arena_allocator<node_id_t, forkunion_allocator_t> {executor.host_arena}),
              shard_distances_(arena_allocator<distance_t, forkunion_allocator_t> {executor.host_arena}),
              frame_(arena_allocator<scored_node_t, forkunion_allocator_t> {executor.host_arena}) {}

        /** Whether @p executor drives a stream on every shard's device - shards sharing a device
         *  share its stream, and queue on it in order. */
        static bool pairs_with(shards_t const& shards, executor_t const& executor) noexcept {
            for (std::size_t shard = 0; shard != shards.size(); ++shard)
                if (util::stream_of(shards, executor, shard) == executor.size()) return false;
            return true;
        }

        /** Opens one traversal context per shard over its device's stream, so a fan-out never
         *  shares scratch; each grows its buffers at its first verb. */
        static status_t reserve_traversals(shards_t const& shards, contexts_t& traversals,
                                           executor_t& executor) noexcept {
            if (failed(traversals.reserve_exactly(shards.size()))) return status_code_t::out_of_memory_k;
            for (std::size_t shard = 0; shard != shards.size(); ++shard) {
                traversals.push_back_reserved(traversal_context_t {
                    metal_unified_allocator_t {executor.stream(util::stream_of(shards, executor, shard))}});
                if (!traversals.back()) return status_code_t::out_of_memory_k;
            }
            return status_code_t::success_k;
        }

        /**
         *  @brief Points @p traversals at the executor's persistent contexts, one per shard.
         *
         *  The k-th shard on a stream takes that stream's k-th context, so no two shards share one
         *  and a warm call opens none.
         *
         *  Safe only under the executor's claim, which keeps any other call from reserving, and so
         *  from moving, those persistent contexts.
         *
         *  @par Statuses:
         *  - @c config_mismatch_k The @p executor drives no stream on some shard's device.
         */
        template <typename allocator_type_>
        static status_t pair_persistent(shards_t const& shards,
                                        growing_buffer<traversal_context_t*, allocator_type_>& traversals,
                                        executor_t& executor) noexcept {
            // Counted once, so a shard generation opening meanwhile gets no context here.
            std::size_t const count = shards.size();
            std::size_t served[gpu_devices_capacity_k + 1] = {};
            for (std::size_t shard = 0; shard != count; ++shard) ++served[util::stream_of(shards, executor, shard)];
            if (served[executor.size()]) return status_code_t::config_mismatch_k;
            for (std::size_t stream = 0; stream != executor.size(); ++stream)
                if (served[stream])
                    if (status_t const grown = reserve_scratch(executor.stream(stream), 0, served[stream]);
                        failed(grown))
                        return grown;
            traversals.clear();
            if (failed(traversals.reserve_exactly(count))) return status_code_t::out_of_memory_k;
            std::size_t paired_before[gpu_devices_capacity_k] = {};
            for (std::size_t shard = 0; shard != count; ++shard) {
                std::size_t const stream = util::stream_of(shards, executor, shard);
                traversals.push_back_reserved(&executor.stream(stream).memory.contexts[paired_before[stream]++]);
            }
            return status_code_t::success_k;
        }

        /** Claims the executor, rewinds its host arena, pairs one of its persistent contexts per
         *  shard, and snapshots the shards' visible rows. */
        status_t begin() noexcept {
            // The executor serializes, never the index: a second caller with its own executor
            // searches concurrently.
            auto [claim, claim_status] = executor_.claim();
            if (failed(claim_status)) return claim_status;
            claim_ = std::move(claim);
            executor_.host_arena.clear();
            if (status_t const readied = pair_persistent(shards_, traversals_, executor_); failed(readied))
                return readied;
            if (failed(visible_.resize(traversals_.size()))) return status_code_t::out_of_memory_k;
            return shards_.snapshot(to_writable_span(visible_)).status;
        }

        /** Every shard's visible rows as @ref begin found them. */
        std::span<node_id_t const> visible() const noexcept { return to_span(visible_); }

        /** Submits @p submit under the snapshot on every shard before awaiting any, then sleeps on
         *  each shard's command buffer in submit order, never polling, handing each shard and its
         *  context to @p merge once it finished, so one merge overlaps the later shards' walks;
         *  sums the telemetry and the rows' @p counts, and a refused window keeps no match, as on
         *  the other vendors. Unified memory leaves the shards no rankings to merge on a device. */
        template <typename submit_type_, typename merge_type_>
        expected<search_result_t> for_each_shard(submit_type_&& submit, merge_type_&& merge,
                                                 std::span<std::size_t> counts) noexcept {
            std::size_t const shards = visible_.size();
            status_t first_refusal = status_code_t::success_k;
            std::size_t queued = 0;
            for (; queued != shards; ++queued) {
                if (status_t const submitted = submit(queued, *traversals_[queued], visible_[queued]);
                    failed(submitted)) {
                    first_refusal = submitted;
                    break;
                }
                traversals_[queued]->record();
            }

            // The refuser is awaited too, since it may have committed work before refusing.
            std::size_t const awaited = failed(first_refusal) ? queued + 1 : queued;
            search_result_t merged;
            for (std::size_t shard = 0; shard != awaited; ++shard) {
                if (status_t const finished = traversals_[shard]->wait(); failed(finished)) {
                    if (succeeded(first_refusal)) first_refusal = finished;
                    // An unfinished submission is unreadable - this shard merges nothing.
                    continue;
                }
                // A finished context's counters hold this call's spend on its shard, unless the
                // shard held nothing to walk and its context kept an earlier call's.
                if (visible_[shard]) {
                    vram_telemetry_block_t const spent = traversals_[shard]->spent();
                    merged.visited_members += spent.hops;
                    merged.computed_distances += spent.scored;
                    merged.restarts += spent.restarts;
                    merged.tail_compactions += spent.tail_compactions;
                    merged.tail_dropped += spent.tail_dropped;
                    merged.visited_saturations += spent.visited_saturations;
                }
                // The refuser wrote nothing to merge.
                if (shard != queued) merge(shard, *traversals_[shard]);
            }
            if (failed(first_refusal)) {
                for (std::size_t& count : counts) count = 0;
                return {{}, first_refusal};
            }
            for (std::size_t const count : counts) merged.count += count;
            return {merged, first_refusal};
        }

        /** Ranks one window of @p queries, as many matches each as @p keys is wide: every shard
         *  submits its walks, whose matches land in its own columns of one wide staging as it
         *  finishes and merge query by query through its key column. Passes any lightning
         *  @p indexer to every shard as is. */
        template <typename score_type_, typename... heads_types_>
        expected<search_result_t> search_shards(rows_view_t queries, search_config_t config,
                                                nk::matrix_span<key_t> keys, nk::matrix_span<score_type_> distances,
                                                std::span<std::size_t> counts,
                                                heads_types_ const&... indexer) noexcept {
            std::size_t const queries_count = queries.rows, shards = visible_.size(), width = keys.extent(1);
            std::size_t const staged_entries = queries_count * shards * width;
            frame_.clear();
            if (failed(shard_ids_.resize_uninitialized(staged_entries)) ||
                failed(shard_distances_.resize_uninitialized(staged_entries)) || failed(frame_.reserve_exactly(width)))
                return {{}, status_code_t::out_of_memory_k};
            frame_.extend_uninitialized(width);
            nk::matrix_span<node_id_t> const ids_wide {shard_ids_.data(), queries_count, shards * width};
            nk::matrix_span<distance_t> const distances_wide {shard_distances_.data(), queries_count, shards * width};

            auto shard_columns = [&](std::size_t shard) noexcept {
                return nk::range(shard * width, (shard + 1) * width);
            };
            auto search_shard = [&](std::size_t shard, traversal_context_t& traversal, std::size_t visible) noexcept {
                return shards_[shard]
                    .index
                    ->submit_search_(queries, ids_wide[nk::all, shard_columns(shard), nk::slice],
                                     distances_wide[nk::all, shard_columns(shard), nk::slice], {}, config, traversal,
                                     visible, indexer...)
                    .status;
            };
            auto merge_shard = [&](std::size_t shard, traversal_context_t const&) noexcept {
                nk::matrix_span<node_id_t> const shard_ids = ids_wide[nk::all, shard_columns(shard), nk::slice];
                nk::matrix_span<distance_t> const shard_distances =
                    distances_wide[nk::all, shard_columns(shard), nk::slice];
                for (std::size_t query = 0; query != queries_count; ++query) {
                    std::size_t live = 0;
                    nk::vector_view<node_id_t> const query_ids = shard_ids.row(query).as_vector();
                    nk::vector_view<distance_t> const query_distances = shard_distances.row(query).as_vector();
                    // An absent match must never index a key column.
                    for (; live != query_ids.size() && query_ids[live] != node_id_unknown_k; ++live)
                        frame_[live] = scored_node_t {query_ids[live], query_distances[live]};
                    counts[query] = merge_search_results(
                        std::span<scored_node_t const> {frame_.data(), live}, shards_[shard].index->keys(),
                        to_span(keys.row(query).as_vector()), to_span(distances.row(query).as_vector()), counts[query]);
                }
            };
            for (std::size_t& count : counts) count = 0;
            return for_each_shard(search_shard, merge_shard, counts);
        }

      private:

        /** The shards the batch reads, which the tower owns past the call. */
        shards_t const& shards_;

        /** The executor every window queues on. */
        executor_t& executor_;

        /** The executor's hold, from @c begin until the fan-out dies. */
        typename executor_t::claim_t claim_;

        /** One of the executor's persistent contexts per shard, listed in its host arena like the
         *  lists below, so all of them stay valid while the claim holds. */
        growing_buffer<traversal_context_t*, arena_allocator<traversal_context_t*, forkunion_allocator_t>> traversals_;

        /** Every shard's visible rows in the one snapshot every window reads below. */
        growing_buffer<node_id_t, arena_allocator<node_id_t, forkunion_allocator_t>> visible_;

        /** The host staging every window's matches are copied into, and the frame one row of them
         *  repacks into, grown to the widest window and reused by the rest. */
        growing_buffer<node_id_t, arena_allocator<node_id_t, forkunion_allocator_t>> shard_ids_;
        growing_buffer<distance_t, arena_allocator<distance_t, forkunion_allocator_t>> shard_distances_;
        growing_buffer<scored_node_t, arena_allocator<scored_node_t, forkunion_allocator_t>> frame_;
    };

    /** Host scratch of one call, carved from its executor's arena once the fan-out rewound it. */
    using scratch_allocator_t = arena_allocator<byte_t, forkunion_allocator_t>;

    /** One key a MaxSim query nominated. */
    struct maxsim_nominee_t {
        key_t key;
    };

    /** What the windows of one MaxSim stage on the host, each reusing the last one's memory. */
    struct maxsim_scratch_t {

        /** Every query's nominees back to back, their totals, and where each query's end. */
        growing_buffer<maxsim_nominee_t, scratch_allocator_t> nominees;
        growing_buffer<maxsim_ranked<total_t>, scratch_allocator_t> ranked;
        growing_buffer<std::size_t, scratch_allocator_t> group_ends;

        /** Every shard's runs of nodes, one per nominee and one closing them, and the nodes. */
        growing_buffer<metal_nominee_run_t, scratch_allocator_t> runs;
        growing_buffer<node_id_t, scratch_allocator_t> nodes;
        growing_buffer<std::size_t, scratch_allocator_t> shard_ends;

        /** One shard's best dot per nominee and token row, then the best over the shards. */
        growing_buffer<dot_result_t, scratch_allocator_t> shard_dots, best_dots;

        explicit maxsim_scratch_t(scratch_allocator_t scratch) noexcept
            : nominees(scratch), ranked(scratch), group_ends(scratch), runs(scratch), nodes(scratch),
              shard_ends(scratch), shard_dots(scratch), best_dots(scratch) {}
    };

    /** Sizes @p buffer to @p count for one window, at least doubling any growth, so the arena keeps
     *  little of what ever wider windows outgrow. */
    template <typename element_type_>
    static status_t size_window_(growing_buffer<element_type_, scratch_allocator_t>& buffer,
                                 std::size_t count) noexcept {
        buffer.clear();
        if (status_t const grown = buffer.reserve(count); failed(grown)) return grown;
        return buffer.resize_uninitialized(count);
    }

    /** Lists in @p nominated the distinct keys every query's @p rows_per_query rankings hold. */
    static status_t nominate_(nk::matrix_view<key_t> ranked_keys, std::span<std::size_t const> ranked_counts,
                              std::size_t rows_per_query, maxsim_scratch_t& nominated) noexcept {
        std::size_t const groups = ranked_counts.size() / rows_per_query;
        std::size_t hits = 0, unique = 0;
        for (std::size_t const count : ranked_counts) hits += count;
        if (failed(size_window_(nominated.nominees, hits)) || failed(nominated.group_ends.resize(groups)))
            return status_code_t::out_of_memory_k;
        for (std::size_t group = 0; group != groups; ++group) {
            // At most one distinct key per hit read, so staging past them overwrites none.
            std::size_t end = unique;
            for (std::size_t row = group * rows_per_query; row != (group + 1) * rows_per_query; ++row)
                for (std::size_t hit = 0; hit != ranked_counts[row]; ++hit)
                    nominated.nominees[end++] = {ranked_keys[row, hit]};
            std::size_t const first = unique;
            radix_group(to_writable_span(nominated.nominees).subspan(first, end - first), &maxsim_nominee_t::key);
            for (std::size_t hit = first; hit != end; ++hit)
                if (unique == first || !(nominated.nominees[unique - 1].key == nominated.nominees[hit].key))
                    nominated.nominees[unique++] = nominated.nominees[hit];
            nominated.group_ends[group] = unique;
        }
        nominated.nominees.extend_uninitialized(unique);
        return status_code_t::success_k;
    }

    /** Totals every nominee in @p nominated over its query's rows in @p queries: every shard's
     *  tokens of the key visible to the walks are listed, its best dots taken on its device, and
     *  their maxima over the shards summed. */
    status_t rescore_(fanout_t& fanout, rows_view_t queries, std::size_t rows_per_query,
                      maxsim_scratch_t& nominated) noexcept {
        std::span<node_id_t const> const visible = fanout.visible();
        std::size_t const nominees_count = nominated.nominees.size(), shards = visible.size();
        std::size_t const runs_per_shard = nominees_count + 1;
        if (!nominees_count) return status_code_t::success_k;
        if (failed(size_window_(nominated.ranked, nominees_count)) ||
            failed(size_window_(nominated.runs, shards * runs_per_shard)) ||
            failed(nominated.shard_ends.resize(shards)) ||
            failed(size_window_(nominated.shard_dots, nominees_count * rows_per_query)) ||
            failed(size_window_(nominated.best_dots, nominees_count * rows_per_query)))
            return status_code_t::out_of_memory_k;
        status_t listed = status_code_t::success_k;
        auto list_node = [&](node_id_t node) noexcept {
            if (failed(nominated.nodes.push_back(node))) listed = status_code_t::out_of_memory_k;
        };
        nominated.nodes.clear();
        for (std::size_t shard = 0; shard != shards; ++shard) {
            std::size_t const first_node = nominated.nodes.size();
            std::span<metal_nominee_run_t> const runs =
                to_writable_span(nominated.runs).subspan(shard * runs_per_shard, runs_per_shard);
            for (std::size_t nominee = 0, group = 0; nominee != nominees_count; ++nominee) {
                while (nominee == nominated.group_ends[group]) ++group;
                runs[nominee] = {static_cast<u32_t>(nominated.nodes.size() - first_node),
                                 static_cast<u32_t>(group * rows_per_query)};
                shards_[shard].index->keys().find_each(nominated.nominees[nominee].key, visible[shard], list_node);
            }
            nominated.shard_ends[shard] = nominated.nodes.size();
            runs[nominees_count] = {static_cast<u32_t>(nominated.nodes.size() - first_node), 0};
        }
        if (failed(listed)) return listed;

        for (dot_result_t& best : nominated.best_dots) best = dot_result_t::finite_min();
        auto nodes_of = [&](std::size_t shard) noexcept {
            std::size_t const first = shard ? nominated.shard_ends[shard - 1] : 0;
            return to_span(nominated.nodes).subspan(first, nominated.shard_ends[shard] - first);
        };
        auto submit_shard = [&](std::size_t shard, traversal_context_t& traversal, std::size_t) noexcept -> status_t {
            if (nodes_of(shard).empty()) return status_code_t::success_k;
            return shards_[shard].index->submit_maxsim_rescore_(
                queries, to_span(nominated.runs).subspan(shard * runs_per_shard, runs_per_shard), nodes_of(shard),
                {nominated.shard_dots.data(), nominees_count, rows_per_query}, traversal);
        };
        // Every shard's dots land in the same staging, as each merges before the next is awaited.
        auto merge_shard = [&](std::size_t shard, traversal_context_t const&) noexcept {
            if (nodes_of(shard).empty()) return;
            for (std::size_t dot = 0; dot != nominated.best_dots.size(); ++dot)
                nominated.best_dots[dot] = max_of(nominated.best_dots[dot], nominated.shard_dots[dot]);
        };
        if (status_t const rescored = fanout.for_each_shard(submit_shard, merge_shard, {}).status; failed(rescored))
            return rescored;
        nk::matrix_span<dot_result_t> const best_dots {nominated.best_dots.data(), nominees_count, rows_per_query};
        for (std::size_t nominee = 0; nominee != nominees_count; ++nominee) {
            total_t total {};
            for (dot_result_t const best : to_span(best_dots.row(nominee).as_vector())) total += total_t(best);
            nominated.ranked[nominee] = {static_cast<u32_t>(nominee), total};
        }
        return status_code_t::success_k;
    }

    /** One unreserved shard placed on the device of @p stream; null when the allocation fails. */
    index_ptr_t build_(typename executor_t::stream_t const& stream) const noexcept {
        // Storage commits to no queue of its own, so it outlives the executor that placed it.
        metal_unified_allocator_t const allocator {*stream.handle.context(), static_cast<int>(stream.ordinal),
                                                   *stream.kernels};
        return allocate_unique<index_t>(forkunion_allocator_t {}, kernel(), geometry_, allocator, allocator,
                                        shards_.allocator());
    }

    /** The rows under @p key across every shard into @p vectors in their scalar, as RAM's twin
     *  gathers them, and the key's true total, under the caller's epoch and commit sequence: the
     *  body of both @ref get forms. */
    std::size_t get_(key_t const& key, rows_span_t vectors, std::size_t wanted) const noexcept {
        std::size_t const room = min_of(wanted, vectors.rows);
        std::size_t total = 0;
        for (shard_t const& shard : shards_) {
            std::size_t const kept = min_of(total, room);
            total += shard.index->get(key, vectors.slice(kept, room - kept), room - kept);
        }
        return total;
    }

    /** Forgets every shard's rows and keys in place, each keeping its storage:
     *  what a clear and an emptied source become, inside their own window with every shard closed.
     *  */
    void clear_() noexcept {
        for (shard_t& shard : shards_) shard.index->forget_();
        shards_.forget_entries();
    }

    /** Closes every shard under the unique side, refusing a call in flight, a claim outstanding or
     *  a plan holding the index closed with @c contended_k; closing moves nothing a reader sees, so
     *  it moves no epoch. */
    status_t close_gated_() noexcept {
        unique_lock_t const held {gate_, std::try_to_lock};
        return held ? shards_.close() : status_t {status_code_t::contended_k, "A call holds the index while closing"};
    }

    /** Runs the reader @p read under the epoch, again once if a destructive window overlapped it,
     *  and answers @c contended_k if one overlapped that too, so whatever it returns was read whole
     *  between windows; @p read answers an @c expected or a @c status_t. */
    template <typename read_type_>
    std::invoke_result_t<read_type_&> bracketed_(read_type_&& read) const noexcept {
        using read_result_t = std::invoke_result_t<read_type_&>;
        for (std::size_t attempt = 0; attempt != 2; ++attempt) {
            u64_t const epoch = shards_.read_epoch();
            read_result_t result = read();
            if (shards_.still_valid(epoch)) return result;
        }
        if constexpr (std::is_same_v<read_result_t, status_t>)
            return {status_code_t::contended_k, "Writes overlapped the read twice"};
        else return {{}, {status_code_t::contended_k, "Writes overlapped the read twice"}};
    }

    /** Validates both lists of a reshard and opens the one they describe, as @ref plan_reshard
     *  documents. */
    static expected<reshard_plan_t> open_reshard_(std::span<vram_apple_indexes* const> sources,
                                                  std::span<vram_apple_indexes* const> targets, executor_t& executor,
                                                  reshard_config_t const& config) noexcept {
        if (sources.empty() || targets.empty()) return {{}, status_code_t::invalid_argument_k};
        for (std::span<vram_apple_indexes* const> const listed : {sources, targets})
            for (std::size_t position = 0; position != listed.size(); ++position) {
                std::size_t earlier = 0;
                while (earlier != position && listed[earlier] != listed[position]) ++earlier;
                if (!listed[position] || earlier != position) return {{}, status_code_t::invalid_argument_k};
            }
        vram_apple_indexes& lead = *targets[0];
        for (std::span<vram_apple_indexes* const> const listed : {sources, targets})
            for (vram_apple_indexes const* index : listed)
                if (index->kernel() != lead.kernel() || !(index->geometry() == lead.geometry()))
                    return {{}, status_code_t::config_mismatch_k};
        if (targets.size() > 1 && lists_share(sources, targets)) return {{}, status_code_t::config_mismatch_k};
        // The moves keep each source shard whole, so no capacity can be honoured, and a round's
        // columns sit whole in unified memory, so no memory limit either.
        if (config.shard_capacity || config.refine.memory_limit) return {{}, status_code_t::unsupported_k};
        reshard_plan_t plan {lead.shards_.allocator()};
        if (failed(plan.sources_.reserve_exactly(sources.size())) ||
            failed(plan.targets_.reserve_exactly(targets.size())))
            return {{}, status_code_t::out_of_memory_k};
        for (vram_apple_indexes* source : sources) plan.sources_.push_back_reserved(source);
        for (vram_apple_indexes* target : targets) plan.targets_.push_back_reserved(target);
        status_t const opened = targets.size() == 1 ? lead.open_pack_(plan, executor, config)
                                                    : sources[0]->open_split_(plan, executor, config);
        if (failed(opened)) return {{}, opened};
        return {std::move(plan), status_code_t::success_k};
    }

    /** Gathers the plan's other sources into this index, the one target or a split's first source:
     *  closes it and every other source under its gate and packs their shards. */
    status_t open_gather_(reshard_plan_t& plan, executor_t& executor, reshard_config_t const& config) noexcept {
        if (!shards_.size()) return status_code_t::uninitialized_k;
        std::size_t const packed = plan.incoming_();
        for (std::size_t position = 0; position != packed; ++position) {
            vram_apple_indexes const* source = plan.incoming_source_(position);
            if (source->shards_.empty()) return status_code_t::uninitialized_k;
            if (!fanout_t::pairs_with(source->shards_, executor)) return status_code_t::config_mismatch_k;
            if (status_t const kept = source->status(); failed(kept)) return kept;
        }
        if (!fanout_t::pairs_with(shards_, executor)) return status_code_t::config_mismatch_k;
        if (status_t const kept = status(); failed(kept)) return kept;
        if (status_t const closed = close_gated_(); failed(closed)) return closed;
        refine_plan_t& rounds = plan.rounds_;
        rounds.owner_ = this;
        rounds.config_ = config.refine;
        // Tiles follow the devices the call runs on unless the caller overrides them, as on RAM.
        if (!rounds.config_.cache_bytes) rounds.config_.cache_bytes = cache_bytes_per_core(executor);
        for (std::size_t closing = 0; closing != packed; ++closing)
            if (status_t const closed = plan.incoming_source_(closing)->close_gated_(); failed(closed)) {
                // Only the sources closed so far reopen; the plan's own release reopens the rest.
                while (closing) plan.incoming_source_(--closing)->shards_.reopen();
                plan.moved_sources_ = packed;
                return closed;
            }
        for (std::size_t position = 0; position != packed; ++position) {
            plan.source_shards_ += plan.incoming_source_(position)->shards_.size();
            plan.moved_entries_ += plan.incoming_source_(position)->size();
        }
        if (packed) {
            if (failed(plan.moves_.resize(plan.source_shards_))) return status_code_t::out_of_memory_k;
            auto source_shard = [&](std::size_t from) noexcept -> shard_t const& {
                std::size_t source = 0;
                for (; from >= plan.incoming_source_(source)->shards_.size(); ++source)
                    from -= plan.incoming_source_(source)->shards_.size();
                return plan.incoming_source_(source)->shards_[from];
            };
            auto device_of = [](shard_t const& shard) noexcept { return shard.index->device_specs().ordinal; };
            auto open = []() noexcept { return status_code_t::overflow_k; };
            if (status_t const packed = shards_.pack(to_writable_span(plan.moves_), 0, shards_.shard_capacity(),
                                                     source_shard, device_of, rank_fewest_entries, open);
                failed(packed))
                return packed;
        }
        // A refine's contexts own their buffers, so they open as any verb's do.
        return fanout_t::reserve_traversals(shards_, rounds.traversals_, executor);
    }

    /** Opens a reshard of the plan's sources into this index, its one target, as @ref open_gather_
     *  packs them. */
    status_t open_pack_(reshard_plan_t& plan, executor_t& executor, reshard_config_t const& config) noexcept {
        if (status_t const gathered = open_gather_(plan, executor, config); failed(gathered)) return gathered;
        refine_plan_t& rounds = plan.rounds_;
        if (failed(rounds.shard_plans_.reserve_exactly(shards_.size()))) return status_code_t::out_of_memory_k;
        if (!plan.incoming_())
            if (status_t const opened = rounds.open_shards_(); failed(opened)) return opened;
        return status_code_t::success_k;
    }

    /** Opens a split of this index, the plan's first source, into its targets: gathers every other
     *  source into it as @ref open_gather_ does, closes every target under its gate, and opens each
     *  shard's split over the rows the appends leave it, queuing its partition. */
    status_t open_split_(reshard_plan_t& plan, executor_t& executor, reshard_config_t const& config) noexcept {
        std::size_t const shards = shards_.size(), parts = plan.targets_.size();
        for (vram_apple_indexes const* into : plan.targets_) {
            if (into->shards_.size() != shards) return status_code_t::config_mismatch_k;
            for (std::size_t shard = 0; shard != shards; ++shard)
                if (into->shards_[shard].index->device_specs().ordinal != shards_[shard].index->device_specs().ordinal)
                    return status_code_t::config_mismatch_k;
        }
        std::size_t const own_entries = size();
        if (status_t const gathered = open_gather_(plan, executor, config); failed(gathered)) return gathered;
        for (std::size_t closing = 0; closing != parts; ++closing)
            if (status_t const closed = plan.targets_[closing]->close_gated_(); failed(closed)) {
                while (closing) plan.targets_[--closing]->shards_.reopen();
                // Unbound, the plan reopens no target, so only the gathered indexes reopen.
                plan.targets_.clear();
                return closed;
            }
        plan.source_shards_ += shards;
        plan.moved_entries_ += own_entries;
        return open_shard_splits_(plan, config.seed);
    }

    /** The rows every shard of this index holds once the appends @p plan placed land: its own, and
     *  those of every incoming source shard its moves send there. */
    void planned_rows_(reshard_plan_t const& plan, std::span<std::size_t> rows) const noexcept {
        for (std::size_t shard = 0; shard != rows.size(); ++shard) rows[shard] = shards_[shard].index->size();
        std::size_t move = 0;
        for (std::size_t position = 0; position != plan.incoming_(); ++position)
            for (shard_t const& shard : plan.incoming_source_(position)->shards_)
                rows[plan.moves_[move++].into] += shard.index->size();
    }

    /** Opens every shard's split of this index into the same shard of every target of @p plan, each
     *  sized for the rows the plan's appends leave it, queuing its partition. */
    status_t open_shard_splits_(reshard_plan_t& plan, u64_t seed) noexcept {
        std::size_t const shards = shards_.size(), parts_count = plan.targets_.size();
        refine_plan_t& rounds = plan.rounds_;
        growing_buffer<index_t*, forkunion_allocator_t> parts {shards_.allocator()};
        growing_buffer<std::size_t, forkunion_allocator_t> rows {shards_.allocator()};
        if (failed(parts.resize(parts_count)) || failed(rows.resize(shards)) ||
            failed(plan.shard_splits_.reserve_exactly(shards)))
            return status_code_t::out_of_memory_k;
        planned_rows_(plan, to_writable_span(rows));
        reshard_config_t const shard_config {rounds.config_, 0, seed};
        for (std::size_t shard = 0; shard != shards; ++shard) {
            for (std::size_t part = 0; part != parts_count; ++part)
                parts[part] = plan.targets_[part]->shards_[shard].index.get();
            index_t* const source = shards_[shard].index.get();
            auto [shard_plan, status] = source->plan_reshard({&source, 1u}, to_span(parts), shard_config,
                                                             rounds.traversals_[shard], rows[shard]);
            if (failed(status)) return status;
            plan.shard_splits_.push_back_reserved(std::move(shard_plan));
        }
        return status_code_t::success_k;
    }

    /** Appends every row of @p source where @p moves, one per source shard, put it and consumes it,
     *  under both indexes' closed claim words and the executor's hold a refine keeps: the source's
     *  gate and every other fallible step first, then one host copy per column, one drain, and the
     *  publication, as the source then forgets all its rows in its own window. */
    status_t move_in_(vram_apple_indexes& source, std::span<shard_move_t const> moves, executor_t& executor) noexcept {
        std::size_t const shards = shards_.size();
        if (!source.size()) return status_code_t::success_k;
        // The source empties once its rows are copied, so its gate comes before anything that a
        // refusal could undo.
        unique_lock_t const emptying {source.gate_, std::try_to_lock};
        if (!emptying) return {status_code_t::contended_k, "A call holds the reshard source"};

        // Every shard claims all its rows first, so a failure before publication releases them all.
        std::size_t const source_shards = moves.size();
        growing_buffer<typename index_t::load_plan_t, forkunion_allocator_t> plans {shards_.allocator()};
        if (failed(plans.reserve_exactly(shards))) return status_code_t::out_of_memory_k;
        for (std::size_t into = 0; into != shards; ++into) {
            std::size_t rows = 0;
            for (std::size_t from = 0; from != source_shards; ++from)
                if (moves[from].into == into) rows += source.shards_[from].index->size();
            auto [plan, status] = shards_[into].index->plan_load(rows);
            if (failed(status)) return status;
            plans.push_back_reserved(std::move(plan));
        }

        // A refused copy still waits for those queued before it, whose rows go to the next claim.
        status_t queued = status_code_t::success_k;
        for (std::size_t into = 0; into != shards && succeeded(queued); ++into) {
            typename index_t::load_plan_t& plan = plans[into];
            node_id_t base = plan.base;
            for (std::size_t from = 0; from != source_shards && succeeded(queued); ++from) {
                if (moves[from].into != into) continue;
                shard_t const& source_slot = source.shards_[from];
                node_id_t const part_rows = static_cast<node_id_t>(source_slot.index->size());
                if (!part_rows) continue;
                typename index_t::load_plan_t::task_t task;
                task.index_nodes = {base, base + part_rows};
                task.source_nodes = {0, part_rows};
                queued = plan.load(task, *source_slot.index, task.source_nodes);
                base += part_rows;
            }
        }
        if (status_t const drained = executor.wait(); failed(queued) || failed(drained))
            return failed(queued) ? queued : drained;
        for (typename index_t::load_plan_t& plan : plans) {
            plan.publish_keys();
            if (status_t const published = plan.finish(); failed(published)) return published;
        }

        source.shards_.begin_window();
        source.clear_();
        source.shards_.end_window();
        return status_code_t::success_k;
    }

    /** Whether the index can write @p config through @p executor - placed, reserved, legal, paired,
     *  unbroken and certified quiescent - then takes the executor's streams and closes every
     *  shard's claim word, which the device storage needs, since it cannot be settlement-probed. */
    expected<checkpoint_residency_t> gate_save_(save_config_t const& config, executor_t& executor) noexcept {
        if (config.synchronization == synchronization_t::concurrent_k) return {{}, status_code_t::config_mismatch_k};
        if (shards_.empty()) return {{}, status_code_t::uninitialized_k};
        if (!fanout_t::pairs_with(shards_, executor)) return {{}, status_code_t::config_mismatch_k};
        if (status_t const kept = status(); failed(kept)) return {{}, kept};
        auto [claim, claim_status] = executor.claim();
        if (failed(claim_status)) return {{}, claim_status};
        if (status_t const closed = close_gated_(); failed(closed)) return {{}, closed};
        return {checkpoint_residency_t {this, std::move(claim)}, status_code_t::success_k};
    }

    /** Whether the index can take a checkpoint through @p executor - placed, empty, unbroken and
     *  paired - then takes the executor's streams; the load plan closes the claim words. */
    expected<checkpoint_residency_t> gate_load_(executor_t& executor) noexcept {
        if (shards_.empty()) return {{}, status_code_t::uninitialized_k};
        if (size() || !fanout_t::pairs_with(shards_, executor)) return {{}, status_code_t::config_mismatch_k};
        if (status_t const kept = status(); failed(kept)) return {{}, kept};
        auto [claim, claim_status] = executor.claim();
        if (failed(claim_status)) return {{}, claim_status};
        return {checkpoint_residency_t {this, std::move(claim)}, status_code_t::success_k};
    }

    /** Walks @p plan 's tasks from this one host thread, taking task @c s of every shard before
     *  task @c s+1, and the first failing task ends it. A save writes each task, a load reads it
     *  straight out of its part. */
    template <typename plan_type_>
    status_t drain_tasks_(plan_type_& plan) noexcept {
        constexpr bool saving_k = requires(plan_type_& planned, typename plan_type_::task_t const& task) {
            planned.save(task);
        };
        std::size_t const shards = shards_.size();
        auto const tasks = plan.tasks();
        std::size_t deepest = 0;
        for (std::size_t shard = 0; shard != shards; ++shard) deepest = max_of(deepest, plan.tasks_of(shard).size());
        for (std::size_t position = 0; position != deepest; ++position)
            for (std::size_t shard = 0; shard != shards; ++shard) {
                iota_view<std::size_t> const own = plan.tasks_of(shard);
                if (position >= own.size()) continue;
                status_t stepped = status_code_t::success_k;
                if constexpr (saving_k) stepped = plan.save(tasks[own.first + position]);
                else stepped = plan.load(tasks[own.first + position]);
                if (failed(stepped)) return stepped;
            }
        return status_code_t::success_k;
    }

    /** The gate every mutator holds shared for one call and every destructive window takes alone,
     *  through @c try_lock, so a window never waits; readers never touch it. */
    using shared_mutex_t = shared_mutex<wait_type_, fu::standard_atomic_ref>;
    using shared_lock_t = std::shared_lock<shared_mutex_t>;
    using unique_lock_t = std::unique_lock<shared_mutex_t>;

    /** The shards, the keys of their rows, their routing, the commit word every reader snapshots by
     *  and the epoch every reader brackets itself with. */
    shards_t shards_;

    /** How the last load from a path read its parts, which @c describe reports. */
    vram_load_path_t loaded_through_ = vram_load_path_t::none_k;

    /** The metric every shard this index builds or accepts scores by. */
    nk_kernel_kind_t kernel_;

    /** The dimensions and connectivity every shard keeps, fixed at construction. */
    geometry_t geometry_ {};

    /** Shared by every mutator for one call, alone by every destructive window; never swapped. */
    alignas(default_alignment_k) shared_mutex_t gate_;
};

/**
 *  @brief A reader's walk over the entries of one @c vram_apple_indexes as its shards stood at
 *      open: every entry as stored, shard after shard, or breadth-first from the start entries,
 *      each entry once, each with the keys it links to.
 *
 *  Every call names the index it walks, which must be the one the cursor opened on. One shard
 *  cursor per shard copies the neighbor rows of one block of nodes out of unified memory whenever a
 *  seek leaves the block it holds, so the walk holds no row a growth may free between pulls and
 *  never blocks a writer, and links stay inside a shard, so each resolves to its key through the
 *  shard it leaves. A breadth-first walk reaches the nodes below each shard cursor's snapshot at
 *  open; a stored walk refreshes each shard's watermark as it enters that shard. The walk holds
 *  only under the epoch the cursor opened in: once a destructive window moved it, every pull
 *  answers @c contended_k.
 */
template <typename indexes_type_>
expected<typename indexes_type_::reshard_plan_t> plan_reshard(std::span<indexes_type_* const> sources,
                                                              std::span<indexes_type_* const> targets,
                                                              metal_executor_t& executor,
                                                              reshard_config_t const& config) noexcept {
    return indexes_type_::open_reshard_(sources, targets, executor, config);
}

template <typename indexes_type_, typename progress_type_>
expected<reshard_report_t> reshard(std::span<indexes_type_* const> sources, std::span<indexes_type_* const> targets,
                                   metal_executor_t& executor, reshard_config_t const& config,
                                   progress_type_&& on_visited) noexcept {
    auto [plan, status] = plan_reshard(sources, targets, executor, config);
    if (failed(status)) return {{}, status};
    status_t const ran = plan.run(executor, {}, on_visited);
    auto const [result, finish_status] = plan.finish(executor, {});
    return {result, failed(finish_status) ? finish_status : ran};
}

template <typename indexes_type_>
struct vram_apple_indexes_cursor {
    using indexes_t = indexes_type_;
    using index_t = typename indexes_t::index_t;
    using key_t = typename indexes_t::key_t;
    using node_id_t = typename index_t::node_id_t;
    using walk_t = cursor_walk<node_id_t, forkunion_allocator_t>;
    using shard_node_t = typename walk_t::shard_node_t;

    /** Where a pull gathers its entries' links, in the caller's arena: the linked keys end to end,
     *  and the offset where each entry's run starts. */
    using links_allocator_t = arena_allocator<byte_t, forkunion_allocator_t>;
    using links_keys_t = growing_buffer<key_t, links_allocator_t>;
    using links_offsets_t = growing_buffer<std::size_t, links_allocator_t>;

    /** One shard as the walk reads it: its watermark as the walk last took it, and the copy of the
     *  neighbor rows of one block of nodes, as many as one word of visited bits spans. */
    struct shard_cursor_t {
        explicit shard_cursor_t(forkunion_allocator_t allocator) noexcept : staged_rows_(allocator) {}

        /**
         *  @brief Takes the watermark of @p shard and sizes the staging for one block of its rows.
         *
         *  @par Statuses:
         *  - @c out_of_memory_k The staging found no memory.
         */
        status_t open(index_t const& shard) noexcept {
            refresh(shard);
            return staged_rows_.resize_uninitialized(breadth_first_walk<node_id_t, forkunion_allocator_t>::lanes_k *
                                                     shard.connectivity());
        }

        /** Nodes visible to this cursor; IDs strictly below are walked. */
        node_id_t visible_count() const noexcept { return visible_count_; }

        /** Widens the snapshot to the nodes @p shard published since. */
        void refresh(index_t const& shard) noexcept { visible_count_ = static_cast<node_id_t>(shard.size()); }

        /** The row of the node the last seek stood on, raw as stored. */
        std::span<node_id_t const> neighbors() const noexcept { return sought_row_; }

        /**
         *  @brief Stands on @p node of @p shard, copying the block of rows it falls in unless the
         *      staged block holds it.
         *
         *  @par Statuses:
         *  - @c malformed_k The @p node is at or past the snapshot.
         *  - @c config_mismatch_k The shard holds fewer rows than the snapshot.
         */
        status_t seek(index_t& shard, node_id_t node) noexcept {
            if (node >= visible_count_) return status_code_t::malformed_k;
            std::size_t const row_ids = shard.connectivity();
            if (node < staged_first_ || node >= staged_first_ + staged_count_) {
                node_id_t const first = static_cast<node_id_t>(
                    node - node % breadth_first_walk<node_id_t, forkunion_allocator_t>::lanes_k);
                node_id_t const count = min_of<node_id_t>(breadth_first_walk<node_id_t, forkunion_allocator_t>::lanes_k,
                                                          visible_count_ - first);
                staged_count_ = 0;
                std::span<node_id_t> const block = to_writable_span(staged_rows_).first(count * row_ids);
                if (status_t const staged = shard.neighbors(first, block); failed(staged)) return staged;
                staged_first_ = first;
                staged_count_ = count;
            }
            sought_row_ = to_span(staged_rows_).subspan((node - staged_first_) * row_ids, row_ids);
            return status_code_t::success_k;
        }

      private:

        /** The neighbor rows of the staged block, @c connectivity IDs per node, raw as stored. */
        growing_buffer<node_id_t, forkunion_allocator_t> staged_rows_;

        /** The first node of the staged block. */
        node_id_t staged_first_ = 0;

        /** Nodes in the staged block: none before the first seek, nor after a failed copy. */
        node_id_t staged_count_ = 0;

        /** The row of the node the last seek stood on, inside @c staged_rows_. */
        std::span<node_id_t const> sought_row_ {};

        /** The shard's watermark at open or the last refresh: IDs strictly below it are walked. */
        node_id_t visible_count_ = 0;
    };

    explicit vram_apple_indexes_cursor(forkunion_allocator_t allocator) noexcept
        : shard_cursors_(allocator), walk_(allocator), allocator_(allocator) {}

    /**
     *  @brief Opens the walk over every shard of @p indexes under the epoch it reads now; any
     *      @p starts make it breadth-first, each key starting from its lowest node in the lowest
     *      shard holding it, and a key held nowhere starting nothing.
     *
     *  @par Statuses:
     *  - @c out_of_memory_k The cursors, their staging, visited bits or frontier got no memory.
     */
    status_t open(indexes_t const& indexes, std::span<key_t const> starts) noexcept {
        epoch_ = indexes.read_epoch();
        std::size_t const count = indexes.shards_count();
        if (failed(shard_cursors_.reserve_exactly(count))) return status_code_t::out_of_memory_k;
        for (std::size_t shard = 0; shard != count; ++shard) {
            shard_cursors_.push_back_reserved(shard_cursor_t {allocator_});
            if (status_t const opened = shard_cursors_.back().open(indexes.shard(shard)); failed(opened)) return opened;
        }
        if (starts.empty()) return status_code_t::success_k;
        if (status_t const opened = walk_.open_breadth_first(
                count, [&](std::size_t shard) noexcept { return shard_cursors_[shard].visible_count(); });
            failed(opened))
            return opened;
        for (key_t const& key : starts)
            for (std::size_t shard = 0; shard != count; ++shard) {
                node_id_t const visible_count = shard_cursors_[shard].visible_count();
                node_id_t lowest = visible_count;
                indexes.shard(shard).find_each(key, [&](node_id_t node) noexcept { lowest = min_of(lowest, node); });
                if (lowest == visible_count) continue;
                if (status_t const visited = walk_.visit(static_cast<u32_t>(shard), lowest); failed(visited))
                    return visited;
                break;
            }
        return status_code_t::success_k;
    }

    /**
     *  @brief Writes up to @p keys.size() next entries' keys into @p keys, gathering each one's
     *      links into @p links_keys and @p links_offsets when both are named, and answers the
     *      number of keys written.
     *
     *  @par Statuses:
     *  - @c out_of_memory_k No memory for a link or a newly visited entry; written entries stand.
     *  - @c contended_k A destructive window of @p indexes opened since the walk did; none stand.
     */
    expected<std::size_t> pull(indexes_t& indexes, std::span<key_t> keys, links_keys_t* links_keys,
                               links_offsets_t* links_offsets) noexcept {
        auto enter = [&](u32_t shard) noexcept {
            shard_cursors_[shard].refresh(indexes.shard(shard));
            return shard_cursors_[shard].visible_count();
        };
        std::size_t written = 0;
        shard_node_t entry;
        // A window can empty a shard under a staged block, so a failure past one is that window.
        auto const refused = [&](status_t status) noexcept -> expected<std::size_t> {
            if (indexes.still_valid(epoch_)) return {written, status};
            return {0, {status_code_t::contended_k, "A window moved the cursor's shard"}};
        };
        while (written != keys.size() && walk_.next(entry, shard_cursors_.size(), enter)) {
            shard_cursor_t& cursor = shard_cursors_[entry.shard];
            index_t& shard = indexes.shard(entry.shard);
            if (status_t const sought = cursor.seek(shard, entry.node); failed(sought)) return refused(sought);
            std::span<node_id_t const> const neighbors = cursor.neighbors();
            if (links_keys && (failed(links_keys->reserve(links_keys->size() + neighbors.size())) ||
                               failed(links_offsets->reserve(links_offsets->size() + 1))))
                return refused(status_code_t::out_of_memory_k);
            for (node_id_t const neighbor : neighbors) {
                // Rows come raw: a self-loop links nowhere, the sentinels fail both bounds below.
                if (neighbor == entry.node) continue;
                // Breadth-first never refreshes, so the bits span the shard cursors' snapshots.
                if (walk_.breadth_first() && neighbor < cursor.visible_count())
                    if (status_t const visited = walk_.visit(entry.shard, neighbor); failed(visited))
                        return refused(visited);
                if (!links_keys) continue;
                auto const [linked, linked_status] = shard.key_of(neighbor);
                if (succeeded(linked_status)) links_keys->push_back_reserved(linked);
            }
            if (links_keys) links_offsets->push_back_reserved(links_keys->size());
            auto const [key, key_status] = shard.key_of(entry.node);
            if (failed(key_status)) return refused(key_status);
            keys[written++] = key;
        }
        // Emptied shards keep their storage, so a pull that ran past a window read nothing freed.
        if (!indexes.still_valid(epoch_)) return {0, {status_code_t::contended_k, "A window passed the cursor's pull"}};
        return {written, status_code_t::success_k};
    }

  private:
    /** One per shard, in placement order, each over the snapshot it took at open. */
    growing_buffer<shard_cursor_t, forkunion_allocator_t> shard_cursors_;

    /** The order of the walk and where it stands. */
    walk_t walk_;

    forkunion_allocator_t allocator_;

    /** The epoch the walk opened under; a pull after a window since answers contended. */
    u64_t epoch_ = 0;
};

} // namespace unum::usearch::dense
