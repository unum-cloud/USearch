/**
 *  @file include/usearch/dense/vram_nvidia_reshard.hpp
 *  @author Ash Vardanian
 *  @date October 22, 2026
 *  @brief The reshard of @c vram_nvidia_indexes sources into a RAM target under a shard capacity.
 *
 *  A reshard packs the source shards largest first into target shards of at most a shard capacity
 *  of rows, each into the first with room, so it ends with as few shards as fit. The shards of one
 *  source going side by side into one target shard form fold bins, which link on the GPUs before
 *  anything crosses: every row searches the bin's other shards through the normal search,
 *  re-selects its neighbors from its own and those over the whole bin as one storage, and every
 *  pick in another shard merges back into the picked row. Each bin then crosses to the host through
 *  its shards' save plans and goes into its target shard through one load, its edges in the bin's
 *  dense ID space and its keys beside it, and each target shard heals.
 *
 *  The one header that sees both residencies: it includes the NVIDIA tower and the portable RAM
 *  one, which never include each other.
 */
#pragma once

#include <cstring> // `std::memset` - the load cursors between bins

#include <bit>         // `std::bit_width` - a bin's shard bits
#include <bitset>      // `std::bitset` - the devices a bin's fold buffers map for
#include <span>        // `std::span`
#include <type_traits> // `std::is_same_v`
#include <utility>     // `std::exchange`, `std::to_underlying`

#include "usearch/dense/types.hpp" // `reshard_config_t`, `reshard_report_t`
#include "usearch/dense/ram_indexes.hpp"
#include "usearch/dense/vram_nvidia_indexes.hpp"

namespace unum::usearch::dense {

/**
 *  @brief Opens a reshard of the device @p sources into the host @p target, each target shard
 *      holding at most @p config.shard_capacity rows.
 *
 *  The target and every source close here, each under its own gate, so the packing never goes
 *  stale: the target stays closed while the plan lives and each source until it is copied, and
 *  insertions into any of them answer @c contended_k meanwhile. Searches of the sources run
 *  throughout, since the fold writes only its own buffers, retrying once around the window that
 *  empties each; searches of the target retry around the commits that publish each source's rows.
 *  Every row moves, so each source reopens empty once copied, keeping its shards and storage, and
 *  the plan copies their list.
 *
 *  @param[in] sources The device indexes giving their rows up, on the devices @p device_executor
 *      drives.
 *  @param[in,out] target The host index receiving them; one never reserved takes the sources'
 *      geometry.
 *  @param[in,out] device_executor The streams every source shard folds and saves through.
 *  @param[in,out] host_executor The threads every target shard loads and heals on.
 *  @param[in] config The shard capacity every target shard holds to.
 *
 *  @par Statuses:
 *  - @c invalid_argument_k No source is named, or a source is null or named twice.
 *  - @c uninitialized_k The target has no shards, or @p host_executor has no threads; or a source
 *    keeps it, as its @c status says.
 *  - @c config_mismatch_k Another metric or geometry, a source device @p device_executor drives
 *    no stream on, or a bin's device that cannot reach another member's storage; or a source
 *    keeps it.
 *  - @c contended_k A call or batch in flight on the target or a source, or another refine,
 *    reshard, save or load holding either.
 *  - @c unsupported_k A source shard past the capacity, which would have to be cut first, or a
 *    source keeps it.
 *  - @c overflow_k A fresh target shard generation still has no room for a source shard, or a
 *    source keeps it.
 *  - @c cancelled_k or @c unsupported_layout_k A source keeps it, as its @c status says.
 */
template <typename vram_indexes_type_, typename ram_indexes_type_>
expected<vram_nvidia_reshard_plan<vram_indexes_type_, ram_indexes_type_>> plan_reshard(
    std::span<vram_indexes_type_* const> sources, ram_indexes_type_& target, cuda_executor_t& device_executor,
    typename ram_indexes_type_::executor_t& host_executor, reshard_config_t const& config = {}) noexcept;

/**
 *  @brief The one-shot @c plan_reshard, run and finished on contexts carved for the call;
 *      @p on_visited reports and cancels the fold alone, as in @c vram_nvidia_reshard_plan::run.
 *
 *  @par Statuses:
 *  - @c invalid_argument_k No source is named, or a source is null or named twice.
 *  - @c uninitialized_k The target has no shards, or @p host_executor has no threads; or a source
 *    keeps it, as its @c status says.
 *  - @c config_mismatch_k Another metric or geometry, a source device @p device_executor drives
 *    no stream on, a bin's device that cannot reach another member's storage, or a source's rows
 *    that are never copied; or a source keeps it.
 *  - @c contended_k A call or batch in flight on the target or a source, another refine,
 *    reshard, save or load holding either, or another call holding an executor.
 *  - @c unsupported_k A source shard past the capacity, which would have to be cut first, or a
 *    source keeps it.
 *  - @c overflow_k A fresh target shard generation still has no room for a source shard, the
 *    copied rows pass a target shard's ceiling, or a source keeps it.
 *  - @c unsupported_layout_k A source keeps it, as its @c status says.
 */
template <typename vram_indexes_type_, typename ram_indexes_type_, typename progress_type_ = dummy_progress_t>
expected<reshard_report_t> reshard(std::span<vram_indexes_type_* const> sources, ram_indexes_type_& target,
                                   cuda_executor_t& device_executor,
                                   typename ram_indexes_type_::executor_t& host_executor,
                                   reshard_config_t const& config = {}, progress_type_&& on_visited = {}) noexcept;

/**
 *  @brief One reshard in flight from NVIDIA device shards into a RAM target, holding every
 *      index it moves closed meanwhile.
 *
 *  @ref run drives the fold's three steps on the devices - the cross searches, the re-selection and
 *  the merge - then copies the sources still pending, each bin staged on the host once through
 *  columns the plan sized at planning for the widest; a cancel pauses between steps, and a later
 *  call continues there. @ref finish heals every target shard once the sources were copied, reopens
 *  the target and every source still pending, and reports.
 *
 *  A bin of @b S shards spends the top @c bit_width(S-1) bits of a bin ID on a shard's place and
 *  the rest on its row, so a shard enters a bin only while its rows fit those, and one too large
 *  starts a bin of its own, as does one that would leave each other member less than one slot of a
 *  row. Every row holds @c cross_count matches from each other shard, one row of cross matches
 *  split evenly, which the re-selection weighs beside its live members, as a back-link round caches
 *  a row of appended nodes beside the row it holds.
 */
template <typename vram_indexes_type_, typename ram_indexes_type_>
struct [[nodiscard]] vram_nvidia_reshard_plan {
    using vram_indexes_t = vram_indexes_type_;
    using ram_indexes_t = ram_indexes_type_;
    using device_executor_t = typename vram_indexes_t::executor_t;
    using host_executor_t = typename ram_indexes_t::executor_t;
    using traversal_context_t = typename ram_indexes_t::traversal_context_t;
    using refine_plan_t = typename ram_indexes_t::refine_plan_t;
    using result_t = reshard_report_t;
    static_assert(vram_indexes_t::vector_dtype_k == ram_indexes_t::vector_dtype_k,
                  "Rows cross as stored, so both residencies keep one dtype");
    static_assert(std::is_same_v<typename vram_indexes_t::key_t, typename ram_indexes_t::key_t>,
                  "Keys cross as stored, so both residencies keep one key");

    vram_nvidia_reshard_plan() noexcept = default;
    vram_nvidia_reshard_plan(vram_nvidia_reshard_plan&& other) noexcept
        : refining_(std::move(other.refining_)), columns_(std::move(other.columns_)),
          members_(std::move(other.members_)), bins_(std::move(other.bins_)), folds_(std::move(other.folds_)),
          bin_tables_(std::move(other.bin_tables_)), fold_tables_(std::move(other.fold_tables_)),
          arenas_(std::move(other.arenas_)), walks_(std::move(other.walks_)), moves_(std::move(other.moves_)),
          sources_(std::move(other.sources_)), copied_(other.copied_), moved_entries_(other.moved_entries_),
          folded_(other.folded_), fold_step_(other.fold_step_) {}
    vram_nvidia_reshard_plan& operator=(vram_nvidia_reshard_plan&&) = delete;
    vram_nvidia_reshard_plan(vram_nvidia_reshard_plan const&) = delete;
    vram_nvidia_reshard_plan& operator=(vram_nvidia_reshard_plan const&) = delete;

    /** Reopens every source still pending; the refine plan reopens the target. */
    ~vram_nvidia_reshard_plan() noexcept { release_sources_(); }

    /**
     *  @brief Drives the fold's pending steps, then copies the pending sources; @c cancelled_k
     *      means a later call continues at the next step.
     *
     *  A source failing to copy stays pending and closed, with every later one, for the next call.
     *
     *  @param[in,out] device_executor The streams the plan was opened over.
     *  @param[in,out] host_executor The threads the plan was opened over.
     *  @param[in,out] traversals The caller's context of every host thread, which @ref finish heals
     *      on; the call checks their count.
     *  @param[in] on_visited Fires once the re-selection and once the merge finished, with the rows
     *      folded so far and the rows moving; a @c cancel_k answer stops before the next step.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The plan is empty or finished.
     *  - @c config_mismatch_k The @p traversals are not one per host thread, or a source's rows
     *    are never copied.
     *  - @c contended_k Another call holds either executor or a source's gate, or a target shard
     *    has a batch or load in flight.
     *  - @c overflow_k The copied rows pass a target shard's ceiling.
     */
    template <typename progress_type_ = dummy_progress_t>
    status_t run(device_executor_t& device_executor, host_executor_t& host_executor,
                 std::span<traversal_context_t> traversals, progress_type_&& on_visited = {}) noexcept {
        ram_indexes_t* const target = refining_.owner_;
        if (!target) return status_code_t::uninitialized_k;
        if (host_executor.size() != traversals.size()) return status_code_t::config_mismatch_k;
        auto [device_claim, device_status] = device_executor.claim();
        if (failed(device_status)) return device_status;
        auto [host_claim, host_status] = host_executor.claim();
        if (failed(host_status)) return host_status;
        if (status_t const folded = fold_(on_visited); failed(folded)) return folded;
        if (status_t const copied = copy_pending_(*target, device_executor, host_executor); failed(copied))
            return copied;
        // The fold linked every bin, so each target shard's round runs in `finish`.
        if (refining_.shard_plans_.empty()) return refining_.open_shards_();
        return status_code_t::success_k;
    }

    /**
     *  @brief Heals on the caller's @p traversals, one per host thread, reopens the target and
     *      reports. A plan whose sources have not all been copied heals nothing.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The plan is empty or finished, or @p host_executor holds no pool or no
     *    workers.
     *  - @c config_mismatch_k The @p traversals hold other than one context per thread.
     *  - @c contended_k Another call holds @p host_executor, or its pool runs another dispatch.
     *  - @c overflow_k A queue capacity wraps when rounded.
     */
    expected<result_t> finish(host_executor_t& host_executor, std::span<traversal_context_t> traversals) noexcept {
        result_t result;
        ram_indexes_t* const target = refining_.owner_;
        if (!target) return {result, status_code_t::uninitialized_k};
        result.source_shards = moves_.size();
        result.moved_entries = moved_entries_;
        release_sources_();
        auto [graph, status] = refining_.close_(host_executor, traversals);
        result.graph = graph;
        result.graph += folded_;
        for (std::size_t shard = 0; shard != target->shards_count(); ++shard)
            if (target->shard(shard).size()) ++result.target_shards;
        return {result, status};
    }

    /** The phase the plan is in: the moves' while a source is pending, then the target's. */
    phase_t phase() const noexcept { return copied_ != sources_.size() ? phase_t::copy_k : refining_.phase(); }

    /** The sources the plan moves out, in the order they were named. */
    std::span<vram_indexes_t* const> sources() const noexcept { return to_span(sources_); }

  private:
    template <typename other_vram_type_, typename other_ram_type_>
    friend expected<vram_nvidia_reshard_plan<other_vram_type_, other_ram_type_>> plan_reshard(
        std::span<other_vram_type_* const>, other_ram_type_&, cuda_executor_t&, typename other_ram_type_::executor_t&,
        reshard_config_t const&) noexcept;
    template <typename other_vram_type_, typename other_ram_type_, typename progress_type_>
    friend expected<reshard_report_t> reshard(std::span<other_vram_type_* const>, other_ram_type_&, cuda_executor_t&,
                                              typename other_ram_type_::executor_t&, reshard_config_t const&,
                                              progress_type_&&) noexcept;

    using vram_index_t = typename vram_indexes_t::index_t;
    using vram_shard_t = typename vram_indexes_t::shard_t;
    using fanout_t = typename vram_indexes_t::fanout_t;
    using walk_context_t = typename vram_indexes_t::traversal_context_t;
    using ram_index_t = typename ram_indexes_t::index_t;
    using ram_shard_t = typename ram_indexes_t::shard_t;
    using ram_load_plan_t = typename ram_index_t::load_plan_t;

    /** A host shard and a device shard never share a placement, so every target shard ranks as
     *  another placement's. */
    struct placement_of_t {
        static bool operator()(ram_shard_t const&) noexcept { return false; }
        static bool operator()(vram_shard_t const&) noexcept { return true; }
    };

    /** One bin: the run of @c members_ from @c first, shards of one source going side by side into
     *  one target shard in their move order, and the first of its members' fold states, which only
     *  a folding bin holds. */
    struct bin_t {
        std::size_t first = 0;
        std::size_t count = 0;
        std::size_t state = 0;
    };

    /** The fold's steps, the last one copying what it linked. */
    enum class fold_step_t : u8_t { cross_k, reselect_k, merge_k, copy_k };

    explicit vram_nvidia_reshard_plan(forkunion_allocator_t allocator) noexcept
        : refining_(allocator), columns_(allocator), members_(allocator), bins_(allocator), folds_(allocator),
          bin_tables_(allocator), fold_tables_(allocator), arenas_(allocator), walks_(allocator), moves_(allocator),
          sources_(allocator) {}

    /** Bytes one row of @p index takes in the host columns: its packed vector, then its
     *  neighbors. */
    static std::size_t staged_row_bytes_(vram_index_t const& index) noexcept {
        return packed_bytes(vram_indexes_t::vector_dtype_k, index.dimensions()) +
               index.connectivity() * sizeof(node_id_t);
    }

    /** Low bits a bin ID of a bin of @p shards shards, two at least, keeps a shard's row in. */
    static u32_t row_bits_(std::size_t shards) noexcept { return 32u - static_cast<u32_t>(std::bit_width(shards - 1)); }

    /** Matches a row of a bin of @p shards shards holds from each other shard: a row of
     *  @p connectivity cross matches split evenly, which @c cut_bins_ keeps at one at least, so the
     *  cross results fit a row and a fold warp caches what a re-selection does. */
    static u32_t cross_count_(std::size_t shards, std::size_t connectivity) noexcept {
        return static_cast<u32_t>(connectivity / (shards - 1));
    }

    /** A source shard as a sharded index and its place in that index's shards. */
    struct located_shard_t {
        vram_indexes_t* indexes = nullptr;
        std::size_t shard = 0;
    };

    /** The source holding the source shard @p global numbers across the sources in order, and the
     *  shard's place in it, counted from the last source, since a copied one may reshape. */
    located_shard_t locate_(std::size_t global) const noexcept {
        std::size_t source = sources_.size(), first = moves_.size();
        while (global < first) first -= sources_[--source]->shards_.size();
        return {sources_[source], global - first};
    }

    /** The source shard @p global numbers across the sources in order. */
    vram_shard_t& shard_at_(std::size_t global) const noexcept {
        located_shard_t const located = locate_(global);
        return located.indexes->shards_[located.shard];
    }

    /** The executor's stream on the device of the source shard @p global numbers. */
    typename device_executor_t::stream_t& stream_at_(device_executor_t& executor, std::size_t global) const noexcept {
        located_shard_t const located = locate_(global);
        return executor.stream(util::stream_of(located.indexes->shards_, executor, located.shard));
    }

    /** Rows the members of @p bin hold together. */
    std::size_t bin_rows_(bin_t const& bin) const noexcept {
        std::size_t rows = 0;
        for (std::size_t member = bin.first; member != bin.first + bin.count; ++member)
            rows += shard_at_(members_[member]).index->size();
        return rows;
    }

    /** Validates @p sources against @p target, closes the target and every source, each under its
     *  own gate, packs every source shard into the target under the tighter of
     *  @p config.shard_capacity and the target's own bound, cuts the moves into bins, and sizes
     *  the host columns for the widest bin and every folding bin's buffers and contexts. */
    static expected<vram_nvidia_reshard_plan> open_(std::span<vram_indexes_t* const> sources, ram_indexes_t& target,
                                                    device_executor_t& device_executor,
                                                    host_executor_t const& host_executor,
                                                    reshard_config_t const& config) noexcept {
        if (sources.empty()) return {{}, status_code_t::invalid_argument_k};
        for (std::size_t position = 0; position != sources.size(); ++position) {
            if (!sources[position]) return {{}, status_code_t::invalid_argument_k};
            for (std::size_t earlier = 0; earlier != position; ++earlier)
                if (sources[earlier] == sources[position]) return {{}, status_code_t::invalid_argument_k};
        }
        if (!target.shards_count() || !host_executor.size()) return {{}, status_code_t::uninitialized_k};
        vram_indexes_t const* shaped = sources.front();
        for (std::size_t position = 0; position != sources.size(); ++position) {
            vram_indexes_t const* source = sources[position];
            if (source->kernel() != target.kernel() || source->dimensions() != target.dimensions() ||
                source->connectivity() != target.connectivity())
                return {{}, status_code_t::config_mismatch_k};
            if (status_t const kept = source->status(); failed(kept)) return {{}, kept};
            if (source->shards_.empty()) return {{}, status_code_t::uninitialized_k};
            if (!fanout_t::pairs_with(source->shards_, device_executor)) return {{}, status_code_t::config_mismatch_k};
            if (!shaped->capacity()) shaped = source;
        }
        // Zero, or anything past the target's own bound, means that bound.
        std::size_t const capacity = config.shard_capacity && config.shard_capacity < target.shard_capacity()
                                         ? config.shard_capacity
                                         : target.shard_capacity();

        vram_nvidia_reshard_plan plan {target.shards_.allocator()};
        refine_plan_t& refining = plan.refining_;
        if (status_t const closed = target.close_gated_(); failed(closed)) return {{}, closed};
        refining.owner_ = &target;
        refining.config_.expansion_factor = config.refine.expansion_factor;
        refining.config_.cache_bytes = config.refine.cache_bytes ? config.refine.cache_bytes
                                                                 : host_executor.cache_bytes_per_core();
        if (failed(plan.sources_.reserve_exactly(sources.size()))) return {{}, status_code_t::out_of_memory_k};
        for (std::size_t closing = 0; closing != sources.size(); ++closing)
            if (status_t const closed = sources[closing]->close_gated_(); failed(closed)) {
                while (closing) sources[--closing]->shards_.reopen();
                return {{}, closed};
            }
        for (vram_indexes_t* source : sources) plan.sources_.push_back_reserved(source);

        // Closed, the sources hold still, so their shards are what the moves pack.
        std::size_t count = 0;
        for (vram_indexes_t const* source : sources) {
            count += source->shards_.size();
            plan.moved_entries_ += source->size();
        }
        if (failed(plan.moves_.resize(count))) return {{}, status_code_t::out_of_memory_k};
        auto source_shard = [&](std::size_t from) noexcept -> vram_shard_t const& { return plan.shard_at_(from); };
        auto open = [&]() noexcept {
            // The target is sealed, so the shard generation opens closed like the rest, past the
            // seal.
            return target.shards_.open_shard_generation_past_seal_(
                target.shards_.open_shard_generation(),
                [&target](ram_shard_t const& built) noexcept { return target.build_shard_(built); });
        };
        if (status_t const packed = target.shards_.pack(to_writable_span(plan.moves_), 0, capacity, source_shard,
                                                        placement_of_t {}, rank_first_fit, open);
            failed(packed))
            return {{}, packed};
        std::size_t const shards = target.shards_.size();
        if (failed(refining.shard_plans_.reserve_exactly(shards)) || failed(refining.cursors_.resize(shards)))
            return {{}, status_code_t::out_of_memory_k};
        if (status_t const binned = plan.cut_bins_(shards); failed(binned)) return {{}, binned};
        if (status_t const opened = plan.open_folds_(device_executor, *shaped); failed(opened)) return {{}, opened};
        return {std::move(plan), status_code_t::success_k};
    }

    /** Cuts the moves into bins: every source's non-empty shards going into one of the @p shards
     *  target shards, in move order, each bin closed once its widest shard outgrows the row bits
     *  one more member would leave, or once one more would leave each other member no slot of a
     *  row; then sizes the host columns for the widest bin. */
    status_t cut_bins_(std::size_t shards) noexcept {
        std::size_t const count = moves_.size();
        if (failed(members_.reserve_exactly(count)) || failed(bins_.reserve_exactly(count)))
            return status_code_t::out_of_memory_k;
        std::size_t first = 0;
        for (vram_indexes_t const* source : sources_) {
            std::size_t const source_shards = source->shards_.size(), connectivity = source->connectivity();
            for (std::size_t into = 0; into != shards; ++into) {
                bin_t bin {members_.size(), 0};
                std::size_t widest = 0;
                for (std::size_t from = first; from != first + source_shards; ++from) {
                    std::size_t const rows = source->shards_[from - first].index->size();
                    if (moves_[from].into != into || !rows) continue;
                    if (bin.count && ((max_of(widest, rows) >> row_bits_(bin.count + 1)) || connectivity < bin.count)) {
                        bins_.push_back_reserved(bin);
                        bin = {members_.size(), 0}, widest = 0;
                    }
                    members_.push_back_reserved(from);
                    widest = max_of(widest, rows), ++bin.count;
                }
                if (bin.count) bins_.push_back_reserved(bin);
            }
            first += source_shards;
        }
        std::size_t staged_bytes = 0;
        for (bin_t const& bin : bins_)
            staged_bytes = max_of(staged_bytes,
                                  bin_rows_(bin) * staged_row_bytes_(*shard_at_(members_[bin.first]).index));
        return failed(columns_.resize_uninitialized(staged_bytes)) ? status_code_t::out_of_memory_k
                                                                   : status_code_t::success_k;
    }

    /**
     *  @brief Grants every folding bin's devices its members' storage, then builds each member's
     *      walk context on its device's stream and its buffer and tables, mapped for every device
     *      of the bin; a bin of one member folds nothing and holds none of them.
     *
     *  A member's buffer holds its copy of the bin's shard table and fold table, then its fold
     *  rows, its picks and its links, @b [rows,connectivity] each, then the heads of its chains
     *  onto every other member, one run per member in bin order.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k A device of a bin that cannot reach another member's storage.
     */
    status_t open_folds_(device_executor_t& device_executor, vram_indexes_t const& shaped) noexcept {
        std::size_t states = 0;
        for (bin_t& bin : bins_)
            if (bin.count > 1) bin.state = states, states += bin.count;
        if (failed(folds_.reserve_exactly(states)) || failed(bin_tables_.resize(states)) ||
            failed(fold_tables_.resize(states)) || failed(arenas_.reserve_exactly(states)) ||
            failed(walks_.reserve_exactly(states)))
            return status_code_t::out_of_memory_k;
        std::size_t const connectivity = shaped.connectivity();
        for (bin_t const& bin : bins_) {
            if (bin.count == 1) continue;
            std::bitset<gpu_devices_capacity_k> devices;
            for (std::size_t member = bin.first; member != bin.first + bin.count; ++member) {
                std::size_t const device = static_cast<std::size_t>(
                    shard_at_(members_[member]).index->device_specs().ordinal);
                if (device >= devices.size()) return status_code_t::config_mismatch_k;
                devices[device] = true;
            }
            std::size_t const rows = bin_rows_(bin);
            std::size_t const table_bytes = bin.count * (sizeof(vram_bin_shard_t) + sizeof(vram_fold_shard_t));
            vram_search_config_t search;
            search.expansion_factor = refining_.config_.expansion_factor;
            search.count = cross_count_(bin.count, connectivity);
            std::size_t first = 0;
            for (std::size_t member = bin.first; member != bin.first + bin.count; ++member) {
                vram_index_t& index = *shard_at_(members_[member]).index;
                std::size_t const own_rows = index.size(), state = bin.state + member - bin.first;
                int const device = index.device_specs().ordinal;
                // Every device of the bin scores this member's vectors and norms.
                if (status_t const granted = index.grant_(devices); failed(granted)) return granted;
                if (failed(cuda_vendor_t::select(index.api(), device))) return status_code_t::device_k;
                // The member's searches by the bin's other rows, then the fold's slices, if shared
                // memory cannot hold them.
                // A search or a fold slice past 32 bits is refused before any arena is reserved.
                std::size_t const search_bytes = index.traversal_memory_usage(
                    min_of(vram_indexes_t::window_rows_k, rows), search);
                u32_t const fold_slice_bytes =
                    gpu_arena_shape(0, 0, index.build_scratch_bytes_per_warp(index.core().reselection_nodes_()))
                        .template slice_bytes<node_id_t>();
                if (!search_bytes || fold_slice_bytes == (std::numeric_limits<u32_t>::max)())
                    return status_code_t::overflow_k;
                std::size_t const walk_bytes = search_bytes +
                                               std::size_t {index.device_specs().multiprocessor_count} *
                                                   vram_index_t::kernels_t::resident_blocks_(
                                                       vram_dense_kernel_t::fold_k, 0) *
                                                   vram_warps_per_block_k * fold_slice_bytes +
                                               default_alignment_k;
                typename device_executor_t::stream_t& stream = stream_at_(device_executor, members_[member]);
                arenas_.push_back_reserved(
                    typename device_executor_t::scratch_t::arena_t {stream.memory.arena.upstream()});
                if (failed(arenas_.back().reserve_exactly(walk_bytes))) return status_code_t::out_of_memory_k;
                walks_.push_back_reserved(
                    walk_context_t {typename walk_context_t::allocator_t {arenas_.back(), stream}});
                if (!walks_.back()) return status_code_t::out_of_memory_k;

                std::size_t const row_words = own_rows * connectivity;
                std::size_t const bytes = table_bytes + (3 * row_words + rows - own_rows) * sizeof(u32_t);
                folds_.push_back_reserved(
                    cuda_virtual_memory_allocator<byte_t> {index.api(), index.extensions(), device});
                cuda_virtual_memory_allocator<byte_t>& buffer = folds_.back();
                if (status_t const granted = buffer.grant(devices); failed(granted)) return granted;
                if (failed(buffer.reserve_range(bytes)) || failed(buffer.commit(bytes)))
                    return status_code_t::out_of_memory_k;
                vram_flat_storage_t const storage = index.core().storage();
                u32_t* const neighbors = advance_bytes<u32_t>(buffer.base(), table_bytes);
                bin_tables_[state] = {storage.vectors, storage.norms, neighbors, static_cast<u32_t>(first),
                                      static_cast<u32_t>(own_rows)};
                fold_tables_[state] = {storage.neighbors, neighbors + row_words, neighbors + 2 * row_words,
                                       neighbors + 3 * row_words};
                first += own_rows;
            }
        }
        return status_code_t::success_k;
    }

    /** The fold launch of the shard at @p place in @p bin for @p phase, over its copies of the
     *  bin's tables. */
    vram_fold_t fold_launch_(bin_t const& bin, std::size_t place, vram_fold_step_t step) const noexcept {
        vram_index_t const& index = *shard_at_(members_[bin.first + place]).index;
        vram_bin_shard_t const* const bin_shards = reinterpret_cast<vram_bin_shard_t const*>(
            folds_[bin.state + place].base());
        vram_fold_t fold;
        fold.storage = index.core().storage();
        fold.bin_shards = bin_shards;
        fold.fold_shards = reinterpret_cast<vram_fold_shard_t const*>(bin_shards + bin.count);
        fold.shards_count = static_cast<u32_t>(bin.count);
        fold.shard = static_cast<u32_t>(place);
        fold.row_bits = row_bits_(bin.count);
        fold.cross_count = cross_count_(bin.count, index.connectivity());
        fold.selection_nodes = index.core().reselection_nodes_();
        fold.step = step;
        return fold;
    }

    /** Queues the cross step of member @p place of @p bin: its tables, its empty heads, and its
     *  searches of every other member on its device, writing the matches into its picks. */
    status_t queue_cross_(bin_t const& bin, std::size_t place, vram_search_config_t const& search) noexcept {
        vram_index_t& index = *shard_at_(members_[bin.first + place]).index;
        std::size_t const connectivity = index.connectivity();
        walk_context_t& walk = walks_[bin.state + place];
        vram_bin_shard_t* const bin_shards = reinterpret_cast<vram_bin_shard_t*>(folds_[bin.state + place].base());
        vram_fold_shard_t* const fold_shards = reinterpret_cast<vram_fold_shard_t*>(bin_shards + bin.count);
        vram_fold_shard_t const& own = fold_tables_[bin.state + place];
        std::size_t const heads = bin_rows_(bin) - index.size();
        if (failed(cuda_vendor_t::copy(walk.api(), bin_shards, &bin_tables_[bin.state],
                                       bin.count * sizeof(vram_bin_shard_t), walk.stream())) ||
            failed(cuda_vendor_t::copy(walk.api(), fold_shards, &fold_tables_[bin.state],
                                       bin.count * sizeof(vram_fold_shard_t), walk.stream())) ||
            failed(cuda_vendor_t::fill(walk.api(), own.heads, 0xFF, heads * sizeof(u32_t), walk.stream())))
            return status_code_t::device_k;

        vram_flat_storage_t const storage = index.core().storage();
        std::size_t const rows = index.size();
        rows_view_t const vectors {storage.vectors, rows, index.dimensions(), index.row_bytes(),
                                   vram_indexes_t::vector_dtype_k};
        nk::matrix_span<node_id_t> const picks {own.picks, rows, connectivity};
        for (std::size_t other = 0; other != bin.count; ++other) {
            if (other == place) continue;
            vram_index_t& searched = *shard_at_(members_[bin.first + other]).index;
            walk_context_t& searching = walks_[bin.state + other];
            std::size_t const block = other - (other > place);
            if (failed(cuda_vendor_t::select(searching.api(), searching.device()))) return status_code_t::device_k;
            std::size_t const column = block * search.count;
            for (std::size_t first = 0; first < rows; first += vram_indexes_t::window_rows_k) {
                std::size_t const window = min_of(vram_indexes_t::window_rows_k, rows - first);
                rows_view_t const queries = vectors.slice(first, window);
                nk::matrix_span<node_id_t> const found =
                    picks[nk::range(first, first + window), nk::range(column, column + search.count), nk::slice];
                if (status_t const searched_status = searched
                                                         .search(queries, found, {}, {},
                                                                 {.expansion_factor = search.expansion_factor},
                                                                 searching, completion_t::deferred_k)
                                                         .status;
                    failed(searched_status))
                    return searched_status;
            }
        }
        return status_code_t::success_k;
    }

    /** Queues the current step on every folding bin's members: the tables, the empty heads and
     *  every member's searches of the others for the cross step, one fold launch per member for
     *  the others. Stops at the first refusal. */
    status_t queue_step_() noexcept {
        for (bin_t const& bin : bins_) {
            if (bin.count == 1) continue;
            vram_search_config_t search;
            search.expansion_factor = refining_.config_.expansion_factor;
            search.count = cross_count_(bin.count, shard_at_(members_[bin.first]).index->connectivity());
            for (std::size_t place = 0; place != bin.count; ++place) {
                vram_index_t& index = *shard_at_(members_[bin.first + place]).index;
                walk_context_t& walk = walks_[bin.state + place];
                if (failed(cuda_vendor_t::select(walk.api(), walk.device()))) return status_code_t::device_k;
                if (fold_step_ != fold_step_t::cross_k) {
                    vram_fold_step_t const step = fold_step_ == fold_step_t::reselect_k ? vram_fold_step_t::reselect_k
                                                                                        : vram_fold_step_t::merge_k;
                    if (status_t const launched = index.core().kernels().launch_fold_(
                            index.core(), fold_launch_(bin, place, step), walk);
                        failed(launched))
                        return launched;
                    continue;
                }
                if (status_t const queued = queue_cross_(bin, place, search); failed(queued)) return queued;
            }
        }
        return status_code_t::success_k;
    }

    /** Drives the fold's pending steps, each queued on every folding bin and awaited on every
     *  member's context before the next, so a step reads only what the last one finished; the
     *  tallies of the re-selection and the merge enter the report. A step failing partway leaves
     *  some members past it, so the fold restarts at the cross step, which refills every head and
     *  pick. */
    template <typename progress_type_>
    status_t fold_(progress_type_& on_visited) noexcept {
        while (fold_step_ != fold_step_t::copy_k) {
            status_t const queued = queue_step_();
            // Every launch queued so far finishes before anything returns, as the buffers die with
            // the plan.
            status_t waited = status_code_t::success_k;
            for (walk_context_t& walk : walks_) {
                status_t const drained = walk.wait();
                if (failed(drained)) walk.allocator().arena().abandon();
                if (succeeded(waited)) waited = drained;
            }
            if (failed(queued) || failed(waited)) {
                fold_step_ = fold_step_t::cross_k;
                return failed(queued) ? queued : waited;
            }
            // The cross step only searches, so only the re-selection and the merge count.
            for (bin_t const& bin : bins_) {
                if (fold_step_ == fold_step_t::cross_k || bin.count == 1) continue;
                for (std::size_t place = 0; place != bin.count; ++place) {
                    vram_telemetry_block_t const spent = walks_[bin.state + place].spent();
                    folded_.traversal_stats.computed_distances += spent.scored;
                    folded_.changed_nodes += spent.changed_nodes;
                    if (fold_step_ == fold_step_t::reselect_k)
                        folded_.reselected_nodes += shard_at_(members_[bin.first + place]).index->size();
                }
            }
            fold_step_ = static_cast<fold_step_t>(std::to_underlying(fold_step_) + 1);
            if (on_visited(folded_.reselected_nodes, moved_entries_) == continuation_t::cancel_k)
                return status_code_t::cancelled_k;
        }
        return status_code_t::success_k;
    }

    /** Copies every pending source into @p target, each source's moves the run of them its
     *  shards number. */
    status_t copy_pending_(ram_indexes_t& target, device_executor_t& device_executor,
                           host_executor_t& host_executor) noexcept {
        // Counted from the last source, since a copied one may reshape.
        std::size_t first = moves_.size();
        for (std::size_t source = copied_; source != sources_.size(); ++source)
            first -= sources_[source]->shards_.size();
        for (; copied_ != sources_.size(); ++copied_) {
            vram_indexes_t& source = *sources_[copied_];
            std::size_t const count = source.shards_.size();
            if (status_t const copied = copy_(target, source, first, device_executor, host_executor); failed(copied))
                return copied;
            // Emptied, the source takes insertions again at once.
            source.shards_.reopen();
            first += count;
        }
        return status_code_t::success_k;
    }

    /**
     *  @brief Copies every row of @p source, whose shards number from @p first across the sources,
     *      where the moves put it, and consumes it.
     *
     *  The source's gate and every other fallible step come first, then the copies, then one commit
     *  bracket publishes and the source shards enter the plan's parts. Every target shard claims
     *  all the rows it takes up front, so a failure before publication releases them. Each bin then
     *  crosses to the host columns side by side: every member's save plan stages its vectors and
     *  neighbors on its device's stream, a folding bin's fold rows replace the neighbors, already
     *  in the bin's dense ID space, and the target shard's load tasks covering the bin copy out of
     *  the columns on the host threads, the keys beside them. Once every bin was copied, the target
     *  files the keys and publishes them with the rows, and the source forgets its rows in place
     *  inside its window.
     */
    status_t copy_(ram_indexes_t& target, vram_indexes_t& source, std::size_t first, device_executor_t& device_executor,
                   host_executor_t& host_executor) noexcept {
        std::size_t const shards = refining_.cursors_.size();
        if (!source.size()) return status_code_t::success_k;
        std::span<shard_move_t const> const moves = to_span(moves_).subspan(first, source.shards_.size());
        // The source empties once its rows are copied, so its gate comes before anything that a
        // refusal might undo.
        typename vram_indexes_t::unique_lock_t const emptying {source.gate_, std::try_to_lock};
        if (!emptying) return {status_code_t::contended_k, "A call holds the reshard source"};

        std::size_t const sources = moves.size();
        growing_buffer<ram_load_plan_t, forkunion_allocator_t> plans {target.shards_.allocator()};
        growing_buffer<std::size_t, forkunion_allocator_t> cursors {target.shards_.allocator()};
        if (failed(plans.reserve_exactly(shards)) || failed(cursors.resize(shards)))
            return status_code_t::out_of_memory_k;
        for (std::size_t into = 0; into != shards; ++into) {
            std::size_t rows = 0;
            for (std::size_t from = 0; from != sources; ++from)
                if (moves[from].into == into) rows += source.shards_[from].index->size();
            auto [plan, status] = target.shards_[into].index->plan_load(rows);
            if (failed(status)) return status;
            plans.push_back_reserved(std::move(plan));
        }

        std::size_t const connectivity = source.connectivity();
        std::size_t const vectors_row_bytes = packed_bytes(vram_indexes_t::vector_dtype_k, source.dimensions());
        std::size_t const neighbors_row_bytes = connectivity * sizeof(node_id_t);
        for (bin_t const& bin : bins_) {
            if (members_[bin.first] < first || members_[bin.first] >= first + sources) continue;
            std::size_t const into = moves[members_[bin.first] - first].into;
            node_id_t const rows = static_cast<node_id_t>(bin_rows_(bin));
            node_id_t first_node = plans[into].base;
            for (std::size_t earlier = 0; earlier != members_[bin.first] - first; ++earlier)
                if (moves[earlier].into == into)
                    first_node += static_cast<node_id_t>(source.shards_[earlier].index->size());
            iota_view<node_id_t> const target_nodes {first_node, static_cast<node_id_t>(first_node + rows)};
            byte_t* const vectors = columns_.data();
            byte_t* const neighbors = vectors + rows * vectors_row_bytes;

            node_id_t offset = 0;
            for (std::size_t member = bin.first; member != bin.first + bin.count; ++member) {
                std::size_t const from = members_[member] - first;
                vram_shard_t const& from_slot = source.shards_[from];
                node_id_t const part_rows = static_cast<node_id_t>(from_slot.index->size());
                typename vram_index_t::columns_t const staged {
                    bytes_of(vectors + offset * vectors_row_bytes, part_rows * vectors_row_bytes),
                    bytes_of(neighbors + offset * neighbors_row_bytes, part_rows * neighbors_row_bytes),
                    {}};
                typename device_executor_t::stream_t& stream = device_executor.stream(
                    util::stream_of(source.shards_, device_executor, from));
                if (status_t const entered = fanout_t::enter(source.shards_, from); failed(entered)) return entered;
                auto [saving, save_status] = from_slot.index->plan_save(staged, synchronization_t::immutable_k, stream);
                if (failed(save_status)) return save_status;
                for (typename vram_index_t::save_plan_t::task_t const task : saving.tasks())
                    if (status_t const saved = saving.save(task); failed(saved)) return saved;
                if (status_t const saved = saving.finish(); failed(saved)) return saved;
                // A folding bin's own rows replace the live ones the save staged.
                std::size_t const state = bin.state + member - bin.first;
                if (bin.count > 1 && (failed(cuda_vendor_t::copy(walks_[state].api(), staged.neighbors.data(),
                                                                 bin_tables_[state].neighbors, staged.neighbors.size(),
                                                                 walks_[state].stream())) ||
                                      failed(walks_[state].wait())))
                    return status_code_t::device_k;
                offset += part_rows;
            }

            // A target task is one storage chunk, which may straddle this bin and its neighbors.
            typename ram_index_t::columns_view_t const view {
                bytes_of(static_cast<byte_t const*>(vectors), rows * vectors_row_bytes),
                bytes_of(static_cast<byte_t const*>(neighbors), rows * neighbors_row_bytes),
                {}};
            auto copy_task = [&](std::size_t shard, typename ram_load_plan_t::task_t const& chunk,
                                 std::size_t) noexcept -> status_t {
                if (shard != into) return status_code_t::success_k;
                typename ram_load_plan_t::task_t task = chunk;
                task.index_nodes = {max_of(chunk.index_nodes.first, target_nodes.first),
                                    min_of(chunk.index_nodes.bound, target_nodes.bound)};
                if (task.index_nodes.first >= task.index_nodes.bound) return status_code_t::success_k;
                task.source_nodes = {static_cast<node_id_t>(task.index_nodes.first - target_nodes.first),
                                     static_cast<node_id_t>(task.index_nodes.bound - target_nodes.first)};
                auto part_of = [&](std::size_t member) noexcept -> vram_shard_t const& {
                    return source.shards_[members_[member] - first];
                };
                // The bin's rows ascend, so the member holding each only moves forward.
                std::size_t member = bin.first;
                node_id_t member_first = 0;
                return plans[into].load(task, view, {0, rows}, [&](node_id_t row) noexcept {
                    while (row - member_first >= part_of(member).index->size())
                        member_first += static_cast<node_id_t>(part_of(member++).index->size());
                    typename vram_index_t::keyed_t const& member_keys = part_of(member).index->keys();
                    return member_keys[row - member_first];
                });
            };
            std::memset(cursors.data(), 0, shards * sizeof(std::size_t));
            if (status_t const loaded = target.drain_tasks_(plans, to_writable_span(cursors), host_executor, copy_task);
                failed(loaded))
                return loaded;
        }

        // Every bin was copied, so no plan refuses, and every run filed its keys as it settled; the
        // bracket shows a search every shard's rows with their keys or none.
        auto publish = [&]() noexcept -> status_t {
            for (ram_load_plan_t& plan : plans)
                if (status_t const finished = plan.finish(); failed(finished)) return finished;
            return status_code_t::success_k;
        };
        target.shards_.begin_commit();
        status_t const published = publish();
        target.shards_.end_commit();
        if (failed(published)) return published;
        source.shards_.begin_window();
        source.clear_();
        source.shards_.end_window();
        return status_code_t::success_k;
    }

    /** Reopens every source still pending, each closed at planning; the plan holds none after. */
    void release_sources_() noexcept {
        for (std::size_t pending = copied_; pending < sources_.size(); ++pending) sources_[pending]->shards_.reopen();
        copied_ = sources_.size();
    }

    /** Runs and finishes the plan on host contexts carved for the call: the one-shot
     *  @ref reshard. */
    template <typename progress_type_>
    expected<result_t> drive_(device_executor_t& device_executor, host_executor_t& host_executor,
                              progress_type_& on_visited) noexcept {
        typename ram_indexes_t::carved_traversals_t traversals {
            arena_allocator<traversal_context_t, forkunion_allocator_t>(host_executor.arena(0))};
        if (status_t const carved = refining_.owner_->carve_traversals_(traversals, host_executor); failed(carved))
            return {{}, carved};
        status_t const ran = run(device_executor, host_executor, to_writable_span(traversals), on_visited);
        auto const [result, finish_status] = finish(host_executor, to_writable_span(traversals));
        return {result, failed(finish_status) ? finish_status : ran};
    }

    /** The target's per-shard rounds, which link the moved rows in. */
    refine_plan_t refining_;

    /** One bin's packed vectors, then its neighbors, sized at planning for the widest, which every
     *  bin crosses to the host through. */
    growing_buffer<byte_t, forkunion_allocator_t> columns_ {forkunion_allocator_t {}};

    /** Every non-empty source shard, numbered across the sources, in bin order. */
    growing_buffer<std::size_t, forkunion_allocator_t> members_ {forkunion_allocator_t {}};

    /** The bins, each a run of @c members_; one of a single member folds nothing and holds no
     *  fold state. */
    growing_buffer<bin_t, forkunion_allocator_t> bins_ {forkunion_allocator_t {}};

    /** Every folding member's fold buffer on its device, mapped for every device of its bin, from
     *  its bin's state on; the tables, runs and contexts below are laid out alike. */
    growing_buffer<cuda_virtual_memory_allocator<byte_t>, forkunion_allocator_t> folds_ {forkunion_allocator_t {}};

    /** Every folding member's entries of its bin's shard table and fold table, as the cross step
     *  uploads them into each member's buffer. */
    growing_buffer<vram_bin_shard_t, forkunion_allocator_t> bin_tables_ {forkunion_allocator_t {}};
    growing_buffer<vram_fold_shard_t, forkunion_allocator_t> fold_tables_ {forkunion_allocator_t {}};

    /** Every folding member's run of device scratch on its stream, and the context its searches and
     *  fold launches ride; the runs die after the contexts carved from them. */
    growing_buffer<typename device_executor_t::scratch_t::arena_t, forkunion_allocator_t> arenas_ {
        forkunion_allocator_t {}};
    growing_buffer<walk_context_t, forkunion_allocator_t> walks_ {forkunion_allocator_t {}};

    /** One move per source shard, numbered across the sources, as the packing placed it. */
    growing_buffer<shard_move_t, forkunion_allocator_t> moves_ {forkunion_allocator_t {}};

    /** The sources, as the caller named them. */
    growing_buffer<vram_indexes_t*, forkunion_allocator_t> sources_ {forkunion_allocator_t {}};

    /** Sources copied so far. */
    std::size_t copied_ = 0;

    /** Source rows, every one of which changes shard. */
    std::size_t moved_entries_ = 0;

    /** The fold's re-selections and merges, as a refine counts them. */
    refine_report_t folded_;

    /** The fold's next step. */
    fold_step_t fold_step_ = fold_step_t::cross_k;
};

template <typename vram_indexes_type_, typename ram_indexes_type_>
expected<vram_nvidia_reshard_plan<vram_indexes_type_, ram_indexes_type_>> plan_reshard(
    std::span<vram_indexes_type_* const> sources, ram_indexes_type_& target, cuda_executor_t& device_executor,
    typename ram_indexes_type_::executor_t& host_executor, reshard_config_t const& config) noexcept {
    return vram_nvidia_reshard_plan<vram_indexes_type_, ram_indexes_type_>::open_(sources, target, device_executor,
                                                                                  host_executor, config);
}

template <typename vram_indexes_type_, typename ram_indexes_type_, typename progress_type_>
expected<reshard_report_t> reshard(std::span<vram_indexes_type_* const> sources, ram_indexes_type_& target,
                                   cuda_executor_t& device_executor,
                                   typename ram_indexes_type_::executor_t& host_executor,
                                   reshard_config_t const& config, progress_type_&& on_visited) noexcept {
    auto [plan, status] = plan_reshard(sources, target, device_executor, host_executor, config);
    if (failed(status)) return {{}, status};
    return plan.drive_(device_executor, host_executor, on_visited);
}

} // namespace unum::usearch::dense
