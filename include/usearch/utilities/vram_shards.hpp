/**
 *  @file include/usearch/utilities/vram_shards.hpp
 *  @author Ash Vardanian
 *  @date September 2, 2026
 *  @brief The fan-out an NVIDIA or AMD tower drives one batched read through: the executor's claim,
 *      one context per shard, one snapshot of every watermark, every shard queued before the first
 *      shard's stream merges them, and one sleeping wait before the host reads anything.
 *
 *  A tower builds one per call over its shard set and the caller's executor. Everything it calls
 *  on the device goes through @p vendor_type_, so every vendor's tower shares it as a component
 *  while keeping its own drivers.
 */
#pragma once

#include <span>    // `std::span` - the caller's rankings & the shards' staging
#include <utility> // `std::move`

#include <numkong/tensor.hpp> // `nk::matrix_span` - the rankings a batch writes

#include "usearch/utilities/types.hpp"
#include "usearch/utilities/ram_buffers.hpp" // `growing_buffer` - the batch's contexts & snapshot
#include "usearch/utilities/ram_device.hpp"  // `forkunion_allocator` - where the snapshot & the frame live
#include "usearch/utilities/ram_shards.hpp"  // `epoch_watch_t` - the epoch a submitted read started under

namespace unum::usearch::utilities {

/** The position of the stream on shard @p shard 's device in @p executor, or its size when it
 *  drives none there: the one pairing lookup every vendor's tower shares. */
template <typename shards_type_, typename executor_type_>
std::size_t stream_of(shards_type_ const& shards, executor_type_ const& executor, std::size_t shard) noexcept {
    return stream_on(executor, static_cast<std::size_t>(shards[shard].index->device_specs().ordinal));
}

/** A batched read submitted to its device and not waited on: the stream that runs its work last,
 *  the executor's claim the read keeps until that stream finished, and the epoch it read under. */
template <typename executor_type_>
struct submitted_search {
    typename executor_type_::stream_t* lead = nullptr;
    typename executor_type_::claim_t claim;
    epoch_watch_t watch;
};

/**
 *  @brief One batched read over every shard of a device tower: the executor's claim, a context per
 *      shard sized for the widest window, and one snapshot of the shards' visible entries, so every
 *      window reads the same entries.
 *
 *  @tparam shards_type_ The tower's @c shard_set.
 *  @tparam vendor_type_ The runtime the shards' devices answer to.
 *  @tparam shard_score_type_ The scores the shards' searches copy to the host, the shard's own
 *      distance unless a modality's search copies another.
 */
template <typename shards_type_, typename vendor_type_,
          typename shard_score_type_ = typename shards_type_::index_t::distance_t>
struct vram_shard_fanout {
    using shards_t = shards_type_;
    using vendor_t = vendor_type_;
    using shard_score_t = shard_score_type_;
    using index_t = typename shards_t::index_t;
    using key_t = typename shards_t::key_t;
    using node_id_t = typename shards_t::node_id_t;
    using executor_t = typename vendor_t::executor_t;
    using traversal_context_t = typename index_t::traversal_context_t;
    using persistent_traversals_t = growing_buffer<traversal_context_t*, forkunion_allocator_t>;
    using search_result_t = typename index_t::search_result_t;

    /** A fan-out of @p shards over @p executor, claimed and sized by @ref begin. */
    vram_shard_fanout(shards_t const& shards, executor_t& executor) noexcept
        : shards_(shards), executor_(executor), traversals_(host_allocator_of<traversal_context_t*>(executor)),
          visible_(host_allocator_of<node_id_t>(executor)), frame_(host_allocator_of<shard_match_t>(executor)) {}

#pragma region Pairing

    /** Whether @p executor drives a stream on every shard's device - shards sharing a device share
     *  its stream, and queue on it in order. */
    static bool pairs_with(shards_t const& shards, executor_t const& executor) noexcept {
        for (std::size_t shard = 0; shard != shards.size(); ++shard)
            if (stream_of(shards, executor, shard) == executor.size()) return false;
        return true;
    }

    /** Makes shard @p shard 's device current, since a launch fails on a stream of any other. */
    static status_t enter(shards_t const& shards, std::size_t shard) noexcept {
        status_t const selected = vendor_t::select(shards[shard].index->api(),
                                                   shards[shard].index->device_specs().ordinal);
        if (failed(selected)) return {selected.code, "Shard device could not be made current"};
        return selected;
    }

    /**
     *  @brief Points @p traversals at the executor's persistent contexts for the @p count shards
     *      from @p first, the k-th of them on a stream taking its k-th context, each stream's run
     *      sized for @p usage, so no two shards share scratch and a warm call opens none.
     *
     *  @p usage is the arguments of a shard's @c traversal_memory_usage. Safe only under the
     *  executor's claim, which keeps any other call from reserving, and so from moving, those
     *  persistent contexts.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The @p executor has no streams.
     */
    template <typename allocator_type_, typename... usage_types_>
    static status_t pair_persistent(shards_t const& shards, std::size_t first, std::size_t count,
                                    growing_buffer<traversal_context_t*, allocator_type_>& traversals,
                                    executor_t& executor, usage_types_ const&... usage) noexcept {
        std::size_t stream_at[gpu_devices_capacity_k];
        return pair_(shards, first, count, traversals, executor, walk_bytes_(shards, first, count, usage...),
                     stream_at);
    }

#pragma endregion Pairing

#pragma region Batches

    /** The executor every window queues on, held by the fan-out since @ref begin. */
    executor_t& executor() noexcept { return executor_; }

    /** Shards the snapshot counted, which every window walks; a shard generation opened since takes
     *  no part. */
    std::size_t shards() const noexcept { return visible_.size(); }

    /**
     *  @brief Claims the executor, snapshots the shards' visible nodes, reserves every shard's
     *      traversals for @p usage and sizes each one's pinned results as the host staging for
     *      windows of up to @p widest queries ranking @p wanted matches each.
     *
     *  @p usage is the arguments of a shard's @c traversal_memory_usage. The sizing repeats for a
     *  shard generation opened meanwhile. A call that never ranks through @ref search_every_shard
     *  passes zero @p wanted. The outputs a fan-out's submissions carve beside that scratch are
     *  sized by each @ref submit_every_shard.
     *
     *  @par Statuses:
     *  - @c contended_k Another call holds the executor.
     *  - @c uninitialized_k The executor has no streams.
     */
    template <typename... usage_types_>
    status_t begin(std::size_t widest, std::size_t wanted, usage_types_ const&... usage) noexcept {
        // The executor serializes, never the index: a second caller with its own executor searches
        // concurrently.
        auto [claim, claim_status] = executor_.claim();
        if (failed(claim_status)) return claim_status;
        claim_ = std::move(claim);
        if (executor_.size()) executor_.stream(0).memory.host_arena.clear();
        while (true) {
            if (status_t const paired = pair_executor_traversals_(usage...); failed(paired)) return paired;
            std::size_t const shards = traversals_.size(), staged_bytes = widest * (2 * wanted + 1) * sizeof(u64_t);
            if (failed(visible_.resize(shards)) || failed(frame_.resize_uninitialized(wanted)))
                return status_code_t::out_of_memory_k;
            // A device-to-host copy into pageable memory returns only once it lands, holding each
            // shard's queuing until the one before it finished, so each shard stages in the pinned
            // results its context keeps across calls, and a warm call pins nothing.
            for (std::size_t shard = 0; shard != shards; ++shard) {
                auto& staging = traversals_[shard]->results.entries_;
                if (failed(staging.resize_uninitialized(divide_round_up(staged_bytes, sizeof(staging[0])))))
                    return status_code_t::out_of_memory_k;
            }
            status_t const taken = shards_.snapshot(to_writable_span(visible_)).status;
            if (taken != status_code_t::shape_mismatch_k) return taken;
        }
    }

    /** What @ref submit_every_shard submitted, which @ref await_submitted waits out: the shards it
     *  submitted to, the refuser included, the first refusal among them and the merge, and whether
     *  the first shard's stream follows every other, so one wait on it covers them all. */
    struct submitted_shards_t {
        std::size_t shards = 0;
        status_t submitted;
        status_t followed;
    };

    /**
     *  @brief Rewinds every stream's run, submits @p submit under the snapshot on every shard,
     *      then @p merge on the first shard's stream behind every other shard's, returning before
     *      any of it finishes.
     *
     *  @p submit is called as <tt>submit(shard, traversal, visible) → status_t</tt>, and @p merge, only
     *  once every shard queued, as <tt>merge(traversal) → status_t</tt> with the first shard's context,
     *  its device current. Neither is called again, so both may capture locals of the caller.
     *
     *  Each shard's submission carves up to @p outputs_bytes from its stream's run, beside the
     *  scratch @ref begin sized, so a run grows at most once per call and a warm call grows none;
     *  the last await finished everything riding the runs, so each rewinds here, and what the
     *  last merge wrote stays readable by @p merge until a submission carves over it.
     *
     *  No compare-and-swap, mutex or atomic orders the shards; the events alone do:
     *  - each shard's context records its event behind its submission, a release of everything its
     *    stream wrote, the counters it copies to the host included;
     *  - the first shard's stream waits on every other shard's event, the refuser's included, an
     *    acquire on the device, so @p merge reads every shard's writes.
     *
     *  When the first stream cannot wait on another's event, @p merge never runs, and
     *  @ref await_submitted sleeps on every submitted shard's event in turn.
     */
    template <typename submit_type_, typename merge_type_>
    submitted_shards_t submit_every_shard(std::size_t outputs_bytes, submit_type_&& submit,
                                          merge_type_&& merge) noexcept {
        if (status_t const sized = reserve_paired_(shards_, 0, traversals_.size(), executor_,
                                                   walk_bytes_per_shard_ + outputs_bytes, 0, stream_at_);
            failed(sized))
            return {0, sized, sized};
        auto [queued, queued_status] = queue_every_shard_(submit);
        status_t followed = status_code_t::success_k;
        for (std::size_t shard = 1; shard != queued && succeeded(followed); ++shard)
            followed = stream_of_(0).follow(stream_of_(shard));
        if (succeeded(followed)) followed = enter(shards_, 0);
        if (succeeded(followed) && succeeded(queued_status)) queued_status = merge(*traversals_[0]);
        return {queued, queued_status, followed};
    }

    /**
     *  @brief Sleeps once until everything @p submission submitted finishes, never polling, and
     *      sums the telemetry over every shard; the caller reads its own outputs, the merged count
     *      included, once this returns.
     *
     *  The first shard's context records its blocking-sync event behind the merge, and the host
     *  sleeps on it, an acquire on the host, before reading any output or counter. The staging is
     *  a DMA target until that wait returns, so nothing returns before it, and a staging carve is
     *  reused only by a later window or call, both submitted after this wait.
     *
     *  That wait cannot see another device fail, so each shard on another stream is then asked how
     *  it ended. Once one failed, every paired stream's scratch is given up, and the caller must
     *  neither reuse nor free the outputs the shards wrote.
     *
     *  @par Statuses:
     *  - @c device_k A device failed the submitted work, ahead of any refusal to submit.
     */
    expected<search_result_t> await_submitted(submitted_shards_t const& submission) noexcept {
        status_t awaited = status_code_t::success_k;
        if (succeeded(submission.followed)) {
            awaited = traversals_[0]->wait();
            for (std::size_t shard = 1; shard < submission.shards; ++shard)
                if (status_t const ended = ended_(shard); succeeded(awaited)) awaited = ended;
        }
        else
            for (std::size_t shard = 0; shard != submission.shards; ++shard)
                if (status_t const drained = traversals_[shard]->wait(); succeeded(awaited)) awaited = drained;
        if (failed(awaited)) abandon_written_();
        status_t status = failed(awaited) ? awaited : submission.submitted;
        if (succeeded(status)) status = submission.followed;

        search_result_t merged;
        if (succeeded(awaited))
            for (std::size_t shard = 0; shard != submission.shards; ++shard)
                if (visible_[shard]) add_spent_(merged, *traversals_[shard]);
        return {merged, status};
    }

    /** The first shard's stream, which runs the merge behind every other shard's work once
     *  @ref submit_every_shard answered it followed them. */
    typename executor_t::stream_t& lead() noexcept { return stream_of_(0); }

    /** Hands the executor's hold over to a caller whose submitted work outlives the fan-out. */
    typename executor_t::claim_t hand_over_claim() noexcept { return std::move(claim_); }

    /**
     *  @brief Queues on shard @p shard 's stream a wait for everything the first shard's stream was
     *      given so far, the caller's own work on an adopted one included, so a copy into memory
     *      that stream writes lands behind it.
     *
     *  @par Statuses:
     *  - @c device_k A device could not be bound, or the driver refused the wait.
     */
    status_t follow_first(std::size_t shard) noexcept { return stream_of_(shard).follow(stream_of_(0)); }

    /**
     *  @brief Queues a copy of @p bytes of shard @p shard 's outputs at @p from into memory of
     *      another GPU at @p to, on the shard's own stream.
     *
     *  @par Statuses:
     *  - @c device_k The driver refused the copy, as it may where no path joins the two GPUs.
     */
    status_t copy_across(std::size_t shard, void* to, void const* from, std::size_t bytes) noexcept {
        if (failed(vendor_t::copy(shards_[shard].index->api(), to, from, bytes, stream_of_(shard).handle)))
            return {status_code_t::device_k, "The driver refused to copy between two GPUs"};
        return {};
    }

    /** Shard @p shard 's context, whose counters a caller reads once
     *  @ref await_submitted returned. */
    traversal_context_t const& traversal(std::size_t shard) const noexcept { return *traversals_[shard]; }

    /** The merge of a call that merges on the host after the one wait, queuing nothing more. */
    static status_t merge_nothing(traversal_context_t&) noexcept { return status_code_t::success_k; }

    /** One match of a shard's query, scored in the type its search copies back. */
    struct shard_match_t {
        node_id_t node_id;
        shard_score_t distance;
    };
    static_assert(sizeof(shard_match_t) == 8 || sizeof(shard_match_t) == 16,
                  "An ID and a score each fit the word a staging slot holds");

    /**
     *  @brief Runs @p search_shard on every live shard's own stream, each copying up to the
     *      @ref begin 's wanted node IDs and @c shard_score_t scores for each of @p queries_count
     *      queries, then merges them by score into @p keys, @p scores and @p counts, resolving
     *      node IDs through each shard's own keys.
     *
     *  @p search_shard is called as <tt>search_shard(shard, node_ids, scores, counts, traversal,
     *  visible) → status_t</tt> with that shard's staging, its context's pinned results laid out as
     *  the IDs, the scores and each query's count, a word per slot: a query's matches end at its
     *  count, which starts at the wanted count for a search that reports none, or at its first
     *  sentinel ID. Every shard merges once the one wait returned, and a refused window merges
     *  nothing, so the rankings and the counts agree. A shard with no visible node walks nothing
     *  and merges nothing. The staging is never zeroed: @ref begin sized it for the widest window,
     *  which every window slices again.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The window is wider than @ref begin sized the staging for.
     */
    template <typename search_shard_type_, typename score_type_>
    expected<search_result_t> search_every_shard(std::size_t queries_count, search_shard_type_&& search_shard,
                                                 nk::matrix_span<key_t> keys, nk::matrix_span<score_type_> scores,
                                                 std::span<std::size_t> counts) noexcept {
        std::size_t const shards = this->shards(), wanted = frame_.size(), shard_entries = queries_count * wanted;
        // Every shard's staging grew alike in `begin`.
        if (shards) {
            auto const& staging = traversals_[0]->results.entries_;
            if (staging.size() * sizeof(staging[0]) < (2 * shard_entries + queries_count) * sizeof(u64_t))
                return {{}, status_code_t::config_mismatch_k};
        }
        auto staged = [&](std::size_t shard) noexcept {
            return reinterpret_cast<byte_t*>(traversals_[shard]->results.entries_.data());
        };
        auto shard_ids = [&](std::size_t shard) noexcept { return reinterpret_cast<node_id_t*>(staged(shard)); };
        auto shard_scores = [&](std::size_t shard) noexcept {
            return advance_bytes<shard_score_t>(staged(shard), shard_entries * sizeof(u64_t));
        };
        auto shard_counts = [&](std::size_t shard) noexcept {
            return std::span<std::size_t>(advance_bytes<std::size_t>(staged(shard), 2 * shard_entries * sizeof(u64_t)),
                                          queries_count);
        };
        auto submit_shard = [&](std::size_t shard, traversal_context_t& traversal,
                                std::size_t visible) noexcept -> status_t {
            if (!visible) return status_code_t::success_k;
            for (std::size_t& count : shard_counts(shard)) count = wanted;
            return search_shard(shard, nk::matrix_span<node_id_t> {shard_ids(shard), queries_count, wanted},
                                nk::matrix_span<shard_score_t> {shard_scores(shard), queries_count, wanted},
                                shard_counts(shard), traversal, visible);
        };
        auto merge_shard = [&](std::size_t shard) noexcept {
            if (!visible_[shard]) return;
            node_id_t const* const ids = shard_ids(shard);
            shard_score_t const* const staged_scores = shard_scores(shard);
            std::span<std::size_t const> const found_counts = shard_counts(shard);
            for (std::size_t query = 0; query != queries_count; ++query) {
                std::size_t const first = query * wanted;
                std::size_t const found = min_of(found_counts[query], wanted);
                // An absent match ends the row, and must never index a key column.
                std::size_t live = 0;
                for (; live != found && ids[first + live] != node_id_limits<node_id_t>::unknown_k; ++live)
                    frame_[live] = shard_match_t {ids[first + live], staged_scores[first + live]};
                std::span<shard_match_t const> const matches {frame_.data(), live};
                counts[query] = merge_search_results(matches, shards_[shard].index->keys(),
                                                     to_span(keys.row(query).as_vector()),
                                                     to_span(scores.row(query).as_vector()), counts[query]);
            }
        };
        for (std::size_t& count : counts) count = 0;
        auto [found, status] = await_submitted(submit_every_shard(0, submit_shard, merge_nothing));
        if (failed(status)) return {found, status};
        for (std::size_t shard = 0; shard != shards; ++shard) merge_shard(shard);
        for (std::size_t const count : counts) found.count += count;
        return {found, status};
    }

#pragma endregion Batches

  private:

    /**
     *  @brief Queues @p submit on every shard in turn, its device made current and its context's
     *      event recorded behind it, stopping at the first refusal.
     *
     *  @return The shards queued, the refuser included, since its upload may already be reading
     *      the caller's queries, so every one of them must be awaited; and the first refusal.
     */
    template <typename submit_type_>
    expected<std::size_t> queue_every_shard_(submit_type_& submit) noexcept {
        // Every shard queues before any is awaited, so the batch costs the slowest device rather
        // than the sum.
        std::size_t const shards = this->shards();
        for (std::size_t shard = 0; shard != shards; ++shard) {
            // A launch fails on a stream of any device but the current one.
            status_t const entered = enter(shards_, shard);
            status_t submitted = succeeded(entered) ? submit(shard, *traversals_[shard], visible_[shard]) : entered;
            if (status_t const recorded = traversals_[shard]->record(); succeeded(submitted)) submitted = recorded;
            if (failed(submitted)) return {shard + 1, submitted};
        }
        return {shards, status_code_t::success_k};
    }

    /** How shard @p shard 's submission ended, slept on only where the first shard's stream
     *  finished ahead of it; one on that stream was awaited with it. */
    status_t ended_(std::size_t shard) noexcept {
        if (&stream_of_(shard) == &lead()) return status_code_t::success_k;
        status_t const polled = traversals_[shard]->finished();
        return polled == status_code_t::deferred_k ? traversals_[shard]->wait() : polled;
    }

    /** Gives up the scratch of every paired stream, which a failed device may still write and the
     *  next window or call would reuse, as each shard writes the first one's. */
    void abandon_written_() noexcept {
        for (std::size_t shard = 0; shard != traversals_.size(); ++shard) stream_of_(shard).memory.abandon();
    }

    /** The widest shard's traversal bytes for @p usage, which every shard's context is sized for;
     *  a call that walks nothing, such as a gather, passes none and needs none. */
    template <typename... usage_types_>
    static std::size_t walk_bytes_(shards_t const& shards, std::size_t first, std::size_t count,
                                   usage_types_ const&... usage) noexcept {
        std::size_t bytes_per_shard = 0;
        if constexpr (sizeof...(usage_types_) != 0)
            for (std::size_t shard = first; shard != first + count; ++shard)
                bytes_per_shard = max_of(bytes_per_shard, shards[shard].index->traversal_memory_usage(usage...));
        return bytes_per_shard;
    }

    /**
     *  @brief Pairs each shard of @p shards with its device's stream in @p executor once per call,
     *      and grows each paired stream's scratch for the shards it serves, by @p bytes_per_shard
     *      and @p contexts_per_shard each.
     *
     *  Writes each paired stream's position at its device's ordinal in @p stream_at, which the
     *  caller pairs through; a stream no shard pairs with keeps what it holds.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k A shard's device has no stream in @p executor.
     */
    static status_t reserve_paired_(shards_t const& shards, std::size_t first, std::size_t count, executor_t& executor,
                                    std::size_t bytes_per_shard, std::size_t contexts_per_shard,
                                    std::size_t (&stream_at)[gpu_devices_capacity_k]) noexcept {
        std::size_t served[gpu_devices_capacity_k + 1] = {};
        for (std::size_t shard = first; shard != first + count; ++shard) {
            std::size_t const stream = stream_of(shards, executor, shard);
            stream_at[device_of_(shards, shard)] = stream;
            ++served[stream];
        }
        if (served[executor.size()]) return status_code_t::config_mismatch_k;
        // Each carve after a stream's first starts on the arena's next boundary.
        std::size_t const padded_bytes = round_up_to_multiple<std::size_t>(bytes_per_shard, default_alignment_k);
        for (std::size_t stream = 0; stream != executor.size(); ++stream) {
            if (!served[stream]) continue;
            if (status_t const grown = reserve_scratch(executor.stream(stream), padded_bytes * served[stream],
                                                       contexts_per_shard * served[stream]);
                failed(grown))
                return grown;
        }
        return status_code_t::success_k;
    }

    /** The stream shard @p shard is paired with this call, as @ref reserve_paired_ found it. */
    typename executor_t::stream_t& stream_of_(std::size_t shard) noexcept {
        return executor_.stream(stream_at_[device_of_(shards_, shard)]);
    }

    /** The ordinal of shard @p shard 's device, where @ref reserve_paired_ writes its stream. */
    static std::size_t device_of_(shards_t const& shards, std::size_t shard) noexcept {
        return static_cast<std::size_t>(shards[shard].index->device_specs().ordinal);
    }

    /** Sizes every stream serving the @p count shards from @p first for @p bytes_per_shard and one
     *  persistent context per shard, writes their streams into @p stream_at, and points
     *  @p traversals at those contexts in shard order. */
    template <typename allocator_type_>
    static status_t pair_(shards_t const& shards, std::size_t first, std::size_t count,
                          growing_buffer<traversal_context_t*, allocator_type_>& traversals, executor_t& executor,
                          std::size_t bytes_per_shard, std::size_t (&stream_at)[gpu_devices_capacity_k]) noexcept {
        if (status_t const sized = reserve_paired_(shards, first, count, executor, bytes_per_shard, 1, stream_at);
            failed(sized))
            return sized;
        traversals.clear();
        if (failed(traversals.reserve_exactly(count))) return status_code_t::out_of_memory_k;
        std::size_t paired_before[gpu_devices_capacity_k] = {};
        for (std::size_t shard = first; shard != first + count; ++shard) {
            std::size_t const stream = stream_at[device_of_(shards, shard)];
            traversals.push_back_reserved(&executor.stream(stream).memory.contexts[paired_before[stream]++]);
        }
        return status_code_t::success_k;
    }

    /** Pairs every shard under the fan-out's own claim, counted once, so a shard published later
     *  gets no context this call, keeping each shard's stream for the joins and the walk bytes
     *  every submission sizes from. */
    template <typename... usage_types_>
    status_t pair_executor_traversals_(usage_types_ const&... usage) noexcept {
        std::size_t const count = shards_.size();
        walk_bytes_per_shard_ = walk_bytes_(shards_, 0, count, usage...);
        return pair_(shards_, 0, count, traversals_, executor_, walk_bytes_per_shard_, stream_at_);
    }

    /** Adds the counters @p traversal copied home behind its last submission to @p merged; read
     *  only once that submission finished. */
    static void add_spent_(search_result_t& merged, traversal_context_t const& traversal) noexcept {
        vram_telemetry_block_t const spent = traversal.spent();
        merged.visited_members += spent.hops;
        merged.computed_distances += spent.scored + spent.sketched;
        if constexpr (a_seeding_telemetry_holder<search_result_t>)
            merged.computed_distances_in_seeding += spent.sketched;
        merged.restarts += spent.restarts;
        merged.tail_compactions += spent.tail_compactions;
        merged.tail_dropped += spent.tail_dropped;
        merged.visited_saturations += spent.visited_saturations;
    }

    /** The shards the batch reads, which the tower owns past the call. */
    shards_t const& shards_;

    /** The executor every window queues on. */
    executor_t& executor_;

    /** The executor's hold, from @ref begin until the fan-out dies. */
    typename executor_t::claim_t claim_;

    /** One of the executor's persistent contexts per shard, listed in its host arena like the
     *  lists below, so all three stay valid while the claim holds. */
    growing_buffer<traversal_context_t*, arena_allocator<traversal_context_t*, forkunion_allocator_t>> traversals_;

    /** The position of the stream on each device in the executor, as @ref reserve_paired_ found it
     *  once per call, which pairing and the fan-outs read. */
    std::size_t stream_at_[gpu_devices_capacity_k] = {};

    /** The widest shard's traversal bytes @ref begin sized every run for, per shard it serves,
     *  which each await's outputs carve beside. */
    std::size_t walk_bytes_per_shard_ = 0;

    /** Every shard's visible entries in the one snapshot every window reads below. */
    growing_buffer<node_id_t, arena_allocator<node_id_t, forkunion_allocator_t>> visible_;

    /** The frame one query's staged matches repack into. */
    growing_buffer<shard_match_t, arena_allocator<shard_match_t, forkunion_allocator_t>> frame_;
};

} // namespace unum::usearch::utilities
