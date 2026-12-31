/**
 *  @file src/lib.hpp
 *  @author Ash Vardanian
 *  @date August 14, 2026
 *  @brief What every modality's C surface shares: the outcome and progress crossings, the CPU
 *      classes, the executor and arena handles, and the one entry every verb's call goes through.
 *
 *  Each modality's dispatch unit includes this, so one verb reads the same on every modality. The
 *  executor, arena and outcome verbs are exported once, from @c executor.cpp.
 */
#pragma once

#include <cassert> // `assert` - a per-thread family is opened before it is asked
#include <cstddef> // `std::size_t` - counts & byte offsets
#include <cstring> // `std::memcpy` - strided keys and coordinates packed into the arena

#include <array>            // `std::array` - the predicate's batch
#include <bit>              // `std::bit_cast` - the C key struct & `us::util::uuid128_t` share sixteen bytes
#include <initializer_list> // `std::initializer_list` - the inputs a call checks against its arena
#include <limits>           // `std::numeric_limits` - the breadth a C walk may name
#include <mutex>            // `std::lock_guard` over the ticks' lock
#include <span>             // `std::span` - key batches crossing the ABI
#include <string_view>      // `std::string_view` - checkpoint paths
#include <thread>           // `std::this_thread::get_id` - the thread running the holding call's body
#include <type_traits>      // `std::is_same_v`, `std::underlying_type_t` - residencies, C enums read as stored
#include <utility>          // `std::to_underlying` - the C enums checked against the engine's
#include <variant>          // `std::variant`, `std::visit` - one of several executors or kinds

#include <forkunion/atomics.hpp>      // `fu::standard_atomic_ref` & kin - the classes' atomic references
#include <forkunion/capabilities.hpp> // `fu::x86_pause_t`, `fu::arm64_wfe_t` - how a CPU waits
#include <forkunion/locks.hpp>        // `fu::spin_mutex_t` - the ticks' lock, `fu::lifetime_t` - every handle's
#include <numkong/capabilities.h>     // `nk_capability_t`, `nk_configure_thread_cpu` - compute masks, AMX grant
#include <smashtable/shared.hpp>      // `st::default_allocator_t` - the heap behind every handle
#include <stringzilla/capabilities.h> // `sz_capability_t` - the basic modalities' kit masks

#include "usearch/usearch.h"       // `usearch_outcome_t`, `usearch_key_t` - every modality's argument structures
#include "usearch/dense/types.hpp" // `dense::search_config_t` & kin - the configs every verb lowers
#include "usearch/utilities/nvme_device.hpp" // `nvme_executor`, `default_io_queue`, `io_queue_config_t` - drives
#include "usearch/utilities/ram_device.hpp"  // `ram_executor`, `forkunion_allocator_t`, `no_memory_domain_k` - host
#include "usearch/utilities/ram_shards.hpp"  // `epoch_watch_t` - the epoch a read its stream finishes began under
#include "usearch/utilities/sample.hpp"      // `sample_inputs`, `sample_outputs` - what SAMPLE reads and writes
#include "usearch/utilities/safegraphs_format.hpp" // `checkpoint_source_t` - a checkpoint on a device
#include "usearch/utilities/vram_device.hpp"       // `gpu_executor_t`, `gpu_arena_t` - any vendor's GPUs

#include "classes.hpp"    // `cpu_class_t`, `gpu_class_t` & the ladders - the classes every verb dispatches over
#include "dense_kits.hpp" // `dense_dtypes_t`, `nk_dtype_of` - the dtypes a verb dispatches over
#include "outputs.hpp"    // `clear_outputs`, `a_call_clearing_outputs` - what every call answers into
#include "ram_spawn.hpp"  // `spawn`, `spawn_near`, `default_threads`, `fu::topology_t` - the executor factories

using namespace unum::usearch;
namespace util = unum::usearch::utilities;
namespace us = unum::usearch;
namespace nk = ashvardanian::numkong;
namespace fu = ashvardanian::forkunion;

#pragma region Scaffolding

/** The allocator every per-call buffer of one executor thread comes from: its arena, rewound per
 *  verb. */
using thread_allocator_t = util::arena_allocator<util::byte_t, util::forkunion_allocator_t>;

/** The C spelling of how an index's last load from a path read its parts. */
inline usearch_load_path_t usearch_load_path_of(util::vram_load_path_t load_path) noexcept {
    switch (load_path) {
    case util::vram_load_path_t::host_copy_k: return usearch_load_path_host_copy_k;
    case util::vram_load_path_t::cufile_k: return usearch_load_path_cufile_k;
    default: return usearch_load_path_none_k;
    }
}

/** Whether a call holds an executor: taken by exchange, given back by a store. */
enum class call_claim_t : util::u32_t {
    free_k = 0,
    held_k = 1,
};

/** The verbs over the words a call's waiters watch - its outcome's status, its executor's claim
 *  and the named-call counts of its handles - lowered onto one CPU class's reference and waiter.
 *  Most classes' waiters watch the address, so their stores notify no one; WebAssembly's waiter
 *  sleeps in @c memory.atomic.wait, so its reference notifies after every releasing store. */
struct host_verbs_t {
    void (*publish)(usearch_outcome_t*, usearch_status_t, std::memory_order) noexcept;
    usearch_status_t (*load)(usearch_outcome_t const*) noexcept;

    /** Loops on the class waiter while the status reads deferred. */
    usearch_status_t (*wait)(usearch_outcome_t const*) noexcept;

    /** Exchanges the claim to held with an acquire, true when the caller now holds it. */
    bool (*take_claim)(call_claim_t*) noexcept;

    /** Stores the claim free with a release. */
    void (*release_claim)(call_claim_t*) noexcept;

    /** Loops on the class waiter while the claim reads held. */
    void (*wait_while_claimed)(call_claim_t const*) noexcept;

    /** The @c fu::lifetime_t operations of every handle, on the class waiter and reference. */
    bool (*enter)(fu::lifetime_t*) noexcept;
    void (*leave)(fu::lifetime_t*) noexcept;
    bool (*enter_child)(fu::lifetime_t*) noexcept;
    bool (*leave_child)(fu::lifetime_t*) noexcept;
    bool (*close)(fu::lifetime_t*) noexcept;
    void (*settle)(fu::lifetime_t*) noexcept;
    bool (*closed)(fu::lifetime_t*) noexcept;

    /** Loops on the class waiter until at most @p allowed calls are inside the handle, releasing
     *  nothing: a reshard waits out the other calls on the handles it lists. */
    void (*wait_calls)(fu::lifetime_t*, util::u32_t allowed) noexcept;
};

/** The row of the newest class this machine admits, picked once by the CPU ladder walk. */
inline host_verbs_t const& host_verbs() noexcept;

/** The one final write to @p outcome: the message, then the status every waiter acquires. A @p rule
 *  names the rule of the C contract the call broke; without one, the status names itself. */
inline bool propagate_error(usearch_status_t status, usearch_outcome_t* outcome, char const* rule = nullptr) noexcept {
    bool const succeeded = status == usearch_status_success_k;
    outcome->message = succeeded ? nullptr : rule ? rule : usearch_status_name(status);
    host_verbs().publish(outcome, status, std::memory_order_release);
    return succeeded;
}

/** An engine failure crosses with its own note, or names itself. */
inline bool propagate_error(util::status_t status, usearch_outcome_t* outcome) noexcept {
    return propagate_error(static_cast<usearch_status_t>(status.code), outcome, status.note);
}

/** The distances @p result's seeding walk spent on sketches, zero where it counts none. */
template <typename result_type_>
inline std::size_t seeding_distances_of(result_type_ const& result) noexcept {
    if constexpr (util::a_seeding_telemetry_holder<result_type_>) return result.computed_distances_in_seeding;
    else return 0;
}

/** Adds one fan-out's telemetry into the caller's stats - accumulating, so chunked verbs report the
 *  whole call rather than the last chunk. */
template <typename result_type_>
inline void accumulate_stats(usearch_traversal_stats_t* stats, result_type_ const& result) noexcept {
    if constexpr (requires { result.telemetry.visited_members; }) accumulate_stats(stats, result.telemetry);
    else if constexpr (requires { result.traversal_stats.visited_members; })
        accumulate_stats(stats, result.traversal_stats);
    else if (stats) {
        stats->visited_members += result.visited_members;
        stats->computed_distances += result.computed_distances;
        stats->restarts += result.restarts;
        if constexpr (requires { result.missing_hints; }) stats->missing_hints += result.missing_hints;
        stats->seeding_distances += seeding_distances_of(result);
    }
}

/** The traversal stats @p result holds: itself, the telemetry it holds, or its own counters. */
template <typename result_type_>
inline util::traversal_stats_t traversal_stats_of(result_type_ const& result) noexcept {
    if constexpr (std::is_same_v<result_type_, util::traversal_stats_t>) return result;
    else if constexpr (requires { result.telemetry.visited_members; }) return traversal_stats_of(result.telemetry);
    else if constexpr (requires { result.traversal_stats.visited_members; }) return result.traversal_stats;
    else {
        util::traversal_stats_t stats;
        stats.computed_distances = result.computed_distances;
        stats.visited_members = result.visited_members;
        stats.restarts = result.restarts;
        if constexpr (requires { result.missing_hints; }) stats.missing_hints = result.missing_hints;
        stats.computed_distances_in_seeding = seeding_distances_of(result);
        return stats;
    }
}

/** Places one shard per memory domain the process may allocate on through @p emplace, as
 *  <tt>emplace(domain) → status_t</tt>, over a transient topology; @c uninitialized_k where it
 *  names none. */
template <typename emplace_type_>
util::status_t emplace_on_every_domain(emplace_type_&& emplace) noexcept {
    fu::topology_t topology;
    if (fu::failed(topology.harvest()) || !topology.memory_domains_count()) return util::status_code_t::uninitialized_k;
    for (std::size_t position = 0; position != topology.memory_domains_count(); ++position)
        if (util::status_t const placed = emplace(topology.memory_domain(position)); util::failed(placed))
            return placed;
    return util::status_code_t::success_k;
}

/** The domain host tables sit on: the first @p ram names, else the heap's. */
inline fu_memory_domain_id_t tables_domain(usearch_ram_options_t const& ram) noexcept {
    return ram.memory_domains && ram.memory_domains_count ? static_cast<fu_memory_domain_id_t>(ram.memory_domains[0])
                                                          : util::no_memory_domain_k;
}

/** The host allocator a variant keeps its tables on: @ref tables_domain on RAM, the heap's
 *  otherwise. */
template <typename residency_options_type_>
inline util::forkunion_allocator_t host_allocator_of(residency_options_type_ const& options) noexcept {
    if constexpr (std::is_same_v<residency_options_type_, usearch_ram_options_t>)
        return util::forkunion_allocator_t {tables_domain(options)};
    else return util::forkunion_allocator_t {util::no_memory_domain_k};
}

/** The host allocator of the RAM placement a RAM init or load names. */
template <typename arguments_type_>
    requires requires(arguments_type_ const& arguments) { arguments.ram; }
inline util::forkunion_allocator_t host_allocator_of(arguments_type_ const& arguments) noexcept {
    return host_allocator_of(arguments.ram);
}

/** Whether a result holds traversal telemetry - one probe both crossings read. */
template <typename value_type_>
concept a_telemetry_holder = requires(value_type_ const& value) { value.visited_members; } ||
                             requires(value_type_ const& value) { value.telemetry.visited_members; } ||
                             requires(value_type_ const& value) { value.traversal_stats.visited_members; };

/** The one crossing for a fallible step: folds telemetry into @p stats when the payload holds
 *  any, finishes @p outcome only on failure, and answers whether @c .value is readable. */
template <typename value_type_>
inline bool crossed(util::expected<value_type_> const& result, usearch_traversal_stats_t* stats,
                    usearch_outcome_t* outcome) noexcept {
    if constexpr (a_telemetry_holder<value_type_>) accumulate_stats(stats, result.value);
    return result || propagate_error(result.status, outcome);
}

/** The C key struct and the engine's @c util::uuid128_t share sixteen bytes: one bit cast. */
inline util::uuid128_t uuid_of(usearch_key_t key) noexcept { return std::bit_cast<util::uuid128_t>(key); }

/** Admits every candidate, for a call that names no predicate. */
struct no_predicate_t {};

/** The C predicate over keys, asked per scored quad through arrays of its own key and admission
 *  types on the stack. */
struct cheap_predicate_t {
    usearch_predicate_t predicate;

    template <std::size_t extent_>
    void operator()(std::span<util::uuid128_t const, extent_> keys,
                    std::span<util::admission_t, extent_> admissions) const noexcept {
        std::array<usearch_key_t, extent_> c_keys;
        std::array<usearch_admission_t, extent_> c_admissions;
        c_admissions.fill(usearch_reject_k);
        for (std::size_t lane = 0; lane != extent_; ++lane) c_keys[lane] = std::bit_cast<usearch_key_t>(keys[lane]);
        predicate.callback(c_keys.data(), c_admissions.data(), extent_, predicate.state);
        for (std::size_t lane = 0; lane != extent_; ++lane)
            admissions[lane] = static_cast<util::admission_t>(c_admissions[lane]);
    }
};

/** The C predicate over keys, asked once per round a thread settles, over the keys it gathers. */
struct expensive_predicate_t {
    usearch_predicate_t predicate;
};

/** The caller's predicate, settled once per call and named by its cost, as C's
 *  @c usearch_predicate_cost_t names it. */
using predicate_t = std::variant<no_predicate_t, cheap_predicate_t, expensive_predicate_t>;

inline predicate_t predicate_of(usearch_predicate_t const& predicate) noexcept {
    if (!predicate.callback) return no_predicate_t {};
    if (util::stored_enum_value(predicate.cost) == usearch_predicate_cost_expensive_k)
        return expensive_predicate_t {predicate};
    return cheap_predicate_t {predicate};
}

/**
 *  @brief An expensive predicate: keys gather beside the engine's @p payload_type_ until the engine
 *      settles a round, then one call answers them all.
 *
 *  One per thread, its buffers reserved for the widest round its engine settles, the only buffers a
 *  predicate ever holds.
 */
template <typename payload_type_>
struct expensive_predicate {
    usearch_predicate_t predicate;
    util::growing_buffer<usearch_key_t, thread_allocator_t> keys;
    util::growing_buffer<payload_type_, thread_allocator_t> payloads;
    util::growing_buffer<usearch_admission_t, thread_allocator_t> admissions;

    expensive_predicate(usearch_predicate_t handler, thread_allocator_t const& allocator) noexcept
        : predicate(handler), keys(allocator), payloads(allocator), admissions(allocator) {}

    /** Reserves for rounds of @p round_capacity candidates. */
    util::status_t reserve(std::size_t round_capacity) noexcept {
        if (util::failed(keys.reserve_exactly(round_capacity)) ||
            util::failed(payloads.reserve_exactly(round_capacity)) ||
            util::failed(admissions.reserve_exactly(round_capacity)))
            return util::status_code_t::out_of_memory_k;
        return util::status_code_t::success_k;
    }

    template <std::size_t extent_>
    void push(std::span<util::uuid128_t const, extent_> asked, std::span<payload_type_ const, extent_> held) noexcept {
        for (std::size_t lane = 0; lane != extent_; ++lane) {
            keys.push_back_reserved(std::bit_cast<usearch_key_t>(asked[lane]));
            payloads.push_back_reserved(held[lane]);
            admissions.push_back_reserved(usearch_reject_k);
        }
    }

    template <typename on_admitted_type_>
    void drain(on_admitted_type_&& on_admitted) noexcept {
        if (keys.empty()) return;
        predicate.callback(keys.data(), admissions.data(), keys.size(), predicate.state);
        for (std::size_t position = 0; position != keys.size(); ++position)
            if (admissions[position] == usearch_admit_k) on_admitted(payloads[position]);
        keys.clear();
        payloads.clear();
        admissions.clear();
    }
};

/** One expensive predicate per executor thread, for engines that drive their own threads: each
 *  thread gathers into its own buffers on its own arena and calls the handler once per round it
 *  settles. The engine opens the family right after rewinding its arenas, building the array in
 *  the first one, so a warm call allocates nothing. */
template <typename payload_type_>
struct expensive_predicates {
    using thread_predicate_t = expensive_predicate<payload_type_>;

    usearch_predicate_t predicate;
    util::growing_buffer<thread_predicate_t, thread_allocator_t> threads {thread_allocator_t {}};

    /** Builds one predicate per thread of @p executor over that thread's arena, the array in the
     *  first; the engine reserves each for its rounds. */
    template <typename executor_type_>
    util::status_t open(executor_type_& executor) noexcept {
        threads = util::growing_buffer<thread_predicate_t, thread_allocator_t> {thread_allocator_t {executor.arena(0)}};
        if (util::failed(threads.reserve_exactly(executor.size()))) return util::status_code_t::out_of_memory_k;
        for (std::size_t thread = 0; thread != executor.size(); ++thread)
            threads.push_back_reserved(thread_predicate_t {predicate, thread_allocator_t {executor.arena(thread)}});
        return util::status_code_t::success_k;
    }

    thread_predicate_t& of_thread(std::size_t thread) noexcept {
        assert(thread < threads.size() && "Engines open a per-thread family before asking it");
        return threads[thread];
    }
};

/** Reports a handler hears when the caller leaves @c usearch_progress_t::steps zero, a tenth of the
 *  call apart. */
inline constexpr std::size_t default_progress_steps_k = 10;

/** One call's reports: the C handler, serialized for the executor's threads, which the contract
 *  promises it never sees concurrently; per-unit ticks thinned to the caller's steps, every barrier
 *  a self-counting verb reaches forwarded, and the slice a batch verb hands its engine whole. */
struct progress_ticks_t {
    usearch_progress_t progress;
    std::size_t total;

    /** Units the per-unit ticks counted, under the mutex that serializes the handler. */
    std::size_t done = 0;

    /** The last step a forwarded per-unit tick closed. */
    std::size_t closed = 0;

    fu::spin_mutex_t mutex;

    progress_ticks_t(usearch_progress_t progress, std::size_t total) noexcept : progress(progress), total(total) {}

    /** Units each slice of a batch spans: a step's share with a handler, the whole batch
     *  without. */
    std::size_t slice() const noexcept {
        return progress.callback ? util::divide_round_up<std::size_t>(total, steps_()) : total;
    }

    /** One unit finished; a tick per entry or query reaches the handler only when it closes a new
     *  step, or the last one. */
    util::continuation_t operator()(std::size_t) noexcept {
        if (!progress.callback) return util::continuation_t::continue_k;
        std::lock_guard guard {mutex};
        std::size_t const finished = ++done;
        std::size_t const step = finished >= total ? steps_() : finished / util::divide_round_up(total, steps_());
        if (step <= closed) return util::continuation_t::continue_k;
        closed = step;
        return forward_(finished, total);
    }

    /** The sibling for verbs that count their own units and know their own population - a
     *  refinement ticks each barrier with its phase's units, which no counter here could derive.
     *  Every barrier reaches the handler, a repeat included, so a cancel lands within one. */
    util::continuation_t operator()(std::size_t finished, std::size_t population) noexcept {
        if (!progress.callback) return util::continuation_t::continue_k;
        std::lock_guard guard {mutex};
        return forward_(finished, population);
    }

  private:
    std::size_t steps_() const noexcept { return progress.steps ? progress.steps : default_progress_steps_k; }

    /** Hands the C handler a tick; the caller holds the mutex. */
    util::continuation_t forward_(std::size_t finished, std::size_t population) noexcept {
        return progress.callback(finished, population, progress.state) == usearch_cancel_k
                   ? util::continuation_t::cancel_k
                   : util::continuation_t::continue_k;
    }
};

#pragma endregion Scaffolding

#pragma region Composites

using dense::candidates_count_t;
using dense::insert_config_t;
using dense::refine_config_t;
using dense::search_config_t;

/** What a reshard asks beside its handles, as the C layer lowers it: the placement a handle recut
 *  in place takes, each @c NULL to keep its own, the shard capacity it recuts under, the closing
 *  rounds' spending, and the seed a split draws its part roots from. */
struct reshard_options_t {
    usearch_ram_options_t const* ram = nullptr;
    usearch_vram_options_t const* vram = nullptr;
    usearch_nvme_options_t const* nvme = nullptr;
    std::size_t shard_capacity = 0;
    refine_config_t refine {};
    util::u64_t seed = 0;
};

/** The engine config a C call's refine options name. */
inline refine_config_t refine_config_of(usearch_refine_options_t options) noexcept {
    return {static_cast<candidates_count_t>(options.expansion_factor), options.memory_limit};
}

/** The variants behind a reshard's sources or targets, read through the caller's own array, so a
 *  verb builds its one typed list straight from them. */
struct variants_view_t {
    void const* handles = nullptr;
    std::size_t count = 0;
    void* (*variant_at)(void const* handles, std::size_t position) noexcept = nullptr;

    std::size_t size() const noexcept { return count; }
    bool empty() const noexcept { return !count; }
    void* operator[](std::size_t position) const noexcept { return variant_at(handles, position); }
};

/** Whether a C call's walk breadth @p expansion_factor passes the 32 bits a walk counts its
 *  candidates in, once @p outcome records why; an exact scan by @p traversal reads no breadth. */
inline bool rejects_expansion_factor(std::size_t expansion_factor, usearch_outcome_t* outcome,
                                     usearch_traversal_t const& traversal = usearch_traversal_walk_k) noexcept {
    return util::stored_enum_value(traversal) != usearch_traversal_scan_k &&
           expansion_factor > (std::numeric_limits<candidates_count_t>::max)() &&
           !propagate_error(usearch_status_overflow_k, outcome, "The expansion factor passes 32 bits");
}

/** The engine config a C call's breadth and traversal name. */
inline search_config_t search_config_of(std::size_t expansion_factor, usearch_traversal_t traversal) noexcept {
    search_config_t config;
    config.expansion_factor = static_cast<candidates_count_t>(expansion_factor);
    config.traversal = traversal == usearch_traversal_scan_k ? util::traversal_t::scan_k : util::traversal_t::walk_k;
    return config;
}

/** Where an arena lives, and where the walks it serves compute: RAM, or one device's VRAM, the
 *  only residencies an arena takes. A RAM shard's memory domain travels beside it, never in it. */
struct arena_residency_t {
    usearch_residency_t residency = usearch_residency_ram_k;

    /** The vendor ordinal, on VRAM. */
    util::u32_t device = 0;

    bool operator==(arena_residency_t const&) const noexcept = default;
};

/** The residency every host walk and host arena names, whatever domain its memory sits in. */
inline constexpr arena_residency_t ram_residency_k {};

inline constexpr arena_residency_t vram_residency(std::size_t device) noexcept {
    return {usearch_residency_vram_k, static_cast<util::u32_t>(device)};
}

/** The C spelling of an engine's reachability @p audit. */
template <typename audit_type_>
inline usearch_reachability_t reachability_of(audit_type_ const& audit) noexcept {
    usearch_reachability_t reachability {audit.audited_nodes, audit.reachable_nodes, audit.depth_from_root,
                                         audit.depth_to_root};
    if constexpr (requires { audit.unlinked; }) {
        reachability.unlinked = audit.unlinked;
        reachability.underlinked = audit.underlinked;
        reachability.beyond_most_populated_depth = audit.beyond_most_populated_depth;
        reachability.unreached_islands = audit.unreached_islands;
        reachability.stranded_islands = audit.stranded_islands;
        reachability.components = audit.components;
    }
    return reachability;
}

/** Writes what a refinement @p refined counts into the caller's @p report, if it names one. */
template <typename refined_type_>
inline void write_refine_report(usearch_refine_report_t* report, refined_type_ const& refined) noexcept {
    // Every engine verdict is valued as its C spelling, as the phases are.
    static_assert(
        static_cast<usearch_refine_verdict_t>(util::refine_verdict_t::none_k) == usearch_refine_verdict_none_k,
        "The verdict crosses the C interface by cast, so its C value must match the engine's");
    static_assert(
        static_cast<usearch_refine_verdict_t>(util::refine_verdict_t::improved_k) == usearch_refine_verdict_improved_k,
        "The verdict crosses the C interface by cast, so its C value must match the engine's");
    static_assert(static_cast<usearch_refine_verdict_t>(util::refine_verdict_t::converged_k) ==
                      usearch_refine_verdict_converged_k,
                  "The verdict crosses the C interface by cast, so its C value must match the engine's");
    static_assert(
        static_cast<usearch_refine_verdict_t>(util::refine_verdict_t::stalled_k) == usearch_refine_verdict_stalled_k,
        "The verdict crosses the C interface by cast, so its C value must match the engine's");
    static_assert(
        static_cast<usearch_refine_verdict_t>(util::refine_verdict_t::stopped_k) == usearch_refine_verdict_stopped_k,
        "The verdict crosses the C interface by cast, so its C value must match the engine's");
    if (!report) return;
    report->reselected = refined.reselected_nodes;
    report->changed = refined.changed_nodes;
    report->islands_found = refined.islands_found;
    report->islands_reconnected = refined.islands_reconnected;
    if constexpr (requires { refined.verdict; }) {
        report->neighborhoods = refined.neighborhoods;
        report->widest_neighborhood = refined.widest_neighborhood;
        report->added_links = refined.added_links;
        report->dropped_links = refined.dropped_links;
        report->verdict = static_cast<usearch_refine_verdict_t>(refined.verdict);
        report->opening = reachability_of(refined.opening);
    }
    report->reachability = reachability_of(refined.reachability);
}

/** Types in order, the variants one basic class unit compiles in one residency. */
template <typename... types_>
struct type_list {
    static constexpr std::size_t size_k = sizeof...(types_);
};

/** The types of every list of @p list_types_ in order, as one list. */
template <typename... list_types_>
struct joined_type_lists {
    using type = type_list<>;
};
template <typename... types_>
struct joined_type_lists<type_list<types_...>> {
    using type = type_list<types_...>;
};
template <typename... first_types_, typename... second_types_, typename... rest_types_>
struct joined_type_lists<type_list<first_types_...>, type_list<second_types_...>, rest_types_...> {
    using type = typename joined_type_lists<type_list<first_types_..., second_types_...>, rest_types_...>::type;
};

#pragma endregion Composites

#pragma region CPU Classes

/** The wait instruction one CPU class pairs: x86 spins PAUSE, the WAITPKG Xeons, Arm and the
 *  monitored RISC-V classes arm TPAUSE, WFE & WRS, WebAssembly threads sleep in
 *  @c memory.atomic.wait, everything else yields - as does any class whose
 *  @c FORKUNION_TARGET_<BIT> is off in the probe list. WFE sleeps on uncapped waits and yields on
 *  capped ones, so it needs no bit to confirm; the timed WFET only a monoversioned build reaches,
 *  where a preset vouches for it. */
template <cpu_class_t cpu_class_>
struct waiter_for_cpu_class {
    using type = fu::standard_yield_t;
};
#if FORKUNION_TARGET_X8664_PAUSE
template <>
struct waiter_for_cpu_class<cpu_class_t::intel_haswell_k> {
    using type = fu::x86_pause_t;
};
template <>
struct waiter_for_cpu_class<cpu_class_t::intel_skylake_k> {
    using type = fu::x86_pause_t;
};
template <>
struct waiter_for_cpu_class<cpu_class_t::intel_icelake_k> {
    using type = fu::x86_pause_t;
};
template <>
struct waiter_for_cpu_class<cpu_class_t::amd_genoa_k> {
    using type = fu::x86_pause_t;
};
template <>
struct waiter_for_cpu_class<cpu_class_t::intel_sapphire_k> {
    using type = fu::x86_pause_t;
};
template <>
struct waiter_for_cpu_class<cpu_class_t::intel_granite_k> {
    using type = fu::x86_pause_t;
};
#endif
#if FORKUNION_TARGET_X8664_TPAUSE
template <>
struct waiter_for_cpu_class<cpu_class_t::intel_sierra_k> {
    using type = fu::x86_tpause_t;
};
template <>
struct waiter_for_cpu_class<cpu_class_t::intel_diamond_k> {
    using type = fu::x86_tpause_t;
};
#endif
#if FORKUNION_TARGET_ARM64_WFE
template <>
struct waiter_for_cpu_class<cpu_class_t::aws_g2_k> {
    using type = fu::arm64_wfe_t;
};
template <>
struct waiter_for_cpu_class<cpu_class_t::apple_m2_k> {
    using type = fu::arm64_wfe_t;
};
template <>
struct waiter_for_cpu_class<cpu_class_t::apple_m4_k> {
    using type = fu::arm64_wfe_t;
};
template <>
struct waiter_for_cpu_class<cpu_class_t::aws_g5_k> {
    using type = fu::arm64_wfe_t;
};
template <>
struct waiter_for_cpu_class<cpu_class_t::nvidia_vera_k> {
    using type = fu::arm64_wfe_t;
};
#elif FORKUNION_TARGET_ARM64_YIELD
template <>
struct waiter_for_cpu_class<cpu_class_t::aws_g2_k> {
    using type = fu::arm64_yield_t;
};
template <>
struct waiter_for_cpu_class<cpu_class_t::apple_m2_k> {
    using type = fu::arm64_yield_t;
};
template <>
struct waiter_for_cpu_class<cpu_class_t::apple_m4_k> {
    using type = fu::arm64_yield_t;
};
#endif
#if FORKUNION_TARGET_RISCV64_WRS
template <>
struct waiter_for_cpu_class<cpu_class_t::alibaba_c930_k> {
    using type = fu::riscv64_wrs_t;
};
#endif
#if FORKUNION_TARGET_PPC64_PAUSE
template <>
struct waiter_for_cpu_class<cpu_class_t::ibm_power10_k> {
    using type = fu::ppc64_pause_t;
};
#endif
#if FORKUNION_TARGET_WASM_WAIT
template <>
struct waiter_for_cpu_class<cpu_class_t::wasm32_v128_k> {
    using type = fu::wasm_wait_t;
};
template <>
struct waiter_for_cpu_class<cpu_class_t::wasm64_extended_k> {
    using type = fu::wasm_wait_t;
};
#endif

/** The waiter a CPU class pairs, spelled short for the variants' explicit instantiations. */
template <cpu_class_t cpu_class_>
using waiter_of = typename waiter_for_cpu_class<cpu_class_>::type;

/** The atomic reference one CPU class pairs: single-instruction LSE read-modify-writes under RCpc
 *  acquiring loads on the Armv8.3+ classes, conditional adds on the CMPCCXADD Xeons, @c amocas on
 *  Zacas RISC-V, and on WebAssembly threads a @c memory.atomic.notify after every releasing write,
 *  so the sleeping waiter wakes on it - the floors, the older classes, and any class whose
 *  @c FORKUNION_TARGET_<BIT> is off in the probe list take the standard one. */
template <cpu_class_t cpu_class_>
struct atomic_ref_for_cpu_class {
    template <typename value_type_>
    using type = fu::standard_atomic_ref<value_type_>;
};
#if FORKUNION_TARGET_X8664_CMPCCXADD
template <>
struct atomic_ref_for_cpu_class<cpu_class_t::intel_sierra_k> {
    template <typename value_type_>
    using type = fu::x86_cmpccxadd_atomic_ref<value_type_>;
};
template <>
struct atomic_ref_for_cpu_class<cpu_class_t::intel_diamond_k> {
    template <typename value_type_>
    using type = fu::x86_cmpccxadd_atomic_ref<value_type_>;
};
#endif
#if FORKUNION_TARGET_ARM64_RCPC
template <>
struct atomic_ref_for_cpu_class<cpu_class_t::apple_m2_k> {
    template <typename value_type_>
    using type = fu::arm64_rcpc_atomic_ref<value_type_>;
};
template <>
struct atomic_ref_for_cpu_class<cpu_class_t::apple_m4_k> {
    template <typename value_type_>
    using type = fu::arm64_rcpc_atomic_ref<value_type_>;
};
template <>
struct atomic_ref_for_cpu_class<cpu_class_t::aws_g5_k> {
    template <typename value_type_>
    using type = fu::arm64_rcpc_atomic_ref<value_type_>;
};
template <>
struct atomic_ref_for_cpu_class<cpu_class_t::nvidia_vera_k> {
    template <typename value_type_>
    using type = fu::arm64_rcpc_atomic_ref<value_type_>;
};
#elif FORKUNION_TARGET_ARM64_LSE
template <>
struct atomic_ref_for_cpu_class<cpu_class_t::apple_m2_k> {
    template <typename value_type_>
    using type = fu::arm64_lse_atomic_ref<value_type_>;
};
template <>
struct atomic_ref_for_cpu_class<cpu_class_t::apple_m4_k> {
    template <typename value_type_>
    using type = fu::arm64_lse_atomic_ref<value_type_>;
};
template <>
struct atomic_ref_for_cpu_class<cpu_class_t::aws_g5_k> {
    template <typename value_type_>
    using type = fu::arm64_lse_atomic_ref<value_type_>;
};
template <>
struct atomic_ref_for_cpu_class<cpu_class_t::nvidia_vera_k> {
    template <typename value_type_>
    using type = fu::arm64_lse_atomic_ref<value_type_>;
};
#endif
#if FORKUNION_TARGET_RISCV64_ZACAS
template <>
struct atomic_ref_for_cpu_class<cpu_class_t::alibaba_c930_k> {
    template <typename value_type_>
    using type = fu::riscv64_zacas_atomic_ref<value_type_>;
};
#endif
#if FORKUNION_TARGET_PPC64_AMO
template <>
struct atomic_ref_for_cpu_class<cpu_class_t::ibm_power10_k> {
    template <typename value_type_>
    using type = fu::ppc64_amo_atomic_ref<value_type_>;
};
#endif
#if FORKUNION_TARGET_WASM_WAIT
template <>
struct atomic_ref_for_cpu_class<cpu_class_t::wasm32_v128_k> {
    template <typename value_type_>
    using type = fu::wasm_atomic_ref<value_type_>;
};
template <>
struct atomic_ref_for_cpu_class<cpu_class_t::wasm64_extended_k> {
    template <typename value_type_>
    using type = fu::wasm_atomic_ref<value_type_>;
};
#endif
#if USEARCH_TARGET_MONOVERSIONED
template <>
struct waiter_for_cpu_class<cpu_class_t::monoversioned_k> {
    using type = fu::preferred_yield_t;
};
template <>
struct atomic_ref_for_cpu_class<cpu_class_t::monoversioned_k> {
    template <typename value_type_>
    using type = fu::preferred_atomic_ref<value_type_>;
};
#endif

/** The cache hints one CPU class pairs: the x86 classes demote with CLDEMOTE and the Arm classes
 *  prefetch with PRFM, all in hint or reserved-NOP space, so no class gains a bit to confirm. */
template <cpu_class_t cpu_class_>
struct cache_hints_for_cpu_class {
    using type = fu::standard_cache_hints_t;
};
#if FORKUNION_TARGET_X8664_CLDEMOTE
template <>
struct cache_hints_for_cpu_class<cpu_class_t::intel_haswell_k> {
    using type = fu::x86_cache_hints_t;
};
template <>
struct cache_hints_for_cpu_class<cpu_class_t::intel_skylake_k> {
    using type = fu::x86_cache_hints_t;
};
template <>
struct cache_hints_for_cpu_class<cpu_class_t::intel_icelake_k> {
    using type = fu::x86_cache_hints_t;
};
template <>
struct cache_hints_for_cpu_class<cpu_class_t::amd_genoa_k> {
    using type = fu::x86_cache_hints_t;
};
template <>
struct cache_hints_for_cpu_class<cpu_class_t::intel_sapphire_k> {
    using type = fu::x86_cache_hints_t;
};
template <>
struct cache_hints_for_cpu_class<cpu_class_t::intel_granite_k> {
    using type = fu::x86_cache_hints_t;
};
template <>
struct cache_hints_for_cpu_class<cpu_class_t::intel_sierra_k> {
    using type = fu::x86_cache_hints_t;
};
template <>
struct cache_hints_for_cpu_class<cpu_class_t::intel_diamond_k> {
    using type = fu::x86_cache_hints_t;
};
#endif
#if FORKUNION_TARGET_ARM64_PRFM
template <>
struct cache_hints_for_cpu_class<cpu_class_t::aws_g2_k> {
    using type = fu::arm64_prefetch_cache_hints_t;
};
template <>
struct cache_hints_for_cpu_class<cpu_class_t::apple_m2_k> {
    using type = fu::arm64_prefetch_cache_hints_t;
};
template <>
struct cache_hints_for_cpu_class<cpu_class_t::apple_m4_k> {
    using type = fu::arm64_prefetch_cache_hints_t;
};
template <>
struct cache_hints_for_cpu_class<cpu_class_t::aws_g5_k> {
    using type = fu::arm64_prefetch_cache_hints_t;
};
template <>
struct cache_hints_for_cpu_class<cpu_class_t::nvidia_vera_k> {
    using type = fu::arm64_prefetch_cache_hints_t;
};
#endif
#if USEARCH_TARGET_MONOVERSIONED
template <>
struct cache_hints_for_cpu_class<cpu_class_t::monoversioned_k> {
    using type = fu::preferred_cache_hints_t;
};
#endif

/** The line every engine's prefetcher steps by: this machine's cache line, or
 *  @c default_alignment_k where no platform source names one. */
inline std::size_t machine_cache_line_bytes() noexcept {
    std::size_t const machine_line_bytes = fu::cache_line_bytes();
    return machine_line_bytes ? machine_line_bytes : util::default_alignment_k;
}

/** The spin hints every core of an architecture holds - PAUSE, YIELD, Zihintpause and Power's
 *  priority nops: the runtime confirms nothing about them, and a class that differs from another by
 *  one of them alone earns no rung. */
inline constexpr fu::capabilities_t baseline_hints_k = fu::capability_x86_pause_k | fu::capability_arm64_yield_k |
                                                       fu::capability_riscv64_pause_k | fu::capability_ppc64_yield_k;

/** Lowers one CPU class onto ForkUnion's mask - the bits the runtime must confirm before the
 *  class's waiter and atomic reference are trusted, read off the two types themselves. */
template <cpu_class_t cpu_class_>
constexpr fu::capabilities_t forkunion_capabilities_of() noexcept {
    constexpr fu::capabilities_t waits_k = waiter_of<cpu_class_>::capability_k;
    constexpr fu::capabilities_t atomics_k =
        atomic_ref_for_cpu_class<cpu_class_>::template type<util::u32_t>::capabilities_k;
    return static_cast<fu::capabilities_t>((waits_k | atomics_k) & ~baseline_hints_k);
}

/** ForkUnion's mask for a class named at run time, read off the template per class. */
constexpr fu::capabilities_t forkunion_capabilities_of(cpu_class_t cpu_class) noexcept {
    switch (cpu_class) {
    case cpu_class_t::intel_haswell_k: return forkunion_capabilities_of<cpu_class_t::intel_haswell_k>();
    case cpu_class_t::intel_sierra_k: return forkunion_capabilities_of<cpu_class_t::intel_sierra_k>();
    case cpu_class_t::intel_skylake_k: return forkunion_capabilities_of<cpu_class_t::intel_skylake_k>();
    case cpu_class_t::intel_icelake_k: return forkunion_capabilities_of<cpu_class_t::intel_icelake_k>();
    case cpu_class_t::amd_genoa_k: return forkunion_capabilities_of<cpu_class_t::amd_genoa_k>();
    case cpu_class_t::intel_sapphire_k: return forkunion_capabilities_of<cpu_class_t::intel_sapphire_k>();
    case cpu_class_t::intel_granite_k: return forkunion_capabilities_of<cpu_class_t::intel_granite_k>();
    case cpu_class_t::intel_diamond_k: return forkunion_capabilities_of<cpu_class_t::intel_diamond_k>();
    case cpu_class_t::aws_g2_k: return forkunion_capabilities_of<cpu_class_t::aws_g2_k>();
    case cpu_class_t::apple_m2_k: return forkunion_capabilities_of<cpu_class_t::apple_m2_k>();
    case cpu_class_t::apple_m4_k: return forkunion_capabilities_of<cpu_class_t::apple_m4_k>();
    case cpu_class_t::aws_g5_k: return forkunion_capabilities_of<cpu_class_t::aws_g5_k>();
    case cpu_class_t::nvidia_vera_k: return forkunion_capabilities_of<cpu_class_t::nvidia_vera_k>();
    case cpu_class_t::alibaba_c930_k: return forkunion_capabilities_of<cpu_class_t::alibaba_c930_k>();
    case cpu_class_t::ibm_power10_k: return forkunion_capabilities_of<cpu_class_t::ibm_power10_k>();
    case cpu_class_t::loongson_3a6000_k: return forkunion_capabilities_of<cpu_class_t::loongson_3a6000_k>();
    case cpu_class_t::wasm32_v128_k: return forkunion_capabilities_of<cpu_class_t::wasm32_v128_k>();
    case cpu_class_t::wasm64_extended_k: return forkunion_capabilities_of<cpu_class_t::wasm64_extended_k>();
    case cpu_class_t::monoversioned_k: return forkunion_capabilities_of<cpu_class_t::monoversioned_k>();
    default: return forkunion_capabilities_of<cpu_class_t::serial_k>();
    }
}

/** What one handle may use: the masks this machine runs, intersected with a ceiling class's masks
 *  when one is set. */
struct cpu_ceiling_t {
    nk_capability_t compute = nk_cap_serial_k;
    sz_capability_t strings = sz_cap_serial_k;
    fu::capabilities_t sync = fu::capabilities_unknown_k;
};

/** Whether @p rung fits under @p ceiling: its kits and waiters need nothing the ceiling lacks. */
constexpr bool cpu_rung_fits(cpu_class_t rung, cpu_ceiling_t ceiling) noexcept {
    return (numkong_capabilities_of(rung) & ~ceiling.compute) == 0 &&
           (stringzilla_capabilities_of(rung) & ~ceiling.strings) == 0 &&
           (forkunion_capabilities_of(rung) & ~ceiling.sync) == 0;
}

/** What NumKong may run across the classes of the ladder this build compiled. */
template <cpu_class_t... classes_>
constexpr nk_capability_t compiled_capabilities(cpu_ladder<classes_...>) noexcept {
    return ((cpu_class_compiled(classes_) ? numkong_capabilities_of(classes_) : nk_capability_t {0}) | ...);
}

/** What NumKong may run on the newest compiled class that fits @p ceiling, or nothing. */
template <cpu_class_t... classes_>
nk_capability_t newest_capabilities(cpu_ladder<classes_...>, cpu_ceiling_t ceiling) noexcept {
    nk_capability_t mask = 0;
    [[maybe_unused]] bool const found = ((cpu_class_compiled(classes_) && cpu_rung_fits(classes_, ceiling) &&
                                          (mask = numkong_capabilities_of(classes_), true)) ||
                                         ...);
    return mask;
}

/** The ceiling of a handle capped at @p ceiling_class, the one caller of NumKong's, StringZilla's
 *  and ForkUnion's detection and of the AMX grant, whose refusal clears the AMX bits. A class this
 *  machine lacks narrows the ceiling to the masks both share rather than refusing. Answers
 *  @c invalid_argument_k for a value no class takes, and @c unsupported_k when no compiled class
 *  fits the ceiling, as on a monoversioned build under an older CPU or a lower ceiling. */
inline util::expected<cpu_ceiling_t> pick_cpu_ceiling(usearch_cpu_class_t const& ceiling_class) noexcept {
    if (util::stored_enum_value(ceiling_class) != usearch_cpu_class_unknown_k && !listed(cpu_classes_k, ceiling_class))
        return {{}, {util::status_code_t::invalid_argument_k, "No CPU class has that value"}};
    cpu_ceiling_t ceiling;
    if (nk_capabilities_detected_cpu(&ceiling.compute) != nk_success_k) ceiling.compute = nk_cap_serial_k;
    if (sz_capabilities_detected_cpu(&ceiling.strings) != sz_success_k) ceiling.strings = sz_cap_serial_k;
    ceiling.sync = fu::cpu_capabilities();
    nk_capability_t const tiles = ceiling.compute & (nk_cap_sapphireamx_k | nk_cap_graniteamx_k | nk_cap_diamondamx_k);
    if (tiles && nk_configure_thread_cpu(tiles) != nk_success_k) ceiling.compute &= ~tiles;
    if (ceiling_class != usearch_cpu_class_unknown_k) {
        cpu_class_t const capped = cpu_class_of(ceiling_class);
        ceiling.compute &= numkong_capabilities_of(capped);
        ceiling.strings = static_cast<sz_capability_t>(ceiling.strings & stringzilla_capabilities_of(capped));
        ceiling.sync = static_cast<fu::capabilities_t>(ceiling.sync & forkunion_capabilities_of(capped));
    }
    bool const compiled = []<cpu_class_t... classes_>(cpu_ladder<classes_...>, cpu_ceiling_t under) noexcept {
        return ((cpu_class_compiled(classes_) && cpu_rung_fits(classes_, under)) || ...);
    }(cpu_ladder_t {}, ceiling);
    if (!compiled) return {ceiling, {util::status_code_t::unsupported_k, "No compiled class fits the CPU ceiling"}};
    return {ceiling, util::status_code_t::success_k};
}

/** One class's row: its reference over the status, the claim and the named-call counts,
 *  its waiter between their loads. */
template <cpu_class_t cpu_class_>
host_verbs_t host_verbs_of() noexcept {
    using status_ref_t = typename atomic_ref_for_cpu_class<cpu_class_>::template type<usearch_status_t>;
    using status_reader_t = typename atomic_ref_for_cpu_class<cpu_class_>::template type<usearch_status_t const>;
    using claim_ref_t = typename atomic_ref_for_cpu_class<cpu_class_>::template type<call_claim_t>;
    using claim_reader_t = typename atomic_ref_for_cpu_class<cpu_class_>::template type<call_claim_t const>;
    using wait_t = waiter_of<cpu_class_>;
    return {
        [](usearch_outcome_t* outcome, usearch_status_t status, std::memory_order order) noexcept {
            status_ref_t(outcome->status).store(status, order);
        },
        [](usearch_outcome_t const* outcome) noexcept {
            return status_reader_t(outcome->status).load(std::memory_order_acquire);
        },
        [](usearch_outcome_t const* outcome) noexcept {
            status_reader_t const status {outcome->status};
            usearch_status_t seen = status.load(std::memory_order_acquire);
            for (; seen == usearch_status_deferred_k; seen = status.load(std::memory_order_acquire))
                wait_t {}(&outcome->status, seen, 0u, fu::wait_capped_t {});
            return seen;
        },
        [](call_claim_t* claim) noexcept {
            return claim_ref_t(*claim).exchange(call_claim_t::held_k, std::memory_order_acquire) ==
                   call_claim_t::free_k;
        },
        [](call_claim_t* claim) noexcept {
            claim_ref_t(*claim).store(call_claim_t::free_k, std::memory_order_release);
        },
        [](call_claim_t const* claim) noexcept {
            claim_reader_t const held {*claim};
            for (call_claim_t observed; (observed = held.load(std::memory_order_acquire)) == call_claim_t::held_k;)
                wait_t {}(claim, observed, 0u, fu::wait_capped_t {});
        },
        [](fu::lifetime_t* lifetime) noexcept {
            return lifetime->enter<wait_t, atomic_ref_for_cpu_class<cpu_class_>::template type>();
        },
        [](fu::lifetime_t* lifetime) noexcept {
            lifetime->leave<wait_t, atomic_ref_for_cpu_class<cpu_class_>::template type>();
        },
        [](fu::lifetime_t* lifetime) noexcept {
            return lifetime->enter_child<wait_t, atomic_ref_for_cpu_class<cpu_class_>::template type>();
        },
        [](fu::lifetime_t* lifetime) noexcept {
            return lifetime->leave_child<wait_t, atomic_ref_for_cpu_class<cpu_class_>::template type>();
        },
        [](fu::lifetime_t* lifetime) noexcept {
            return lifetime->close<wait_t, atomic_ref_for_cpu_class<cpu_class_>::template type>();
        },
        [](fu::lifetime_t* lifetime) noexcept {
            lifetime->settle<wait_t, atomic_ref_for_cpu_class<cpu_class_>::template type>();
        },
        [](fu::lifetime_t* lifetime) noexcept {
            return lifetime->closed<atomic_ref_for_cpu_class<cpu_class_>::template type>();
        },
        [](fu::lifetime_t* lifetime, util::u32_t allowed) noexcept {
            lifetime->wait_calls<wait_t, atomic_ref_for_cpu_class<cpu_class_>::template type>(allowed);
        },
    };
}

inline host_verbs_t const& host_verbs() noexcept {
    static host_verbs_t const picked = []<cpu_class_t... classes_>(cpu_ladder<classes_...>) noexcept {
        cpu_ceiling_t const ceiling = pick_cpu_ceiling(usearch_cpu_class_unknown_k).value;
        host_verbs_t row = host_verbs_of<cpu_ladder_floor_k>();
        bool found = false;
        auto rung = [&]<cpu_class_t class_>() noexcept {
            if constexpr (cpu_class_compiled(class_))
                if (!found && cpu_rung_fits(class_, ceiling)) row = host_verbs_of<class_>(), found = true;
        };
        (rung.template operator()<classes_>(), ...);
        return row;
    }(cpu_ladder_t {});
    return picked;
}

#pragma endregion CPU Classes

#pragma region Residencies

/** Every I/O queue this build admits, yielding between polls, since one NVMe executor serves every
 *  CPU class. */
using default_io_queue_t = util::default_io_queue<fu::standard_yield_t>;

/** The executor over every engine this build admits, each thread's NVMe class picked at spawn. */
using nvme_executor_t = util::nvme_executor<default_io_queue_t, fu::pool_t>;

using util::a_gpu_executor;
using util::caller_t;
using util::cuda_module_t;
using util::gpu_device_t;
using util::gpu_devices_capacity_k;
using util::gpu_drivers_t;
using util::hip_module_t;
using util::kernel_tables;
using util::metal_module_t;

/** Residency discrimination off the alternative's own executor type - no second tag exists to
 *  disagree with the variant. */
template <typename multi_type_>
inline constexpr bool is_ram_index = requires {
    requires std::is_same_v<typename multi_type_::executor_t, util::ram_executor<fu::pool_t>>;
};

/** Whether an executor drives GPUs: every vendor's names the vendor it drives. */
template <typename executor_type_>
inline constexpr bool is_gpu_executor = requires { executor_type_::vendor_k; };

template <typename multi_type_>
inline constexpr bool is_vram_index = requires { requires is_gpu_executor<typename multi_type_::executor_t>; };

template <typename multi_type_>
inline constexpr bool is_nvme_index = requires {
    requires std::is_same_v<typename multi_type_::executor_t, nvme_executor_t>;
};

/** Where a variant runs and which executor it takes, the dense and basic modalities alike. */
enum class vendored_residency_t : util::u32_t {
    ram_k,
    nvme_k,
    vram_nvidia_k,
    vram_amd_k,
    vram_apple_k,
};

/** The executor each residency's verbs take. */
template <vendored_residency_t residency_>
struct vendored_residency_executor;
template <>
struct vendored_residency_executor<vendored_residency_t::ram_k> {
    using type = util::ram_executor<fu::pool_t>;
};
template <>
struct vendored_residency_executor<vendored_residency_t::nvme_k> {
    using type = nvme_executor_t;
};
template <>
struct vendored_residency_executor<vendored_residency_t::vram_nvidia_k> {
    using type = util::cuda_executor_t;
};
template <>
struct vendored_residency_executor<vendored_residency_t::vram_amd_k> {
    using type = util::hip_executor_t;
};
template <>
struct vendored_residency_executor<vendored_residency_t::vram_apple_k> {
    using type = util::metal_executor_t;
};

/** The residency whose verbs take @p executor_type_. */
template <typename executor_type_>
inline constexpr vendored_residency_t vendored_residency_of =
    std::is_same_v<executor_type_, util::ram_executor<fu::pool_t>> ? vendored_residency_t::ram_k
    : std::is_same_v<executor_type_, nvme_executor_t>              ? vendored_residency_t::nvme_k
    : std::is_same_v<executor_type_, util::cuda_executor_t>        ? vendored_residency_t::vram_nvidia_k
    : std::is_same_v<executor_type_, util::hip_executor_t>         ? vendored_residency_t::vram_amd_k
                                                                   : vendored_residency_t::vram_apple_k;

#pragma region Shared VRAM

/** The GPU side of the process, built at its first VRAM call: every vendor's driver, every device
 *  they report, NVIDIA first, then AMD, then Apple, a device's position here being its ordinal in
 *  the C interface, the classes whose bundles load on each, probed when it is first asked about,
 *  and every vendor's kernels, loaded once per device and shared by every executor there. A device
 *  no class runs on is listed too and refuses all work. */
struct gpu_runtime_t {
    gpu_drivers_t drivers;
    gpu_device_t devices[3 * gpu_devices_capacity_k];

    /** The classes whose bundles load on each device, zero until probed, and where none does. */
    gpu_class_mask_t loaded[3 * gpu_devices_capacity_k] = {};
    kernel_tables<cuda_module_t> cuda_kernels;
    kernel_tables<hip_module_t> hip_kernels;
    kernel_tables<metal_module_t> metal_kernels;
    std::size_t devices_count = 0;

    gpu_runtime_t() noexcept;
};

/** The one runtime every VRAM call passes its drivers down from. */
inline gpu_runtime_t& gpu_runtime() noexcept {
    static gpu_runtime_t runtime;
    return runtime;
}

/** Every vendor's driver, loaded at the first VRAM call. */
inline gpu_drivers_t& gpu_drivers() noexcept { return gpu_runtime().drivers; }

/** What the calling thread had current in the runtime of the vendor of @p executor_type_ , which is
 *  current again once the answer dies; a host executor opens no driver. */
template <typename executor_type_>
caller_t<executor_type_> caller_of() noexcept {
    if constexpr (a_gpu_executor<executor_type_>)
        return caller_of(gpu_drivers(), std::type_identity<executor_type_> {});
    else return {};
}

/** Every GPU the drivers report, as the ABI numbers them. */
inline std::span<gpu_device_t const> gpu_devices() noexcept {
    gpu_runtime_t const& runtime = gpu_runtime();
    return {runtime.devices, runtime.devices_count};
}

#pragma endregion Shared VRAM

/** Applies @p visitor to the verb table @p tables hold, as @c std::visit does, and leaves the
 *  calling thread the device it had current, as the entries select their own. */
template <typename visitor_type_, typename tables_type_>
void visit_tables(visitor_type_&& visitor, tables_type_ const& tables) noexcept {
    std::visit(
        [&]<typename verbs_type_>(verbs_type_ const* verbs) noexcept {
            [[maybe_unused]] auto const caller = caller_of<typename verbs_type_::executor_t>();
            visitor(verbs);
        },
        tables);
}

/** USearch's optional entries of the vendor @p executor drives, which a shard's storage maps
 *  through. */
inline util::cuda_extensions_t const& gpu_extensions_of(util::cuda_executor_t const&) noexcept {
    return gpu_drivers().extensions.cuda;
}
inline util::hip_extensions_t const& gpu_extensions_of(util::hip_executor_t const&) noexcept {
    return gpu_drivers().extensions.hip;
}

/** The probe of each GPU class, the bounds of one empty kernel for its codes, which CMake writes
 *  for every kept NVIDIA and AMD class whatever the selections keep. */
extern "C" util::byte_t const* const usearch_nvidia_ampere_probe[];
extern "C" util::byte_t const* const usearch_nvidia_ada_probe[];
extern "C" util::byte_t const* const usearch_nvidia_hopper_probe[];
extern "C" util::byte_t const* const usearch_nvidia_blackwell_probe[];
extern "C" util::byte_t const* const usearch_nvidia_blackwellrtx_probe[];
extern "C" util::byte_t const* const usearch_amd_cdna3_probe[];
extern "C" util::byte_t const* const usearch_amd_cdna4_probe[];
extern "C" util::byte_t const* const usearch_amd_cdna5_probe[];

/** The device code the loader is asked about for @p gpu_class: its probe, empty where the build
 *  has none. */
inline util::bytes_view_t gpu_class_probe_of(gpu_class_t gpu_class) noexcept {
    util::byte_t const* const* bounds = nullptr;
    switch (gpu_class) {
#if USEARCH_TARGET_NVIDIA_AMPERE
    case gpu_class_t::nvidia_ampere_k: bounds = usearch_nvidia_ampere_probe; break;
#endif
#if USEARCH_TARGET_NVIDIA_ADA
    case gpu_class_t::nvidia_ada_k: bounds = usearch_nvidia_ada_probe; break;
#endif
#if USEARCH_TARGET_NVIDIA_HOPPER
    case gpu_class_t::nvidia_hopper_k: bounds = usearch_nvidia_hopper_probe; break;
#endif
#if USEARCH_TARGET_NVIDIA_BLACKWELL
    case gpu_class_t::nvidia_blackwell_k: bounds = usearch_nvidia_blackwell_probe; break;
#endif
#if USEARCH_TARGET_NVIDIA_BLACKWELLRTX
    case gpu_class_t::nvidia_blackwellrtx_k: bounds = usearch_nvidia_blackwellrtx_probe; break;
#endif
#if USEARCH_TARGET_AMD_CDNA3
    case gpu_class_t::amd_cdna3_k: bounds = usearch_amd_cdna3_probe; break;
#endif
#if USEARCH_TARGET_AMD_CDNA4
    case gpu_class_t::amd_cdna4_k: bounds = usearch_amd_cdna4_probe; break;
#endif
#if USEARCH_TARGET_AMD_CDNA5
    case gpu_class_t::amd_cdna5_k: bounds = usearch_amd_cdna5_probe; break;
#endif
    default: return {};
    }
    return {bounds[0], bounds[1]};
}

/** Whether @p device runs @p gpu_class, as the loader of @p drivers answers: the driver loads a
 *  class's device code only where some code it holds runs there, and an Apple class runs from the
 *  Apple family it needs on. */
inline bool gpu_class_serves(gpu_class_t gpu_class, util::gpu_device_t const& device,
                             util::gpu_drivers_t& drivers) noexcept {
    if (gpu_vendor_of(gpu_class) != device.vendor || !gpu_class_compiled(gpu_class)) return false;
    int const ordinal = static_cast<int>(device.vendor_ordinal);
    switch (device.vendor) {
    case util::gpu_vendor_t::nvidia_k:
        return drivers.cuda.retain_device(ordinal) == util::cuda_success_k &&
               succeeded(util::cuda_module_t::load(drivers.cuda, ordinal, gpu_class_probe_of(gpu_class)).status);
    case util::gpu_vendor_t::amd_k:
        return succeeded(util::hip_module_t::load(drivers.hip, ordinal, gpu_class_probe_of(gpu_class)).status);
    case util::gpu_vendor_t::apple_k: return device.architecture_major >= apple_family_of(gpu_class);
    default: return false;
    }
}

/** Lists every device the drivers reach, but a vendor whose optional entries USearch's storage
 *  needs are missing, probing none, so the listing opens no context on any device. */
inline gpu_runtime_t::gpu_runtime_t() noexcept {
    util::gpu_device_t listed[3 * util::gpu_devices_capacity_k];
    std::size_t const listed_count = util::list_gpu_devices(drivers, listed);
    for (std::size_t position = 0; position != listed_count; ++position) {
        util::gpu_device_t const& device = listed[position];
        if ((device.vendor == util::gpu_vendor_t::nvidia_k && !drivers.extensions.cuda) ||
            (device.vendor == util::gpu_vendor_t::amd_k && !drivers.extensions.hip))
            continue;
        devices[devices_count++] = device;
    }
}

/** The classes whose bundles load on the device at listing @p position, probed until one does, so
 *  the process opens a context only on devices something asks about. */
inline gpu_class_mask_t gpu_classes_loaded(std::size_t position) noexcept {
    gpu_runtime_t& runtime = gpu_runtime();
    fu::standard_atomic_ref<gpu_class_mask_t> const loaded(runtime.loaded[position]);
    if (gpu_class_mask_t const kept = loaded.load(std::memory_order_acquire)) return kept;
    gpu_class_mask_t found = 0;
    for (usearch_gpu_class_t const gpu_class : gpu_classes_k)
        if (gpu_class_serves(static_cast<gpu_class_t>(gpu_class), runtime.devices[position], runtime.drivers))
            found |= gpu_class_bit(static_cast<gpu_class_t>(gpu_class));
    // Racing first asks probe the same device alike, so either store stands.
    loaded.store(found, std::memory_order_release);
    return found;
}

/** Resolves the devices @p vram names against this process's listing, under
 *  @p gpu_class_ceiling, probing only those devices. */
inline util::expected<gpu_placement_t> resolve_placement(usearch_vram_options_t const& vram,
                                                         usearch_gpu_class_t const& gpu_class_ceiling) noexcept {
    std::span<util::gpu_device_t const> const listed = gpu_devices();
    gpu_class_mask_t loaded[3 * util::gpu_devices_capacity_k];
    std::span<gpu_class_mask_t> const masks {loaded, listed.size()};
    // As if every class loaded, so a bad ceiling, ordinal or vendor mix is refused before a probe.
    for (gpu_class_mask_t& mask : masks) mask = ~gpu_class_mask_t {0};
    auto const assumed = resolve_placement(listed, masks, vram, gpu_class_ceiling);
    if (failed(assumed.status)) return assumed;
    for (std::int32_t const ordinal : assumed.value.positions)
        loaded[ordinal] = gpu_classes_loaded(static_cast<std::size_t>(ordinal));
    return resolve_placement(listed, masks, vram, gpu_class_ceiling);
}

/** Whether @p device is the one executors of @p executor_type_ number @p ordinal, as shards do. */
template <typename executor_type_>
inline bool is_device_of(util::gpu_device_t const& device, std::size_t ordinal) noexcept {
    return device.vendor == executor_type_::vendor_k && device.vendor_ordinal == ordinal;
}

/** The checkpoint in @p bytes and where it sits: on the NVIDIA or AMD device whose memory holds it,
 *  which no host read reaches, or on the host, as host pages and Apple's unified memory are. */
inline util::checkpoint_source_t checkpoint_source_of(util::bytes_view_t bytes) noexcept {
    util::gpu_drivers_t const& drivers = gpu_drivers();
    int const nvidia = util::cuda_device_of(drivers.cuda, bytes.data());
    return {bytes, nvidia >= 0 ? nvidia : util::hip_device_of(drivers.hip, bytes.data())};
}

/** Copies the NVIDIA or AMD device bytes @p source into the host's @p destination through the
 *  driver whose device holds them, returning once they arrived, as a checkpoint's headers cross. */
inline util::status_t copy_off_device(util::bytes_span_t destination, util::bytes_view_t source) noexcept {
    if (destination.size() != source.size()) return util::status_code_t::config_mismatch_k;
    util::gpu_drivers_t& drivers = gpu_drivers();
    // The bytes may sit on a device only the caller opened so far.
    if (int const nvidia = util::cuda_device_of(drivers.cuda, source.data()); nvidia >= 0) {
        util::cuda_caller_context_t const caller {drivers.cuda};
        return drivers.cuda.retain_device(nvidia) == util::cuda_success_k &&
                       util::cuda_set_device(drivers.cuda, nvidia) == util::cuda_success_k &&
                       util::cuda_copy(drivers.cuda, destination.data(), source.data(), source.size()) ==
                           util::cuda_success_k
                   ? util::status_code_t::success_k
                   : util::status_code_t::device_k;
    }
    if (int const amd = util::hip_device_of(drivers.hip, source.data()); amd >= 0) {
        util::hip_caller_device_t const caller {drivers.hip};
        return util::hip_set_device(drivers.hip, amd) == util::hip_success_k &&
                       drivers.hip.copy(destination.data(), source.data(), source.size(),
                                        util::hip_copy_device_to_host_k) == util::hip_success_k
                   ? util::status_code_t::success_k
                   : util::status_code_t::device_k;
    }
    return util::status_code_t::device_k;
}

/** Writes into @p into the listing positions an executor naming no devices drives: the first
 *  device with a class under @p ceiling, then each later device of its vendor while every device
 *  taken still shares a class under the ceiling, so the executor spans no devices lacking one. */
inline util::status_t every_known_gpu(usearch_gpu_class_t ceiling, util::growing_buffer<std::int32_t>& into) noexcept {
    std::span<util::gpu_device_t const> const listed = gpu_devices();
    if (failed(into.reserve_exactly(listed.size()))) return util::status_code_t::out_of_memory_k;
    std::size_t first = 0;
    gpu_class_mask_t shared = 0;
    for (; first != listed.size(); ++first) {
        // A ceiling off this vendor's ladder opens none of its devices.
        if (pick_gpu_class(listed[first].vendor, ~gpu_class_mask_t {0}, ceiling) == gpu_class_t::unknown_k) continue;
        shared = gpu_classes_loaded(first);
        if (pick_gpu_class(listed[first].vendor, shared, ceiling) != gpu_class_t::unknown_k) break;
    }
    for (std::size_t position = first; position != listed.size(); ++position) {
        if (listed[position].vendor != listed[first].vendor) continue;
        gpu_class_mask_t const loaded = gpu_classes_loaded(position);
        if (pick_gpu_class(listed[first].vendor, shared & loaded, ceiling) != gpu_class_t::unknown_k)
            shared &= loaded, into.push_back_reserved(static_cast<std::int32_t>(position));
    }
    return util::status_code_t::success_k;
}

// The device listing crosses the ABI by casts, so the C vendors and classes mirror the engine's.
static_assert(std::to_underlying(util::gpu_vendor_t::apple_k) == usearch_gpu_vendor_apple_k,
              "The listing crosses the C interface by cast, so the C vendor must match the engine's");
static_assert(std::to_underlying(gpu_class_t::apple_metal10_k) == usearch_gpu_class_apple_metal10_k,
              "The listing crosses the C interface by cast, so the C class must match the engine's");

#pragma endregion Residencies

#pragma region Calls

/** Every argument structure that names an executor, so a delegated call keeps its arguments by
 *  value; whatever the copy points to stays the caller's until final. */
using deferred_arguments_t = std::variant< //

    /* No call */
    std::monostate, //

    /* Loading */
    usearch_dense_load_ram_t, usearch_dense_load_ram_buffer_t, usearch_dense_view_nvme_t,                //
    usearch_dense_load_nvme_t, usearch_dense_load_vram_t, usearch_dense_load_vram_buffer_t,              //
    usearch_sequence_load_ram_t, usearch_sequence_load_ram_buffer_t, usearch_sequence_view_nvme_t,       //
    usearch_sequence_load_vram_t, usearch_sequence_load_vram_buffer_t,                                   //
    usearch_shapes_load_ram_t, usearch_shapes_load_ram_buffer_t, usearch_shapes_view_nvme_t,             //
    usearch_shapes_load_vram_t, usearch_shapes_load_vram_buffer_t,                                       //
    usearch_geospatial_load_ram_t, usearch_geospatial_load_ram_buffer_t, usearch_geospatial_view_nvme_t, //
    usearch_geospatial_load_vram_t, usearch_geospatial_load_vram_buffer_t,                               //

    /* Building */
    usearch_dense_reserve_t, usearch_dense_clear_t, usearch_dense_insert_t,                //
    usearch_sequence_reserve_t, usearch_sequence_clear_t, usearch_sequence_insert_t,       //
    usearch_shapes_reserve_t, usearch_shapes_clear_t, usearch_shapes_insert_t,             //
    usearch_geospatial_reserve_t, usearch_geospatial_clear_t, usearch_geospatial_insert_t, //

    /* Refining */
    usearch_dense_refine_t, usearch_dense_health_t, usearch_dense_reshard_t,                //
    usearch_sequence_refine_t, usearch_sequence_health_t, usearch_sequence_reshard_t,       //
    usearch_shapes_refine_t, usearch_shapes_health_t, usearch_shapes_reshard_t,             //
    usearch_geospatial_refine_t, usearch_geospatial_health_t, usearch_geospatial_reshard_t, //

    /* Plans */
    usearch_dense_refine_plan_finish_t, usearch_dense_reshard_plan_finish_t,           //
    usearch_sequence_refine_plan_finish_t, usearch_sequence_reshard_plan_finish_t,     //
    usearch_shapes_refine_plan_finish_t, usearch_shapes_reshard_plan_finish_t,         //
    usearch_geospatial_refine_plan_finish_t, usearch_geospatial_reshard_plan_finish_t, //

    /* Reading */
    usearch_dense_search_t, usearch_dense_search_stream_next_t, usearch_dense_count_t, usearch_dense_get_t,      //
    usearch_dense_cursor_next_t, usearch_dense_sample_t, usearch_dense_describe_t,                               //
    usearch_sequence_search_t, usearch_sequence_count_t, usearch_sequence_get_t, usearch_sequence_cursor_next_t, //
    usearch_sequence_sample_t, usearch_sequence_describe_t,                                                      //
    usearch_shapes_search_t, usearch_shapes_count_t, usearch_shapes_get_t, usearch_shapes_cursor_next_t,         //
    usearch_shapes_sample_t, usearch_shapes_describe_t,                                                          //
    usearch_geospatial_search_t, usearch_geospatial_within_t, usearch_geospatial_count_t,                        //
    usearch_geospatial_get_t, usearch_geospatial_cursor_next_t, usearch_geospatial_sample_t,                     //
    usearch_geospatial_describe_t,                                                                               //

    /* Persisting */
    usearch_dense_save_t, usearch_dense_save_buffer_t, usearch_dense_metadata_read_t,                //
    usearch_dense_metadata_read_buffer_t,                                                            //
    usearch_sequence_save_t, usearch_sequence_save_buffer_t, usearch_sequence_metadata_read_t,       //
    usearch_sequence_metadata_read_buffer_t,                                                         //
    usearch_shapes_save_t, usearch_shapes_save_buffer_t, usearch_shapes_metadata_read_t,             //
    usearch_shapes_metadata_read_buffer_t,                                                           //
    usearch_geospatial_save_t, usearch_geospatial_save_buffer_t, usearch_geospatial_metadata_read_t, //
    usearch_geospatial_metadata_read_buffer_t,                                                       //

    /* Products */
    usearch_dense_multiply_t, usearch_dense_maxsim_t>;

/** The stream a body leaves its call to, whose callback finishes it once the device ran everything
 *  the body submitted; none for a call the body finished. */
using lead_stream_t = std::variant<std::monostate, util::cuda_executor_t::stream_t*, util::hip_executor_t::stream_t*>;

/** The GPU executor's own claim a call its stream finishes keeps until that finish. */
using device_claim_t = std::variant<std::monostate, util::cuda_executor_t::claim_t, util::hip_executor_t::claim_t>;

/** A reshard's lists, every handle of which its call entered: the caller's own arrays, unchanged
 *  until the call is final, and the reader of their handles' lifetimes. */
struct named_lists_t {
    void const* sources = nullptr;
    void const* targets = nullptr;
    std::size_t sources_count = 0, targets_count = 0;
    fu::lifetime_t* (*lifetime_at)(void const*, std::size_t) noexcept = nullptr;
};

/** The lifetimes a call entered - its index or target, cursor, plan and arena, and a reshard's
 *  lists - which it leaves at its end; null where it names none or the handle was closed. */
struct named_calls_t {
    std::array<fu::lifetime_t*, 5> handles {};
    named_lists_t lists;
};

/** A plan its opening call half made, freed once that call left the handles the plan is a child
 *  of, as the last child of a closed parent releases it only outside the calls on it. */
struct orphaned_plan_t {
    void* plan = nullptr;
    void (*free)(void*) noexcept = nullptr;

    /** Frees the plan, if any, once. */
    void operator()() noexcept {
        if (plan) std::exchange(free, nullptr)(std::exchange(plan, nullptr));
    }
};

/** What a body answers before it reports anything, so a path that forgot to report finishes as a
 *  defect rather than hanging its waiters. */
inline constexpr usearch_outcome_t unreported_k {usearch_status_internal_k,
                                                 "The call finished without reporting a status"};

/** What a body answers: the outcome it recorded, and the stream that finishes the call, which the
 *  router arms once the body unwound, or none for a call whose outcome the router publishes. */
struct prepared_call_t {
    usearch_outcome_t outcome = unreported_k;
    lead_stream_t lead;

    /** The executor's lifetime a body without a claim entered, left once the outcome is final. */
    fu::lifetime_t* entered = nullptr;
};

/** The one call that holds a USearch executor, from its claim to its end. */
struct holding_call_t {

    /** Free, or held by the call from its claim to its end. */
    call_claim_t claim = call_claim_t::free_k;

    /** The call's copy of its arguments, which the pool's first worker serves when the call is
     *  handed to the pool, and whose outputs a failing stream clears, since the caller's structure
     *  may go out of scope. */
    deferred_arguments_t delegated_arguments;

    /** The caller's outcome, published last. */
    usearch_outcome_t* outcome = nullptr;

    /** The status the body answered, which @c end_call publishes. */
    usearch_outcome_t recorded = unreported_k;

    /** The arena the call holds, which @c end_call lets go of before publishing. */
    usearch_arena_t arena = nullptr;

    /** The lifetimes the router entered, which @c end_call leaves. */
    named_calls_t named_calls {};

    /** A plan the body half made, which @c end_call frees once the call left its parents. */
    orphaned_plan_t orphan;

    /** The GPU executor's claim a call its stream finishes keeps, which @c end_call releases. */
    device_claim_t device_claim;

    /** The epoch the read of a call its stream finishes began under, which the finish compares. */
    util::epoch_watch_t watch;

    /** The thread serving the body: the submitting thread, or the pool's first worker. */
    std::thread::id body_thread;
};

/** The state behind @c usearch_executor_t: the call holding it and one residency's executor; the
 *  variant is the kind tag, so no second word can disagree. */
struct usearch_executor_handle_t {

    /** The one call that holds the executor, from its claim to its end. */
    holding_call_t holding_call;

    /** The calls on the executor, whatever else uses its streams, such as a new arena or the free
     *  of one, and its close. */
    fu::lifetime_t lifetime;

    /** The residency's executor, none once released. */
    std::variant<std::monostate, util::ram_executor<fu::pool_t>, nvme_executor_t, util::gpu_executor_t> residency;

    /** What the close found as it drained every stream, which arenas freed later ask instead of the
     *  streams, and which that close answers; written once, under the claim. */
    util::status_t drained;

    /** Where the calls compute, which a close leaves as it was: VRAM once it drives GPUs. */
    usearch_residency_t computes_in = usearch_residency_ram_k;
};

/** The allow-mask a pool spawns under @p ceiling: every thread and memory facility, and only the
 *  instruction bits the ceiling holds. */
constexpr fu_capabilities_t forkunion_allowed_of(cpu_ceiling_t ceiling) noexcept {
    return static_cast<fu_capabilities_t>((fu_capabilities_all_k & ~fu_capability_any_instruction_k) | ceiling.sync |
                                          baseline_hints_k);
}

/** Discovers the topology and spawns @p threads over it into @p handle under @p ceiling, near the
 *  one memory domain @p ram names on a machine of several, each thread's scratch holding at most
 *  @p scratch_limit bytes, answering @p handle, or null once the outcome records why not; zero
 *  threads takes @ref default_threads over the cores it spawns on. */
inline usearch_executor_t spawn_ram_executor(usearch_executor_handle_t& handle, std::size_t threads,
                                             cpu_ceiling_t ceiling, usearch_ram_options_t const& ram,
                                             std::size_t scratch_limit, usearch_outcome_t* outcome) noexcept {
    fu::topology_t topology;
    if (fu::failed(topology.harvest()))
        return propagate_error(usearch_status_device_k, outcome, "Topology discovery failed"), nullptr;
    // A pool spawns near one memory domain or across all of them, so several named ones take all.
    bool const near_one = ram.memory_domains && ram.memory_domains_count == 1 && topology.memory_domains_count() > 1;
    fu_memory_domain_id_t const near_domain = near_one ? static_cast<fu_memory_domain_id_t>(ram.memory_domains[0])
                                                       : util::no_memory_domain_k;
    if (!threads) threads = default_threads(topology, near_domain);
    auto [spawned, status] = near_one ? spawn_near(topology.get(), near_domain, threads, forkunion_allowed_of(ceiling),
                                                   scratch_limit)
                                      : spawn(topology.get(), threads, forkunion_allowed_of(ceiling), scratch_limit);
    if (util::failed(status)) return propagate_error(status, outcome), nullptr;
    handle.residency.emplace<util::ram_executor<fu::pool_t>>(std::move(spawned));
    return &handle;
}

/** What an NVMe executor spawns by: the fewest hardware queues of any disk or SPDK controller under
 *  its paths, zero when none answers, the memory domain every one of them sits nearest, or
 *  @c no_memory_domain_k when they differ or none is known, and each path's block queue, which the
 *  rings open deep and polled enough for. */
struct nvme_media_shape_t {
    std::size_t fewest_queues = 0;
    fu_memory_domain_id_t memory_domain = util::no_memory_domain_k;
    util::growing_buffer<util::io_device_queues_t> queues {util::global_allocator};
};

/** The shape of the media under @p paths, opened as views open them. */
inline nvme_media_shape_t nvme_media_shape(std::span<usearch_bytes_view_t const> paths) noexcept {
    nvme_media_shape_t shape;
    // Without room for the queues, the rings open one read deep and grow on the first call.
    [[maybe_unused]] util::status_t const reserved = shape.queues.reserve_exactly(paths.size());
    for (std::size_t position = 0; position != paths.size(); ++position) {
        std::string_view const named {reinterpret_cast<char const*>(paths[position].data), paths[position].length};
        util::io_device_queues_t queues;
        fu_memory_domain_id_t domain = util::no_memory_domain_k;
#if USEARCH_WITH_LINUX_SPDK
        if (util::names_transport_id(named)) {
            auto [name_space, open_status] = util::spdk_medium_t::open<fu::standard_yield_t>(named);
            if (succeeded(open_status))
                queues = util::device_queues_of(name_space), domain = util::memory_domain_of(name_space);
            name_space.release<fu::standard_yield_t>();
        }
#endif
        if (!util::names_transport_id(named)) {
            auto const [medium, open_status] = util::file_medium_t::open(named);
            if (succeeded(open_status))
                queues = util::device_queues_of(medium), domain = util::memory_domain_of(medium);
        }
        if (queues.hardware_queues && (!shape.fewest_queues || queues.hardware_queues < shape.fewest_queues))
            shape.fewest_queues = queues.hardware_queues;
        if (shape.queues.capacity() > position) shape.queues.push_back_reserved(queues);
        shape.memory_domain = !position || shape.memory_domain == domain ? domain : util::no_memory_domain_k;
    }
    return shape;
}

/** The threads an NVMe executor spawns when its caller names none: @ref default_threads over the
 *  cores near @p memory_domain, capped by @p queues, the fewest hardware queues of its media, so no
 *  two threads share a queue. */
inline std::size_t nvme_default_threads(fu::topology_t const& topology, fu_memory_domain_id_t memory_domain,
                                        std::size_t queues) noexcept {
    std::size_t const cores = default_threads(topology, memory_domain);
    return queues ? util::min_of(cores, queues) : cores;
}

/** Discovers the topology and spawns @p threads into @p handle under @p ceiling, each opening the
 *  engine @p config names as deep and polled as the media under @p paths admit and holding at most
 *  @p scratch_limit bytes of scratch, near the first memory domain @p ram names, else the media's
 *  when an allowed core sits there, answering @p handle, or null once the outcome records why not;
 *  zero threads takes @ref nvme_default_threads over those media. */
inline usearch_executor_t spawn_nvme_executor(usearch_executor_handle_t& handle, std::size_t threads,
                                              std::span<usearch_bytes_view_t const> paths,
                                              usearch_ram_options_t const& ram, util::io_queue_config_t config,
                                              cpu_ceiling_t ceiling, std::size_t scratch_limit,
                                              usearch_outcome_t* outcome) noexcept {
    nvme_media_shape_t const shape = nvme_media_shape(paths);
    std::size_t const queues = shape.fewest_queues;
    // Each SPDK thread holds a queue pair of its own, and a controller grants only so many.
    if (config.nvme_class == util::nvme_class_t::linux_spdk_k && queues && threads > queues)
        return propagate_error(usearch_status_config_mismatch_k, outcome,
                               "More threads than the SPDK controller granted I/O queue pairs"),
               nullptr;
    fu::topology_t topology;
    if (fu::failed(topology.harvest()))
        return propagate_error(usearch_status_device_k, outcome, "Topology discovery failed"), nullptr;
    // A named domain wins; else drives on one allowed domain keep their issuers there.
    fu_memory_domain_id_t const near_domain = ram.memory_domains && ram.memory_domains_count
                                                  ? static_cast<fu_memory_domain_id_t>(ram.memory_domains[0])
                                                  : util::memory_domain_near_drives(topology, shape.memory_domain);
    if (!threads) threads = nvme_default_threads(topology, near_domain, queues);
    std::span<util::io_device_queues_t const> const media_queues = util::to_span(shape.queues);
    config.polling = util::nvme_polling(media_queues);
    std::size_t const opening_depth = threads ? util::nvme_queue_depth(media_queues, threads) : 0;
    auto [spawned, status] = spawn<default_io_queue_t>(topology.get(), threads, config, forkunion_allowed_of(ceiling),
                                                       near_domain, scratch_limit, opening_depth);
    if (util::failed(status)) return propagate_error(status, outcome), nullptr;
    handle.residency.emplace<nvme_executor_t>(std::move(spawned));
    return &handle;
}

/** The executor a null handle runs RAM work on: the calling thread alone, with one arena for this
 *  call, built into @p call_executor without a topology probe, a pool or a thread. */
template <typename multi_type_>
    requires is_ram_index<multi_type_>
inline bool make_call_executor(multi_type_&, typename multi_type_::executor_t& call_executor,
                               usearch_outcome_t* outcome) noexcept {
    auto [threads, threads_status] = util::ram_executor<fu::pool_t>::on_calling_thread();
    if (util::failed(threads_status)) return propagate_error(threads_status, outcome);
    call_executor = std::move(threads);
    return true;
}

/** Whether @p multi_type_ 's verbs answer if its media read through SPDK. */
template <typename multi_type_>
concept an_spdk_reporting_variant = requires(multi_type_& variant) { variant.verbs.reads_spdk(variant.index); };

/** The executor a null handle runs NVMe work on: one blocking queue on the calling thread alone,
 *  reading the files the index holds, so a call opens no ring and starts no thread. */
template <typename multi_type_>
    requires is_nvme_index<multi_type_>
inline bool make_call_executor(multi_type_& variant, typename multi_type_::executor_t& call_executor,
                               usearch_outcome_t* outcome) noexcept {
    // No blocking read reaches a namespace, and the executor is the argument the call lacks.
    if constexpr (an_spdk_reporting_variant<multi_type_>)
        if (variant.verbs.reads_spdk(variant.index))
            return propagate_error(usearch_status_invalid_argument_k, outcome, "SPDK reads need an executor");
    auto [threads, threads_status] = util::ram_executor<fu::pool_t>::on_calling_thread();
    if (util::failed(threads_status)) return propagate_error(threads_status, outcome);
    // Zero leaves each call's depth to the block queues of the media it reads.
    util::io_queue_config_t config;
    config.nvme_class = util::nvme_class_t::posix_k;
    auto [opened, status] = nvme_executor_t::acquire(std::move(threads), config);
    if (util::failed(status)) return propagate_error(status, outcome);
    call_executor = std::move(opened);
    return true;
}

/** Visits the GPU executor @p executor holds and its stream at @p position, refusing a host
 *  executor and a position past its streams; @p prepared keeps the executor entered, by the verb
 *  itself or here. */
template <typename visitor_type_>
inline util::status_t visit_executor_stream(usearch_executor_handle_t& executor, std::size_t position,
                                            prepared_call_t& prepared, visitor_type_&& visitor) noexcept {
    if (!prepared.entered && !host_verbs().enter(&executor.lifetime))
        return {util::status_code_t::uninitialized_k, "The executor is closed"};
    prepared.entered = &executor.lifetime;
    util::status_t visited {util::status_code_t::unsupported_k, "A host executor drives no stream"};
    if (util::gpu_executor_t* const gpus = std::get_if<util::gpu_executor_t>(&executor.residency))
        visited = std::visit(
            [&]<typename kind_type_>(kind_type_& kind) noexcept -> util::status_t {
                if constexpr (std::is_same_v<kind_type_, std::monostate>) return {util::status_code_t::device_k};
                else if (position >= kind.size())
                    return {util::status_code_t::invalid_argument_k, "No stream of the executor holds the position"};
                else return visitor(kind, kind.stream(position));
            },
            *gpus);
    return visited;
}

/** The residency's executor inside @p executor 's variant: an NVMe executor serves RAM work through
 *  its threads, and GPU executors nest one level deeper. */
template <typename executor_type_>
inline executor_type_* residency_executor(usearch_executor_handle_t& executor) noexcept {
    if constexpr (std::is_same_v<executor_type_, util::ram_executor<fu::pool_t>>) {
        if (nvme_executor_t* const nvme = std::get_if<nvme_executor_t>(&executor.residency)) return &nvme->threads();
        return std::get_if<util::ram_executor<fu::pool_t>>(&executor.residency);
    }
    else if constexpr (std::is_same_v<executor_type_, nvme_executor_t>)
        return std::get_if<nvme_executor_t>(&executor.residency);
    else {
        util::gpu_executor_t* const gpu = std::get_if<util::gpu_executor_t>(&executor.residency);
        return gpu ? std::get_if<executor_type_>(gpu) : nullptr;
    }
}

/** The typed executor behind the C handle, or null with @c usearch_status_device_k on a kind
 *  mismatch. A null handle builds @p call_executor for this call alone, through the overload of
 *  @c make_call_executor its residency names, the VRAM ones defined beside the dense and the basic
 *  GPU variants. */
template <typename multi_type_>
inline typename multi_type_::executor_t* executor_of(multi_type_& variant, usearch_executor_t executor,
                                                     typename multi_type_::executor_t& call_executor,
                                                     usearch_outcome_t* outcome) noexcept {
    if (!executor) return make_call_executor(variant, call_executor, outcome) ? &call_executor : nullptr;
    typename multi_type_::executor_t* const typed = residency_executor<typename multi_type_::executor_t>(*executor);
    if (!typed)
        propagate_error(usearch_status_device_k, outcome, "The executor's kind must match the handle's residency");
    return typed;
}

/** Whether @p traversal names a walk, a scan, or nothing, which derives the walk, and @p predicate
 *  leaves the walks at @p residency alone, since a host callback cannot narrow a device walk; false
 *  once @p outcome records why not. */
inline bool accepts_traversal(arena_residency_t residency, usearch_traversal_t const& traversal,
                              usearch_predicate_t predicate, usearch_outcome_t* outcome) noexcept {
    std::underlying_type_t<usearch_traversal_t> const stored_traversal = util::stored_enum_value(traversal);
    if (stored_traversal != usearch_traversal_unknown_k && stored_traversal != usearch_traversal_walk_k &&
        stored_traversal != usearch_traversal_scan_k)
        return propagate_error(usearch_status_unknown_kind_k, outcome, "Unknown traversal");
    if (predicate.callback && residency != ram_residency_k)
        return propagate_error(usearch_status_unsupported_k, outcome, "A host predicate cannot narrow a device walk");
    return true;
}

/** The Arrow device an arena's outputs sit on, and the vendor's ordinal of it, or -1 in host pages
 *  and in Apple's RAM. */
struct arrow_device_t {
    ArrowDeviceType type = ARROW_DEVICE_CPU;
    std::int64_t ordinal = -1;
};

/** Where an arena on @p device_memory made for @p residency exports its outputs; only Apple's RAM
 *  and VRAM ones share a memory. */
inline arrow_device_t arrow_device_of(util::gpu_arena_t const& device_memory, usearch_residency_t residency) noexcept {
    return std::visit(
        [&]<typename arena_type_>(arena_type_ const& placed) noexcept -> arrow_device_t {
            if constexpr (std::is_same_v<arena_type_, std::monostate>) return {};
            else if constexpr (std::is_same_v<arena_type_, util::cuda_device_arena_t>)
                return {ARROW_DEVICE_CUDA, placed.device()};
            else if constexpr (std::is_same_v<arena_type_, util::cuda_pinned_arena_t>)
                return {ARROW_DEVICE_CUDA_HOST, placed.device()};
            else if constexpr (std::is_same_v<arena_type_, util::hip_device_arena_t>)
                return {ARROW_DEVICE_ROCM, placed.device()};
            else if constexpr (std::is_same_v<arena_type_, util::hip_pinned_arena_t>)
                return {ARROW_DEVICE_ROCM_HOST, placed.device()};
            else
                return residency == usearch_residency_ram_k ? arrow_device_t {}
                                                            : arrow_device_t {ARROW_DEVICE_METAL, placed.device()};
        },
        device_memory.arena);
}

/** What @c usearch_arena_t owns: memory that one call at a time rewinds and refills, as host pages
 *  or on one device, beside page-locked pages in RAM, and the call holding it. */
struct usearch_arena_handle_t {
    util::growing_arena<util::forkunion_allocator_t> memory {util::forkunion_allocator_t {util::no_memory_domain_k}};

    /** Why some of the memory stays allocated, as a driver refused its free. */
    util::status_t refused;

    /** Device memory on the first device of the executor the arena was made for, or none. */
    util::gpu_arena_t device_memory;

    /** The residency the arena was made with, RAM or VRAM, and the Arrow device its outputs sit on,
     *  which its close leaves as they were. */
    usearch_residency_t outputs_residency = usearch_residency_ram_k;
    arrow_device_t arrow_device;

    /** The executor the arena was made with, whose shell outlives it. Device memory is filled on
     *  the first stream of a VRAM one and serves only its calls; host pages serve any. */
    usearch_executor_t executor = nullptr;

    /** Held by a call until just before its final store, or by a close until the memory is gone. */
    call_claim_t holder = call_claim_t::free_k;

    /** The executor calls naming the arena, and its close, which waits them out. */
    fu::lifetime_t lifetime;

    /** Holds consumers have on the arena's outputs, taken and released by the bindings; while any
     *  stands, no call rewinds the arena. */
    util::u32_t holds = 0;

    /** Calls that rewound the arena, each advancing it once before it writes, through the standard
     *  reference; @c usearch_arena_generation reads it. */
    util::u64_t generation = 0;

    /** Where the calls filling the arena compute: on the host, or on a device. */
    arena_residency_t residency() const noexcept {
        return device_memory ? vram_residency(static_cast<std::size_t>(device_memory.device())) : ram_residency_k;
    }
};

/** Whether a consumer still holds the outputs of @p arena ; a null arena has none, and in a closed
 *  one only a hold backing out still counts, for a moment. A call reads it after taking the arena,
 *  and a hold reads the taker after counting itself, so of a call and a hold racing for one arena,
 *  at least one sees the other and backs out. */
inline bool outputs_held(usearch_arena_t arena) noexcept {
    return arena && fu::standard_atomic_ref<util::u32_t>(arena->holds).load(std::memory_order_seq_cst) != 0 &&
           !host_verbs().closed(&arena->lifetime);
}

/** The calls that rewound @p arena so far. */
inline util::u64_t arena_generation(usearch_arena_handle_t& arena) noexcept {
    return fu::standard_atomic_ref<util::u64_t> {arena.generation}.load(std::memory_order_relaxed);
}

/** Lets go of @p arena , which the caller holds; a null arena holds nothing. */
inline void release_arena(usearch_arena_t arena) noexcept {
    if (arena) host_verbs().release_claim(&arena->holder);
}

/** Holds @p arena for one call, or answers why not: another call or a close holds it, or a consumer
 *  holds its outputs; a null arena is left for the verb to refuse. */
inline usearch_outcome_t hold_arena(usearch_arena_t arena) noexcept {
    if (!arena) return {usearch_status_success_k, nullptr};
    // Sequentially consistent, as a hold of the outputs reads the holder after its own count
    if (fu::standard_atomic_ref<call_claim_t>(arena->holder)
            .exchange(call_claim_t::held_k, std::memory_order_seq_cst) == call_claim_t::held_k)
        return host_verbs().closed(&arena->lifetime)
                   ? usearch_outcome_t {usearch_status_uninitialized_k, "The arena is closed"}
                   : usearch_outcome_t {usearch_status_contended_k, "The arena serves another call"};
    if (outputs_held(arena))
        return release_arena(arena), usearch_outcome_t {usearch_status_contended_k, "The arena's outputs are held"};
    return {usearch_status_success_k, nullptr};
}

/** Whether @p address lies in memory @p arena handed out, which its next rewind reuses or frees. */
inline bool arena_contains(usearch_arena_handle_t const& arena, void const* address) noexcept {
    return arena.device_memory ? arena.device_memory.contains(address) : arena.memory.contains(address);
}

/** Where @ref rewind_arena wants @p arena for a verb filling host pages over an index at
 *  @p residency : a host arena keeps them, and any other must sit on that device to take them over
 *  by @ref publish. */
inline arena_residency_t staging_residency(usearch_arena_t arena, arena_residency_t residency) noexcept {
    return arena && arena->residency() == ram_residency_k ? ram_residency_k : residency;
}

/** The GPUs whose first stream fills the device memory of @p arena , which a call holds; none for
 *  host pages. */
inline util::gpu_executor_t* gpus_of(usearch_arena_handle_t const& arena) noexcept {
    return arena.device_memory ? std::get_if<util::gpu_executor_t>(&arena.executor->residency) : nullptr;
}

/** Rewinds @p arena , which the router holds for the call, freeing the previous call's outputs and
 *  advancing its generation. An input of @p inputs still inside it is refused, as is an arena
 *  elsewhere than @p residency or a GPU arena in a call whose @p executor drives no such GPU, and a
 *  refusal leaves the outputs there. */
inline usearch_arena_handle_t* rewind_arena(usearch_arena_t arena, usearch_executor_t executor,
                                            arena_residency_t residency, std::initializer_list<void const*> inputs,
                                            usearch_outcome_t* outcome) noexcept {
    if (!arena) return propagate_error(usearch_status_uninitialized_k, outcome, "The arena must not be null"), nullptr;
    if (arena->residency() != residency)
        return propagate_error(usearch_status_device_k, outcome, "The arena lives where the call does not compute"),
               nullptr;
    if (arena->device_memory && !executor)
        return propagate_error(usearch_status_device_k, outcome, "A GPU arena needs the executor that made it"),
               nullptr;
    for (void const* input : inputs)
        if (input && arena_contains(*arena, input))
            return propagate_error(usearch_status_invalid_argument_k, outcome,
                                   "An input lies inside the arena it rewinds"),
                   nullptr;
    util::gpu_executor_t* const gpus = executor ? std::get_if<util::gpu_executor_t>(&executor->residency) : nullptr;
    if (util::status_t const rewound = arena->device_memory.clear(gpus); util::failed(rewound))
        return propagate_error(rewound, outcome), nullptr;
    arena->memory.clear();
    // Relaxed, as the call's release of the arena and the handshake with holds order it for readers
    fu::standard_atomic_ref<util::u64_t> {arena->generation}.fetch_add(1, std::memory_order_relaxed);
    return arena;
}

/** Applies @p visitor to whichever executor @p executor holds, a GPU one included; a released one
 *  answers @c uninitialized_k and an empty GPU alternative @c device_k. */
template <typename visitor_type_>
inline util::status_t visit_executor(usearch_executor_handle_t& executor, visitor_type_&& visitor) noexcept {
    auto const visit_gpu = [&]<typename gpu_type_>(gpu_type_& gpu) noexcept {
        if constexpr (std::is_same_v<gpu_type_, std::monostate>) return util::status_t {util::status_code_t::device_k};
        else return util::status_t {visitor(gpu)};
    };
    return std::visit(
        [&]<typename executor_type_>(executor_type_& typed) noexcept {
            if constexpr (std::is_same_v<executor_type_, std::monostate>)
                return util::status_t {util::status_code_t::uninitialized_k, "The executor is closed"};
            else if constexpr (std::is_same_v<executor_type_, util::gpu_executor_t>)
                return std::visit(visit_gpu, typed);
            else return util::status_t {visitor(typed)};
        },
        executor.residency);
}

/** Waits for everything @p executor was given, keeping the first failure while every stream drains.
 *  After one, every GPU's scratch is given up, as a failed GPU may still write its own and the
 *  first one's, so nothing frees or reuses either. */
inline util::status_t drain_streams(usearch_executor_handle_t& executor) noexcept {
    return visit_executor(executor, []<typename kind_type_>(kind_type_& kind) noexcept -> util::status_t {
        util::status_t const drained = kind.wait();
        if constexpr (util::a_gpu_executor<kind_type_>)
            for (std::size_t position = 0; util::failed(drained) && position != kind.size(); ++position)
                kind.stream(position).memory.abandon();
        return drained;
    });
}

/** Gives up the memory of @p arena , which the caller holds, as a failed device may still write it;
 *  the next call grows it anew, and its close reports what stays allocated. */
inline void abandon_arena(usearch_arena_handle_t& arena) noexcept {
    arena.memory.abandon();
    arena.device_memory.abandon();
    arena.refused = {util::status_code_t::device_k, "A failed device may still write the arena"};
}

/** Carves @p count values of @p value_type_ out of a claimed arena's host pages, @p staging, where
 *  every verb computes, even one whose outputs @ref publish moves to a device; null when they
 *  cannot grow. */
template <typename value_type_>
inline value_type_* carve(util::growing_arena<util::forkunion_allocator_t>& staging, std::size_t count) noexcept {
    if (util::wraps_on_multiply(count, sizeof(value_type_))) return nullptr;
    return reinterpret_cast<value_type_*>(staging.allocate(count * sizeof(value_type_), util::default_alignment_k));
}

/** Carves @p count values of @p value_type_ out of a claimed arena's @p device_memory, for outputs
 *  the device writes in place. */
template <typename value_type_>
inline value_type_* carve(util::gpu_arena_t& device_memory, std::size_t count) noexcept {
    return device_memory.template allocate<value_type_>(count);
}

/** The pages of a claimed @c arena a verb computing on the host writes its outputs to: the ones the
 *  caller reads, or the staging of an arena the device writes. */
struct host_pages_t {
    usearch_arena_handle_t& arena;
};

/** Carves @p count values of @p value_type_ on the host @p pages of a claimed arena. */
template <typename value_type_>
inline value_type_* carve(host_pages_t pages, std::size_t count) noexcept {
    if (pages.arena.device_memory.page_locked())
        return pages.arena.device_memory.template allocate_pinned<value_type_>(count);
    return carve<value_type_>(pages.arena.memory, count);
}

/** Whether the @p count values @ref carve put at @p output lie where the caller reads them. */
inline bool lies_published(usearch_arena_handle_t const& arena, void const* output, std::size_t count) noexcept {
    return !arena.device_memory || !output || !count ||
           (arena.device_memory.page_locked() ? arena.device_memory.contains_pinned(output)
                                              : arena.device_memory.contains(output));
}

/** Carves @p count values of @p value_type_ where a GPU executor's @p arena hands outputs out, or
 *  null when it cannot grow. */
template <typename value_type_>
inline value_type_* carve_room(usearch_arena_handle_t& arena, std::size_t count) noexcept {
    return arena.device_memory.page_locked() ? arena.device_memory.template allocate_pinned<value_type_>(count)
                                             : carve<value_type_>(arena.device_memory, count);
}

/** Copies the @p count values at @p output to @p published, where @ref carve_published said: one
 *  upload or download queued on the first stream of the arena's executor, which the call awaits
 *  through @ref drained or its stream finishes behind, or a host copy; nothing in place. */
template <typename value_type_>
inline util::status_t transfer(usearch_arena_handle_t& arena, value_type_* published, value_type_ const* output,
                               std::size_t count) noexcept {
    if (published == output) return util::status_code_t::success_k;
    if (!published) return util::status_code_t::out_of_memory_k;
    std::size_t const bytes = count * sizeof(value_type_);
    if (!arena.device_memory.page_locked()) return arena.device_memory.upload(gpus_of(arena), published, output, bytes);
    if (arena.device_memory.contains(output))
        return arena.device_memory.download(gpus_of(arena), published, output, bytes);
    std::memcpy(published, output, bytes);
    return util::status_code_t::success_k;
}

/** Where the @p count values @ref carve put at @p output reach the caller, their @ref transfer
 *  queued, the pages it reads living until @ref drained; null for no values in a VRAM arena, whose
 *  outputs never name the host pages they were staged on. */
template <typename value_type_>
inline util::expected<value_type_*> publish(usearch_arena_handle_t& arena, value_type_* output,
                                            std::size_t count) noexcept {
    using published_t = std::remove_const_t<value_type_>;
    if (!count && arena.outputs_residency == usearch_residency_vram_k) return {nullptr, util::status_code_t::success_k};
    if (lies_published(arena, output, count)) return {output, util::status_code_t::success_k};
    published_t* const published = carve_room<published_t>(arena, count);
    return {published, transfer<published_t>(arena, published, output, count)};
}

/** The first failure of the steps of one call, or success. */
inline util::status_t first_failure(std::initializer_list<util::status_t> statuses) noexcept {
    for (util::status_t const status : statuses)
        if (util::failed(status)) return status;
    return util::status_code_t::success_k;
}

/** Keeps the first failure of @p status, awaiting @p arena 's transfers either way. */
inline util::status_t drained(usearch_arena_handle_t& arena, util::status_t status) noexcept {
    util::status_t const waited = arena.device_memory.wait(gpus_of(arena));
    return util::failed(status) ? status : waited;
}

/** Keeps the first failure of @p status, awaiting the uploads @ref publish queued of outputs a verb
 *  computed on the host, on @ref host_pages_t ; those already lie in page-locked pages, so an arena
 *  of them has nothing to await. */
inline util::status_t uploaded(usearch_arena_handle_t& arena, util::status_t status) noexcept {
    return arena.device_memory.page_locked() ? status : drained(arena, status);
}

/** The arena @p arguments name for their outputs, or null for a verb that names none. */
template <typename arguments_type_>
inline usearch_arena_t arena_of(arguments_type_ const& arguments) noexcept {
    if constexpr (requires(usearch_arena_t named) { named = arguments.arena; }) return arguments.arena;
    else return nullptr;
}

/** Whether @p index, the index a verb reads, is null, once @p outcome records why; the router
 *  nulled a closed one in the call's copy, as a call admitted before a close runs to its end. */
template <typename index_handle_type_>
inline bool rejects_index(index_handle_type_ const* index, usearch_outcome_t* outcome) noexcept {
    return !index && !propagate_error(usearch_status_uninitialized_k, outcome, "The index is null or closed");
}

/** Whether the C hints @p given of @p count queries refuse to parse for a handle at @p residency,
 *  once @p outcome records why; @c NULL hints parse as none, and a device walk takes none. */
inline bool rejects_hints(usearch_matches_view_t const* given, std::size_t count, arena_residency_t residency,
                          usearch_outcome_t* outcome) noexcept {
    if (!given || !count) return false;
    if (!given->counts || (given->columns && !given->keys))
        return !propagate_error(usearch_status_invalid_argument_k, outcome, "The hints must name keys and counts");
    if (residency != ram_residency_k)
        return !propagate_error(usearch_status_unsupported_k, outcome, "A device walk takes no hints");
    for (std::size_t query = 0; query != count; ++query)
        if (given->counts[query] > given->columns)
            return !propagate_error(usearch_status_shape_mismatch_k, outcome, "A query counts more hints than columns");
    return false;
}

/** Where a ranked run is written inside a claimed arena: @c wanted keys and scores per query, and a
 *  count per query. */
struct matches_outputs_t {
    usearch_key_t* keys = nullptr;
    usearch_distance_t* scores = nullptr;
    std::size_t* counts = nullptr;
    std::size_t wanted = 0;

    /** The view the call publishes once every query published. */
    usearch_matches_view_t view() const noexcept { return {keys, scores, counts, wanted}; }
};

/** The outputs of @p count queries of @p wanted matches, carved out of a claimed arena's host pages
 *  or device memory, @p memory; a zero @p wanted carves only the counts. */
template <typename memory_type_>
inline util::expected<matches_outputs_t> carve_matches(memory_type_&& memory, std::size_t count,
                                                       std::size_t wanted) noexcept {
    matches_outputs_t outputs;
    outputs.wanted = wanted;
    outputs.counts = carve<std::size_t>(memory, count);
    if (wanted) {
        outputs.keys = carve<usearch_key_t>(memory, count * wanted);
        outputs.scores = carve<usearch_distance_t>(memory, count * wanted);
    }
    bool const carved = outputs.counts && (!wanted || (outputs.keys && outputs.scores));
    return {outputs, carved ? util::status_code_t::success_k : util::status_code_t::out_of_memory_k};
}

/** Where the @p count values @ref carve put at @p output reach the caller once @ref transfer filled
 *  it: @p output itself where it lies there already, else room on the other side, null when that
 *  side of the arena cannot grow. */
template <typename value_type_>
inline value_type_* carve_published(usearch_arena_handle_t& arena, value_type_* output, std::size_t count) noexcept {
    return lies_published(arena, output, count) ? output : carve_room<value_type_>(arena, count);
}

/** Where the @p count queries @ref carve_matches put in @p outputs reach the caller, as
 *  @ref carve_published places each run. */
inline util::expected<matches_outputs_t> carve_published_matches(usearch_arena_handle_t& arena,
                                                                 matches_outputs_t const& outputs,
                                                                 std::size_t count) noexcept {
    std::size_t const entries = count * outputs.wanted;
    matches_outputs_t const published {carve_published(arena, outputs.keys, entries),
                                       carve_published(arena, outputs.scores, entries),
                                       carve_published(arena, outputs.counts, count), outputs.wanted};
    bool const carved = published.counts && !published.keys == !outputs.keys && !published.scores == !outputs.scores;
    return {published, carved ? util::status_code_t::success_k : util::status_code_t::out_of_memory_k};
}

/** Queues the @ref transfer of the @p count queries of @p outputs to @p published. */
inline util::status_t transfer_matches(usearch_arena_handle_t& arena, matches_outputs_t const& published,
                                       matches_outputs_t const& outputs, std::size_t count) noexcept {
    std::size_t const entries = count * outputs.wanted;
    return first_failure({transfer(arena, published.counts, outputs.counts, count),
                          transfer(arena, published.keys, outputs.keys, entries),
                          transfer(arena, published.scores, outputs.scores, entries)});
}

/** The @p count queries @ref carve_matches put in @p outputs on @ref host_pages_t as the caller
 *  reads them, where @p arena hands outputs out, once their uploads arrived. */
inline util::expected<usearch_matches_view_t> publish_matches(usearch_arena_handle_t& arena,
                                                              matches_outputs_t const& outputs,
                                                              std::size_t count) noexcept {
    auto const [published, carve_status] = carve_published_matches(arena, outputs, count);
    if (util::failed(carve_status)) return {{}, carve_status};
    return {published.view(), uploaded(arena, transfer_matches(arena, published, outputs, count))};
}

/** Where a cursor pull gathers its entries' links, straight in the call's arena: their keys end to
 *  end, and the offset where each entry's run starts, one more than the entries, as the C tape
 *  reads them out. */
struct links_outputs_t {
    util::growing_buffer<util::uuid128_t, thread_allocator_t> keys;
    util::growing_buffer<std::size_t, thread_allocator_t> offsets;

    explicit links_outputs_t(util::growing_arena<util::forkunion_allocator_t>& memory) noexcept
        : keys(thread_allocator_t {memory}), offsets(thread_allocator_t {memory}) {}

    /** Opens the first run; @c out_of_memory_k when the arena cannot grow. */
    util::status_t open() noexcept { return offsets.push_back(0); }

    /** The C tape over the gathered links. */
    usearch_keys_tape_view_t tape() const noexcept {
        static_assert(sizeof(util::uuid128_t) == sizeof(usearch_key_t), "Links land as the walk reads them");
        return {reinterpret_cast<usearch_key_t const*>(keys.data()), offsets.data()};
    }
};

/** Where the host @p links a pull gathered reach the caller, as @ref publish moves them. */
inline util::expected<usearch_keys_tape_view_t> publish_links(usearch_arena_handle_t& arena,
                                                              links_outputs_t const& links) noexcept {
    usearch_keys_tape_view_t const gathered = links.tape();
    auto const [keys, keys_status] = publish(arena, gathered.keys, links.keys.size());
    auto const [offsets, offsets_status] = publish(arena, gathered.offsets, links.offsets.size());
    return {{keys, offsets}, first_failure({keys_status, offsets_status})};
}

/** Where a sample is written on a claimed arena's host pages, @c wanted rows each: the plan writes
 *  its keys, ordinals, parents, f32 parent distances and coordinates, and @ref publish_sample
 *  widens the distances into the parents' scores and counts. */
struct sample_staging_t {
    usearch_key_t* keys = nullptr;
    std::size_t* ordinals = nullptr;
    usearch_key_t* parents = nullptr;
    util::f32_t* parent_distances = nullptr;
    usearch_distance_t* scores = nullptr;
    std::size_t* counts = nullptr;
    util::f32_t* coordinates = nullptr;
    std::size_t wanted = 0;

    /** The plan's outputs over these rows, in the key type @p key_type_ the index stores. */
    template <typename key_type_>
    util::sample_outputs<key_type_> outputs() const noexcept {
        static_assert(sizeof(key_type_) == sizeof(usearch_key_t), "Keys land in the arena as the plan writes them");
        return {{reinterpret_cast<key_type_*>(keys), wanted},
                {ordinals, wanted},
                {reinterpret_cast<key_type_*>(parents), wanted},
                {parent_distances, wanted},
                {coordinates, wanted * 3}};
    }
};

/** Carves the staging of @p wanted draws out of the host pages @p memory. */
inline util::expected<sample_staging_t> carve_sample(util::growing_arena<util::forkunion_allocator_t>& memory,
                                                     std::size_t wanted) noexcept {
    sample_staging_t staging;
    staging.wanted = wanted;
    staging.keys = carve<usearch_key_t>(memory, wanted);
    staging.ordinals = carve<std::size_t>(memory, wanted);
    staging.parents = carve<usearch_key_t>(memory, wanted);
    staging.parent_distances = carve<util::f32_t>(memory, wanted);
    staging.scores = carve<usearch_distance_t>(memory, wanted);
    staging.counts = carve<std::size_t>(memory, wanted);
    staging.coordinates = carve<util::f32_t>(memory, wanted * 3);
    bool const carved = staging.keys && staging.ordinals && staging.parents && staging.parent_distances &&
                        staging.scores && staging.counts && staging.coordinates;
    return {staging, carved || !wanted ? util::status_code_t::success_k : util::status_code_t::out_of_memory_k};
}

/** The @p count keys of @p keys as the plan reads them: the caller's own when packed, otherwise
 *  copied onto the host pages @p memory. */
template <typename key_type_>
inline util::expected<std::span<key_type_ const>> view_keys(
    usearch_keys_view_t keys, std::size_t count, util::growing_arena<util::forkunion_allocator_t>& memory) noexcept {
    static_assert(sizeof(key_type_) == sizeof(usearch_key_t), "The plan reads the caller's keys as they are");
    if (count <= 1 || keys.stride == sizeof(usearch_key_t))
        return {{reinterpret_cast<key_type_ const*>(keys.data), count}, util::status_code_t::success_k};
    key_type_* const packed = carve<key_type_>(memory, count);
    if (!packed) return {{}, util::status_code_t::out_of_memory_k};
    for (std::size_t offset = 0; offset != count; ++offset)
        std::memcpy(packed + offset, reinterpret_cast<util::byte_t const*>(keys.data) + offset * keys.stride,
                    sizeof(usearch_key_t));
    return {{packed, count}, util::status_code_t::success_k};
}

/** The @p count rows of three f32 values of @p rows as the plan reads them: the caller's own when
 *  packed, otherwise copied onto the host pages @p memory. */
inline util::expected<std::span<util::f32_t const>> view_coordinates(
    usearch_rows_view_t rows, std::size_t count, util::growing_arena<util::forkunion_allocator_t>& memory) noexcept {
    std::size_t const row_bytes = 3 * sizeof(util::f32_t);
    if (count <= 1 || rows.stride == row_bytes)
        return {{static_cast<util::f32_t const*>(rows.data), count * 3}, util::status_code_t::success_k};
    util::f32_t* const packed = carve<util::f32_t>(memory, count * 3);
    if (!packed) return {{}, util::status_code_t::out_of_memory_k};
    for (std::size_t row = 0; row != count; ++row)
        std::memcpy(packed + row * 3, static_cast<util::byte_t const*>(rows.data) + row * rows.stride, row_bytes);
    return {{packed, count * 3}, util::status_code_t::success_k};
}

/** A sample's shown keys, their coordinates and its focus, viewed in place where packed and copied
 *  onto the host pages @p memory otherwise. */
template <typename key_type_, typename arguments_type_>
inline util::expected<util::sample_inputs<key_type_>> view_sample(
    arguments_type_ const& arguments, util::growing_arena<util::forkunion_allocator_t>& memory) noexcept {
    auto const [shown, shown_status] = view_keys<key_type_>(arguments.shown, arguments.shown_count, memory);
    auto const [coordinates, coordinates_status] = view_coordinates(arguments.shown_coordinates, arguments.shown_count,
                                                                    memory);
    auto const [focus, focus_status] = view_keys<key_type_>(arguments.focus, arguments.focus_count, memory);
    if (util::failed(first_failure({shown_status, coordinates_status, focus_status})))
        return {{}, util::status_code_t::out_of_memory_k};
    return {{shown, coordinates, focus}, util::status_code_t::success_k};
}

/** Whether a sample's @p arguments name their shown keys and focus as the header asks; false once
 *  @p outcome records why not. */
template <typename arguments_type_>
inline bool accepts_sample(arguments_type_ const& arguments, usearch_outcome_t* outcome) noexcept {
    usearch_rows_view_t const& coordinates = arguments.shown_coordinates;
    if ((arguments.shown_count && !arguments.shown.data) || (arguments.focus_count && !arguments.focus.data))
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The shown keys and focus must name keys");
    if ((arguments.shown.stride && arguments.shown.stride < sizeof(usearch_key_t)) ||
        (arguments.focus.stride && arguments.focus.stride < sizeof(usearch_key_t)))
        return propagate_error(usearch_status_unsupported_layout_k, outcome, "The key stride is shorter than a key");
    if (arguments.shown_count && (!coordinates.data || coordinates.columns != 3 ||
                                  util::stored_enum_value(coordinates.dtype) != usearch_dtype_f32_k ||
                                  (coordinates.stride && coordinates.stride < 3 * sizeof(util::f32_t))))
        return propagate_error(usearch_status_invalid_argument_k, outcome,
                               "The shown coordinates must be three f32 values per key");
    return true;
}

/** Hands the @p sampled draws of @p staging out through a sample's @p arguments, their parents'
 *  distances widened into the scores; the self-parent of a first draw without shown points counts
 *  as no parent. */
template <typename arguments_type_>
inline void publish_sample(arguments_type_ const& arguments, sample_staging_t const& staging,
                           util::sample_result_t const& sampled) noexcept {
    std::size_t const written = sampled.written;
    if (arguments.stats)
        arguments.stats->visited_members += sampled.visited_members,
            arguments.stats->computed_distances += sampled.computed_distances;
    for (std::size_t draw = 0; draw != written; ++draw) {
        bool const own = staging.parent_distances[draw] == 0 &&
                         !std::memcmp(&staging.parents[draw], &staging.keys[draw], sizeof(usearch_key_t));
        staging.scores[draw] = static_cast<usearch_distance_t>(staging.parent_distances[draw]);
        staging.counts[draw] = own ? 0 : 1;
    }
    if (!written) return;
    *arguments.keys = {staging.keys, sizeof(usearch_key_t)};
    *arguments.entry_ordinals = staging.ordinals;
    *arguments.parents = {staging.parents, staging.scores, staging.counts, 1};
    *arguments.coordinates = {staging.coordinates, 3 * sizeof(util::f32_t), 3, usearch_dtype_f32_k};
    *arguments.written = written;
}

/** Writes the @p required bytes of a checkpoint into @p arena through @p save, as
 *  <tt>save(bytes_span_t) → status_t</tt>, and points @p monolith at its published copy. */
template <typename save_type_>
inline void save_into_arena(usearch_arena_handle_t& arena, util::expected<std::size_t> required, save_type_&& save,
                            usearch_bytes_view_t& monolith, usearch_outcome_t* outcome) noexcept {
    if (util::failed(required.status)) return propagate_error(required.status, outcome), void();
    std::byte* const checkpoint = carve<std::byte>(host_pages_t {arena}, required.value);
    if (!checkpoint)
        return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to grow the arena"), void();
    if (util::status_t const saved = save(util::bytes_span_t {checkpoint, required.value}); util::failed(saved))
        return propagate_error(saved, outcome), void();
    // A device checkpoint is written on the host, then uploaded to the arena's device.
    auto const [published, publish_status] = publish(arena, checkpoint, required.value);
    if (util::status_t const arrived = uploaded(arena, publish_status); util::failed(arrived))
        return propagate_error(arrived, outcome), void();
    monolith = {reinterpret_cast<uint8_t const*>(published), required.value};
    propagate_error(usearch_status_success_k, outcome, nullptr);
}

/** The run read as text - a path, which is bytes that happen to decode. The ABI spells a byte
 *  @c uint8_t and the language spells it @c char, so the two never meet implicitly. */
inline std::string_view as_text(usearch_bytes_view_t bytes) noexcept {
    return {reinterpret_cast<char const*>(bytes.data), bytes.length};
}

/** The run read as the engine's bytes - a buffer the ABI spells in @c uint8_t. */
inline util::bytes_view_t as_bytes(usearch_bytes_view_t bytes) noexcept {
    return util::bytes_of(bytes.data, bytes.length);
}

/** The checkpoint a load or metadata read names in memory. */
template <typename arguments_type_>
    requires requires(arguments_type_ const& arguments) { arguments.buffer; }
inline util::bytes_view_t checkpoint_of(arguments_type_ const& arguments) noexcept {
    return as_bytes(arguments.buffer);
}

/** The checkpoint a load or metadata read names by path. */
template <typename arguments_type_>
    requires requires(arguments_type_ const& arguments) { arguments.path; }
inline std::string_view checkpoint_of(arguments_type_ const& arguments) noexcept {
    return as_text(arguments.path);
}

#pragma endregion Calls

#pragma region Holding Calls

/** The host threads behind @p executor, an NVMe executor's included, or null for a VRAM one. */
inline util::ram_executor<fu::pool_t>* threads_of(usearch_executor_handle_t& executor) noexcept {
    return residency_executor<util::ram_executor<fu::pool_t>>(executor);
}

/** The memory domain the first of @p threads sits on; none without threads. */
inline fu_memory_domain_id_t memory_domain_of(util::ram_executor<fu::pool_t> const& threads) noexcept {
    return threads.size() ? threads.memory_domain(0) : util::no_memory_domain_k;
}

/** The memory domain @p executor 's first thread sits on, where a handle opened on it keeps its
 *  long-lived state; none for a @c NULL or a VRAM executor. */
inline fu_memory_domain_id_t memory_domain_of(usearch_executor_t executor) noexcept {
    util::ram_executor<fu::pool_t> const* const threads = executor ? threads_of(*executor) : nullptr;
    return threads ? memory_domain_of(*threads) : util::no_memory_domain_k;
}

/** Whether the calling thread runs @p executor 's holding call body, as a callback the body calls
 *  on its own thread does. */
inline bool runs_holding_call(usearch_executor_handle_t& executor) noexcept {
    std::thread::id const body_thread =
        fu::standard_atomic_ref<std::thread::id>(executor.holding_call.body_thread).load(std::memory_order_relaxed);
    return body_thread == std::this_thread::get_id();
}

/** Releases what the closed @p index holds, once its lifetime gave this caller the release - on its
 *  close, its free, or the free of its last child - answering whether its devices finished. */
template <typename index_handle_type_>
inline util::status_t release_index(index_handle_type_& index) noexcept {
    util::status_t const released = index.release();
    host_verbs().settle(&index.lifetime);
    return released;
}

/** Closes @p index: refuses every later call on it and on what was made from it, waits out the
 *  calls inside, and releases everything it holds, or, while a plan opened on it is open, leaves
 *  the release to that plan's finish or free; @c NULL and repeats succeed. */
template <typename index_handle_type_>
inline util::status_t close_index(index_handle_type_* index) noexcept {
    if (!index || !host_verbs().close(&index->lifetime)) return util::status_code_t::success_k;
    return release_index(*index);
}

/** Closes @p index unless a close did, which released what it holds, and deletes the shell;
 *  @c NULL is safe, and every cursor, stream and plan made from it is freed first. */
template <typename index_handle_type_>
inline void free_index(index_handle_type_* index) noexcept {
    if (!index) return;
    util::allocated_pointer<index_handle_type_, st::default_allocator_t> const index_ptr {index};
    [[maybe_unused]] util::status_t const closed = close_index(index);
}

/** Frees @p handle, one no close reaches - a cursor, an arena or a plan - once the calls naming it
 *  ran out, refusing any later one; @c NULL is safe. */
template <typename handle_type_>
inline void free_after_calls(handle_type_* handle) noexcept {
    if (!handle) return;
    util::allocated_pointer<handle_type_, st::default_allocator_t> const handle_ptr {handle};
    if (host_verbs().close(&handle->lifetime)) host_verbs().settle(&handle->lifetime);
}

/** Leaves every lifetime in @p lists, the first @p sources and @p targets of each. */
inline void leave_lists(named_lists_t const& lists, std::size_t sources, std::size_t targets) noexcept {
    for (std::size_t position = 0; position != sources; ++position)
        if (fu::lifetime_t* const lifetime = lists.lifetime_at(lists.sources, position)) host_verbs().leave(lifetime);
    for (std::size_t position = 0; position != targets; ++position)
        if (fu::lifetime_t* const lifetime = lists.lifetime_at(lists.targets, position)) host_verbs().leave(lifetime);
}

/** Leaves the lifetimes @ref raise_named_calls entered. */
inline void lower_named_calls(named_calls_t const& named_calls) noexcept {
    for (fu::lifetime_t* const lifetime : named_calls.handles)
        if (lifetime) host_verbs().leave(lifetime);
    if (named_calls.lists.lifetime_at)
        leave_lists(named_calls.lists, named_calls.lists.sources_count, named_calls.lists.targets_count);
}

/** Finishes the call holding @p executor: lets go of its arena and the executor claims, publishes
 *  its status, then leaves the lifetimes it entered. A call handed to the pool finishes inside its
 *  first worker's slice, so the next call awaits that dispatch first. */
inline void end_call(usearch_executor_handle_t& executor) noexcept {
    holding_call_t& call = executor.holding_call;
    usearch_outcome_t* const outcome = call.outcome;
    usearch_outcome_t const recorded = call.recorded;
    named_calls_t named = std::exchange(call.named_calls, {});
    call.device_claim = std::monostate {};
    call.watch = {};
    release_arena(std::exchange(call.arena, nullptr));
    // A half-made plan is a child of these handles, and a reshard's lists are the caller's arrays
    if (call.orphan.plan || named.lists.lifetime_at) lower_named_calls(std::exchange(named, {})), call.orphan();
    fu::standard_atomic_ref<std::thread::id>(call.body_thread).store(std::thread::id {}, std::memory_order_relaxed);
    call.delegated_arguments.template emplace<std::monostate>();
    host_verbs().release_claim(&call.claim);
    propagate_error(recorded.status, outcome, recorded.message);
    // Last, so a close waiting on a handle or the executor returns only once the outcome is final
    lower_named_calls(named);
    host_verbs().leave(&executor.lifetime);
}

/** Marks @p outcome deferred until the call is final; no waiter watches for this store, so it is
 *  relaxed. */
inline void publish_deferred(usearch_outcome_t* outcome) noexcept {
    outcome->message = nullptr;
    host_verbs().publish(outcome, usearch_status_deferred_k, std::memory_order_relaxed);
}

/** Calls naming an index, a target, a cursor or an arena by a handle with a lifetime. */
template <typename arguments_type_>
concept a_call_naming_index = requires(arguments_type_ const& arguments) { arguments.index->lifetime; };
template <typename arguments_type_>
concept a_call_naming_target = requires(arguments_type_ const& arguments) { arguments.target->lifetime; };
template <typename arguments_type_>
concept a_call_naming_cursor = requires(arguments_type_ const& arguments) { arguments.cursor->lifetime; };
template <typename arguments_type_>
concept a_call_naming_arena = requires(arguments_type_ const& arguments) { arguments.arena->lifetime; };

/** Calls naming a plan slot, which a live plan continues, and calls finishing a plan, which
 *  refuse a closed parent themselves. */
template <typename arguments_type_>
concept a_call_continuing_plans = requires(arguments_type_ const& arguments) { (*arguments.plan)->held.lifetime; };
template <typename arguments_type_>
concept a_call_finishing_a_plan = requires(arguments_type_ const& arguments) { arguments.plan->held.lifetime; };

/** Calls listing reshard sources and targets. */
template <typename arguments_type_>
concept a_call_listing_indexes = requires(arguments_type_ const& arguments) {
    arguments.sources[0]->lifetime;
    arguments.targets[0]->lifetime;
};

/** The lifetime of the handle at @p position of the list @p list of @p handle_type_ pointers, or
 *  null for a null handle. */
template <typename handle_type_>
fu::lifetime_t* lifetime_at(void const* list, std::size_t position) noexcept {
    handle_type_* const* const handles = static_cast<handle_type_* const*>(list);
    handle_type_* const handle = handles[position];
    return handle ? &handle->lifetime : nullptr;
}

/** Enters every handle of a reshard's @p sources and @p targets into @p named, or none once one is
 *  closed, leaving the refusal to the reshard's own check of its lists. */
template <typename handle_type_>
inline void enter_lists(handle_type_* const* sources, std::size_t sources_count, handle_type_* const* targets,
                        std::size_t targets_count, named_calls_t& named) noexcept {
    named_lists_t lists {sources, targets, sources ? sources_count : 0, targets ? targets_count : 0,
                         &lifetime_at<handle_type_>};
    for (std::size_t position = 0; position != lists.sources_count; ++position)
        if (fu::lifetime_t* const lifetime = lists.lifetime_at(lists.sources, position);
            lifetime && !host_verbs().enter(lifetime))
            return leave_lists(lists, position, 0);
    for (std::size_t position = 0; position != lists.targets_count; ++position)
        if (fu::lifetime_t* const lifetime = lists.lifetime_at(lists.targets, position);
            lifetime && !host_verbs().enter(lifetime))
            return leave_lists(lists, lists.sources_count, position);
    named.lists = lists;
}

/** Enters the lifetime of every handle @p arguments name and answers which, so @c end_call leaves
 *  the same ones; an output slot for a handle the call creates names nothing yet. A closed index or
 *  target is not entered but nulled in the call's own copy @p arguments, which its body then
 *  refuses as null or closed without reading the handle. */
template <typename arguments_type_>
inline named_calls_t raise_named_calls(arguments_type_& arguments) noexcept {
    named_calls_t named;
    fu::lifetime_t** next = named.handles.data();
    auto const enter = [&](auto* handle) noexcept {
        bool const entered = handle && host_verbs().enter(&handle->lifetime);
        if (entered) *next++ = &handle->lifetime;
        return entered;
    };
    // A plan being finished keeps its index, which the finish may release, so no call holds it
    if constexpr (a_call_naming_index<arguments_type_> && !a_call_finishing_a_plan<arguments_type_>)
        if (!enter(arguments.index)) arguments.index = nullptr;
    if constexpr (a_call_naming_target<arguments_type_>)
        if (!enter(arguments.target)) arguments.target = nullptr;
    if constexpr (a_call_naming_cursor<arguments_type_>) enter(arguments.cursor);
    bool continues_plan = false;
    if constexpr (a_call_continuing_plans<arguments_type_>) continues_plan = arguments.plan && *arguments.plan;
    if constexpr (a_call_continuing_plans<arguments_type_>)
        if (continues_plan) enter(&(*arguments.plan)->held);
    if constexpr (a_call_finishing_a_plan<arguments_type_>)
        if (arguments.plan) enter(&arguments.plan->held);
    if constexpr (a_call_naming_arena<arguments_type_>)
        if (!enter(arguments.arena)) arguments.arena = nullptr;
    // A live plan is a child of every handle its lists named, so a call continuing it reads none.
    if constexpr (a_call_listing_indexes<arguments_type_>)
        if (!continues_plan)
            enter_lists(arguments.sources, arguments.sources_count, arguments.targets, arguments.targets_count, named);
    return named;
}

/** Serves a call without an executor on the submitting thread: enters the handles it names, holds
 *  its arena, serves it, lets go of the arena, publishes, then leaves the handles. */
template <auto serve_, typename call_type_>
void run_alone(call_type_* call) noexcept {
    usearch_outcome_t* const outcome = call->outcome;
    // Served from a copy, which a closed handle is nulled in
    call_type_ admitted = *call;
    named_calls_t named = raise_named_calls(admitted);
    usearch_arena_t const arena = arena_of(admitted);
    usearch_outcome_t served = arena_of(*call) && !arena
                                   ? usearch_outcome_t {usearch_status_uninitialized_k, "The arena is closed"}
                                   : hold_arena(arena);
    fu::lifetime_t* entered = nullptr;
    if (served.status == usearch_status_success_k) {
        publish_deferred(outcome);
        prepared_call_t const prepared = serve_(admitted);
        served = prepared.outcome;
        entered = prepared.entered;
        release_arena(arena);
    }
    // A reshard's lists are the caller's arrays, which may go once the outcome is final
    if (named.lists.lifetime_at) lower_named_calls(std::exchange(named, {}));
    propagate_error(served.status, outcome, served.message);
    lower_named_calls(named);
    if (entered) host_verbs().leave(entered);
}

/** Whether a GPU of @p executor may still write memory after it failed a call; never on Metal,
 *  where no wait returns before its device is done. */
inline bool writes_past_failures(usearch_executor_handle_t const& executor) noexcept {
    util::gpu_executor_t const* const gpus = std::get_if<util::gpu_executor_t>(&executor.residency);
    return gpus && !std::holds_alternative<util::metal_executor_t>(*gpus);
}

/** Whether @p executor hands deferred calls to the pool: a caller-exclusive pool, a RAM or an NVMe
 *  executor's, does, while a build without OS threads and a VRAM executor run them inline. */
inline bool delegates(usearch_executor_handle_t& executor) noexcept {
    util::ram_executor<fu::pool_t> const* const threads = threads_of(executor);
    return threads && threads->exclusivity() == fu::caller_exclusive_k;
}

/** Waits out the tail of the slice in which the pool's first worker finished the last call handed
 *  to @p executor 's pool; only the claim holder may, as one thread joins each split dispatch. */
inline void await_delegated_call(usearch_executor_handle_t& executor) noexcept {
    if (delegates(executor)) threads_of(executor)->unsafe_await();
}

/** Records the calling thread as the one serving the body of the call holding @p executor, so a
 *  callback draining or freeing it refuses. */
inline void mark_body_thread(usearch_executor_handle_t& executor) noexcept {
    fu::standard_atomic_ref<std::thread::id>(executor.holding_call.body_thread)
        .store(std::this_thread::get_id(), std::memory_order_relaxed);
}

/** Whether a destructive window began since @p watch was taken, so the read it brackets may have
 *  seen entries the window moved; never for a call watching nothing. */
inline bool overlapped(util::epoch_watch_t const& watch) noexcept {
    return watch.epoch &&
           fu::standard_atomic_ref<util::u64_t const>(*watch.epoch).load(std::memory_order_acquire) != watch.observed;
}

/** Clears the outputs the held copy of a call its stream finishes names, as the router did before
 *  the body ran. */
inline void clear_held_outputs(holding_call_t& call) noexcept {
    std::visit(
        []<typename call_type_>(call_type_ const& held) noexcept {
            if constexpr (a_call_clearing_outputs<call_type_>) clear_outputs(held);
        },
        call.delegated_arguments);
}

/** The outcome of a call its stream ran, once the @p device answered: a failure of the submitted
 *  work, a destructive window overlapping the read, or what the body recorded. */
inline usearch_outcome_t verdict_of(holding_call_t const& call, util::status_t device) noexcept {
    if (util::failed(device)) return {usearch_status_device_k, "The submitted device work failed"};
    if (overlapped(call.watch)) return {usearch_status_contended_k, "Writes overlapped the read"};
    return call.recorded;
}

/** Finishes the call holding @p executor once its stream ran everything submitted: a failed
 *  @p device, or a write window overlapping the read, clears the outputs before the status is
 *  published, and a failed one gives up the arena. It makes no driver call, as a stream callback
 *  may make none, so the next call drains the streams. */
inline void finish_from_stream(usearch_executor_handle_t& executor, util::status_t device) noexcept {
    holding_call_t& call = executor.holding_call;
    call.recorded = verdict_of(call, device);
    if (call.recorded.status != usearch_status_success_k) clear_held_outputs(call);
    if (util::failed(device) && call.arena) abandon_arena(*call.arena);
    end_call(executor);
}

/** The driver's callback on a lead stream, finishing the call holding the executor it names. */
template <typename handle_type_, typename result_type_, result_type_ success_>
void stream_callback(handle_type_, result_type_ result, void* executor) noexcept {
    finish_from_stream(*static_cast<usearch_executor_handle_t*>(executor),
                       result == success_ ? util::status_t {} : util::status_t {util::status_code_t::device_k});
}

/** Attaches the callback finishing the call holding @p executor to @p stream, answering whether the
 *  driver took it; once it did, the call may already be final. The body gave the caller its device
 *  back, so the stream's is bound again. */
inline bool arm(util::cuda_executor_t::stream_t& stream, usearch_executor_handle_t& executor) noexcept {
    util::cuda_caller_context_t const caller {stream.handle.api()};
    return stream.bind().succeeded() &&
           stream.handle.api().stream_add_callback(
               stream.handle, &stream_callback<util::cuda_stream_handle_t, util::cuda_result_t, util::cuda_success_k>,
               &executor, 0) == util::cuda_success_k;
}

/** @copydoc arm(util::cuda_executor_t::stream_t&, usearch_executor_handle_t&) */
inline bool arm(util::hip_executor_t::stream_t& stream, usearch_executor_handle_t& executor) noexcept {
    util::hip_caller_device_t const caller {stream.handle.api()};
    return stream.bind().succeeded() &&
           stream.handle.api().stream_add_callback(
               stream.handle, &stream_callback<util::hip_stream_handle_t, util::hip_result_t, util::hip_success_k>,
               &executor, 0) == util::hip_success_k;
}

/** What @c hand_to_stream answers once the stream it armed finishes the call. */
inline constexpr usearch_outcome_t handed_to_stream_k {usearch_status_deferred_k, "The stream finishes the call"};

/**
 *  @brief Hands the call holding @p executor to the stream @p prepared leads with, answering
 *      @ref handed_to_stream_k once armed, or answers the outcome the router publishes.
 *
 *  Nothing may touch the call or @p executor once armed, as the callback may already have finished
 *  the call and another may hold the executor. A stream refusing the callback is waited on here,
 *  with the verdict and clearing the callback applies.
 */
inline usearch_outcome_t hand_to_stream(prepared_call_t const& prepared, usearch_executor_handle_t& executor) noexcept {
    return std::visit(
        [&]<typename lead_type_>(lead_type_ lead) noexcept -> usearch_outcome_t {
            if constexpr (std::is_same_v<lead_type_, std::monostate>) return prepared.outcome;
            else {
                holding_call_t& call = executor.holding_call;
                call.recorded = prepared.outcome;
                fu::standard_atomic_ref<std::thread::id>(call.body_thread)
                    .store(std::thread::id {}, std::memory_order_relaxed);
                if (arm(*lead, executor)) return handed_to_stream_k;
                usearch_outcome_t const verdict = verdict_of(call, drain_streams(executor));
                if (verdict.status != usearch_status_success_k) clear_held_outputs(call);
                return verdict;
            }
        },
        prepared.lead);
}

/** The pool's first worker serves the copy of the call handed to the pool, then finishes it; every
 *  other worker returns at once, joining only the forks the body makes. */
template <auto serve_, typename call_type_>
void serve_delegated(fu_lambda_context_t context, std::size_t thread, std::size_t) noexcept {
    if (thread) return;
    usearch_executor_handle_t& held = *static_cast<usearch_executor_t>(context);
    call_type_& delegated = *std::get_if<call_type_>(&held.holding_call.delegated_arguments);
    mark_body_thread(held);
    prepared_call_t const prepared = serve_(delegated);
    held.holding_call.recorded = prepared.outcome;
    end_call(held);
}

/**
 *  @brief Every verb's entry: clears the call's outputs, refuses a call its own fields refuse, runs
 *      a call without an executor inline, and otherwise claims the executor and the arena, then
 *      serves the call on the submitting thread or hands it to the pool.
 *
 *  A deferred call on a RAM or NVMe executor is handed to the pool, whose first worker serves a
 *  copy of the arguments; every other call is served on the submitting thread, and one whose body
 *  names a lead stream is finished by that stream. Either way @c end_call releases what the router
 *  took before it publishes the body's answer. A second call on a held executor finishes
 *  @c usearch_status_contended_k, and nothing queues.
 */
template <auto serve_, typename call_type_>
void route(call_type_* call) noexcept {
    // Before anything can refuse, so a body never clears and a refused call leaves no output behind
    if constexpr (a_call_clearing_outputs<call_type_>) clear_outputs(*call);
    // The router reads the completion itself, and nothing below it would refuse one it cannot name
    std::underlying_type_t<usearch_completion_t> const completion = util::stored_enum_value(call->completion);
    if (completion != usearch_completion_blocking_k && completion != usearch_completion_deferred_k)
        return propagate_error(usearch_status_invalid_argument_k, call->outcome, "Unknown completion"), void();
    usearch_executor_t const executor = call->executor;
    if (!executor) return run_alone<serve_>(call);
    if (outputs_held(arena_of(*call)))
        return propagate_error(usearch_status_contended_k, call->outcome, "The arena's outputs are held"), void();
    if (!host_verbs().enter(&executor->lifetime))
        return propagate_error(usearch_status_uninitialized_k, call->outcome, "The executor is closed"), void();
    holding_call_t& holding = executor->holding_call;
    // A refusal too leaves the executor last, so its close returns only once the outcome is final
    if (!host_verbs().take_claim(&holding.claim)) {
        propagate_error(usearch_status_contended_k, call->outcome, "Another call holds the executor");
        return host_verbs().leave(&executor->lifetime);
    }
    usearch_arena_t const arena = arena_of(*call);
    if (usearch_outcome_t const refused = hold_arena(arena); refused.status != usearch_status_success_k) {
        host_verbs().release_claim(&holding.claim);
        propagate_error(refused.status, call->outcome, refused.message);
        return host_verbs().leave(&executor->lifetime);
    }
    await_delegated_call(*executor);
    // A GPU that failed the last call may still write its scratch, which this one would reuse
    if (holding.recorded.status == usearch_status_device_k) [[maybe_unused]]
        util::status_t const drained = drain_streams(*executor);
    holding.outcome = call->outcome;
    holding.arena = arena;
    // Served from the held copy, which a closed handle is nulled in
    call_type_& admitted = holding.delegated_arguments.template emplace<call_type_>(*call);
    holding.named_calls = raise_named_calls(admitted);
    if (arena && !arena_of(admitted))
        return holding.recorded = {usearch_status_uninitialized_k, "The arena is closed"}, end_call(*executor);
    // Before the body or the dispatch, never after, so it never overwrites a final status
    publish_deferred(call->outcome);
    // A call its stream finishes may be final, and its structure gone, once handed over
    usearch_outcome_t* const outcome = call->outcome;
    bool const blocking = call->completion != usearch_completion_deferred_k;
    if (!delegates(*executor) || blocking) {
        mark_body_thread(*executor);
        util::u64_t const generation = arena ? arena_generation(*arena) : 0;
        prepared_call_t const prepared = serve_(admitted);
        // Armed once every local of the body unwound; the arming is the last touch of the executor
        usearch_outcome_t const served = hand_to_stream(prepared, *executor);
        if (served.status != usearch_status_deferred_k) {
            // A call refused before it rewound the arena wrote nothing there and keeps its outputs
            if (served.status == usearch_status_device_k && arena && arena_generation(*arena) != generation &&
                writes_past_failures(*executor))
                abandon_arena(*arena);
            return holding.recorded = served, end_call(*executor);
        }
        if (blocking) host_verbs().wait(outcome);
        return;
    }
    if (util::failed(threads_of(*executor)->unsafe_for_threads(&serve_delegated<serve_, call_type_>, executor)))
        return holding.recorded = {usearch_status_contended_k, "The pool runs another dispatch"}, end_call(*executor);
}

/** Takes the claim of @p executor once no call holds it, then joins the slice the pool's first
 *  worker may still be leaving, so the caller alone joins, parks or frees its pool. */
inline void take_idle_claim(usearch_executor_handle_t& executor) noexcept {
    call_claim_t& claim = executor.holding_call.claim;
    while (!host_verbs().take_claim(&claim)) host_verbs().wait_while_claimed(&claim);
    await_delegated_call(executor);
}

/** Drains the closed @p executor, recording and answering whether its devices finished, and
 *  releases what it holds - its threads, devices, streams and NVMe queues - with arenas made with
 *  it open or not. */
inline util::status_t release_executor(usearch_executor_handle_t& executor) noexcept {
    take_idle_claim(executor);
    util::status_t const drained = executor.drained = drain_streams(executor);
    executor.residency.emplace<std::monostate>();
    host_verbs().release_claim(&executor.holding_call.claim);
    host_verbs().settle(&executor.lifetime);
    return drained;
}

#pragma endregion Holding Calls

#pragma region Plans

/** The C spelling of where an engine's @p plan stands. */
template <typename plan_type_>
usearch_phase_progress_t phase_of(plan_type_ const& plan) noexcept {
    // Every engine phase is valued as its C spelling, so a reorder on either side fails to compile.
    static_assert(static_cast<usearch_phase_t>(util::phase_t::none_k) == usearch_phase_none_k,
                  "The phase crosses the C interface by cast, so its C value must match the engine's");
    static_assert(static_cast<usearch_phase_t>(util::phase_t::copy_k) == usearch_phase_copy_k,
                  "The phase crosses the C interface by cast, so its C value must match the engine's");
    static_assert(static_cast<usearch_phase_t>(util::phase_t::build_k) == usearch_phase_build_k,
                  "The phase crosses the C interface by cast, so its C value must match the engine's");
    static_assert(static_cast<usearch_phase_t>(util::phase_t::partition_k) == usearch_phase_partition_k,
                  "The phase crosses the C interface by cast, so its C value must match the engine's");
    static_assert(static_cast<usearch_phase_t>(util::phase_t::scatter_k) == usearch_phase_scatter_k,
                  "The phase crosses the C interface by cast, so its C value must match the engine's");
    static_assert(static_cast<usearch_phase_t>(util::phase_t::health_k) == usearch_phase_health_k,
                  "The phase crosses the C interface by cast, so its C value must match the engine's");
    static_assert(static_cast<usearch_phase_t>(util::phase_t::heal_k) == usearch_phase_heal_k,
                  "The phase crosses the C interface by cast, so its C value must match the engine's");
    static_assert(static_cast<usearch_phase_t>(util::phase_t::hubs_k) == usearch_phase_hubs_k,
                  "The phase crosses the C interface by cast, so its C value must match the engine's");
    static_assert(static_cast<usearch_phase_t>(util::phase_t::gather_k) == usearch_phase_gather_k,
                  "The phase crosses the C interface by cast, so its C value must match the engine's");
    static_assert(static_cast<usearch_phase_t>(util::phase_t::restitch_k) == usearch_phase_restitch_k,
                  "The phase crosses the C interface by cast, so its C value must match the engine's");
    static_assert(static_cast<usearch_phase_t>(util::phase_t::reach_k) == usearch_phase_reach_k,
                  "The phase crosses the C interface by cast, so its C value must match the engine's");
    static_assert(static_cast<usearch_phase_t>(util::phase_t::write_k) == usearch_phase_write_k,
                  "The phase crosses the C interface by cast, so its C value must match the engine's");
    static_assert(static_cast<usearch_phase_t>(util::phase_t::done_k) == usearch_phase_done_k,
                  "The phase crosses the C interface by cast, so its C value must match the engine's");
    return {static_cast<usearch_phase_t>(plan.phase()), plan.ordinal(), plan.completed(), plan.total()};
}

/** The entries one residency's tables give every plan of one operation, over its engine plan
 *  behind a @c void*. */
template <typename executor_type_>
struct plan_verbs {

    /** Runs the plan's phases until its round ends or @p ticks cancels. */
    util::status_t (*run)(void* plan, executor_type_& executor, progress_ticks_t& ticks) noexcept;

    /** Opens the next round, from the same root, once the last one ended. */
    void (*next_round)(void* plan) noexcept;
    usearch_phase_progress_t (*phase)(void const* plan) noexcept;

    /** What the plan did to the graph so far. */
    util::refine_report_t (*running)(void const* plan) noexcept;

    /** Closes the round a cancel stopped as a stop at that barrier would, and reports the whole
     *  plan; a plan still moving entries runs no round and reports zeros. */
    util::expected<util::refine_report_t> (*finish)(void* plan, executor_type_& executor) noexcept;
    void (*free)(void* plan) noexcept;
};

/** The two operations a plan handle serves, each through its own table entries. */
enum class plan_operation_t : util::u8_t { refine_k, reshard_k };

/** The entries of @p verbs serving plans of @p operation_. */
template <plan_operation_t operation_, typename verbs_type_>
plan_verbs<typename verbs_type_::executor_t> const& plan_verbs_of(verbs_type_ const& verbs) noexcept {
    if constexpr (operation_ == plan_operation_t::refine_k) return verbs.refine_plan;
    else return verbs.reshard_plan;
}

/**
 *  @brief What a C plan handle of @p operation_ holds: the table of the variant it was opened on,
 *      its engine plan, and the index and executor it was opened with.
 *
 *  The engine plan keeps its handles closed until the finish closes its round, or the free does,
 *  which waits out the calls naming the plan first. A finished one is a shell only its free takes.
 */
template <plan_operation_t operation_, typename index_handle_type_, typename tables_type_>
struct held_plan {
    tables_type_ tables;

    /** The variant's engine plan, opened by the call that made the handle; null once finished. */
    void* engine_plan = nullptr;

    /** The handle a refine plan was opened on and the executor any plan was opened with, only ever
     *  compared with the ones each call passes; a reshard names no one handle. */
    index_handle_type_ const* opened_on = nullptr;
    usearch_executor_t opened_with = nullptr;

    /** The handles the plan was made from, a refine's index or a reshard's sources and targets,
     *  each counting the plan as its child: a closed one refuses the plan's later calls, and keeps
     *  its contents until the round is closed. */
    util::growing_buffer<index_handle_type_*> parents {util::global_allocator};

    /** The executor calls naming the plan, which its free waits out. */
    fu::lifetime_t lifetime;

    held_plan() noexcept = default;
    held_plan(held_plan const&) = delete;
    held_plan& operator=(held_plan const&) = delete;

    ~held_plan() noexcept {
        if (host_verbs().close(&lifetime)) host_verbs().settle(&lifetime);
        close_round();
    }

    /** Frees the engine plan and leaves the parents, reopening them; repeats do nothing. Runs
     *  outside every call on the parents, so the last child of a closed one may release it here. */
    void close_round() noexcept {
        if (engine_plan)
            visit_tables(
                [&](auto const* verbs) noexcept {
                    plan_verbs_of<operation_>(*verbs).free(std::exchange(engine_plan, nullptr));
                },
                tables);
        for (index_handle_type_* const parent : parents)
            if (host_verbs().leave_child(&parent->lifetime)) [[maybe_unused]]
                util::status_t const released = release_index(*parent);
        parents.clear();
    }

    /** Counts the plan as a child of @p parent; @c uninitialized_k once it was closed,
     *  @c overflow_k past its children, @c out_of_memory_k when the list cannot grow. */
    util::status_t adopt_parent(index_handle_type_& parent) noexcept {
        if (util::status_t const reserved = parents.reserve_exactly(parents.size() + 1); util::failed(reserved))
            return reserved;
        if (!host_verbs().enter_child(&parent.lifetime))
            return host_verbs().closed(&parent.lifetime)
                       ? util::status_t {util::status_code_t::uninitialized_k, "The index is null or closed"}
                       : util::status_t {util::status_code_t::overflow_k, "The index has too many open plans"};
        parents.push_back_reserved(&parent);
        return {};
    }
};

/** Whether any handle @p held was made from was closed. */
template <plan_operation_t operation_, typename index_handle_type_, typename tables_type_>
bool closed(held_plan<operation_, index_handle_type_, tables_type_> const& held) noexcept {
    for (index_handle_type_* const parent : held.parents)
        if (host_verbs().closed(&parent->lifetime)) return true;
    return false;
}

/** Frees @p plan, finished or not, once the calls naming it ran out; @c NULL is safe. */
template <typename plan_handle_type_>
inline void free_plan(plan_handle_type_* plan) noexcept {
    util::allocated_pointer<plan_handle_type_, st::default_allocator_t> {plan}.reset();
}

/** Whether the call @p arguments describe may continue or finish the live plan @p held: one opened
 *  with the same executor and, for a refine, on the same index, which no finish closed; false once
 *  @p outcome records why not. */
template <typename arguments_type_, typename held_type_>
bool accepts_live_plan(arguments_type_ const& arguments, held_type_ const& held, usearch_outcome_t* outcome) noexcept {
    // First, as only the calls on this executor take turns with the finish that empties the plan
    if (arguments.executor != held.opened_with)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The plan was opened with another executor");
    if (!held.engine_plan) return propagate_error(usearch_status_invalid_argument_k, outcome, "The plan is finished");
    if (closed(held)) return propagate_error(usearch_status_uninitialized_k, outcome, "The index is null or closed");
    if constexpr (a_call_naming_index<arguments_type_>)
        if (arguments.index != held.opened_on)
            return propagate_error(usearch_status_invalid_argument_k, outcome, "The plan was opened on another index");
    return true;
}

/** Whether the call @p arguments describe may take the plan slot it names: none, a null one with an
 *  executor to outlive it, or a live plan it may continue; false once @p outcome says why not. */
template <typename arguments_type_>
bool accepts_plan(arguments_type_ const& arguments, usearch_outcome_t* outcome) noexcept {
    if (!arguments.plan) return true;
    if (!arguments.executor)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "A plan needs an executor that outlives it");
    return !*arguments.plan || accepts_live_plan(arguments, (*arguments.plan)->held, outcome);
}

/**
 *  @brief Runs one call of a long verb on @p plan through its operation's @p verbs: starts a live
 *      one's next round once its last one ended, then runs it until it ends or @p ticks cancels,
 *      and answers its report so far beside how the call ended.
 *
 *  @p phase, when named, hears where the plan stopped; a cancel heard at the barrier closing a
 *  round answers success, since the round had ended.
 */
template <typename executor_type_>
util::expected<util::refine_report_t> drive_plan(plan_verbs<executor_type_> const& verbs, void* plan,
                                                 executor_type_& executor, progress_ticks_t& ticks,
                                                 usearch_phase_progress_t* phase) noexcept {
    if (verbs.phase(plan).phase == usearch_phase_done_k) verbs.next_round(plan);
    util::status_t ran = verbs.run(plan, executor, ticks);
    usearch_phase_progress_t const reached = verbs.phase(plan);
    if (ran == util::status_code_t::cancelled_k && reached.phase == usearch_phase_done_k)
        ran = util::status_code_t::success_k;
    if (phase) *phase = reached;
    return {verbs.running(plan), ran};
}

/** Drives @p plan once through @ref drive_plan, then closes and frees it, so a cancel still closes
 *  its round and reports beside @c cancelled_k; the path every call naming no plan takes. */
template <typename executor_type_>
util::expected<util::refine_report_t> drive_plan_once(plan_verbs<executor_type_> const& verbs, void* plan,
                                                      executor_type_& executor, progress_ticks_t& ticks,
                                                      usearch_phase_progress_t* phase) noexcept {
    auto [report, status] = drive_plan(verbs, plan, executor, ticks, phase);
    if (succeeded(status) || status == util::status_code_t::cancelled_k) {
        auto const [finished, finish_status] = verbs.finish(plan, executor);
        if (util::failed(finish_status)) status = finish_status;
        report = finished;
    }
    verbs.free(plan);
    return {report, status};
}

/** Records in @p held every handle @p arguments made it from: a refine's index, also as the one it
 *  was opened on, or a reshard's sources and targets. */
template <plan_operation_t operation_, typename index_handle_type_, typename tables_type_, typename arguments_type_>
util::status_t adopt_parents(held_plan<operation_, index_handle_type_, tables_type_>& held,
                             arguments_type_ const& arguments) noexcept {
    if constexpr (operation_ == plan_operation_t::refine_k) {
        held.opened_on = arguments.index;
        return held.adopt_parent(*arguments.index);
    }
    else {
        for (std::size_t position = 0; position != arguments.sources_count; ++position)
            if (util::status_t const adopted = held.adopt_parent(*arguments.sources[position]); util::failed(adopted))
                return adopted;
        for (std::size_t position = 0; position != arguments.targets_count; ++position)
            if (util::status_t const adopted = held.adopt_parent(*arguments.targets[position]); util::failed(adopted))
                return adopted;
        return {};
    }
}

/**
 *  @brief Runs one call of a long verb @p arguments describe through their plan slot @p planned,
 *      and answers the report beside how the call ended.
 *
 *  A live plan in the slot continues; otherwise @p open_plan opens one, which a null slot adopts
 *  and a call naming no slot drives as a one-shot plan. A failed @p open_plan answers its status,
 *  leaving the slot null. A plan in a slot stays live whatever the call answers, until its
 *  operation's finish closes it.
 */
template <typename arguments_type_, typename handle_type_, typename executor_type_, typename tables_type_,
          typename open_plan_type_>
util::expected<util::refine_report_t> drive_planned(arguments_type_ const& arguments, handle_type_** planned,
                                                    plan_verbs<executor_type_> const& verbs, tables_type_ tables,
                                                    executor_type_& executor, progress_ticks_t& ticks,
                                                    open_plan_type_ const& open_plan) noexcept {
    usearch_phase_progress_t* const phase = arguments.phase;
    if (planned && *planned) return drive_plan(verbs, (*planned)->held.engine_plan, executor, ticks, phase);
    auto const [opened, open_status] = open_plan();
    if (util::failed(open_status)) return {{}, open_status};
    if (!planned) return drive_plan_once(verbs, opened, executor, ticks, phase);
    util::allocated_pointer<handle_type_, st::default_allocator_t> adopted = util::allocate_unique<handle_type_>(
        st::default_allocator_t {});
    if (!adopted)
        return verbs.free(opened), util::expected<util::refine_report_t> {{}, util::status_code_t::out_of_memory_k};
    adopted->held.tables = tables;
    adopted->held.opened_with = arguments.executor;
    if (util::status_t const adopted_parents = adopt_parents(adopted->held, arguments); util::failed(adopted_parents)) {
        // The engine's plan reopens its indexes, which a close may release once this call left them
        verbs.free(opened);
        arguments.executor->holding_call.orphan = {
            adopted.release(), [](void* half_made) noexcept { free_plan(static_cast<handle_type_*>(half_made)); }};
        return {{}, adopted_parents};
    }
    adopted->held.engine_plan = opened;
    *planned = adopted.release();
    return drive_plan(verbs, opened, executor, ticks, phase);
}

/** Writes what a long verb's @p refined result counts into the outputs @p arguments name, and
 *  answers how the call ended: a stopped round's report stands beside the cancel. */
template <typename arguments_type_>
inline void publish_refined(arguments_type_ const& arguments, util::expected<util::refine_report_t> const& refined,
                            usearch_outcome_t* outcome) noexcept {
    accumulate_stats(arguments.stats, refined.value);
    if (util::failed(refined.status) && refined.status != util::status_code_t::cancelled_k)
        return propagate_error(refined.status, outcome), void();
    write_refine_report(arguments.report, refined.value);
    if (util::failed(refined.status)) return propagate_error(refined.status, outcome), void();
    propagate_error(usearch_status_success_k, outcome, nullptr);
}

/** Waits out every call on @p handle but those of the reshard @p arguments describe, which entered
 *  it once per listing; the reshard writes it next, which no other call may overlap. */
template <typename arguments_type_, typename handle_type_>
inline void wait_other_calls(arguments_type_ const& arguments, handle_type_* handle) noexcept {
    util::u32_t listed = 0;
    for (std::size_t position = 0; position != arguments.sources_count; ++position)
        listed += arguments.sources[position] == handle;
    for (std::size_t position = 0; position != arguments.targets_count; ++position)
        listed += arguments.targets[position] == handle;
    host_verbs().wait_calls(&handle->lifetime, listed);
}

/** Whether the @p count handles of @p handles name each one once; false once @p outcome records
 *  which list named one twice. */
template <typename handle_type_>
bool names_each_once(handle_type_ const* handles, std::size_t count, char const* refusal,
                     usearch_outcome_t* outcome) noexcept {
    for (std::size_t position = 1; position < count; ++position)
        for (std::size_t earlier = 0; earlier != position; ++earlier)
            if (handles[earlier] == handles[position])
                return propagate_error(usearch_status_invalid_argument_k, outcome, refusal);
    return true;
}

/** Whether a reshard's @p arguments name its lists well enough to open a plan: some sources and
 *  some targets, none named twice in one list; false once @p outcome records why not. A call
 *  continuing a live plan passes unread, since the plan holds its own handles. */
template <typename arguments_type_>
bool accepts_reshard_lists(arguments_type_ const& arguments, usearch_outcome_t* outcome) noexcept {
    if (arguments.plan && *arguments.plan) return true;
    if (!arguments.sources_count || !arguments.sources || !arguments.targets_count || !arguments.targets)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "A reshard needs sources and targets");
    for (std::size_t position = 0; position != arguments.sources_count; ++position)
        if (!arguments.sources[position] || host_verbs().closed(&arguments.sources[position]->lifetime))
            return propagate_error(usearch_status_uninitialized_k, outcome, "A source is null or closed");
    for (std::size_t position = 0; position != arguments.targets_count; ++position)
        if (!arguments.targets[position] || host_verbs().closed(&arguments.targets[position]->lifetime))
            return propagate_error(usearch_status_uninitialized_k, outcome, "A target is null or closed");
    if (!names_each_once(arguments.sources, arguments.sources_count, "A source is named twice", outcome) ||
        !names_each_once(arguments.targets, arguments.targets_count, "A target is named twice", outcome))
        return false;
    return true;
}

/** Closes the round of the plan @p arguments name, reporting what the whole plan did, and leaves a
 *  shell only its free takes; a refused finish leaves the plan live. One finish per long verb. */
template <plan_operation_t operation_, typename plan_handle_type_, typename arguments_type_>
prepared_call_t serve_finish_planned(arguments_type_& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (!arguments.plan)
        return propagate_error(usearch_status_uninitialized_k, outcome, "The plan must not be null"), prepared;
    auto& held = arguments.plan->held;
    if (!accepts_live_plan(arguments, held, outcome)) return prepared;
    visit_tables(
        [&]<typename verbs_type_>(verbs_type_ const* verbs) noexcept {
            using executor_t = typename verbs_type_::executor_t;
            executor_t* const executor = residency_executor<executor_t>(*arguments.executor);
            if (!executor)
                return propagate_error(usearch_status_device_k, outcome,
                                       "The executor's kind must match the handle's residency"),
                       void();
            auto const [refined, status] = plan_verbs_of<operation_>(*verbs).finish(held.engine_plan, *executor);
            held.close_round();
            if (util::failed(status)) return propagate_error(status, outcome), void();
            write_refine_report(arguments.report, refined);
            propagate_error(usearch_status_success_k, outcome, nullptr);
        },
        held.tables);
    return prepared;
}

#pragma endregion Plans
