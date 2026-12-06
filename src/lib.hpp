/**
 *  @file src/lib.hpp
 *  @author Ash Vardanian
 *  @date August 14, 2026
 *  @brief What every modality's C surface shares: the outcome and progress crossings, the CPU
 *      classes, the executor and arena handles, and the one entry every verb's call goes through.
 *
 *  Each modality's dispatch unit includes this, so one verb reads the same on every modality. The
 *  executor, arena and outcome verbs are defined once, in @c dense_index.cuh.
 */
#pragma once

#include <cassert> // `assert` - a per-thread family is opened before it is asked
#include <cstddef> // `std::size_t`
#include <cstring> // `std::memcpy` - strided keys and coordinates packed into the arena

#include <array>            // `std::array` - the predicate's batch
#include <bit>              // `std::bit_cast` - the C key struct & `us::util::uuid128_t` share sixteen bytes
#include <initializer_list> // `std::initializer_list` - the inputs a call checks against its arena
#include <limits>           // `std::numeric_limits` - the breadth a C walk may name
#include <memory>           // `std::unique_ptr` - the executor's topology
#include <mutex>            // `std::lock_guard` over the ticks' lock
#include <new>              // `std::nothrow` - the plan handle a long verb opens
#include <span>             // `std::span` - key batches crossing the ABI
#include <string_view>      // `std::string_view` - checkpoint paths
#include <thread>           // `std::this_thread::get_id` - the thread running the holding call's body
#include <type_traits>      // `std::is_same_v` - the residency discrimination
#include <utility>          // `std::to_underlying` - the C enums checked against the engine's
#include <variant>          // `std::variant`, `std::visit`

#include <forkunion/atomics.hpp>      // `fu::standard_atomic_ref` & kin - the classes' atomic references
#include <forkunion/capabilities.hpp> // `fu::x86_pause_t`, `fu::arm64_wfe_t` & waiter kin
#include <forkunion/locks.hpp>        // `fu::spin_mutex_t` - the ticks' lock
#include <numkong/capabilities.h>     // `nk_capability_t`, `nk_configure_thread_cpu` - compute masks, AMX grant
#include <stringzilla/capabilities.h> // `sz_capability_t` - the basic modalities' kit masks

#include "usearch/usearch.h"                       // every modality's argument structures
#include "usearch/dense/types.hpp"                 // `dense::search_config_t` & kin - the configs every verb lowers
#include "usearch/utilities/nvme_device.hpp"       // `nvme_executor`, `default_io_queue`, `io_queue_config_t`
#include "usearch/utilities/ram_device.hpp"        // `ram_executor`, `forkunion_allocator_t`, `no_memory_domain_k`
#include "usearch/utilities/sample.hpp"            // `sample_inputs`, `sample_outputs` - what SAMPLE reads and writes
#include "usearch/utilities/safegraphs_format.hpp" // `checkpoint_source_t` - a checkpoint on a device
#include "usearch/utilities/vram_device.hpp"       // `gpu_executor_t`, `gpu_arena_t`

#include "classes.hpp"    // `cpu_class_t`, `gpu_class_t` & the ladders - the classes every verb dispatches over
#include "dense_kits.hpp" // `value_lookup_t`, `dense_dtypes_t`, `nk_dtype_of` - the lookup a verb lifts, its dtypes
#include "ram_spawn.hpp"  // `spawn`, `spawn_near`, `default_threads`, `fu::topology_t` - the executor factories

using namespace unum::usearch;
namespace util = unum::usearch::utilities;
namespace us = unum::usearch;
namespace nk = ashvardanian::numkong;
namespace fu = ashvardanian::forkunion;

#pragma region Scaffolding

/** The C spelling of how an index's last load from a path read its parts. */
inline usearch_load_path_t usearch_load_path_of(util::vram_load_path_t load_path) noexcept {
    switch (load_path) {
    case util::vram_load_path_t::host_copy_k: return usearch_load_path_host_copy_k;
    case util::vram_load_path_t::cufile_k: return usearch_load_path_cufile_k;
    default: return usearch_load_path_none_k;
    }
}

/** Reports a handler hears when the caller leaves @c usearch_progress_t::steps zero, a tenth of the
 *  call apart. */
inline constexpr std::size_t default_progress_steps_k = 10;

/** Whether a call holds an executor: taken by exchange, given back by a store. */
enum class call_claim_t : util::u32_t {
    free_k = 0,
    held_k = 1,
};

/** The verbs over the words a call's waiters watch - its outcome's status, its executor's claim
 *  and the named-call counts of its handles - lowered onto one CPU class's reference and waiter.
 *  Most classes' waiters watch the address, so their stores notify no one; WebAssembly's waiter
 *  sleeps in @c memory.atomic.wait, so its reference notifies after every releasing store. */
struct outcome_verbs_t {
    void (*publish)(usearch_outcome_t*, usearch_status_t, std::memory_order) noexcept;
    usearch_status_t (*load)(usearch_outcome_t const*) noexcept;

    /** Loops on the class waiter while the status reads deferred. */
    usearch_status_t (*wait)(usearch_outcome_t const*) noexcept;

    /** Exchanges the claim to held with an acquire, answering what it read. */
    call_claim_t (*take_claim)(call_claim_t*) noexcept;

    /** Stores the claim free with a release. */
    void (*release_claim)(call_claim_t*) noexcept;

    /** Loops on the class waiter while the claim reads held. */
    void (*wait_claim)(call_claim_t const*) noexcept;

    /** Counts one more call naming a handle; the claim's acquire orders it. */
    void (*raise_named)(util::u32_t*) noexcept;

    /** Counts one call naming a handle off, with a release. */
    void (*lower_named)(util::u32_t*) noexcept;

    /** Loops on the class waiter until the count reads zero. */
    void (*wait_named)(util::u32_t const*) noexcept;
};

/** The row of the newest class this machine admits, picked once by the CPU ladder walk. */
inline outcome_verbs_t const& host_outcome_verbs() noexcept;

/** Marks @p outcome as running; no waiter watches for this store, so it is relaxed. */
inline void propagate_pending(usearch_outcome_t* outcome) noexcept {
    outcome->message = nullptr;
    host_outcome_verbs().publish(outcome, usearch_status_deferred_k, std::memory_order_relaxed);
}

/** The one final write to @p outcome: the message, then the status every waiter acquires. A @p rule
 *  names the rule of the C contract the call broke; without one, the status names itself. */
inline bool propagate_error(usearch_status_t status, usearch_outcome_t* outcome, char const* rule = nullptr) noexcept {
    bool const succeeded = status == usearch_status_success_k;
    outcome->message = succeeded ? nullptr : rule ? rule : usearch_status_name(status);
    host_outcome_verbs().publish(outcome, status, std::memory_order_release);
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

inline predicate_t predicate_of(usearch_predicate_t predicate) noexcept {
    if (!predicate.callback) return no_predicate_t {};
    if (predicate.cost == usearch_predicate_cost_expensive_k) return expensive_predicate_t {predicate};
    return cheap_predicate_t {predicate};
}

/** Spells @c value_lookup_t into the name of an attend kernel instantiated over it. */
inline void append_itanium_argument(util::vram_kernel_symbol_t& symbol, util::itanium_type<value_lookup_t>) noexcept {
    symbol.append_name("value_lookup_t");
}

/** The allocator every per-call buffer of one executor thread comes from: its arena, rewound per
 *  verb. */
using thread_allocator_t = util::arena_allocator<util::byte_t, util::forkunion_allocator_t>;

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
                                     usearch_traversal_t traversal = usearch_traversal_walk_k) noexcept {
    return traversal != usearch_traversal_scan_k &&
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
    static_assert(static_cast<usearch_refine_verdict_t>(util::refine_verdict_t::none_k) == usearch_refine_none_k);
    static_assert(static_cast<usearch_refine_verdict_t>(util::refine_verdict_t::improved_k) ==
                  usearch_refine_improved_k);
    static_assert(static_cast<usearch_refine_verdict_t>(util::refine_verdict_t::converged_k) ==
                  usearch_refine_converged_k);
    static_assert(static_cast<usearch_refine_verdict_t>(util::refine_verdict_t::stalled_k) == usearch_refine_stalled_k);
    static_assert(static_cast<usearch_refine_verdict_t>(util::refine_verdict_t::stopped_k) == usearch_refine_stopped_k);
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

/** The wait instruction one CPU class pairs: x86 spins PAUSE, the WAITPKG Xeons and the monitored
 *  Arm & RISC-V classes arm TPAUSE, WFE & WRS, WebAssembly threads sleep in @c memory.atomic.wait,
 *  everything else yields - as does any class whose @c FORKUNION_TARGET_<BIT> is off in the probe
 *  list. WFE sleeps on uncapped waits and yields on capped ones, so it needs no bit to confirm; the
 *  timed WFET only a monoversioned build reaches, where a preset vouches for it. */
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
#if FORKUNION_TARGET_ARM64_YIELD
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
#if FORKUNION_TARGET_ARM64_WFE
template <>
struct waiter_for_cpu_class<cpu_class_t::aws_g5_k> {
    using type = fu::arm64_wfe_t;
};
template <>
struct waiter_for_cpu_class<cpu_class_t::nvidia_vera_k> {
    using type = fu::arm64_wfe_t;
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

/** The allow-mask a pool spawns under @p ceiling: every thread and memory facility, and only the
 *  instruction bits the ceiling holds. */
constexpr fu_capabilities_t forkunion_allowed_of(cpu_ceiling_t ceiling) noexcept {
    return static_cast<fu_capabilities_t>((fu_capabilities_all_k & ~fu_capability_any_instruction_k) | ceiling.sync |
                                          baseline_hints_k);
}

/** The ceiling of a handle capped at @p ceiling_class, the one caller of NumKong's, StringZilla's
 *  and ForkUnion's detection and of the AMX grant, whose refusal clears the AMX bits. A class this
 *  machine lacks narrows the ceiling to the masks both share rather than refusing. Answers
 *  @c invalid_argument_k for a value no class takes, and @c unsupported_k when no compiled class
 *  fits the ceiling, as on a monoversioned build under an older CPU or a lower ceiling. */
inline util::expected<cpu_ceiling_t> pick_cpu_ceiling(usearch_cpu_class_t ceiling_class) noexcept {
    if (ceiling_class != usearch_cpu_class_unknown_k && !listed(cpu_classes_k, ceiling_class))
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

/** One class's outcome row: its reference over the status, the claim and the named-call counts,
 *  its waiter between their loads. */
template <cpu_class_t cpu_class_>
outcome_verbs_t outcome_verbs_of() noexcept {
    using status_ref_t = typename atomic_ref_for_cpu_class<cpu_class_>::template type<usearch_status_t>;
    using status_reader_t = typename atomic_ref_for_cpu_class<cpu_class_>::template type<usearch_status_t const>;
    using claim_ref_t = typename atomic_ref_for_cpu_class<cpu_class_>::template type<call_claim_t>;
    using claim_reader_t = typename atomic_ref_for_cpu_class<cpu_class_>::template type<call_claim_t const>;
    using count_ref_t = typename atomic_ref_for_cpu_class<cpu_class_>::template type<util::u32_t>;
    using count_reader_t = typename atomic_ref_for_cpu_class<cpu_class_>::template type<util::u32_t const>;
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
            return claim_ref_t(*claim).exchange(call_claim_t::held_k, std::memory_order_acquire);
        },
        [](call_claim_t* claim) noexcept {
            claim_ref_t(*claim).store(call_claim_t::free_k, std::memory_order_release);
        },
        [](call_claim_t const* claim) noexcept {
            claim_reader_t const held {*claim};
            for (call_claim_t observed; (observed = held.load(std::memory_order_acquire)) == call_claim_t::held_k;)
                wait_t {}(claim, observed, 0u, fu::wait_capped_t {});
        },
        [](util::u32_t* count) noexcept { count_ref_t(*count).store_add(1, std::memory_order_relaxed); },
        [](util::u32_t* count) noexcept { count_ref_t(*count).store_sub(1, std::memory_order_release); },
        [](util::u32_t const* count) noexcept {
            count_reader_t const named {*count};
            for (util::u32_t observed; (observed = named.load(std::memory_order_acquire)) != 0;)
                wait_t {}(count, observed, 0u, fu::wait_capped_t {});
        },
    };
}

inline outcome_verbs_t const& host_outcome_verbs() noexcept {
    static outcome_verbs_t const picked = []<cpu_class_t... classes_>(cpu_ladder<classes_...>) noexcept {
        cpu_ceiling_t const ceiling = pick_cpu_ceiling(usearch_cpu_class_unknown_k).value;
        outcome_verbs_t row = outcome_verbs_of<cpu_ladder_floor_k>();
        bool found = false;
        auto rung = [&]<cpu_class_t class_>() noexcept {
            if constexpr (cpu_class_compiled(class_))
                if (!found && cpu_rung_fits(class_, ceiling)) row = outcome_verbs_of<class_>(), found = true;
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

/** The executor over every engine this build admits, each thread's transport picked at spawn. */
using nvme_executor_t = util::nvme_executor<default_io_queue_t, fu::pool_t>;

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

using util::kernel_tables;

#pragma region Shared VRAM

/** The GPU side of the process, built at its first VRAM call: every vendor's driver, every device
 *  they report, NVIDIA first, then AMD, then Apple, a device's position here being its ordinal in
 *  the C interface, the classes whose bundles loaded on each, and every vendor's kernels, loaded
 *  once per device and shared by every executor there. A device no class runs on is listed too and
 *  refuses all work. */
struct gpu_runtime_t {
    util::gpu_drivers_t drivers;
    util::gpu_device_t devices[3 * util::gpu_devices_capacity_k];
    gpu_class_mask_t loaded[3 * util::gpu_devices_capacity_k] = {};
    kernel_tables<util::cuda_module_t> cuda_kernels;
    kernel_tables<util::hip_module_t> hip_kernels;
    kernel_tables<util::metal_module_t> metal_kernels;
    std::size_t devices_count = 0;

    gpu_runtime_t() noexcept;
};

/** The one runtime every VRAM call passes its drivers down from. */
inline gpu_runtime_t& gpu_runtime() noexcept {
    static gpu_runtime_t runtime;
    return runtime;
}

/** Every vendor's driver, loaded at the first VRAM call. */
inline util::gpu_drivers_t& gpu_drivers() noexcept { return gpu_runtime().drivers; }

/** Every GPU the drivers report, as the ABI numbers them. */
inline std::span<util::gpu_device_t const> gpu_devices() noexcept {
    gpu_runtime_t const& runtime = gpu_runtime();
    return {runtime.devices, runtime.devices_count};
}

/** The classes whose bundles load on each device @ref gpu_devices lists, asked once at listing. */
inline std::span<gpu_class_mask_t const> gpu_classes_loaded() noexcept {
    gpu_runtime_t const& runtime = gpu_runtime();
    return {runtime.loaded, runtime.devices_count};
}

#pragma endregion Shared VRAM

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
                             util::gpu_drivers_t const& drivers) noexcept {
    if (gpu_vendor_of(gpu_class) != device.vendor || !gpu_class_compiled(gpu_class)) return false;
    int const ordinal = static_cast<int>(device.vendor_ordinal);
    switch (device.vendor) {
    case util::gpu_vendor_t::nvidia_k:
        return succeeded(util::cuda_module_t::load(drivers.cuda, ordinal, gpu_class_probe_of(gpu_class)).status);
    case util::gpu_vendor_t::amd_k:
        return succeeded(util::hip_module_t::load(drivers.hip, ordinal, gpu_class_probe_of(gpu_class)).status);
    case util::gpu_vendor_t::apple_k: return device.architecture_major >= apple_family_of(gpu_class);
    default: return false;
    }
}

/** Lists every device the drivers reach, but a vendor whose optional entries USearch's storage
 *  needs are missing, and keeps the classes whose bundles each one's loader takes. */
inline gpu_runtime_t::gpu_runtime_t() noexcept {
    util::gpu_device_t listed[3 * util::gpu_devices_capacity_k];
    std::size_t const listed_count = util::list_gpu_devices(drivers, listed);
    for (std::size_t position = 0; position != listed_count; ++position) {
        util::gpu_device_t const& device = listed[position];
        if ((device.vendor == util::gpu_vendor_t::nvidia_k && !drivers.extensions.cuda) ||
            (device.vendor == util::gpu_vendor_t::amd_k && !drivers.extensions.hip))
            continue;
        for (usearch_gpu_class_t const gpu_class : gpu_classes_k)
            if (gpu_class_serves(static_cast<gpu_class_t>(gpu_class), device, drivers))
                loaded[devices_count] |= gpu_class_bit(static_cast<gpu_class_t>(gpu_class));
        devices[devices_count++] = device;
    }
}

/** Resolves the devices @p vram names against this process's listing, under
 *  @p gpu_class_ceiling. */
inline util::expected<gpu_placement_t> resolve_placement(usearch_vram_options_t const& vram,
                                                         usearch_gpu_class_t gpu_class_ceiling) noexcept {
    return resolve_placement(gpu_devices(), gpu_classes_loaded(), vram, gpu_class_ceiling);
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
    util::gpu_drivers_t const& drivers = gpu_drivers();
    if (int const nvidia = util::cuda_device_of(drivers.cuda, source.data()); nvidia >= 0)
        return util::cuda_set_device(drivers.cuda, nvidia) == util::cuda_success_k &&
                       util::cuda_copy(drivers.cuda, destination.data(), source.data(), source.size()) ==
                           util::cuda_success_k
                   ? util::status_code_t::success_k
                   : util::status_code_t::device_k;
    if (int const amd = util::hip_device_of(drivers.hip, source.data()); amd >= 0)
        return util::hip_set_device(drivers.hip, amd) == util::hip_success_k &&
                       drivers.hip.copy(destination.data(), source.data(), source.size(),
                                        util::hip_copy_device_to_host_k) == util::hip_success_k
                   ? util::status_code_t::success_k
                   : util::status_code_t::device_k;
    return util::status_code_t::device_k;
}

/** Devices @p vram names, one when it names none. */
inline std::size_t named_count(usearch_vram_options_t const& vram) noexcept {
    return vram.devices && vram.devices_count ? vram.devices_count : 1;
}

/** The USearch device ordinal shard @p shard of @p vram sits on: the named devices taken
 *  round-robin, device zero when it names none. */
inline std::size_t named_ordinal(usearch_vram_options_t const& vram, std::size_t shard) noexcept {
    return vram.devices && vram.devices_count ? static_cast<std::size_t>(vram.devices[shard % vram.devices_count]) : 0;
}

/** Writes into @p into the listing positions an executor naming no devices drives: the first
 *  device with a class under @p ceiling, then each later device of its vendor while every device
 *  taken still shares a class under the ceiling, so the executor spans no devices lacking one. */
inline util::status_t every_known_gpu(usearch_gpu_class_t ceiling, util::growing_buffer<std::int32_t>& into) noexcept {
    std::span<util::gpu_device_t const> const listed = gpu_devices();
    std::span<gpu_class_mask_t const> const loaded = gpu_classes_loaded();
    if (failed(into.reserve_exactly(listed.size()))) return util::status_code_t::out_of_memory_k;
    std::size_t first = 0;
    while (first != listed.size() &&
           pick_gpu_class(listed[first].vendor, loaded[first], ceiling) == gpu_class_t::unknown_k)
        ++first;
    gpu_class_mask_t shared = first != listed.size() ? loaded[first] : 0;
    for (std::size_t position = first; position != listed.size(); ++position)
        if (listed[position].vendor == listed[first].vendor &&
            pick_gpu_class(listed[first].vendor, shared & loaded[position], ceiling) != gpu_class_t::unknown_k)
            shared &= loaded[position], into.push_back_reserved(static_cast<std::int32_t>(position));
    return util::status_code_t::success_k;
}

// The device listing crosses the ABI by casts, so the C vendors and classes mirror the engine's.
static_assert(std::to_underlying(util::gpu_vendor_t::apple_k) == usearch_gpu_vendor_apple_k);
static_assert(std::to_underlying(gpu_class_t::apple_metal10_k) == usearch_gpu_class_apple_metal10_k);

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
    usearch_dense_multiply_t, usearch_dense_attend_t, usearch_dense_maxsim_t>;

/** The counts of the handles a call names - its index or target, cursor, plan, and arena - each
 *  raised at its entry and lowered at its end; null where it names none. */
using named_calls_t = std::array<util::u32_t*, 5>;

/** Raises the count of every handle @p arguments name and answers where they are, so @c end_call
 *  lowers the same ones; an output slot for a handle the call creates names nothing yet. */
template <typename arguments_type_>
inline named_calls_t raise_named_calls(arguments_type_ const& arguments) noexcept {
    named_calls_t named {};
    util::u32_t** next = named.data();
    auto const name = [&](auto* handle) noexcept {
        if (!handle) return;
        host_outcome_verbs().raise_named(&handle->named_calls);
        *next++ = &handle->named_calls;
    };
    if constexpr (requires { arguments.index->named_calls; }) name(arguments.index);
    if constexpr (requires { arguments.target->named_calls; }) name(arguments.target);
    if constexpr (requires { arguments.cursor->named_calls; }) name(arguments.cursor);
    // A finish frees its plan mid-call, so only a verb continuing a live one names it.
    if constexpr (requires { (*arguments.plan)->held.named_calls; })
        if (arguments.plan && *arguments.plan) name(&(*arguments.plan)->held);
    if constexpr (requires { arguments.arena->named_calls; }) name(arguments.arena);
    return named;
}

/** Lowers the counts @ref raise_named_calls raised. */
inline void lower_named_calls(named_calls_t const& named_calls) noexcept {
    for (util::u32_t* const named : named_calls)
        if (named) host_outcome_verbs().lower_named(named);
}

/** The one call that holds a USearch executor, from its claim to its end. */
struct holding_call_t {

    /** Free, or held by the call from its claim to its end. */
    call_claim_t claim = call_claim_t::free_k;

    /** The holding call's arguments; the entry runs the body when it meets this address again. */
    void const* arguments = nullptr;

    /** A delegated call's copy, which pool thread 0 runs, since the caller's structure may go out
     *  of scope. */
    deferred_arguments_t delegated_arguments;

    /** The caller's outcome, published last. */
    usearch_outcome_t* outcome = nullptr;

    /** The status the body recorded, which @c end_call publishes. */
    usearch_outcome_t recorded {usearch_status_internal_k, "The call finished without reporting a status"};

    /** The counts the entry raised, which @c end_call lowers. */
    named_calls_t named_calls {};

    /** The thread running the body: an eager call's caller, or a delegated one's pool thread 0. */
    std::thread::id body_thread;
};

/** The state behind @c usearch_executor_t: the call holding it and one residency's executor; the
 *  variant is the kind tag, so no second word can disagree. */
struct usearch_executor_handle_t {

    /** The one call that holds the executor, from its claim to its end. */
    holding_call_t holding_call;

    /** Arenas made with the executor and not yet freed, which refuse its free; set through the
     *  standard reference, as any thread may make or free one. */
    util::u32_t arenas = 0;

    std::variant<util::ram_executor<fu::pool_t>, nvme_executor_t, util::gpu_executor_t> residency;
};

/** Discovers the topology and spawns @p threads over it into @p handle under @p ceiling, near the
 *  one memory domain @p ram names on a machine of several, each thread's scratch holding at most
 *  @p scratch_limit bytes, answering @p handle, or null once the outcome records why not; one
 *  thread is the caller. */
inline usearch_executor_t spawn_ram_executor(usearch_executor_handle_t& handle, std::size_t threads,
                                             cpu_ceiling_t ceiling, usearch_ram_options_t const& ram,
                                             std::size_t scratch_limit, usearch_outcome_t* outcome) noexcept {
    fu::topology_t topology;
    if (fu::failed(topology.harvest()))
        return propagate_error(usearch_status_device_k, outcome, "Topology discovery failed"), nullptr;
    // A pool spawns near one memory domain or across all of them, so several named ones take all.
    bool const near_one = ram.memory_domains && ram.memory_domains_count == 1 && topology.memory_domains_count() > 1;
    auto [spawned, status] = near_one
                                 ? spawn_near(topology.get(), static_cast<fu_memory_domain_id_t>(ram.memory_domains[0]),
                                              threads, forkunion_allowed_of(ceiling), scratch_limit)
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

/** The threads an NVMe executor spawns when its caller names none: ForkUnion's default for a
 *  caller-exclusive pool, capped by @p queues, the fewest hardware queues of its media, so no two
 *  threads share a queue; zero, ForkUnion's own default, when the cores are unknown. */
inline std::size_t nvme_default_threads(fu_topology_t topology, std::size_t queues) noexcept {
    auto const [cores, cores_status] = default_threads(topology);
    if (util::failed(cores_status)) return 0;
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
    if (config.transport == util::io_transport_t::linux_spdk_k && queues && threads > queues)
        return propagate_error(usearch_status_config_mismatch_k, outcome,
                               "More threads than the SPDK controller granted I/O queue pairs"),
               nullptr;
    fu::topology_t topology;
    if (fu::failed(topology.harvest()))
        return propagate_error(usearch_status_device_k, outcome, "Topology discovery failed"), nullptr;
    if (!threads) threads = nvme_default_threads(topology.get(), queues);
    // A named domain wins; else drives on one allowed domain keep their issuers there.
    fu_memory_domain_id_t const near_domain = ram.memory_domains && ram.memory_domains_count
                                                  ? static_cast<fu_memory_domain_id_t>(ram.memory_domains[0])
                                                  : util::memory_domain_near_drives(topology, shape.memory_domain);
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
    config.transport = util::io_transport_t::blocking_k;
    auto [opened, status] = nvme_executor_t::acquire(std::move(threads), config);
    if (util::failed(status)) return propagate_error(status, outcome);
    call_executor = std::move(opened);
    return true;
}

/** Applies @p visitor to whichever executor @p executor holds, a GPU one included; an empty GPU
 *  alternative answers @c device_k. */
template <typename visitor_type_>
inline util::status_t visit_executor(usearch_executor_handle_t& executor, visitor_type_&& visitor) noexcept {
    auto const visit_gpu = [&]<typename gpu_type_>(gpu_type_& gpu) noexcept {
        if constexpr (std::is_same_v<gpu_type_, std::monostate>) return util::status_t {util::status_code_t::device_k};
        else return util::status_t {visitor(gpu)};
    };
    return std::visit(
        [&]<typename executor_type_>(executor_type_& typed) noexcept {
            if constexpr (std::is_same_v<executor_type_, util::gpu_executor_t>) return std::visit(visit_gpu, typed);
            else return util::status_t {visitor(typed)};
        },
        executor.residency);
}

/** Visits the GPU executor @p executor holds and its stream at @p position, refusing a host
 *  executor and a position past its streams. */
template <typename visitor_type_>
inline util::status_t visit_executor_stream(usearch_executor_handle_t& executor, std::size_t position,
                                            visitor_type_&& visitor) noexcept {
    util::gpu_executor_t* const gpus = std::get_if<util::gpu_executor_t>(&executor.residency);
    if (!gpus) return {util::status_code_t::unsupported_k, "A host executor drives no stream"};
    return std::visit(
        [&]<typename kind_type_>(kind_type_& kind) noexcept -> util::status_t {
            if constexpr (std::is_same_v<kind_type_, std::monostate>) return {util::status_code_t::device_k};
            else if (position >= kind.size())
                return {util::status_code_t::invalid_argument_k, "No stream of the executor holds the position"};
            else return visitor(kind, kind.stream(position));
        },
        *gpus);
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
inline bool accepts_traversal(arena_residency_t residency, usearch_traversal_t traversal, usearch_predicate_t predicate,
                              usearch_outcome_t* outcome) noexcept {
    if (traversal != usearch_traversal_unknown_k && traversal != usearch_traversal_walk_k &&
        traversal != usearch_traversal_scan_k)
        return propagate_error(usearch_status_unknown_kind_k, outcome, "Unknown traversal");
    if (predicate.callback && residency != ram_residency_k)
        return propagate_error(usearch_status_unsupported_k, outcome, "A host predicate cannot narrow a device walk");
    return true;
}

/** What @c usearch_arena_t owns: memory that one call at a time rewinds and refills, as host pages
 *  or on one device, and the call holding it. */
struct usearch_arena_handle_t {
    util::growing_arena<util::forkunion_allocator_t> memory {util::forkunion_allocator_t {util::no_memory_domain_k}};

    /** Device memory on the first stream of the executor the arena was made for, or none. */
    util::gpu_arena_t device_memory;

    /** The executor the arena was made with, which counts it until its free. Device memory rides
     *  the first stream of a VRAM one and serves only its calls; host pages serve any. */
    usearch_executor_t executor = nullptr;

    /** The outcome of the call holding the arena, from its claim until just before its final store;
     *  touched through a reference, since a delegated call finishes on a pool thread. */
    usearch_outcome_t const* holder = nullptr;

    /** Executor calls naming the arena that have not ended, which its free waits out. */
    util::u32_t named_calls = 0;

    /** Exports of the arena's outputs a consumer still holds, opened and closed by the bindings;
     *  while any is open, no call rewinds the arena and its free frees nothing. */
    util::u32_t exports = 0;

    /** Calls that took the arena and found no export open, each advancing it once before it
     *  writes, through the standard reference; @c usearch_arena_generation reads it. */
    util::u64_t generation = 0;

    /** Where the memory lives: host pages, or a device's VRAM. */
    arena_residency_t residency() const noexcept {
        return device_memory ? vram_residency(static_cast<std::size_t>(device_memory.device())) : ram_residency_k;
    }
};

/** How a call stands with an arena it names: refused by another holder, newly taken, or taken
 *  before by itself. */
enum class arena_hold_t { refused_k, taken_k, retaken_k };

/** Holds @p arena for the call whose outcome is @p call ; a null arena holds nothing, left for the
 *  verb to refuse, and has no generation to advance. */
inline arena_hold_t hold_arena(usearch_arena_t arena, usearch_outcome_t const* call) noexcept {
    if (!arena) return arena_hold_t::retaken_k;
    usearch_outcome_t const* holder = nullptr;
    if (fu::standard_atomic_ref<usearch_outcome_t const*> {arena->holder}.compare_exchange_strong(
            holder, call, std::memory_order_seq_cst, std::memory_order_acquire))
        return arena_hold_t::taken_k;
    return holder == call ? arena_hold_t::retaken_k : arena_hold_t::refused_k;
}

/** Whether a consumer still holds an export of @p arena 's outputs; a null arena has none. A call
 *  reads it after taking the arena, and an export after counting itself, so of a call and an export
 *  racing for one arena, at least one sees the other and backs out. */
inline bool exported(usearch_arena_t arena) noexcept {
    return arena && fu::standard_atomic_ref<util::u32_t>(arena->exports).load(std::memory_order_seq_cst) != 0;
}

/** Lets go of @p arena when the call whose outcome is @p call holds it. */
inline void release_arena(usearch_arena_t arena, usearch_outcome_t const* call) noexcept {
    if (arena)
        fu::standard_atomic_ref<usearch_outcome_t const*>(arena->holder)
            .compare_exchange_strong(call, nullptr, std::memory_order_release, std::memory_order_relaxed);
}

/** Where @p arena 's outputs live: host pages, readable and on no device, or one device's memory,
 *  which host code may read only on Apple's shared memory; the arena keeps its vendor's own
 *  ordinal, and @c usearch_gpu_devices maps it back to a position. */
inline usearch_arena_description_t arena_description(usearch_arena_handle_t const& arena) noexcept {
    usearch_arena_description_t described {usearch_residency_ram_k, -1, usearch_gpu_vendor_unknown_k, -1,
                                           usearch_host_access_readable_k};
    std::visit(
        [&]<typename arena_type_>(arena_type_ const& placed) noexcept {
            if constexpr (!std::is_same_v<arena_type_, std::monostate>) {
                constexpr util::gpu_vendor_t vendor = std::is_same_v<arena_type_, util::cuda_device_arena_t>
                                                          ? util::gpu_vendor_t::nvidia_k
                                                      : std::is_same_v<arena_type_, util::hip_device_arena_t>
                                                          ? util::gpu_vendor_t::amd_k
                                                          : util::gpu_vendor_t::apple_k;
                int const vendor_ordinal = placed.device();
                described.residency = usearch_residency_vram_k;
                described.vendor = static_cast<usearch_gpu_vendor_t>(vendor);
                described.vendor_ordinal = static_cast<std::int32_t>(vendor_ordinal);
                if (vendor != util::gpu_vendor_t::apple_k) described.host_access = usearch_host_access_refused_k;
                std::span<util::gpu_device_t const> const listed = gpu_devices();
                for (std::size_t ordinal = 0; ordinal != listed.size(); ++ordinal)
                    if (listed[ordinal].vendor == vendor &&
                        static_cast<int>(listed[ordinal].vendor_ordinal) == vendor_ordinal)
                        described.device = static_cast<std::int32_t>(ordinal);
            }
        },
        arena.device_memory.arena);
    return described;
}

/** Whether @p address lies in memory @p arena handed out, which its next rewind reuses or frees. */
inline bool arena_contains(usearch_arena_handle_t const& arena, void const* address) noexcept {
    return arena.device_memory ? arena.device_memory.contains(address) : arena.memory.contains(address);
}

/** The Arrow device an arena's outputs sit on, and the vendor's ordinal of it. */
struct arrow_device_t {
    ArrowDeviceType type = ARROW_DEVICE_CPU;
    std::int64_t ordinal = -1;
};

inline arrow_device_t arrow_device_of(usearch_arena_handle_t const& arena) noexcept {
    return std::visit(
        []<typename arena_type_>(arena_type_ const& device) noexcept -> arrow_device_t {
            if constexpr (std::is_same_v<arena_type_, std::monostate>) return {};
            else if constexpr (std::is_same_v<arena_type_, util::cuda_device_arena_t>)
                return {ARROW_DEVICE_CUDA, device.device()};
            else if constexpr (std::is_same_v<arena_type_, util::hip_device_arena_t>)
                return {ARROW_DEVICE_ROCM, device.device()};
            else return {ARROW_DEVICE_METAL, device.device()};
        },
        arena.device_memory.arena);
}

/** Where @ref claim_arena wants @p arena for a verb filling host pages over an index at
 *  @p residency : a host arena keeps them, and any other must sit on that device to take them over
 *  by @ref publish. */
inline arena_residency_t staging_residency(usearch_arena_t arena, arena_residency_t residency) noexcept {
    return arena && arena->residency() == ram_residency_k ? ram_residency_k : residency;
}

/** Holds @p arena for the call whose outcome is @p call and rewinds it, freeing the previous call's
 *  outputs, so an input of @p inputs still inside it is refused, as is an arena elsewhere than
 *  @p residency or device memory another @p executor made. The call's @c call_outcome_t lets go of
 *  it before the final store. */
inline usearch_arena_handle_t* claim_arena(usearch_arena_t arena, usearch_outcome_t const* call,
                                           usearch_executor_t executor, arena_residency_t residency,
                                           std::initializer_list<void const*> inputs,
                                           usearch_outcome_t* outcome) noexcept {
    if (!arena)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The arena must not be null"), nullptr;
    if (arena->residency() != residency)
        return propagate_error(usearch_status_device_k, outcome, "The arena lives where the call does not compute"),
               nullptr;
    if (arena->device_memory && arena->executor != executor)
        return propagate_error(usearch_status_device_k, outcome,
                               "A device arena serves calls on the executor that made it"),
               nullptr;
    // A call on an executor took the arena at its entry, which checked the exports and advanced it
    arena_hold_t const hold = hold_arena(arena, call);
    if (hold == arena_hold_t::refused_k)
        return propagate_error(usearch_status_contended_k, outcome, "The arena serves another call"), nullptr;
    if (hold == arena_hold_t::taken_k) {
        if (exported(arena))
            return release_arena(arena, call),
                   propagate_error(usearch_status_contended_k, outcome, "An export of the arena's outputs is open"),
                   nullptr;
        // Relaxed, as the arena hold's release and the export handshake order it for readers
        fu::standard_atomic_ref<util::u64_t> {arena->generation}.fetch_add(1, std::memory_order_relaxed);
    }
    for (void const* input : inputs)
        if (input && arena_contains(*arena, input))
            return propagate_error(usearch_status_invalid_argument_k, outcome,
                                   "An input lies inside the arena it rewinds"),
                   nullptr;
    arena->device_memory.clear();
    arena->memory.clear();
    return arena;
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

/** Where the @p count values @ref carve put at @p output reach the caller: in place on host pages,
 *  or one upload to the arena's device queued on its executor's first stream, which the call
 *  awaits once through @ref drained, the host pages it reads living until then. */
template <typename value_type_>
inline util::expected<value_type_*> publish(usearch_arena_handle_t& arena, value_type_* output,
                                            std::size_t count) noexcept {
    if (!arena.device_memory || !output || !count) return {output, util::status_code_t::success_k};
    using uploaded_t = std::remove_const_t<value_type_>;
    uploaded_t* const uploaded = carve<uploaded_t>(arena.device_memory, count);
    if (!uploaded) return {nullptr, util::status_code_t::out_of_memory_k};
    return {uploaded, arena.device_memory.upload(uploaded, output, count * sizeof(value_type_))};
}

/** The first failure of the steps of one call, or success. */
inline util::status_t first_failure(std::initializer_list<util::status_t> statuses) noexcept {
    for (util::status_t const status : statuses)
        if (util::failed(status)) return status;
    return util::status_code_t::success_k;
}

/** Keeps the first failure of @p status, awaiting @p arena 's uploads either way. */
inline util::status_t drained(usearch_arena_handle_t& arena, util::status_t status) noexcept {
    util::status_t const waited = arena.device_memory.wait();
    return util::failed(status) ? status : waited;
}

/** The arena @p arguments name for their outputs, or null for a verb that names none. */
template <typename arguments_type_>
inline usearch_arena_t arena_of(arguments_type_ const& arguments) noexcept {
    if constexpr (requires(usearch_arena_t named) { named = arguments.arena; }) return arguments.arena;
    else return nullptr;
}

/** The executor whose holding call @p arguments are, so the body records for @c end_call; null
 *  for a call without an executor or one that never claimed it. */
template <typename arguments_type_>
inline usearch_executor_t holding_executor_of(arguments_type_ const& arguments) noexcept {
    if constexpr (requires(usearch_executor_t named) { named = arguments.executor; }) {
        usearch_executor_t const executor = arguments.executor;
        if (!executor) return nullptr;
        void const* const holding =
            fu::standard_atomic_ref<void const*>(executor->holding_call.arguments).load(std::memory_order_relaxed);
        return holding == &arguments ? executor : nullptr;
    }
    else return nullptr;
}

/**
 *  @brief A verb's outcome while it runs: every step records into a private one, and the end lets
 *      go of the arena, then publishes the record itself, or leaves it to @c end_call.
 *
 *  Declared first in a verb, it unwinds last, so a waiter that sees the final status may reuse the
 *  arena at once. A path that forgot to report finishes @c usearch_status_internal_k rather than
 *  hanging its waiters.
 */
class call_outcome_t {
  public:
    template <typename arguments_type_>
    explicit call_outcome_t(arguments_type_ const& arguments) noexcept
        : published_(arguments.outcome), holding_(holding_executor_of(arguments)), arena_(arena_of(arguments)) {
        if (holding_) return;
        named_calls_ = raise_named_calls(arguments);
        propagate_pending(published_);
    }
    ~call_outcome_t() noexcept {
        release_arena(arena_, published_);
        if (holding_) {
            holding_->holding_call.recorded = recorded_;
            return;
        }
        lower_named_calls(named_calls_);
        propagate_error(recorded_.status, published_, recorded_.message);
    }
    call_outcome_t(call_outcome_t const&) = delete;
    call_outcome_t& operator=(call_outcome_t const&) = delete;

    /** The private record every step reports into. */
    operator usearch_outcome_t*() noexcept { return &recorded_; }

  private:
    usearch_outcome_t* published_;

    /** The executor the call holds, whose @c end_call publishes the record, or null. */
    usearch_executor_t holding_;
    usearch_arena_t arena_;
    named_calls_t named_calls_ {};
    usearch_outcome_t recorded_ {usearch_status_internal_k, "The call finished without reporting a status"};
};

/** Whether the C hints @p given of @p count queries refuse to parse, once @p outcome records why;
 *  @c NULL hints parse as none. */
inline bool rejects_hints(usearch_matches_view_t const* given, std::size_t count, usearch_outcome_t* outcome) noexcept {
    if (!given || !count) return false;
    if (!given->counts || (given->columns && !given->keys))
        return !propagate_error(usearch_status_invalid_argument_k, outcome, "The hints must name keys and counts");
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
inline util::expected<matches_outputs_t> carve_matches(memory_type_& memory, std::size_t count,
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

/** The @p count queries @ref carve_matches put in @p outputs as the caller reads them, where
 *  @p arena hands outputs out, once its uploads drained. */
inline util::expected<usearch_matches_view_t> publish_matches(usearch_arena_handle_t& arena,
                                                              matches_outputs_t const& outputs,
                                                              std::size_t count) noexcept {
    std::size_t const entries = count * outputs.wanted;
    auto const [counts, counts_status] = publish(arena, outputs.counts, count);
    auto const [keys, keys_status] = publish(arena, outputs.keys, entries);
    auto const [scores, scores_status] = publish(arena, outputs.scores, entries);
    util::status_t const published = drained(arena, first_failure({counts_status, keys_status, scores_status}));
    return {{keys, scores, counts, outputs.wanted}, published};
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

/** Resets every output of a sample's @p arguments, so a refused call leaves nothing behind. */
template <typename arguments_type_>
inline void reset_sample(arguments_type_ const& arguments) noexcept {
    *arguments.keys = {};
    *arguments.entry_ordinals = nullptr;
    *arguments.parents = {};
    *arguments.coordinates = {};
    *arguments.written = 0;
    if (arguments.stats) *arguments.stats = {};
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
    if (arguments.shown_count &&
        (!coordinates.data || coordinates.columns != 3 || coordinates.scalar != usearch_scalar_f32_k ||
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
    *arguments.coordinates = {staging.coordinates, 3 * sizeof(util::f32_t), 3, usearch_scalar_f32_k};
    *arguments.written = written;
}

/** Writes the @p required bytes of a checkpoint into @p arena through @p save, as
 *  <tt>save(bytes_span_t) → status_t</tt>, and points @p monolith at its published copy. */
template <typename save_type_>
inline void save_into_arena(usearch_arena_handle_t& arena, util::expected<std::size_t> required, save_type_&& save,
                            usearch_bytes_view_t& monolith, usearch_outcome_t* outcome) noexcept {
    if (util::failed(required.status)) return propagate_error(required.status, outcome), void();
    std::byte* const checkpoint = carve<std::byte>(arena.memory, required.value);
    if (!checkpoint)
        return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to grow the arena"), void();
    if (util::status_t const saved = save(util::bytes_span_t {checkpoint, required.value}); util::failed(saved))
        return propagate_error(saved, outcome), void();
    // A device checkpoint is written on the host, then uploaded to the arena's device.
    auto const [published, publish_status] = publish(arena, checkpoint, required.value);
    if (util::status_t const uploaded = drained(arena, publish_status); util::failed(uploaded))
        return propagate_error(uploaded, outcome), void();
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

#pragma endregion Calls

#pragma region Holding Calls

/** The host threads behind @p executor, or null for a VRAM one, which has none. */
inline util::ram_executor<fu::pool_t>* threads_of(usearch_executor_handle_t& executor) noexcept {
    if (util::ram_executor<fu::pool_t>* const threads = std::get_if<util::ram_executor<fu::pool_t>>(
            &executor.residency))
        return threads;
    if (nvme_executor_t* const nvme = std::get_if<nvme_executor_t>(&executor.residency)) return &nvme->threads();
    return nullptr;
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

/** Whether @p executor hands deferred calls to its thread 0: a caller-exclusive pool does, while an
 *  inclusive one, a single thread, WebAssembly and a VRAM executor run them at submission. */
inline bool delegates(usearch_executor_handle_t& executor) noexcept {
    util::ram_executor<fu::pool_t> const* const threads = threads_of(executor);
    return threads && threads->exclusivity() == fu::caller_exclusive_k;
}

/** Whether the calling thread runs @p executor 's holding call body, as a callback the body calls
 *  on its own thread does. */
inline bool runs_holding_call(usearch_executor_handle_t& executor) noexcept {
    std::thread::id const body_thread =
        fu::standard_atomic_ref<std::thread::id>(executor.holding_call.body_thread).load(std::memory_order_relaxed);
    return body_thread == std::this_thread::get_id();
}

/** Waits out the tail of the last delegated call's slice on thread 0, after its status went out;
 *  only the claim holder may, as exactly one thread joins each split dispatch. */
inline void await_delegated_call(usearch_executor_handle_t& executor) noexcept {
    if (delegates(executor)) threads_of(executor)->unsafe_await();
}

/** Returns once no call naming the handle that owns @p named_calls is left: what every free and
 *  every reshard accepting the handle waits for. */
inline void wait_named_calls(util::u32_t const& named_calls) noexcept { host_outcome_verbs().wait_named(&named_calls); }

/** Ends the call holding @p executor: its handle counts, the executor claim, then its status. A
 *  delegated call ends inside thread 0's slice, so the next call awaits that dispatch first. */
inline void end_call(usearch_executor_handle_t& executor) noexcept {
    holding_call_t& call = executor.holding_call;
    usearch_outcome_t* const outcome = call.outcome;
    usearch_outcome_t const recorded = call.recorded;
    lower_named_calls(call.named_calls);
    fu::standard_atomic_ref<void const*>(call.arguments).store(nullptr, std::memory_order_relaxed);
    fu::standard_atomic_ref<std::thread::id>(call.body_thread).store(std::thread::id {}, std::memory_order_relaxed);
    call.delegated_arguments.template emplace<std::monostate>();
    host_outcome_verbs().release_claim(&call.claim);
    propagate_error(recorded.status, outcome, recorded.message);
}

/** Marks @p arguments as @p call 's body, run on the calling thread. */
inline void hold_body(holding_call_t& call, void const* arguments) noexcept {
    fu::standard_atomic_ref<void const*>(call.arguments).store(arguments, std::memory_order_relaxed);
    fu::standard_atomic_ref<std::thread::id>(call.body_thread)
        .store(std::this_thread::get_id(), std::memory_order_relaxed);
}

/**
 *  @brief Every verb's entry. A call on an executor claims it and runs its body now, or dispatches
 *      a copy to thread 0 when it is deferred on a caller-exclusive pool; either way it answers
 *      true, and @c end_call publishes the status.
 *
 *  The body itself, met again under its own arguments, answers false, so the verb runs it in place.
 *  So does a call with no executor, which is final when it returns, whatever its completion says.
 *  A second call on a held executor finishes @c usearch_status_contended_k, and nothing queues.
 */
template <auto verb_, typename arguments_type_>
inline bool submitted(arguments_type_* arguments) noexcept {
    usearch_executor_t const executor = arguments->executor;
    if (!executor || holding_executor_of(*arguments)) return false;
    if (exported(arena_of(*arguments)))
        return propagate_error(usearch_status_contended_k, arguments->outcome,
                               "An export of the arena's outputs is open"),
               true;
    holding_call_t& call = executor->holding_call;
    if (host_outcome_verbs().take_claim(&call.claim) == call_claim_t::held_k)
        return propagate_error(usearch_status_contended_k, arguments->outcome, "Another call holds the executor"), true;
    usearch_arena_t const arena = arena_of(*arguments);
    arena_hold_t const hold = hold_arena(arena, arguments->outcome);
    // An export opened since the check above sees the hold and backs out, or this load sees it
    bool const export_open = hold == arena_hold_t::taken_k && exported(arena);
    if (hold == arena_hold_t::refused_k || export_open) {
        if (export_open) release_arena(arena, arguments->outcome);
        host_outcome_verbs().release_claim(&call.claim);
        return propagate_error(
                   usearch_status_contended_k, arguments->outcome,
                   export_open ? "An export of the arena's outputs is open" : "The arena serves another call"),
               true;
    }
    // Relaxed, as the arena hold's release and the export handshake order it for readers
    if (hold == arena_hold_t::taken_k)
        fu::standard_atomic_ref<util::u64_t> {arena->generation}.fetch_add(1, std::memory_order_relaxed);
    await_delegated_call(*executor);
    call.outcome = arguments->outcome;
    call.named_calls = raise_named_calls(*arguments);
    // Before the body or the dispatch, never after, so it never overwrites a final status.
    propagate_pending(arguments->outcome);
    if (arguments->completion != usearch_completion_deferred_k || !delegates(*executor)) {
        hold_body(call, arguments);
        verb_(arguments);
        return end_call(*executor), true;
    }
    arguments_type_& copy = call.delegated_arguments.template emplace<arguments_type_>(*arguments);
    fu::standard_atomic_ref<void const*>(call.arguments).store(&copy, std::memory_order_relaxed);
    fu_for_threads_t const delegated_body = [](fu_lambda_context_t context, std::size_t thread, std::size_t) noexcept {
        if (thread) return;
        usearch_executor_handle_t& held = *static_cast<usearch_executor_t>(context);
        arguments_type_* const delegated = std::get_if<arguments_type_>(&held.holding_call.delegated_arguments);
        hold_body(held.holding_call, delegated);
        verb_(delegated);
        end_call(held);
    };
    if (util::failed(threads_of(*executor)->unsafe_for_threads(delegated_body, executor))) {
        // No body runs to let go of the arena the entry took
        release_arena(arena, arguments->outcome);
        call.recorded = {usearch_status_contended_k, "The pool runs another dispatch"}, end_call(*executor);
    }
    return true;
}

/** Takes the claim of @p executor once no call holds it, then joins the slice thread 0 may still be
 *  leaving, so the caller alone joins, parks or frees its pool. */
inline void take_idle_claim(usearch_executor_handle_t& executor) noexcept {
    call_claim_t& claim = executor.holding_call.claim;
    while (host_outcome_verbs().take_claim(&claim) == call_claim_t::held_k) host_outcome_verbs().wait_claim(&claim);
    await_delegated_call(executor);
}

#pragma endregion Holding Calls

#pragma region Plans

/** The C spelling of where an engine's @p plan stands. */
template <typename plan_type_>
usearch_phase_progress_t phase_of(plan_type_ const& plan) noexcept {
    // Every engine phase is valued as its C spelling, so a reorder on either side fails to compile.
    static_assert(static_cast<usearch_phase_t>(util::phase_t::none_k) == usearch_phase_none_k);
    static_assert(static_cast<usearch_phase_t>(util::phase_t::copy_k) == usearch_phase_copy_k);
    static_assert(static_cast<usearch_phase_t>(util::phase_t::build_k) == usearch_phase_build_k);
    static_assert(static_cast<usearch_phase_t>(util::phase_t::partition_k) == usearch_phase_partition_k);
    static_assert(static_cast<usearch_phase_t>(util::phase_t::scatter_k) == usearch_phase_scatter_k);
    static_assert(static_cast<usearch_phase_t>(util::phase_t::health_k) == usearch_phase_health_k);
    static_assert(static_cast<usearch_phase_t>(util::phase_t::heal_k) == usearch_phase_heal_k);
    static_assert(static_cast<usearch_phase_t>(util::phase_t::hubs_k) == usearch_phase_hubs_k);
    static_assert(static_cast<usearch_phase_t>(util::phase_t::gather_k) == usearch_phase_gather_k);
    static_assert(static_cast<usearch_phase_t>(util::phase_t::restitch_k) == usearch_phase_restitch_k);
    static_assert(static_cast<usearch_phase_t>(util::phase_t::reach_k) == usearch_phase_reach_k);
    static_assert(static_cast<usearch_phase_t>(util::phase_t::write_k) == usearch_phase_write_k);
    static_assert(static_cast<usearch_phase_t>(util::phase_t::done_k) == usearch_phase_done_k);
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
 *  The engine plan keeps its handles closed until it is freed, which waits out the executor calls
 *  naming the handle first.
 */
template <plan_operation_t operation_, typename index_handle_type_, typename tables_type_>
struct held_plan {
    tables_type_ tables;

    /** The variant's engine plan, opened by the call that made the handle and freed with it. */
    void* engine_plan = nullptr;

    /** The handle a refine plan was opened on and the executor any plan was opened with, only ever
     *  compared with the ones each call passes; a reshard names no one handle. */
    index_handle_type_ const* opened_on = nullptr;
    usearch_executor_t opened_with = nullptr;

    /** Executor calls naming the plan that have not ended. */
    util::u32_t named_calls = 0;

    held_plan() noexcept = default;
    held_plan(held_plan const&) = delete;
    held_plan& operator=(held_plan const&) = delete;
    ~held_plan() noexcept {
        wait_named_calls(named_calls);
        if (engine_plan)
            std::visit([&](auto const* verbs) noexcept { plan_verbs_of<operation_>(*verbs).free(engine_plan); },
                       tables);
    }
};

/** Whether the call @p arguments describe may take the plan it names: none, a null one with an
 *  executor to outlive it, or a live one opened with the same executor and, for a refine, on the
 *  same index; false once @p outcome records why not. */
template <typename arguments_type_>
bool accepts_plan(arguments_type_ const& arguments, usearch_outcome_t* outcome) noexcept {
    if (!arguments.plan) return true;
    if (!arguments.executor)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "A plan needs an executor that outlives it");
    if (!*arguments.plan) return true;
    if (arguments.executor != (*arguments.plan)->held.opened_with)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The plan was opened with another executor");
    if constexpr (requires { arguments.index; })
        if (arguments.index != (*arguments.plan)->held.opened_on)
            return propagate_error(usearch_status_invalid_argument_k, outcome, "The plan was opened on another index");
    return true;
}

/**
 *  @brief Runs one call of a long verb through the plan slot @p planned, and answers the report
 *      beside how the call ended.
 *
 *  A live plan in the slot continues; otherwise @p open_plan opens one, which a null slot adopts
 *  and a call naming no slot drives as a one-shot plan. A failed @p open_plan answers its status,
 *  leaving the slot null. A plan in a slot stays live whatever the call answers, until its
 *  operation's finish frees it.
 */
template <typename handle_type_, typename executor_type_, typename tables_type_, typename index_handle_type_,
          typename open_plan_type_>
util::expected<util::refine_report_t> drive_planned(handle_type_** planned, plan_verbs<executor_type_> const& verbs,
                                                    tables_type_ tables, index_handle_type_ const* index,
                                                    usearch_executor_t executor_handle, executor_type_& executor,
                                                    progress_ticks_t& ticks, usearch_phase_progress_t* phase,
                                                    open_plan_type_ const& open_plan) noexcept {
    if (planned && *planned) return drive_plan(verbs, (*planned)->held.engine_plan, executor, ticks, phase);
    auto const [opened, open_status] = open_plan();
    if (util::failed(open_status)) return {{}, open_status};
    if (!planned) return drive_plan_once(verbs, opened, executor, ticks, phase);
    handle_type_* const adopted = new (std::nothrow) handle_type_ {};
    if (!adopted)
        return verbs.free(opened), util::expected<util::refine_report_t> {{}, util::status_code_t::out_of_memory_k};
    adopted->held.tables = tables;
    adopted->held.engine_plan = opened;
    adopted->held.opened_on = index;
    adopted->held.opened_with = executor_handle;
    *planned = adopted;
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

/** Clears the outputs of a long verb @p arguments name, before it runs. */
template <typename arguments_type_>
inline void reset_refined(arguments_type_ const& arguments) noexcept {
    if (arguments.stats) *arguments.stats = {};
    if (arguments.report) *arguments.report = {};
    if (arguments.phase) *arguments.phase = {};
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
 *  some targets, none null, and none named twice in one list; false once @p outcome records why
 *  not. A call continuing a live plan passes unread, since the plan holds its own handles. */
template <typename arguments_type_>
bool accepts_reshard_lists(arguments_type_ const& arguments, usearch_outcome_t* outcome) noexcept {
    if (arguments.plan && *arguments.plan) return true;
    if (!arguments.sources_count || !arguments.sources || !arguments.targets_count || !arguments.targets)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "A reshard needs sources and targets");
    for (std::size_t position = 0; position != arguments.sources_count; ++position)
        if (!arguments.sources[position])
            return propagate_error(usearch_status_invalid_argument_k, outcome, "A source must not be null");
    for (std::size_t position = 0; position != arguments.targets_count; ++position)
        if (!arguments.targets[position])
            return propagate_error(usearch_status_invalid_argument_k, outcome, "A target must not be null");
    if (!names_each_once(arguments.sources, arguments.sources_count, "A source is named twice", outcome) ||
        !names_each_once(arguments.targets, arguments.targets_count, "A target is named twice", outcome))
        return false;
    return true;
}

/** Closes the plan @p arguments name and frees it, whatever the call answers, reporting what the
 *  whole plan did; one finish per long verb, each over its own plan handle. */
template <auto verb_, plan_operation_t operation_, typename plan_handle_type_, typename arguments_type_>
void finish_planned(arguments_type_* arguments) noexcept {
    if (submitted<verb_>(arguments)) return;
    call_outcome_t outcome(*arguments);
    if (arguments->report) *arguments->report = {};
    // A plan dying unfinished reopens its handles.
    std::unique_ptr<plan_handle_type_> const plan {arguments->plan};
    if (!plan) return propagate_error(usearch_status_invalid_argument_k, outcome, "The plan must not be null"), void();
    if (arguments->executor != plan->held.opened_with)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The plan was opened with another executor"),
               void();
    if constexpr (requires { arguments->index; })
        if (arguments->index != plan->held.opened_on)
            return propagate_error(usearch_status_invalid_argument_k, outcome, "The plan was opened on another index"),
                   void();
    std::visit(
        [&]<typename verbs_type_>(verbs_type_ const* verbs) noexcept {
            using executor_t = typename verbs_type_::executor_t;
            executor_t* const executor = residency_executor<executor_t>(*arguments->executor);
            if (!executor)
                return propagate_error(usearch_status_device_k, outcome,
                                       "The executor's kind must match the handle's residency"),
                       void();
            auto const [refined, status] = plan_verbs_of<operation_>(*verbs).finish(plan->held.engine_plan, *executor);
            if (util::failed(status)) return propagate_error(status, outcome), void();
            write_refine_report(arguments->report, refined);
            propagate_error(usearch_status_success_k, outcome, nullptr);
        },
        plan->held.tables);
}

#pragma endregion Plans
