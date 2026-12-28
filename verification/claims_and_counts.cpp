/**
 *  @file verification/claims_and_counts.cpp
 *  @author Ash Vardanian
 *  @date December 28, 2026
 *  @brief GenMC client for a claim taken by one exchange and for counts of links kept in one byte.
 *
 *  The claim is the GPU executors' @c claim and the NVMe index's @c begin_rewrite : an exchange of
 *  1 that acquires, and a release store of 0 by the holder alone. The counts are the shallower
 *  in-links of @c dense/ram_index.hpp , @c basic/ram_index.hpp , @c dense/nvme_reshard.hpp and
 *  @c utilities/nvme_walks.hpp , over the bounded calls the headers make.
 *
 *  - One caller at a time holds the claim, sees what the last holder wrote, and no loser's
 *    exchange undoes a release.
 *  - Takers never drop a count below one, every take that answers so lowers it by one, and adders
 *    stop at 255.
 *
 *  @verify pass sc,rc11,imm claimers
 *  @verify pass sc,rc11,imm takers_from_one
 *  @verify pass sc,rc11,imm takers_from_two
 *  @verify pass sc,rc11,imm takers_from_three
 *  @verify pass sc,rc11,imm adders_at_the_ceiling
 *  @verify pass sc,rc11,imm taker_beside_adder
 *  @verify fail rc11,imm claimers_claim_order_relaxed: the next holder's write races the last one's
 *  @verify fail rc11,imm claimers_release_order_relaxed: the next holder's write races the last
 *      one's, though it acquires
 *  @verify fail sc claimers_one_step_false: a load and a store let two callers in at once
 *  @verify fail sc takers_one_step_false: a load and a store let two takers drop the last link
 */
#include <atomic> // `std::memory_order`

#include <genmc.hpp> // `spawn`, `join`, `verify` - the threads and the assertion GenMC intercepts

#include <forkunion/atomics.hpp> // `fu::standard_atomic_ref`, `fu::atomic_fetch_sub_if_at_least`

#include "usearch/utilities/types.hpp" // `u8_t`, `u32_t` - the counts and the executors' word

namespace fu = ashvardanian::forkunion;
namespace us = unum::usearch;
using us::utilities::u8_t, us::utilities::u32_t;

/** The header's choices; each mutant entry changes one. */
struct knobs_t {
    std::memory_order claim_order = std::memory_order_acquire;
    std::memory_order release_order = std::memory_order_release;
    bool one_step = true;
};

constexpr knobs_t header_k {};
constexpr knobs_t claim_order_relaxed_k {.claim_order = std::memory_order_relaxed};
constexpr knobs_t release_order_relaxed_k {.release_order = std::memory_order_relaxed};
constexpr knobs_t split_k {.one_step = false};

u32_t held = 0;

/** Plain, as the scratch behind an executor: two holders at once would race on it. */
u32_t scratch = 0;
u32_t claims_won[3] = {};

template <knobs_t const& knobs_>
void* claim(void* index) noexcept {
    fu::standard_atomic_ref<u32_t> const word {held};
    u32_t observed;
    if constexpr (knobs_.one_step) observed = word.exchange(1, knobs_.claim_order);
    else observed = word.load(knobs_.claim_order), word.store(1, std::memory_order_relaxed);
    if (observed) return nullptr;
    ++scratch, claims_won[*static_cast<u32_t*>(index)] = 1;
    word.store(0, knobs_.release_order);
    return nullptr;
}

template <knobs_t const& knobs_>
int claims_race() noexcept {
    u32_t indices[3] = {0, 1, 2};
    thread_t threads[3];
    for (u32_t thread = 0; thread != 3; ++thread) threads[thread] = spawn(claim<knobs_>, &indices[thread]);
    for (u32_t thread = 0; thread != 3; ++thread) join(threads[thread]);
    verify(held == 0);
    verify(scratch >= 1 && scratch == claims_won[0] + claims_won[1] + claims_won[2]);
    return 0;
}

u8_t links = 0;
u32_t takes[2] = {};

/** @c take_shallower_in_link_if_spare , recording whether it took the link. */
template <knobs_t const& knobs_>
void* take(void* index) noexcept {
    fu::standard_atomic_ref<u8_t> const count {links};
    u8_t observed;
    if constexpr (knobs_.one_step)
        observed = fu::atomic_fetch_sub_if_at_least(count, u8_t {1}, u8_t {1}, std::memory_order_relaxed);
    else {
        observed = count.load(std::memory_order_acquire);
        if (observed > 1) count.store(static_cast<u8_t>(observed - 1), std::memory_order_relaxed);
    }
    takes[*static_cast<u32_t*>(index)] = observed > 1;
    return nullptr;
}

/** @c count_shallower_in_link_ . */
void* add(void*) noexcept {
    fu::atomic_fetch_add_if_at_most(fu::standard_atomic_ref<u8_t>(links), u8_t {1}, u8_t {255},
                                    std::memory_order_relaxed);
    return nullptr;
}

template <knobs_t const& knobs_>
int takes_race(u8_t before, u32_t spare) noexcept {
    links = before;
    u32_t indices[2] = {0, 1};
    thread_t const first = spawn(take<knobs_>, &indices[0]);
    thread_t const second = spawn(take<knobs_>, &indices[1]);
    join(first);
    join(second);
    verify(takes[0] + takes[1] == spare);
    verify(links == before - spare);
    return 0;
}

extern "C" int claimers() { return claims_race<header_k>(); }
extern "C" int claimers_claim_order_relaxed() { return claims_race<claim_order_relaxed_k>(); }
extern "C" int claimers_release_order_relaxed() { return claims_race<release_order_relaxed_k>(); }
extern "C" int claimers_one_step_false() { return claims_race<split_k>(); }
extern "C" int takers_from_one() { return takes_race<header_k>(1, 0); }
extern "C" int takers_from_two() { return takes_race<header_k>(2, 1); }
extern "C" int takers_from_three() { return takes_race<header_k>(3, 2); }
extern "C" int takers_one_step_false() { return takes_race<split_k>(2, 1); }

extern "C" int adders_at_the_ceiling() {
    links = 254;
    thread_t const first = spawn(add);
    thread_t const second = spawn(add);
    join(first);
    join(second);
    verify(links == 255);
    return 0;
}

extern "C" int taker_beside_adder() {
    links = 1;
    u32_t index = 0;
    thread_t const adder = spawn(add);
    thread_t const taker = spawn(take<header_k>, &index);
    join(adder);
    join(taker);
    verify(links == 2 - takes[0]);
    return 0;
}
