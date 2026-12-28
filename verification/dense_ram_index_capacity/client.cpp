/**
 *  @file verification/dense_ram_index_capacity/client.cpp
 *  @author Ash Vardanian
 *  @date September 9, 2026
 *  @brief GenMC client for the dense index's capacity protocol: @c claim_capacity in
 *      @c include/usearch/dense/ram_index.hpp over @c free_entries in @c utilities/types.hpp.
 *
 *  Both are spelled line for line over the ForkUnion reference the index binds, with the chunk
 *  count a plain word, so a second grower is a data race.
 *
 *  - Every claim's rows lie inside the chunks the claimer sees.
 *
 *  @verify pass sc,rc11 claimers
 *  @verify pass sc,rc11,imm releases_beside_growth
 *  @verify fail sc,rc11 claimers_held_elects_false: the crossing alone elects, and a revert lifts
 *      the count across zero during a growth, so two threads write the chunk count
 *  @verify fail rc11,imm claimers_return_order_relaxed: the next grower's read races the last one
 *  @verify fail rc11,imm claimers_take_order_acquire: a claimer pushed into the new chunk has no
 *      edge to it
 */
#include <cstddef> // `std::size_t`
#include <cstdint> // `std::int64_t` - the signed count of free rows

#include <atomic> // `std::memory_order`

#include <genmc.hpp> // `spawn`, `join`, `verify` - the threads and the assertion GenMC intercepts

#include <forkunion/atomics.hpp> // `fu::standard_atomic_ref` - the reference the index binds

#include "usearch/utilities/types.hpp" // `u32_t`, `u64_t`, `claim_held_k` - the take and the word

namespace fu = ashvardanian::forkunion;
namespace us = unum::usearch;
using us::utilities::claim_held_bit_k, us::utilities::claim_held_k;
using us::utilities::u32_t, us::utilities::u64_t;
template <typename value_type_>
using atomic_ref = fu::standard_atomic_ref<value_type_>;

/** The header's choices; each mutant entry changes one. */
struct knobs_t {
    bool held_elects = true;
    std::memory_order return_order = std::memory_order_release;
    std::memory_order take_order = std::memory_order_acq_rel;
};

constexpr knobs_t header_k {};
constexpr knobs_t held_elects_false_k {.held_elects = false};
constexpr knobs_t return_order_relaxed_k {.return_order = std::memory_order_relaxed};
constexpr knobs_t take_order_acquire_k {.take_order = std::memory_order_acquire};

constexpr std::int64_t rows_per_chunk_k = 2;

/** Claims one thread makes before it gives up, in place of the header's wait, which GenMC would
 *  fold into a loop without effects and so drop the revert under test. */
constexpr int attempts_k = 2;
constexpr u64_t none_k = u64_t {1} << 62;

/** Free rows less the claims in flight, under the bit of the thread that grows. */
u64_t free_entries = none_k;

std::int64_t rows_in(u64_t word) noexcept { return static_cast<std::int64_t>((word & ~claim_held_k) - none_k); }

/** The take: the first row of every claim. */
u32_t last_allocated_id = 0;

/** Plain, as in the index: the release ordering alone publishes them. */
std::int64_t chunks_count = 0;
bool chunks[4] = {};

/** Reads the directory entry of every row in the claim, as a dispense does. */
void check_covered(u32_t first, std::int64_t claimed) noexcept {
    for (std::int64_t row = first; row != first + claimed; ++row) verify(chunks[row / rows_per_chunk_k]);
}

template <knobs_t const& knobs_>
void claim_capacity(std::int64_t claimed) noexcept {
    atomic_ref<u64_t> const claims {free_entries};
    atomic_ref<u32_t> const allocated {last_allocated_id};
    u64_t const rows = static_cast<u64_t>(claimed);
    for (int attempts = 0; attempts != attempts_k; ++attempts) {
        std::int64_t const unclaimed = rows_in(claims.fetch_sub(rows, std::memory_order_acquire));
        bool const fits = unclaimed >= claimed;
        bool const elected = !fits && (knobs_.held_elects
                                           ? !claims.fetch_test_and_set_bit(claim_held_bit_k, std::memory_order_acquire)
                                           : unclaimed >= 0);
        if (elected) {
            std::int64_t const lacking = -rows_in(claims.load(std::memory_order_acquire));
            std::int64_t added = 0;
            // Peers' rows are in the count too; this claim lacks its own at most.
            for (; added < lacking && added < claimed; added += rows_per_chunk_k) chunks[chunks_count++] = true;
            claims.store_sub((knobs_.held_elects ? claim_held_k : 0) - static_cast<u64_t>(added), knobs_.return_order);
        }
        if (fits || elected)
            return check_covered(allocated.fetch_add(static_cast<u32_t>(claimed), knobs_.take_order), claimed);
        claims.store_add(rows, std::memory_order_release);
    }
}

template <knobs_t const& knobs_>
void* claim(void*) noexcept {
    claim_capacity<knobs_>(1);
    return nullptr;
}

template <knobs_t const& knobs_>
int three_claims() noexcept {
    thread_t const first = spawn(claim<knobs_>);
    thread_t const second = spawn(claim<knobs_>);
    thread_t const third = spawn(claim<knobs_>);
    join(first);
    join(second);
    join(third);
    return 0;
}

/** @c release_capacity of the first chunk's rows. */
void* release(void*) noexcept {
    atomic_ref<u32_t>(last_allocated_id).store_sub(rows_per_chunk_k, std::memory_order_release);
    atomic_ref<u64_t>(free_entries).store_add(rows_per_chunk_k, std::memory_order_release);
    return nullptr;
}

/** One full chunk, given back while two claims contend for the growth. */
extern "C" int releases_beside_growth() {
    chunks[chunks_count++] = true;
    last_allocated_id = rows_per_chunk_k;
    thread_t const releaser = spawn(release);
    thread_t const first = spawn(claim<header_k>);
    thread_t const second = spawn(claim<header_k>);
    join(releaser);
    join(first);
    join(second);
    return 0;
}

extern "C" int claimers() { return three_claims<header_k>(); }
extern "C" int claimers_held_elects_false() { return three_claims<held_elects_false_k>(); }
extern "C" int claimers_return_order_relaxed() { return three_claims<return_order_relaxed_k>(); }
extern "C" int claimers_take_order_acquire() { return three_claims<take_order_acquire_k>(); }
