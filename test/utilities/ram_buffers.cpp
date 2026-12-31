/**
 *  @file test/utilities/ram_buffers.cpp
 *  @author Ash Vardanian
 *  @date April 24, 2026
 *  @brief Smoke tests for the @c ram_buffers.hpp & @c ram_tables.hpp containers - @c max_heap,
 *      @c sorted_buffer, and @c growing_hash_set - and the @c ram_sorts.hpp orderings.
 *
 *  The containers' four-wide and larger-N batch overloads are covered, plus @c insert_many and @c pop_many
 *  on the heap. Eight threads race the first-failure latch of @c types.hpp, and its saturating
 *  helpers stick at the largest @c u32_t.
 *
 *  Mirrors the structure of @c test/dense_metric.hpp:
 *
 *  1. One monolithic TU over the harness's run: each case is a @c run_test_case of its own, and its
 *     checks count into the run, which exits non-zero when any failed.
 *  2. Serial single-element operations define the oracle for the multi-element overloads.
 *  For @c sorted_buffer::insert(std::array,limit) the oracle uses @c std::sort on
 *  the union because the "top-k of (existing ∪ batch)" semantic can accept
 *  candidates that cascading single-element inserts would reject.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cmath>   // `std::isnan` - a distance no walk scored
#include <cstdint> // `std::uintptr_t` - the alignment of an address
#include <cstdlib> // `std::malloc`, `std::free` - the stand-in driver's page-locked chunks

#include <algorithm>     // `std::sort`, `std::find` - the oracles
#include <array>         // `std::array` - small fixed inputs
#include <barrier>       // `std::barrier` - where a racing close meets the drain of the other
#include <limits>        // `std::numeric_limits` - the saturating helpers' ceiling
#include <map>           // `std::map` - the chunks of each stand-in device's pool
#include <memory>        // `std::allocator` - every container names its allocator
#include <thread>        // `std::jthread` - the other thread closing an executor
#include <unordered_set> // `std::unordered_set` - the oracle of the growing hash set
#include <vector>        // `std::vector` - drawn inputs

#include <fmt/format.h> // `fmt::print` - what a case measured

#include <forkunion/atomics.hpp>   // `fu::standard_atomic_ref` - the flags and counters threads share
#include <forkunion/forkunion.hpp> // `fu::topology_t`, `fu::pool_t` - the threads a case races

#include "usearch/dense/types.hpp"           // `closer_scored_node_t` - the attend frontier's order, NaN last
#include "usearch/utilities/ram_buffers.hpp" // `growing_arena`, `sorted_buffer` - the buffers under test
#include "usearch/utilities/ram_device.hpp"  // `memory_domain_near_drives`, `no_memory_domain_k` - placement
#include "usearch/utilities/ram_sorts.hpp"   // `network_sort`, `push_farthest` - the sorts under test
#include "usearch/utilities/ram_tables.hpp"  // `growing_hash_set`, `membership_t` - the tables under test
#include "usearch/utilities/ram_walks.hpp"   // `ram_head_groups_frontier` - the frontier under test
#include "usearch/utilities/vram_device.hpp" // `gpu_arena_t` - its page-locked chunks
#include "usearch/utilities/vram_shards.hpp" // `vram_shard_fanout` - the wait over several devices
#include "usearch/utilities/vram_walks.hpp"  // `gpu_walk_visits`, `gpu_arena_shape` - the saturated slices

#include "executor.cuh" // `close_executor`, `serve_arena_init` - the C handles over the stand-in's streams
#include "harness.hpp"  // `run_test_case`, `expect_true` - the cases & their checks

namespace unum::usearch::test::utilities {

#pragma region Sorted Buffer

void test_sorted_buffer_single_element() noexcept {
    sorted_buffer<u32_t> buffer {global_allocator};
    expect_true(succeeded(buffer.reserve(16)));

    buffer.insert(u32_t {5}, 4);
    buffer.insert(u32_t {3}, 4);
    buffer.insert(u32_t {7}, 4);
    buffer.insert(u32_t {1}, 4);
    expect_equal(buffer.size(), 4u);
    expect_equal(buffer[0], 1u);
    expect_equal(buffer[3], 7u);

    buffer.insert(u32_t {4}, 4);
    expect_equal(buffer.size(), 4u);
    expect_equal(buffer[3], 5u);

    bool const accepted_above_top = buffer.insert(u32_t {100}, 4);
    expect_true(!accepted_above_top);
}

/** Parity of the sorted-span @c insert(span,limit) against a full @c std::sort of
 *  (existing ∪ batch) truncated to the limit. Quad-sized batches pre-sort through
 *  @c network_sort - auditing the network itself - wider ones through the library sort. */
template <std::size_t batch_size_>
void test_sorted_buffer_batch_parity(u64_t seed) noexcept {
    constexpr std::size_t limit_k = 64;
    constexpr int steps_k = 400;
    sorted_buffer<u32_t> tested {global_allocator};
    std::vector<u32_t> oracle_flat;
    oracle_flat.reserve(2 * limit_k);

    split_mix_generator_t random_generator {seed};
    uniform_below<u32_t> distribution {1'000'000 + 1};

    expect_true(succeeded(tested.reserve(2 * limit_k)));
    for (int step = 0; step < steps_k; ++step) {
        std::array<u32_t, batch_size_> batch;
        for (auto& value : batch) value = distribution(random_generator);
        if constexpr (batch_size_ <= 4) network_sort(std::span(batch));
        else std::sort(batch.begin(), batch.end());
        tested.insert(std::span(batch), limit_k);

        for (u32_t v : batch) oracle_flat.push_back(v);
        std::sort(oracle_flat.begin(), oracle_flat.end());
        if (oracle_flat.size() > limit_k) oracle_flat.resize(limit_k);

        if (tested.size() != oracle_flat.size()) {
            fmt::print(stderr, "FAIL sorted_buffer N={} parity step={} sizes diverge tested={} oracle={}\n",
                       batch_size_, step, tested.size(), oracle_flat.size());
            return void(expect_true(false));
        }
        for (std::size_t i = 0; i < tested.size(); ++i)
            if (tested[i] != oracle_flat[i]) {
                fmt::print(stderr, "FAIL sorted_buffer N={} parity step={} i={} tested={} oracle={}\n", batch_size_,
                           step, i, tested[i], oracle_flat[i]);
                return void(expect_true(false));
            }
    }
}

#pragma endregion Sorted Buffer

#pragma region Orderings

/** One radix grouping of @p keys: every value survives with its own key, and every key forms one run. */
template <typename key_type_>
void check_radix_group(std::vector<key_type_> const& keys) noexcept {
    struct value_t {
        key_type_ key;
        u32_t arrival;
    };
    std::vector<value_t> values(keys.size());
    for (u32_t arrival = 0; arrival != keys.size(); ++arrival) values[arrival] = {keys[arrival], arrival};
    radix_group(std::span {values}, &value_t::key);

    std::vector<bool> survived(keys.size());
    std::vector<key_type_> closed;
    for (std::size_t rank = 0; rank != values.size(); ++rank) {
        value_t const& value = values[rank];
        expect_true(!survived[value.arrival] && keys[value.arrival] == value.key);
        survived[value.arrival] = true;
        if (!rank || value.key == values[rank - 1].key) continue;
        expect_true(std::find(closed.begin(), closed.end(), value.key) == closed.end());
        closed.push_back(values[rank - 1].key);
    }
}

/** Radix groupings of words differing in two of their bytes, and of UUIDs differing in one middle byte. */
void test_radix_groups(u64_t seed) noexcept {
    split_mix_generator_t random_generator {seed};
    std::vector<u64_t> words(1000);
    for (u64_t& word : words) word = (random_generator() % 8) | (u64_t {random_generator() % 4} << 32);
    std::vector<uuid128_t> uuids(1000);
    for (uuid128_t& uuid : uuids) uuid.bytes[7] = static_cast<std::byte>(random_generator() % 16);
    check_radix_group(words);
    check_radix_group(uuids);
}

/** Keeps the eight nearest of a thousand values with @c push_farthest while short and then with
 *  @c replace_farthest, as @c std::push_heap and @c std::pop_heap would, the farthest on top. */
void test_farthest_heap(u64_t seed) noexcept {
    split_mix_generator_t random_generator {seed};
    std::vector<u32_t> values(1000);
    for (u32_t& value : values) value = static_cast<u32_t>(random_generator() % 512);
    auto const further = [](u32_t left, u32_t right) noexcept { return left > right; };
    std::array<u32_t, 8> heap {};
    std::size_t count = 0;
    for (u32_t const value : values) {
        if (count != heap.size()) heap[count++] = value, push_farthest(std::span<u32_t>(heap).first(count), further);
        else if (further(heap[0], value)) replace_farthest(std::span<u32_t>(heap), value, further);
        for (std::size_t child = 1; child < count; ++child) expect_true(!further(heap[child], heap[(child - 1) / 2]));
    }
    std::vector<u32_t> nearest = values;
    std::sort(nearest.begin(), nearest.end());
    std::array<u32_t, 8> kept = heap;
    std::sort(kept.begin(), kept.end());
    for (std::size_t rank = 0; rank != kept.size(); ++rank) expect_equal(kept[rank], nearest[rank]);
    expect_equal(heap[0], nearest[kept.size() - 1]);
}

#pragma endregion Orderings

#pragma region Growing Hash Set

void test_hash_set_single_element() noexcept {
    growing_hash_set<u32_t> hash_set {global_allocator};
    expect_true(succeeded(hash_set.reserve(16)));
    expect_true(hash_set.insert(42) == membership_t::absent_k);
    expect_true(hash_set.insert(42) == membership_t::present_k);
    expect_true(hash_set.contains(42));
    expect_true(!hash_set.contains(99));
}

/** Randomized membership parity against @c std::unordered_set across repeated growth
 *  cycles - the audit for the grown-into-unreachable bug class: a rehash placing
 *  elements through any probe walk other than the reader's strands them invisible. */
void test_hash_set_growth_parity(u64_t seed) noexcept {
    constexpr int rounds_k = 12, inserts_per_round_k = 700;
    growing_hash_set<u32_t> tested {global_allocator};
    std::unordered_set<u32_t> oracle;

    split_mix_generator_t random_generator {seed};
    uniform_below<u32_t> distribution {100'000 + 1};

    // Start tiny, so the rounds force many rehashes through every size.
    expect_true(succeeded(tested.reserve(16)));
    for (int round = 0; round < rounds_k; ++round) {
        if (failed(tested.reserve(oracle.size() + inserts_per_round_k))) {
            fmt::print(stderr, "FAIL hash_set growth round={} reserve failed\n", round);
            return void(expect_true(false));
        }
        for (int step = 0; step < inserts_per_round_k; ++step) {
            u32_t key = distribution(random_generator);
            while (key == unused_hash_slot_value<u32_t>()) key = distribution(random_generator);
            bool const was_known = tested.insert(key) == membership_t::present_k;
            bool const oracle_known = !oracle.insert(key).second;
            if (was_known != oracle_known) {
                fmt::print(stderr, "FAIL hash_set growth round={} step={} key={} tested={} oracle={}\n", round, step,
                           key, was_known, oracle_known);
                return void(expect_true(false));
            }
        }
        // Every element ever inserted must remain reachable after all the rehashes so far.
        for (u32_t key : oracle)
            if (!tested.contains(key)) {
                fmt::print(stderr, "FAIL hash_set growth round={} key={} unreachable after rehash\n", round, key);
                return void(expect_true(false));
            }
        if (tested.size() != oracle.size()) {
            fmt::print(stderr, "FAIL hash_set growth round={} sizes diverge tested={} oracle={}\n", round,
                       tested.size(), oracle.size());
            return void(expect_true(false));
        }
    }
}

template <std::size_t batch_size_>
void test_hash_set_batch_parity(u64_t seed) noexcept {
    constexpr int steps_k = 200;
    growing_hash_set<u32_t> tested {global_allocator};
    growing_hash_set<u32_t> oracle {global_allocator};
    expect_true(succeeded(tested.reserve(1024)));
    expect_true(succeeded(oracle.reserve(1024)));

    split_mix_generator_t random_generator {seed};
    uniform_below<u32_t> distribution {500 + 1};
    auto draw_key = [&](void) noexcept {
        u32_t candidate;
        do candidate = distribution(random_generator);
        while (candidate == unused_hash_slot_value<u32_t>());
        return candidate;
    };

    for (int step = 0; step < steps_k; ++step) {
        std::array<u32_t, batch_size_> batch;
        for (auto& key : batch) key = draw_key();

        u64_t const tested_mask = tested.insert(batch);
        u64_t oracle_mask = 0;
        for (std::size_t lane = 0; lane < batch_size_; ++lane)
            if (oracle.insert(batch[lane]) == membership_t::absent_k) oracle_mask |= u64_t {1} << lane;
        if (tested_mask != oracle_mask) {
            fmt::print(stderr, "FAIL hash_set N={} parity step={} tested=0x{:x} oracle=0x{:x}\n", batch_size_, step,
                       tested_mask, oracle_mask);
            return void(expect_true(false));
        }
        if (tested.size() != oracle.size()) {
            fmt::print(stderr, "FAIL hash_set N={} parity step={} sizes diverge tested={} oracle={}\n", batch_size_,
                       step, tested.size(), oracle.size());
            return void(expect_true(false));
        }
    }
}

/** A set over a spent arena re-tables into a chunk the arena opens beside the seed, keeps
 *  its table where a refusing upstream stops it, and the rewind keeps only the widest chunk. */
void test_hash_set_arena_growth() noexcept {
    allocation_ledger_t ledger;
    {
        using upstream_t = counting_allocator_t;
        using arena_t = growing_arena<upstream_t>;
        using set_t = growing_hash_set<u32_t, std::hash<u32_t>, arena_allocator<std::byte, upstream_t>>;
        arena_t arena {upstream_t(ledger)};
        expect_true(succeeded(arena.reserve_exactly(1024)));
        std::ptrdiff_t const seed_bytes = ledger.live_bytes;

        set_t set {arena_allocator<std::byte, upstream_t>(arena)};
        expect_true(succeeded(set.reserve(16)));
        expect_equal(ledger.live_bytes, seed_bytes); // The seed chunk served it.
        for (u32_t value = 0; value != 16; ++value) expect_true(set.insert(value) == membership_t::absent_k);

        expect_true(succeeded(set.reserve(4'096)));
        expect_true(ledger.live_bytes > seed_bytes); // A wider chunk opened beside the seed.
        expect_true(arena.capacity() > 1024u);
        for (u32_t value = 0; value != 16; ++value) expect_true(set.contains(value));
        for (u32_t value = 16; value != 4'096; ++value) expect_true(set.insert(value) == membership_t::absent_k);

        ledger.byte_budget = ledger.live_bytes;
        expect_equal(set.reserve(1u << 20), status_code_t::out_of_memory_k);
        expect_equal(set.size(), 4'096u);
        expect_true(set.contains(4'095));

        std::ptrdiff_t const grown_bytes = ledger.live_bytes;
        set.reset();
        arena.clear();
        // The rewind drops the seed and keeps the widest chunk, so the next reservation goes in it.
        expect_true(ledger.live_bytes < grown_bytes && ledger.live_bytes > seed_bytes);
        expect_true(arena.capacity() > 1024u);
    }
    expect_equal(ledger.live_bytes, 0);
}

#pragma endregion Growing Hash Set

#pragma region Max Heap

void test_max_heap_push_pop() noexcept {
    max_heap<u32_t> heap {global_allocator};
    expect_true(succeeded(heap.reserve(32)));
    for (u32_t value : {5u, 3u, 7u, 1u, 9u, 4u}) expect_true(succeeded(heap.insert(u32_t(value))));
    std::array<u32_t, 6> const expected = {9, 7, 5, 4, 3, 1};
    for (std::size_t i = 0; i < expected.size(); ++i) expect_equal(heap.pop(), expected[i]);
    expect_true(heap.empty());
}

/** D-ary heap pops in descending order, parameterised by arity. */
template <std::size_t arity_>
void test_max_heap_dary_push_pop(u64_t seed, std::size_t element_count) noexcept {
    max_heap_dary<arity_, u32_t> heap {global_allocator};
    expect_true(succeeded(heap.reserve(element_count)));
    split_mix_generator_t random_generator {seed};
    uniform_below<u32_t> distribution {1'000'000 + 1};
    std::vector<u32_t> inputs;
    inputs.reserve(element_count);
    for (std::size_t i = 0; i < element_count; ++i) {
        u32_t const value = distribution(random_generator);
        inputs.push_back(value);
        expect_true(succeeded(heap.insert(u32_t(value))));
    }
    std::sort(inputs.begin(), inputs.end(), std::greater<u32_t> {});
    for (std::size_t i = 0; i < element_count; ++i) {
        u32_t const popped = heap.pop();
        if (popped != inputs[i]) {
            fmt::print(stderr, "FAIL max_heap_dary<{}> pop[{}] expected={} got={}\n", arity_, i, inputs[i], popped);
            return void(expect_true(false));
        }
    }
}

/** `erase_below` sheds exactly the entries under the bar; what remains still pops in order. */
template <std::size_t arity_>
void test_max_heap_dary_erase_below(u64_t seed, std::size_t element_count) noexcept {
    max_heap_dary<arity_, u32_t> heap {global_allocator};
    expect_true(succeeded(heap.reserve(element_count)));
    split_mix_generator_t random_generator {seed};
    uniform_below<u32_t> distribution {1'000'000 + 1};
    u32_t const bar = 500'000;
    std::vector<u32_t> kept;
    kept.reserve(element_count);
    for (std::size_t index = 0; index != element_count; ++index) {
        u32_t const value = distribution(random_generator);
        expect_true(succeeded(heap.insert(u32_t(value))));
        if (value >= bar) kept.push_back(value);
    }
    std::size_t const erased = heap.erase_below(bar);
    expect_equal(erased, element_count - kept.size());
    expect_equal(heap.size(), kept.size());
    std::sort(kept.begin(), kept.end(), std::greater<u32_t> {});
    for (std::size_t index = 0; index != kept.size(); ++index) expect_equal(heap.pop(), kept[index]);
    expect_true(heap.empty());
}

/** D=2 d-ary heap must agree with the binary heap pop-by-pop on the same input. */
void test_max_heap_dary_parity_with_binary(u64_t seed, std::size_t element_count) noexcept {
    max_heap<u32_t> binary {global_allocator};
    max_heap_dary<2, u32_t> dary {global_allocator};
    expect_true(succeeded(binary.reserve(element_count)));
    expect_true(succeeded(dary.reserve(element_count)));
    split_mix_generator_t random_generator {seed};
    uniform_below<u32_t> distribution {1'000'000 + 1};
    for (std::size_t i = 0; i < element_count; ++i) {
        u32_t const value = distribution(random_generator);
        expect_true(succeeded(binary.insert(u32_t(value))));
        expect_true(succeeded(dary.insert(u32_t(value))));
    }
    for (std::size_t i = 0; i < element_count; ++i) {
        u32_t const a = binary.pop();
        u32_t const b = dary.pop();
        if (a != b) {
            fmt::print(stderr, "FAIL d=2 parity pop[{}] binary={} dary={}\n", i, a, b);
            return void(expect_true(false));
        }
    }
}

/** D-ary @c insert_many (Floyd vs @c shift_up paths) must match descending-pop order from individual inserts. */
template <std::size_t arity_>
void test_max_heap_dary_insert_many(u64_t seed, std::size_t initial_count, std::size_t batch_count) noexcept {
    max_heap_dary<arity_, u32_t> bulk {global_allocator};
    max_heap_dary<arity_, u32_t> sequential {global_allocator};
    expect_true(succeeded(bulk.reserve(initial_count + batch_count)));
    expect_true(succeeded(sequential.reserve(initial_count + batch_count)));
    split_mix_generator_t random_generator {seed};
    uniform_below<u32_t> distribution {1'000'000 + 1};
    for (std::size_t i = 0; i < initial_count; ++i) {
        u32_t const value = distribution(random_generator);
        expect_true(succeeded(bulk.insert(u32_t(value))));
        expect_true(succeeded(sequential.insert(u32_t(value))));
    }
    std::vector<u32_t> batch(batch_count);
    for (auto& value : batch) value = distribution(random_generator);
    expect_true(succeeded(bulk.insert_many(batch.data(), batch_count)));
    for (auto value : batch) expect_true(succeeded(sequential.insert(u32_t(value))));
    while (!bulk.empty()) {
        u32_t const a = bulk.pop();
        u32_t const b = sequential.pop();
        if (a != b) {
            fmt::print(stderr, "FAIL max_heap_dary<{}>::insert_many parity init={} batch={} a={} b={}\n", arity_,
                       initial_count, batch_count, a, b);
            return void(expect_true(false));
        }
    }
}

/** Bulk @c insert_many(std::array) must pop in the same descending order as single inserts. */
template <std::size_t batch_size_>
void test_max_heap_insert_many(u64_t seed, std::size_t initial_size) noexcept {
    max_heap<u32_t> bulk {global_allocator};
    max_heap<u32_t> sequential {global_allocator};
    expect_true(succeeded(bulk.reserve(initial_size + batch_size_)));
    expect_true(succeeded(sequential.reserve(initial_size + batch_size_)));

    split_mix_generator_t random_generator {seed};
    uniform_below<u32_t> distribution {1'000'000 + 1};

    for (std::size_t i = 0; i < initial_size; ++i) {
        u32_t const value = distribution(random_generator);
        expect_true(succeeded(bulk.insert(u32_t(value))));
        expect_true(succeeded(sequential.insert(u32_t(value))));
    }

    std::array<u32_t, batch_size_> batch;
    for (auto& value : batch) value = distribution(random_generator);
    expect_true(succeeded(bulk.insert_many(batch)));
    for (auto const& value : batch) expect_true(succeeded(sequential.insert(u32_t(value))));

    expect_equal(bulk.size(), sequential.size());
    for (std::size_t i = 0; i < bulk.size(); ++i) {
        u32_t const bulk_pop = bulk.pop();
        u32_t const sequential_pop = sequential.pop();
        if (bulk_pop != sequential_pop) {
            fmt::print(stderr, "FAIL insert_many N={} init={} pop[{}] bulk={} sequential={}\n", batch_size_,
                       initial_size, i, bulk_pop, sequential_pop);
            return void(expect_true(false));
        }
    }
}

/** @c pop_many<N> must return the same sequence as N sequential @c pop calls. */
template <std::size_t batch_size_>
void test_max_heap_pop_many() noexcept {
    max_heap<u32_t> heap {global_allocator};
    expect_true(succeeded(heap.reserve(32)));
    for (u32_t value : {5u, 3u, 7u, 1u, 9u, 4u, 8u, 2u, 6u, 10u}) expect_true(succeeded(heap.insert(u32_t(value))));

    auto popped = heap.pop_many<batch_size_>();

    for (std::size_t i = 1; i < batch_size_; ++i)
        if (popped[i - 1] < popped[i]) {
            fmt::print(stderr, "FAIL pop_many N={} not descending at i={} ({} < {})\n", batch_size_, i, popped[i - 1],
                       popped[i]);
            return void(expect_true(false));
        }
}

#pragma endregion Max Heap

/** An entry owning one ledgered word drawn from the column's allocator, so the ledger counts every
 *  entry built and balances only once every one is destroyed. */
struct ledgered_entry_t {
    [[no_unique_address]] counting_allocator<u32_t> allocator;
    u32_t* word = nullptr;

    explicit ledgered_entry_t(counting_allocator_t const& column_allocator) noexcept
        : allocator(column_allocator), word(allocator.allocate(1)) {}
    ledgered_entry_t(ledgered_entry_t const&) = delete;
    ledgered_entry_t& operator=(ledgered_entry_t const&) = delete;
    ~ledgered_entry_t() noexcept {
        if (word) allocator.deallocate(word, 1);
    }
};

/** Covered entries start zeroed and keep their addresses as the column grows, and a bulk walk
 *  visits every entry once, run by run; entries that are not trivially copyable are built from the
 *  column's allocator and destroyed with their chunks. */
void test_chunked_column() noexcept {
    using schedule_t = chunk_schedule<4, 6>;
    allocation_ledger_t ledger;
    {
        chunked_column<u32_t, schedule_t, 1024, counting_allocator_t> column {counting_allocator_t {ledger}};
        expect_true(succeeded(column.cover(20)));
        expect_equal(column[19], 0u); // A covered chunk starts zeroed.
        for (u32_t entry = 0; entry != 20; ++entry) column[entry] = entry;
        u32_t const* const early = &column[3];
        expect_true(succeeded(column.cover(500)));
        expect_true(early == &column[3]);
        for (u32_t entry = 20; entry != 500; ++entry) column[entry] = entry;
        std::size_t visited = 0, runs = 0;
        column.for_each_span({7, 487}, [&](std::span<u32_t> run) noexcept {
            for (u32_t const value : run) expect_equal(value, static_cast<u32_t>(7 + visited++));
            ++runs;
        });
        expect_equal(visited, 480u);
        expect_true(runs > 1);
        expect_equal(column.cover(2048), status_code_t::overflow_k);
    }
    expect_equal(ledger.live_bytes, 0);

    allocation_ledger_t built_ledger;
    {
        chunked_column<ledgered_entry_t, schedule_t, 1024, counting_allocator_t> column {
            counting_allocator_t {built_ledger}};
        expect_true(succeeded(column.cover(20)));
        // Two chunks, then one word per entry: every entry was built, from the column's allocator.
        expect_equal(built_ledger.allocations, 2 + column.capacity());
        expect_true(column[19].allocator.ledger_ == &built_ledger);
        column.reset();
        expect_equal(built_ledger.live_bytes, 0);
        expect_true(succeeded(column.cover(20))); // The column's destructor destroys these.
    }
    expect_equal(built_ledger.live_bytes, 0);
}

/** Rows read packed into the tail of padded storage spread forward to their own places, each
 *  padded with the fill, and rows already as wide as their storage stay put. */
void test_expand_entries_forward() noexcept {
    constexpr std::size_t rows = 5, stored_bytes = 3, padded_bytes = 8;
    std::array<byte_t, rows * padded_bytes> storage {};
    for (std::size_t byte = 0; byte != rows * stored_bytes; ++byte)
        storage[storage.size() - rows * stored_bytes + byte] = static_cast<byte_t>(byte + 1);
    expand_entries_forward(storage, rows, stored_bytes, padded_bytes, byte_t {0xFF});
    for (std::size_t row = 0; row != rows; ++row)
        for (std::size_t byte = 0; byte != padded_bytes; ++byte)
            expect_equal(std::to_integer<unsigned>(storage[row * padded_bytes + byte]),
                         byte < stored_bytes ? static_cast<unsigned>(row * stored_bytes + byte + 1) : 0xFFu);
    std::array<byte_t, rows * padded_bytes> const unchanged = storage;
    expand_entries_forward(storage, rows, padded_bytes, padded_bytes, byte_t {0});
    expect_true(storage == unchanged);
}

/** Memory domains with the allowed cores on the first alone, as a cpuset leaves the harvest. */
struct allowed_on_first_domain_t {
    std::size_t memory_domains = 2;
    std::size_t memory_domains_count() const noexcept { return memory_domains; }
    std::size_t compute_domains_count() const noexcept { return 1; }
    fu_memory_domain_id_t memory_domain_near(std::size_t) const noexcept { return 0; }
    std::size_t cores_in(std::size_t) const noexcept { return 4; }
};

/** Drives on a domain no allowed core sits on, or on a one-domain host, spawn their threads
 *  anywhere, while drives on an allowed domain of several spawn near it. */
void test_near_drives_skips_domains_without_allowed_cores() noexcept {
    allowed_on_first_domain_t const two_domains {2};
    expect_equal(memory_domain_near_drives(two_domains, 1), no_memory_domain_k);
    expect_equal(memory_domain_near_drives(two_domains, 0), fu_memory_domain_id_t {0});
    expect_equal(memory_domain_near_drives(two_domains, no_memory_domain_k), no_memory_domain_k);
    allowed_on_first_domain_t const one_domain {1};
    expect_equal(memory_domain_near_drives(one_domain, 0), no_memory_domain_k);
}

/** Threads fail at once with distinct codes and notes, and the latch keeps one thread's pair whole,
 *  never one thread's code beside another's note. */
void test_keep_first_failure_pairs() noexcept {
    constexpr std::size_t threads_k = 8;
    std::array<status_t, threads_k> const failures {{
        {status_code_t::out_of_memory_k, "First thread failed"},
        {status_code_t::shape_mismatch_k, "Second thread failed"},
        {status_code_t::io_k, "Third thread failed"},
        {status_code_t::device_k, "Fourth thread failed"},
        {status_code_t::malformed_k, "Fifth thread failed"},
        {status_code_t::overflow_k, "Sixth thread failed"},
        {status_code_t::contended_k, "Seventh thread failed"},
        {status_code_t::invalid_argument_k, "Eighth thread failed"},
    }};
    fu::topology_t topology;
    fu::pool_t pool;
    if (fu::failed(topology.harvest()) || fu::failed(pool.spawn(topology, threads_k, fu::caller_inclusive_k)))
        return void(expect_true(false));
    for (std::size_t repetition = 0; repetition != 256; ++repetition) {
        status_t first;
        expect_true(!fu::failed(pool.for_threads([&](std::size_t thread) noexcept {
            if (thread < threads_k) keep_first_failure<fu::standard_atomic_ref>(first, failures[thread]);
        })));
        auto const winner = std::ranges::find(failures, first.code, &status_t::code);
        expect_true(winner != failures.end() && winner->note == first.note);
    }
}

/** Sizes past the address space are refused before anything allocates, where they used to wrap into
 *  small requests that succeeded. */
void test_wrapping_sizes_refused() noexcept {
    constexpr std::size_t max_k = (std::numeric_limits<std::size_t>::max)();
    expect_equal(checked_round_up_to_multiple<std::size_t>(max_k - 8, 64).status, status_code_t::overflow_k);
    expect_equal(checked_round_up_to_multiple<std::size_t>(100, 0).status, status_code_t::config_mismatch_k);
    auto const [rounded, round_status] = checked_round_up_to_multiple<std::size_t>(100, 64);
    expect_true(succeeded(round_status) && rounded == 128u);
    allocation_ledger_t ledger;
    {
        using upstream_t = counting_allocator_t;
        growing_arena<upstream_t> arena {upstream_t(ledger)};
        expect_true(arena.allocate(max_k - 8, 64) == nullptr);
        expect_true(arena.allocate(16, 0) == nullptr);
        expect_true(arena_allocator<u64_t, upstream_t>(arena).allocate(max_k / sizeof(u64_t) + 1) == nullptr);
        growing_buffer<u64_t, counting_allocator<u64_t>> buffer {counting_allocator<u64_t>(ledger)};
        expect_equal(buffer.reserve_exactly(max_k / sizeof(u64_t) + 1), status_code_t::overflow_k);
        expect_equal(ledger.allocations, 0u);
    }
    expect_equal(ledger.live_bytes, 0);
}

/** Reservations that hand out little keep doubling, so they never run out of chunks; one past the
 *  limit frees nothing, one of no bytes takes nothing, and an abandoned arena serves again. */
void test_arena_reservations() noexcept {
    allocation_ledger_t ledger;
    {
        growing_arena<counting_allocator_t> arena {counting_allocator_t(ledger), 1u << 20};
        expect_true(succeeded(arena.reserve(0)) && ledger.allocations == 0u);
        for (std::size_t round = 0; round != 1'000; ++round)
            expect_true(succeeded(arena.reserve(100)) && arena.allocate(1, 1));
        std::ptrdiff_t const held = ledger.live_bytes;
        expect_equal(arena.reserve(1u << 20), status_code_t::out_of_memory_k);
        expect_equal(ledger.live_bytes, held);
    }
    expect_equal(ledger.live_bytes, 0);
    std::array<std::byte, 64> memory;
    growing_arena<caller_span_allocator<>> arena {caller_span_allocator<> {memory}};
    expect_true(succeeded(arena.reserve(64)) && arena.allocate(1, 1) == memory.data());
    arena.abandon();
    expect_true(!arena.contains(memory.data()) && succeeded(arena.reserve(64)));
}

/** Sums and products past the largest @c u32_t stick at it, while those up to it stay exact. */
void test_saturating_sizes() noexcept {
    constexpr u32_t max_k = (std::numeric_limits<u32_t>::max)();
    expect_equal(saturating_add(max_k, 1u), max_k);
    expect_equal(saturating_add(max_k - 1, 1u), max_k);
    expect_equal(saturating_add(0u, 0u), 0u);
    expect_equal(saturating_multiply(max_k, 2u), max_k);
    expect_equal(saturating_multiply(1u << 16, 1u << 16), max_k);
    expect_equal(saturating_multiply(0xFFFFu, 0xFFFFu), 0xFFFE0001u);
    expect_equal(saturating_multiply(max_k, 0u), 0u);
    expect_equal(saturating_multiply(0u, 0u), 0u);
    // The walk sizes saturate where they used to wrap, and a saturated shape answers a saturated slice.
    expect_equal(gpu_walk_visits(1u << 27, 32u, 32u), max_k);
    expect_equal(gpu_walk_tail_entries(1u << 27, 32u, 32u), max_k);
    expect_equal(gpu_arena_shape(max_k / 4 + 1u, 0u, 0u).slice_bytes<u32_t>(), max_k);
    expect_equal(gpu_arena_shape(0u, max_k, 0u).slice_bytes<u32_t>(), max_k);
    // A slice claiming no IDs keeps no visited set, so a scratch-only slice is its scratch alone.
    gpu_arena_shape_t const empty = gpu_arena_shape(0u, 0u, 32u);
    expect_equal(empty.visited_slots, 0u);
    expect_equal(empty.visited_hash_shift, 0u);
    expect_equal(empty.slice_bytes<u32_t>(), 32u);
    // The largest slice is the last whole 16-byte word, and one byte more saturates.
    constexpr u32_t largest_slice_k = max_k & ~15u;
    expect_equal(gpu_arena_shape(0u, 0u, largest_slice_k).slice_bytes<u32_t>(), largest_slice_k);
    expect_equal(gpu_arena_shape(0u, 0u, largest_slice_k + 1u).slice_bytes<u32_t>(), max_k);
}

/** One chunk of a stand-in device's pool. */
struct stand_in_pooled_t {
    std::size_t bytes = 0;
    std::uintptr_t device = 0;
};

/** What the stand-in driver answered: the chunks still page-locked and those on a device, the waits
 *  and the polls asked of it, the streams it destroyed, the frees queued since the last wait, the
 *  context the thread has current, the devices with a primary context open, the streams, by device,
 *  refusing a wait, whether it refuses every free and unpin, the newest page-locked chunk, and what
 *  a failed device keeps, so LeakSanitizer finds it reachable. Every call naming @c dead, a stream
 *  its owner destroyed, is counted as misuse, and the next wait meets another thread at @c meeting.
 *  Each chunk of a device's pool sits in @c pooled by its address. While @c recovering, a device
 *  refuses one wait and answers the next. */
static struct {
    std::size_t chunks = 0, device_chunks = 0, waits = 0, polls = 0, destroyed = 0, undrained = 0;
    void* dead = nullptr;
    std::barrier<>* meeting = nullptr;
    std::map<std::uintptr_t, stand_in_pooled_t> pooled {};
    std::size_t misuses = 0;
    std::uintptr_t current_context = 0;
    std::array<bool, 3> open {}, refusing {};
    bool refusing_frees = false, recovering = false;
    void* newest_chunk = nullptr;
    std::array<void const*, 256> kept {};
    std::size_t kept_count = 0;
} stand_in;

/** Counts a call naming @p stream once its owner destroyed it. */
static void stand_in_names(void* stream) noexcept { stand_in.misuses += stream && stream == stand_in.dead; }

/** Whether @p handle, a stream or an event, is on a device refusing waits, counting the wait. */
static bool stand_in_refuses_wait(void* handle) noexcept {
    stand_in_names(handle);
    if (std::barrier<>* const meeting = std::exchange(stand_in.meeting, nullptr)) meeting->arrive_and_wait();
    bool& refusing = stand_in.refusing[reinterpret_cast<std::uintptr_t>(handle) - 1];
    return stand_in.undrained = 0, ++stand_in.waits, stand_in.recovering ? std::exchange(refusing, false) : refusing;
}

/** Whether @p event is on a device refusing its waits, counting the poll. */
static bool stand_in_refuses_poll(void* event) noexcept {
    return ++stand_in.polls, stand_in.refusing[reinterpret_cast<std::uintptr_t>(event) - 1];
}

/** The device a copy or an allocation on @p stream runs on. */
static std::uintptr_t stand_in_device(void* stream) noexcept {
    return stream ? reinterpret_cast<std::uintptr_t>(stream) : stand_in.current_context;
}

/** Whether a copy on @p stream may write @p address, as a pool admits its own device alone. */
static bool stand_in_admits(std::uintptr_t address, void* stream) noexcept {
    auto chunk = stand_in.pooled.upper_bound(address);
    if (chunk == stand_in.pooled.begin()) return true;
    --chunk;
    stand_in_pooled_t const& pooled = chunk->second;
    return address >= chunk->first + pooled.bytes || pooled.device == stand_in_device(stream);
}

/** Whether the thread is in the context of @p stream, any but none for a null one. */
static bool stand_in_reaches(void* stream) noexcept {
    stand_in_names(stream);
    return stand_in.current_context &&
           (!stream || reinterpret_cast<std::uintptr_t>(stream) == stand_in.current_context);
}

/** An NVIDIA driver of two devices without one, whose streams and contexts are their devices'
 *  numbers past one, whose page-locked chunks are pages of the heap, each under 4 GiB and freed in
 *  any context but none, and which takes, frees and copies device memory, pages of the heap as
 *  well, in the stream's own context alone, the null stream's being any. */
static cuda_api_t stand_in_driver() noexcept {
    cuda_api_t api;
    for (auto& domain : api.memory_domains) domain = no_memory_domain_k;
    api.get_device = [](int* device, int ordinal) { return *device = ordinal, cuda_success_k; };
    api.retain_primary_context = [](cuda_context_handle_t* context, int device) {
        stand_in.open[static_cast<std::size_t>(device)] = true;
        return *context = reinterpret_cast<cuda_context_handle_t>(std::uintptr_t(device) + 1), cuda_success_k;
    };
    api.get_primary_context_state = [](int device, unsigned*, int* open) {
        return *open = stand_in.open[static_cast<std::size_t>(device)], cuda_success_k;
    };
    api.get_current_context = [](cuda_context_handle_t* context) {
        return *context = reinterpret_cast<cuda_context_handle_t>(stand_in.current_context), cuda_success_k;
    };
    api.set_current_context = [](cuda_context_handle_t context) {
        return stand_in.current_context = reinterpret_cast<std::uintptr_t>(context), cuda_success_k;
    };
    api.stream_create = [](cuda_stream_handle_t* stream, unsigned) {
        return *stream = reinterpret_cast<cuda_stream_handle_t>(stand_in.current_context), cuda_success_k;
    };
    api.stream_destroy = [](cuda_stream_handle_t) { return ++stand_in.destroyed, cuda_success_k; };
    api.stream_get_context = [](cuda_stream_handle_t stream, cuda_context_handle_t* context) {
        return *context = reinterpret_cast<cuda_context_handle_t>(stream), cuda_success_k;
    };
    api.stream_synchronize = [](cuda_stream_handle_t stream) {
        return stand_in_refuses_wait(stream) ? cuda_error_not_ready_k : cuda_success_k;
    };
    api.event_create = [](cuda_event_handle_t* event, unsigned) {
        return *event = reinterpret_cast<cuda_event_handle_t>(stand_in.current_context), cuda_success_k;
    };
    api.event_destroy = [](cuda_event_handle_t) { return cuda_success_k; };
    api.event_record = [](cuda_event_handle_t, cuda_stream_handle_t stream) {
        return stand_in_names(stream), cuda_success_k;
    };
    api.event_query = [](cuda_event_handle_t event) {
        return stand_in_refuses_poll(event) ? cuda_error_not_initialized_k : cuda_success_k;
    };
    api.stream_wait_event = [](cuda_stream_handle_t, cuda_event_handle_t, unsigned) { return cuda_success_k; };
    api.stream_add_callback = [](cuda_stream_handle_t stream, cuda_stream_callback_t callback, void* data, unsigned) {
        bool const failing = stand_in.refusing[reinterpret_cast<std::uintptr_t>(stream) - 1];
        return callback(stream, failing ? cuda_error_not_ready_k : cuda_success_k, data), cuda_success_k;
    };
    api.event_synchronize = [](cuda_event_handle_t event) {
        return stand_in_refuses_wait(event) ? cuda_error_not_ready_k : cuda_success_k;
    };
    api.allocate_host = [](void** pages, std::size_t bytes, unsigned) {
        if (bytes >> 32) return cuda_error_not_ready_k;
        return *pages = stand_in.newest_chunk = std::malloc(bytes), ++stand_in.chunks, cuda_success_k;
    };
    api.free_host = [](void* pages) {
        if (!stand_in.current_context || stand_in.refusing_frees) return cuda_error_not_initialized_k;
        return std::free(pages), --stand_in.chunks, cuda_success_k;
    };
    api.register_host = [](void const*, std::size_t, unsigned) { return ++stand_in.chunks, cuda_success_k; };
    api.unregister_host = [](void const*) {
        if (!stand_in.current_context || stand_in.refusing_frees) return cuda_error_not_initialized_k;
        return --stand_in.chunks, cuda_success_k;
    };
    api.allocate_async = [](cuda_device_address_t* address, std::size_t bytes, cuda_stream_handle_t stream) {
        if (!stand_in_reaches(stream)) return cuda_error_not_initialized_k;
        *address = cuda_address(std::malloc(bytes)), ++stand_in.device_chunks;
        return stand_in.pooled[*address] = {bytes, stand_in_device(stream)}, cuda_success_k;
    };
    api.free_async = [](cuda_device_address_t address, cuda_stream_handle_t stream) {
        if (!stand_in_reaches(stream) || stand_in.refusing_frees) return cuda_error_not_initialized_k;
        std::free(reinterpret_cast<void*>(address)), stand_in.pooled.erase(address);
        return ++stand_in.undrained, --stand_in.device_chunks, cuda_success_k;
    };
    api.allocate = [](cuda_device_address_t* address, std::size_t bytes) {
        if (!stand_in.current_context) return cuda_error_not_initialized_k;
        return *address = cuda_address(std::malloc(bytes)), ++stand_in.device_chunks, cuda_success_k;
    };
    api.free = [](cuda_device_address_t address) {
        if (!stand_in.current_context || stand_in.refusing_frees) return cuda_error_not_initialized_k;
        return std::free(reinterpret_cast<void*>(address)), --stand_in.device_chunks, cuda_success_k;
    };
    api.copy_async = [](cuda_device_address_t to, cuda_device_address_t from, std::size_t bytes,
                        cuda_stream_handle_t stream) {
        if (!stand_in_reaches(stream) || !stand_in_admits(to, stream)) return cuda_error_not_initialized_k;
        return std::memcpy(reinterpret_cast<void*>(to), reinterpret_cast<void const*>(from), bytes), cuda_success_k;
    };
    api.launch_kernel = [](cuda_launch_config_t const*, cuda_function_handle_t, void**, void**) {
        return cuda_error_not_initialized_k;
    };
    return api;
}

/** The AMD twin of @ref stand_in_driver, over the same counts, launching nothing. */
static hip_api_t stand_in_runtime() noexcept {
    hip_api_t api;
    for (auto& domain : api.memory_domains) domain = no_memory_domain_k;
    api.get_current_device = [](int* device) {
        return *device = static_cast<int>(stand_in.current_context) - 1, hip_success_k;
    };
    api.get_primary_context_state = [](int device, unsigned*, int* active) {
        return *active = device >= 0, hip_success_k;
    };
    api.set_device = [](int device) {
        return stand_in.current_context = static_cast<std::uintptr_t>(device) + 1, hip_success_k;
    };
    api.stream_create_with_flags = [](hip_stream_handle_t* stream, unsigned) {
        return *stream = reinterpret_cast<hip_stream_handle_t>(stand_in.current_context), hip_success_k;
    };
    api.stream_destroy = [](hip_stream_handle_t) { return ++stand_in.destroyed, hip_success_k; };
    api.stream_get_device = [](hip_stream_handle_t stream, int* device) {
        return *device = static_cast<int>(reinterpret_cast<std::uintptr_t>(stream)) - 1, hip_success_k;
    };
    api.stream_synchronize = [](hip_stream_handle_t stream) {
        return stand_in_refuses_wait(stream) ? hip_error_not_ready_k : hip_success_k;
    };
    api.event_create_with_flags = [](hip_event_handle_t* event, unsigned) {
        return *event = reinterpret_cast<hip_event_handle_t>(stand_in.current_context), hip_success_k;
    };
    api.event_destroy = [](hip_event_handle_t) { return hip_success_k; };
    api.event_record = [](hip_event_handle_t, hip_stream_handle_t stream) {
        return stand_in_names(stream), hip_success_k;
    };
    api.event_query = [](hip_event_handle_t event) {
        return stand_in_refuses_poll(event) ? hip_error_not_initialized_k : hip_success_k;
    };
    api.stream_wait_event = [](hip_stream_handle_t, hip_event_handle_t, unsigned) { return hip_success_k; };
    api.stream_add_callback = [](hip_stream_handle_t stream, hip_stream_callback_t callback, void* data, unsigned) {
        bool const failing = stand_in.refusing[reinterpret_cast<std::uintptr_t>(stream) - 1];
        return callback(stream, failing ? hip_error_not_ready_k : hip_success_k, data), hip_success_k;
    };
    api.event_synchronize = [](hip_event_handle_t event) {
        return stand_in_refuses_wait(event) ? hip_error_not_ready_k : hip_success_k;
    };
    api.host_malloc = [](void** pages, std::size_t bytes, unsigned) {
        return *pages = std::malloc(bytes), ++stand_in.chunks, hip_success_k;
    };
    api.host_free = [](void* pages) {
        if (stand_in.refusing_frees) return hip_error_not_initialized_k;
        return std::free(pages), --stand_in.chunks, hip_success_k;
    };
    api.host_register = [](void*, std::size_t, unsigned) { return ++stand_in.chunks, hip_success_k; };
    api.host_unregister = [](void*) {
        return stand_in.refusing_frees ? hip_error_not_initialized_k : (--stand_in.chunks, hip_success_k);
    };
    api.malloc_async = [](void** address, std::size_t bytes, hip_stream_handle_t stream) {
        stand_in_names(stream), *address = std::malloc(bytes), ++stand_in.device_chunks;
        return stand_in.pooled[reinterpret_cast<std::uintptr_t>(*address)] = {bytes, stand_in_device(stream)},
               hip_success_k;
    };
    api.free_async = [](void* address, hip_stream_handle_t stream) {
        if (stand_in_names(stream), stand_in.refusing_frees) return hip_error_not_initialized_k;
        std::free(address), stand_in.pooled.erase(reinterpret_cast<std::uintptr_t>(address));
        return ++stand_in.undrained, --stand_in.device_chunks, hip_success_k;
    };
    api.malloc = [](void** address, std::size_t bytes) {
        return *address = std::malloc(bytes), ++stand_in.device_chunks, hip_success_k;
    };
    api.free = [](void* address) {
        if (stand_in.refusing_frees) return hip_error_not_initialized_k;
        return std::free(address), --stand_in.device_chunks, hip_success_k;
    };
    api.copy_async = [](void* to, void const* from, std::size_t bytes, hip_copy_kind_t, hip_stream_handle_t stream) {
        stand_in_names(stream);
        if (!stand_in_admits(reinterpret_cast<std::uintptr_t>(to), stream)) return hip_error_not_initialized_k;
        return std::memcpy(to, from, bytes), hip_success_k;
    };
    api.module_launch_kernel = [](hip_function_handle_t, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                  unsigned, hip_stream_handle_t, void**,
                                  void**) { return hip_error_not_initialized_k; };
    return api;
}

/** A rewind neither reuses a page-locked chunk nor frees an outgrown one while either device of its
 *  executor may still write it, as a wait failed, and says so. On one device it asks for no wait
 *  behind a call that waited or an allocation the driver refused, nor to reuse device memory. */
void test_page_locked_chunks_outlive_failed_waits() noexcept {
    cuda_api_t api = stand_in_driver();
    struct {
        kernel_tables<cuda_module_t> cuda_kernels;
    } runtime;
    std::size_t scratch_limit = 0;
    std::array<int, 2> const devices {0, 1};
    auto [spawned, spawn_status] = cuda_executor_t::spawn(api, devices, {}, runtime, scratch_limit);
    if (failed(spawn_status)) return void(expect_true(false));
    gpu_executor_t executor {std::move(spawned)};
    gpu_arena_t arena = gpu_arena_t::in_ram_beside(executor);
    expect_true(succeeded(arena.clear(&executor)) && stand_in.chunks == 0u);

    u32_t const* const first = arena.allocate_pinned<u32_t>(4);
    expect_true(arena.contains_pinned(first) && arena.allocate_pinned<u32_t>(1u << 20) && stand_in.chunks == 2u);
    for (std::size_t device = 0; device != devices.size(); ++device) {
        std::size_t const waits = stand_in.waits;
        stand_in.refusing[device] = true;
        expect_equal(arena.clear(&executor), status_code_t::device_k);
        expect_true(arena.contains_pinned(first) && stand_in.chunks == 2u && stand_in.waits == waits + 2);
        stand_in.refusing[device] = false;
    }
    expect_true(succeeded(arena.clear(&executor)) && !arena.contains_pinned(first) && stand_in.chunks == 1u);
    expect_true(succeeded(arena.release()) && stand_in.chunks == 0u);

    auto [lone, lone_status] = cuda_executor_t::spawn(api, std::span {devices}.first(1), {}, runtime, scratch_limit);
    if (failed(lone_status)) return void(expect_true(false));
    gpu_executor_t alone {std::move(lone)};
    arena = gpu_arena_t::in_ram_beside(alone);
    std::size_t const waits = stand_in.waits;
    expect_true(!arena.allocate_pinned<u64_t>(1u << 29) && succeeded(arena.clear(&alone)));
    expect_equal(stand_in.waits, waits);
    expect_true(arena.allocate_pinned<u32_t>(4) && succeeded(arena.wait(&alone)));
    expect_true(succeeded(arena.clear(&alone)) && succeeded(arena.release()) && stand_in.chunks == 0u);
    expect_equal(stand_in.waits, waits + 1);

    arena = gpu_arena_t::on(alone);
    std::size_t const device_chunks = stand_in.device_chunks;
    expect_true(arena.allocate<u32_t>(4) && arena.allocate<u32_t>(1u << 20));
    stand_in.refusing[0] = true;
    expect_equal(arena.clear(&alone), status_code_t::device_k);
    expect_equal(stand_in.device_chunks, device_chunks + 2);
    stand_in.refusing[0] = false;
    expect_true(succeeded(arena.clear(&alone)) && stand_in.device_chunks == device_chunks + 1);
    expect_equal(stand_in.waits, waits + 3);
    expect_true(arena.allocate<u32_t>(4) && succeeded(arena.clear(&alone)) && stand_in.waits == waits + 3);
    expect_true(succeeded(arena.release()) && stand_in.device_chunks == device_chunks);
}

/** An arena copies on its own device, and a rewind and a close free its chunks there, whichever
 *  context the thread has current, and leave it that one, or none; the last device of the executor
 *  is not the arena's. */
void test_arenas_free_beside_a_foreign_context() noexcept {
    cuda_api_t api = stand_in_driver();
    struct {
        kernel_tables<cuda_module_t> cuda_kernels;
    } runtime;
    std::size_t scratch_limit = 0;
    std::array<int, 2> const devices {0, 1};
    auto [spawned, spawn_status] = cuda_executor_t::spawn(api, devices, {}, runtime, scratch_limit);
    if (failed(spawn_status)) return void(expect_true(false));
    gpu_executor_t executor {std::move(spawned)};
    std::size_t const device_chunks = stand_in.device_chunks;
    for (bool const hosted : {false, true})
        for (std::uintptr_t const mine : {std::uintptr_t(0), std::uintptr_t(7)}) {
            gpu_arena_t arena = hosted ? gpu_arena_t::in_ram_beside(executor) : gpu_arena_t::on(executor);
            u32_t const sent = 7;
            u32_t* const resident = arena.allocate<u32_t>(1u << 4);
            u32_t* const landed = arena.allocate_pinned<u32_t>(1u << 4);
            for (std::size_t const count : {1u << 12, 1u << 20})
                expect_true(arena.allocate<u32_t>(count) && (!hosted || arena.allocate_pinned<u32_t>(count)));
            expect_equal(stand_in.device_chunks, device_chunks + 3);
            stand_in.current_context = mine;
            expect_true(succeeded(arena.upload(&executor, resident, &sent, sizeof(sent))) && *resident == sent);
            stand_in.current_context = mine;
            expect_true(succeeded(arena.download(&executor, landed, resident, sizeof(sent))) == hosted);
            expect_true(!hosted || *landed == sent);
            stand_in.current_context = mine;
            expect_true(succeeded(arena.clear(&executor)) && stand_in.current_context == mine);
            expect_equal(stand_in.device_chunks, device_chunks + 1);
            expect_true(succeeded(arena.release()) && stand_in.current_context == mine);
            expect_true(stand_in.device_chunks == device_chunks && stand_in.chunks == 0u);
        }

    // Pages alone, rewound already, so nothing but their own free selects the device
    {
        gpu_arena_t arena = gpu_arena_t::in_ram_beside(executor);
        expect_true(arena.allocate_pinned<u32_t>(1u << 4) && succeeded(arena.clear(&executor)));
        stand_in.current_context = 0;
        expect_true(succeeded(arena.release()) && !stand_in.current_context && stand_in.chunks == 0u);
    }

    // A walk's context, as a plan dropped between calls leaves it behind
    {
        cuda_executor_t::stream_t const& stream = std::get<cuda_executor_t>(executor).stream(0);
        cuda_scratch_t::arena_t scratch {cuda_driver_allocator<> {&stream.handle.api(), 0}};
        cuda_scratch_t::traversal_context_t const context {cuda_arena_allocator_t {scratch, stream}};
        expect_true(stand_in.device_chunks > device_chunks);
        stand_in.current_context = 0;
    }
    expect_equal(stand_in.device_chunks, device_chunks);
    stand_in.current_context = 0;
    std::get<cuda_executor_t>(executor) = cuda_executor_t {};
    expect_true(stand_in.device_chunks == 0u && stand_in.chunks == 0u && !stand_in.current_context);
}

/** The executor @p spawned holds, checked to have opened. */
template <typename executor_type_>
executor_type_ opened(expected<executor_type_> spawned) noexcept {
    auto& [executor, status] = spawned;
    expect_equal(status, status_code_t::success_k);
    return std::move(executor);
}

/** Gives the first of two devices scratch it may still write as its waits fail, and expects the
 *  other one waited on and freed alone, however @p executor orders its work. */
template <typename executor_type_>
void check_scratch_outlives_a_failed_wait(executor_type_ executor) noexcept {
    if (!expect_equal(executor.size(), std::size_t {2})) return;
    std::size_t const chunks = stand_in.chunks, device_chunks = stand_in.device_chunks;
    for (std::size_t device : {1, 0})
        if (!expect_true(succeeded(reserve_scratch(executor.stream(device), 1u << 12, 1)))) return;
    typename executor_type_::scratch_t& scratch = executor.stream(0).memory;
    for (void const* address :
         {static_cast<void const*>(scratch.contexts.data()), static_cast<void const*>(scratch.arena.allocate(1, 1))})
        stand_in.kept[stand_in.kept_count++] = address;

    std::size_t const waits = stand_in.waits;
    stand_in.refusing[0] = true;
    expect_equal(executor.wait(), status_code_t::device_k);
    expect_equal(stand_in.waits, waits + 2);
    std::size_t const pinned = stand_in.chunks - chunks, resident = stand_in.device_chunks - device_chunks;
    executor = executor_type_ {};
    expect_true(pinned && stand_in.chunks == chunks + pinned / 2);
    expect_true(resident && stand_in.device_chunks == device_chunks + resident / 2);
    stand_in.refusing[0] = false;
    stand_in.chunks = chunks, stand_in.device_chunks = device_chunks;
}

/** A run a carve outgrew is rewound only once its device, the last of @p executor, finished,
 *  keeping its widest chunk, and keeps every chunk where that wait fails. */
template <typename executor_type_>
void check_outgrown_run_waits(executor_type_ executor) noexcept {
    std::size_t const last = executor.size() - 1, device_chunks = stand_in.device_chunks;
    typename executor_type_::stream_t& stream = executor.stream(last);
    auto const outgrow = [&]() noexcept {
        auto& run = stream.memory.arena;
        for (std::size_t const bytes : {run.capacity(), run.capacity() + 1})
            stand_in.kept[stand_in.kept_count++] = run.allocate(bytes, 1);
    };
    if (!expect_true(succeeded(stream.bind()) && succeeded(reserve_scratch(stream, 1u << 12)))) return;
    outgrow();
    std::size_t const waits = stand_in.waits;
    expect_equal(stand_in.device_chunks, device_chunks + 2);
    expect_true(succeeded(reserve_scratch(stream, 1u << 12)));
    expect_true(stand_in.waits == waits + 1 && stand_in.device_chunks == device_chunks + 1);
    expect_true(succeeded(reserve_scratch(stream, 1u << 12)) && stand_in.waits == waits + 1);

    outgrow();
    stand_in.refusing[last] = true;
    expect_equal(reserve_scratch(stream, 1u << 12), status_code_t::device_k);
    stand_in.refusing[last] = false;
    expect_true(stand_in.device_chunks == device_chunks + 2 && !stream.memory.arena.capacity());
    stand_in.device_chunks = device_chunks;
}

/** A failed wait on a stream, owned or the device's legacy one, frees and unpins nothing its device
 *  may still write, and leaves no other device unwaited. */
void test_scratch_outlives_failed_waits() noexcept {
    cuda_api_t cuda = stand_in_driver();
    hip_api_t hip = stand_in_runtime();
    struct {
        kernel_tables<cuda_module_t> cuda_kernels;
        kernel_tables<hip_module_t> hip_kernels;
    } runtime;
    std::size_t scratch_limit = 0;
    std::array<int, 2> const devices {0, 1};
    check_scratch_outlives_a_failed_wait(opened(cuda_executor_t::spawn(cuda, devices, {}, runtime, scratch_limit)));
    check_scratch_outlives_a_failed_wait(opened(on_default_streams(cuda, devices, runtime, scratch_limit)));
    check_scratch_outlives_a_failed_wait(opened(hip_executor_t::spawn(hip, devices, {}, runtime, scratch_limit)));
    check_scratch_outlives_a_failed_wait(opened(on_default_streams(hip, devices, runtime, scratch_limit)));
    for (std::size_t const count : {1, 2}) {
        std::span<int const> const used = std::span {devices}.first(count);
        check_outgrown_run_waits(opened(cuda_executor_t::spawn(cuda, used, {}, runtime, scratch_limit)));
        check_outgrown_run_waits(opened(hip_executor_t::spawn(hip, used, {}, runtime, scratch_limit)));
    }
    stand_in.current_context = 0;
}

/** Closes an executor over a stream it opened, then one over a caller's, on the third device, as
 *  the first two have the handles of default streams, and last names the caller's stream beside a
 *  device it does not sit on. */
template <typename executor_type_, typename api_type_, typename runtime_type_>
void check_only_opened_streams_are_destroyed(api_type_& api, runtime_type_& runtime) noexcept {
    std::size_t scratch_limit = 0;
    std::array<int, 1> const devices {2};
    std::array<void*, 1> const streams {reinterpret_cast<void*>(std::uintptr_t(3))};
    std::size_t const destroyed = stand_in.destroyed;
    opened(executor_type_::spawn(api, devices, {}, runtime, scratch_limit));
    expect_equal(stand_in.destroyed, destroyed + 1);
    {
        executor_type_ executor = opened(executor_type_::spawn(api, devices, streams, runtime, scratch_limit));
        expect_true(succeeded(reserve_scratch(executor.stream(0), 1u << 12, 1)));
    }
    expect_equal(stand_in.destroyed, destroyed + 1);
    expect_true(!stand_in.undrained && !stand_in.device_chunks);

    std::array<int, 1> const elsewhere {1};
    stand_in.open[1] = false;
    expect_equal(executor_type_::spawn(api, elsewhere, streams, runtime, scratch_limit).status,
                 status_code_t::config_mismatch_k);
    expect_true(!stand_in.open[1]);
}

/** An executor destroys the stream it opened once, and leaves nothing queued on one the caller
 *  lent, not even the frees of its own scratch, while a refused one opens no device. */
void test_adopted_streams_stay_the_callers() noexcept {
    cuda_api_t cuda = stand_in_driver();
    hip_api_t hip = stand_in_runtime();
    struct {
        kernel_tables<cuda_module_t> cuda_kernels;
        kernel_tables<hip_module_t> hip_kernels;
    } runtime;
    check_only_opened_streams_are_destroyed<cuda_executor_t>(cuda, runtime);
    check_only_opened_streams_are_destroyed<hip_executor_t>(hip, runtime);
    stand_in.current_context = 0;
}

/** One shard per device of a stand-in driver, holding just what @c vram_shard_fanout asks of a
 *  tower's shards, whose walks need no scratch beyond what a submission carves. */
template <typename vendor_type_>
struct stand_in_shards {
    using key_t = u64_t;
    using node_id_t = u32_t;
    using executor_t = typename vendor_type_::executor_t;
    struct index_t {
        using traversal_context_t = typename executor_t::scratch_t::traversal_context_t;
        using distance_t = f32_t;
        struct search_result_t {
            std::size_t count = 0, visited_members = 0, computed_distances = 0, restarts = 0;
            std::size_t tail_compactions = 0, tail_dropped = 0, visited_saturations = 0;
        };
        struct specs_t {
            int ordinal = 0;
        };
        typename vendor_type_::api_t const* driver = nullptr;
        specs_t specs;

        typename vendor_type_::api_t const& api() const noexcept { return *driver; }
        specs_t const& device_specs() const noexcept { return specs; }
    };
    struct shard_t {
        index_t const* index = nullptr;
    };

    std::array<index_t, 2> indexes {};
    std::size_t count = 0;

    std::size_t size() const noexcept { return count; }
    shard_t operator[](std::size_t shard) const noexcept { return {&indexes[shard]}; }
    expected<std::size_t> snapshot(std::span<node_id_t> watermarks) const noexcept {
        if (watermarks.size() != count) return {0, status_code_t::shape_mismatch_k};
        for (node_id_t& watermark : watermarks) watermark = 1;
        return {count, status_code_t::success_k};
    }
};

/** Runs one batch over @p shards that carves outputs for each on its device's stream, copies the
 *  second shard's into the first one's and merges there, answering its status and the outputs. */
template <typename vendor_type_>
expected<std::array<void*, 2>> run_stand_in_batch(stand_in_shards<vendor_type_> const& shards,
                                                  typename vendor_type_::executor_t& executor) noexcept {
    vram_shard_fanout<stand_in_shards<vendor_type_>, vendor_type_> fanout {shards, executor};
    if (status_t const begun = fanout.begin(1, 1); failed(begun)) return {{}, begun};
    constexpr std::size_t outputs_k = 1u << 12;
    std::array<void*, 2> outputs {};
    auto const submit = [&](std::size_t shard, auto& traversal, u32_t) noexcept -> status_t {
        outputs[shard] = traversal.allocator().allocate(outputs_k);
        if (!outputs[shard]) return status_code_t::out_of_memory_k;
        if (!shard) return status_code_t::success_k;
        return fanout.copy_across(shard, outputs[0], outputs[shard], 1);
    };
    status_t const awaited =
        fanout.await_submitted(fanout.submit_every_shard(outputs_k, submit, fanout.merge_nothing)).status;
    return {outputs, awaited};
}

/** A batch over two shards, on one device or on two, whose second is asked how it ended, as the
 *  first one's wait succeeds whether or not it failed: a failure reaches the caller, frees and
 *  reuses nothing a device may still write, and leaves the executor serving the next batch. */
template <typename vendor_type_>
void check_batch_sees_every_device_fail(typename vendor_type_::api_t const& api,
                                        typename vendor_type_::executor_t executor) noexcept {
    std::size_t const last = executor.size() - 1;
    stand_in_shards<vendor_type_> shards {{{{&api, {0}}, {&api, {static_cast<int>(last)}}}}, 1};
    std::size_t const polls = stand_in.polls;
    expect_equal(run_stand_in_batch(shards, executor).status, status_code_t::success_k);
    expect_equal(stand_in.polls, polls);
    shards.count = 2;
    expect_equal(run_stand_in_batch(shards, executor).status, status_code_t::success_k);
    expect_equal(stand_in.polls, polls + last);
    // Where `malloc` aligned the first run's chunk too little, this one drops it for a wider one.
    auto const [warm, warm_status] = run_stand_in_batch(shards, executor);
    expect_equal(warm_status, status_code_t::success_k);

    std::size_t const chunks = stand_in.chunks, device_chunks = stand_in.device_chunks;
    for (void const* address : warm) stand_in.kept[stand_in.kept_count++] = address;
    for (std::size_t device = 0; device != executor.size(); ++device)
        stand_in.kept[stand_in.kept_count++] = executor.stream(device).memory.contexts.data();
    stand_in.refusing[last] = true;
    auto const [failing, failing_status] = run_stand_in_batch(shards, executor);
    stand_in.refusing[last] = false;
    expect_equal(failing_status, status_code_t::device_k);
    expect_true(failing == warm && stand_in.chunks == chunks && stand_in.device_chunks == device_chunks);
    for (std::size_t device = 0; device != executor.size(); ++device)
        expect_true(!executor.stream(device).memory.contexts.size() &&
                    !executor.stream(device).memory.arena.capacity());

    auto const [next, next_status] = run_stand_in_batch(shards, executor);
    expect_equal(next_status, status_code_t::success_k);
    for (std::size_t shard : {0, 1}) expect_true(next[shard] && next[shard] != failing[shard]);
    expect_true(stand_in.device_chunks > device_chunks);
}

/** An arena given up keeps its chunks allocated, grows anew, and then frees only what it grew. */
void check_abandoned_arena(gpu_arena_t arena) noexcept {
    std::size_t const chunks = stand_in.chunks, device_chunks = stand_in.device_chunks;
    u32_t const* const lost = arena.allocate<u32_t>(4);
    u32_t const* const lost_pages = arena.allocate_pinned<u32_t>(4);
    stand_in.kept[stand_in.kept_count++] = lost, stand_in.kept[stand_in.kept_count++] = lost_pages;
    std::size_t const kept = stand_in.chunks - chunks, waits = stand_in.waits;
    arena.abandon();
    expect_true(stand_in.waits == waits && stand_in.device_chunks == device_chunks + 1);
    expect_true(arena.allocate<u32_t>(4) != lost && !arena.contains_pinned(lost_pages));
    expect_true(succeeded(arena.release()));
    expect_true(stand_in.device_chunks == device_chunks + 1 && stand_in.chunks == chunks + kept);
}

void test_batches_see_every_device_fail() noexcept {
    cuda_api_t cuda = stand_in_driver();
    hip_api_t hip = stand_in_runtime();
    struct {
        kernel_tables<cuda_module_t> cuda_kernels;
        kernel_tables<hip_module_t> hip_kernels;
    } runtime;
    std::size_t scratch_limit = 0;
    std::array<int, 2> const devices {0, 1};
    for (std::size_t const count : {1, 2}) {
        std::span<int const> const used = std::span {devices}.first(count);
        check_batch_sees_every_device_fail<cuda_vendor_t>(
            cuda, opened(cuda_executor_t::spawn(cuda, used, {}, runtime, scratch_limit)));
        check_batch_sees_every_device_fail<hip_vendor_t>(
            hip, opened(hip_executor_t::spawn(hip, used, {}, runtime, scratch_limit)));
    }
    {
        gpu_executor_t executor {opened(cuda_executor_t::spawn(cuda, devices, {}, runtime, scratch_limit))};
        check_abandoned_arena(gpu_arena_t::on(executor));
        check_abandoned_arena(gpu_arena_t::in_ram_beside(executor));
    }
    stand_in.chunks = stand_in.device_chunks = 0;
    stand_in.current_context = 0;
}

/** A context of @p executor dropped with pinned results waits for the copies into them, and leaves
 *  them and the run it carved from, as a plan's, allocated where that wait fails. */
template <typename executor_type_>
void check_dropped_context_waits(executor_type_ executor) noexcept {
    using scratch_t = typename executor_type_::scratch_t;
    if (!expect_equal(executor.size(), std::size_t {1})) return;
    typename executor_type_::stream_t& stream = executor.stream(0);
    std::size_t const chunks = stand_in.chunks, device_chunks = stand_in.device_chunks;
    for (bool const failing : {false, true}) {
        std::size_t const waits = stand_in.waits;
        {
            typename scratch_t::arena_t run {stream.memory.arena.upstream()};
            typename scratch_t::traversal_context_t context {
                typename scratch_t::traversal_context_t::allocator_t {run, stream}};
            std::size_t const slots = stand_in.chunks;
            if (!expect_true(succeeded(context.results.entries_.resize_uninitialized(4)))) return;
            expect_equal(stand_in.chunks, slots + 1);
            void const* const carved = context.allocator().allocate(1);
            if (failing)
                stand_in.kept[stand_in.kept_count++] = context.results.data(),
                stand_in.kept[stand_in.kept_count++] = carved;
            stand_in.refusing[0] = failing;
        }
        stand_in.refusing[0] = false;
        expect_equal(stand_in.waits, waits + 1);
        expect_equal(stand_in.device_chunks, device_chunks + failing);
        // The slots a context borrows stay with the stream
        expect_equal(stand_in.chunks, chunks + (failing ? 2 : 1));
    }
    stand_in.chunks -= 1, stand_in.device_chunks -= 1;
}

void test_dropped_contexts_wait_for_their_results() noexcept {
    cuda_api_t cuda = stand_in_driver();
    hip_api_t hip = stand_in_runtime();
    struct {
        kernel_tables<cuda_module_t> cuda_kernels;
        kernel_tables<hip_module_t> hip_kernels;
    } runtime;
    std::size_t scratch_limit = 0;
    std::array<int, 1> const devices {0};
    check_dropped_context_waits(opened(cuda_executor_t::spawn(cuda, devices, {}, runtime, scratch_limit)));
    check_dropped_context_waits(opened(hip_executor_t::spawn(hip, devices, {}, runtime, scratch_limit)));
    stand_in.current_context = 0;
}

/** Pages the driver of @p executor refuses to unpin stay mapped, and an arena whose free it refuses
 *  says so as it closes. */
template <typename pinned_allocator_type_, typename executor_type_>
void check_refused_frees_reported(executor_type_ spawned) noexcept {
    if (!expect_equal(spawned.size(), std::size_t {1}) || !expect_true(succeeded(spawned.stream(0).bind()))) return;
    std::size_t const chunks = stand_in.chunks, device_chunks = stand_in.device_chunks;
    status_t refused;
    pinned_allocator_type_ pages {spawned.stream(0).handle.api(), 0, &refused};
    byte_t* const page = pages.allocate(1);
    if (!expect_true(page && stand_in.chunks == chunks + 1)) return;
    stand_in.refusing_frees = true;
    pages.deallocate(page, 1);
    expect_equal(refused, status_code_t::device_k);
    page[0] = byte_t {1};
    stand_in.refusing_frees = false;
    pages.deallocate(page, 1);
    expect_equal(stand_in.chunks, chunks);

    refused = {};
    gpu_executor_t executor {std::move(spawned)};
    gpu_arena_t arena = gpu_arena_t::on(executor, &refused);
    stand_in.kept[stand_in.kept_count++] = arena.allocate<u32_t>(4);
    stand_in.refusing_frees = true;
    expect_equal(arena.release(), status_code_t::device_k);
    expect_equal(stand_in.device_chunks, device_chunks + 1);
    stand_in.refusing_frees = false;
    stand_in.device_chunks = device_chunks;
}

void test_refused_frees_reported() noexcept {
    cuda_api_t cuda = stand_in_driver();
    hip_api_t hip = stand_in_runtime();
    cuda.memory_domains[0] = hip.memory_domains[0] = 0;
    struct {
        kernel_tables<cuda_module_t> cuda_kernels;
        kernel_tables<hip_module_t> hip_kernels;
    } runtime;
    std::size_t scratch_limit = 0;
    std::array<int, 1> const devices {0};
    check_refused_frees_reported<cuda_pinned_allocator_t>(
        opened(cuda_executor_t::spawn(cuda, devices, {}, runtime, scratch_limit)));
    check_refused_frees_reported<hip_pinned_allocator_t>(
        opened(hip_executor_t::spawn(hip, devices, {}, runtime, scratch_limit)));

    // An arena whose device cannot be selected keeps its chunks, even as it dies
    gpu_executor_t executor {opened(cuda_executor_t::spawn(cuda, devices, {}, runtime, scratch_limit))};
    status_t refused;
    gpu_arena_t arena = gpu_arena_t::on(executor, &refused);
    stand_in.kept[stand_in.kept_count++] = arena.allocate<u32_t>(4);
    std::size_t const device_chunks = stand_in.device_chunks;
    auto const select = std::exchange(cuda.set_current_context,
                                      [](cuda_context_handle_t) { return cuda_error_not_initialized_k; });
    expect_equal(arena.release(), status_code_t::device_k);
    expect_equal(stand_in.device_chunks, device_chunks);
    cuda.set_current_context = select;
    stand_in.device_chunks = device_chunks - 1;
    stand_in.current_context = 0;
}

/** What a spawn over a stand-in opens its streams' kernels from. */
struct stand_in_kernels_t {
    kernel_tables<cuda_module_t> cuda_kernels;
    kernel_tables<hip_module_t> hip_kernels;
};

/** An arena of @p executor with one chunk in each memory its devices write, as the calls of C make
 *  and fill one, or the status refusing it. */
expected<usearch_arena_t> stand_in_arena(usearch_executor_handle_t& executor, usearch_residency_t residency) noexcept {
    usearch_arena_t arena = nullptr;
    usearch_outcome_t outcome {};
    usearch_arena_init_t arguments {};
    arguments.arena = &arena, arguments.executor = &executor, arguments.residency = residency;
    arguments.outcome = &outcome;
    run_alone<&serve_arena_init>(&arguments);
    if (!arena) return {nullptr, static_cast<status_code_t>(outcome.status)};
    void const* const written = carve<u32_t>(arena->device_memory, 4);
    void const* const landed = residency == usearch_residency_ram_k ? carve<u32_t>(host_pages_t {*arena}, 4) : written;
    expect_true(written && landed);
    stand_in.kept[stand_in.kept_count++] = written, stand_in.kept[stand_in.kept_count++] = landed;
    return {arena, status_code_t::success_k};
}

/** An executor closed under an open arena, its outputs held, is done with the caller's stream as
 *  the close returns, while the arena still names its GPU, keeps its memory until the hold ends,
 *  and then frees it once, naming no stream. No new arena opens. */
template <typename executor_type_, typename api_type_>
void check_arenas_outlive_their_executor(api_type_& api, stand_in_kernels_t& runtime) noexcept {
    std::size_t scratch_limit = 0;
    std::array<int, 1> const devices {2};
    std::array<void*, 1> const callers_stream {reinterpret_cast<void*>(std::uintptr_t(3))};
    bool const on_nvidia = executor_type_::vendor_k == gpu_vendor_t::nvidia_k;
    stand_in.open[2] = true; // as the stream's owner left it
    for (usearch_residency_t const residency : {usearch_residency_vram_k, usearch_residency_ram_k}) {
        usearch_executor_handle_t executor;
        executor.residency.emplace<gpu_executor_t>(
            opened(executor_type_::spawn(api, devices, callers_stream, runtime, scratch_limit)));
        auto const [arena, arena_status] = stand_in_arena(executor, residency);
        if (!expect_equal(arena_status, status_code_t::success_k)) return;
        std::size_t const destroyed = stand_in.destroyed;
        expect_equal(hold_arena_outputs(arena), status_code_t::success_k);
        expect_equal(close_executor(&executor), status_code_t::success_k);
        expect_equal(stand_in.destroyed, destroyed);
        stand_in.dead = callers_stream[0], stand_in.misuses = 0;
        expect_equal(stand_in_arena(executor, residency).status, status_code_t::uninitialized_k);

        bool const in_ram = residency == usearch_residency_ram_k;
        expect_equal(arena->arrow_device.type, in_ram ? (on_nvidia ? ARROW_DEVICE_CUDA_HOST : ARROW_DEVICE_ROCM_HOST)
                                                      : (on_nvidia ? ARROW_DEVICE_CUDA : ARROW_DEVICE_ROCM));
        expect_equal(arena->arrow_device.ordinal, std::int64_t {2});
        expect_equal(close_arena(arena), status_code_t::contended_k);
        expect_true(stand_in.device_chunks == 1u && stand_in.chunks == std::size_t {in_ram});
        release_arena_outputs(arena);
        expect_equal(close_arena(arena), status_code_t::success_k);
        expect_true(!stand_in.device_chunks && !stand_in.chunks && !stand_in.misuses);
        free_arena(arena);
        stand_in.dead = nullptr;
    }
}

void test_arenas_outlive_their_executor() noexcept {
    cuda_api_t cuda = stand_in_driver();
    hip_api_t hip = stand_in_runtime();
    stand_in_kernels_t runtime;
    check_arenas_outlive_their_executor<cuda_executor_t>(cuda, runtime);
    check_arenas_outlive_their_executor<hip_executor_t>(hip, runtime);
    stand_in.current_context = 0;
}

/** Two devices write one arena. It is freed only once both finished, however the first ended, and
 *  one freed after a close that failed to drain, and said so once, keeps its memory, though every
 *  later wait would succeed, asking the devices nothing again. */
template <typename executor_type_, typename api_type_>
void check_failed_drains_keep_arenas(api_type_& api, stand_in_kernels_t& runtime) noexcept {
    std::size_t scratch_limit = 0;
    std::array<int, 2> const devices {0, 1};
    usearch_executor_handle_t executor;
    executor.residency.emplace<gpu_executor_t>(opened(executor_type_::spawn(api, devices, {}, runtime, scratch_limit)));
    std::array<usearch_arena_t, 3> arenas {};
    for (usearch_arena_t& arena : arenas) {
        auto const [opened_arena, arena_status] = stand_in_arena(executor, usearch_residency_ram_k);
        if (!expect_equal(arena_status, status_code_t::success_k)) return;
        arena = opened_arena;
    }
    std::size_t waits = stand_in.waits;
    expect_equal(close_arena(arenas[0]), status_code_t::success_k);
    expect_true(stand_in.waits == waits + 2 && stand_in.chunks == 2u && stand_in.device_chunks == 2u);

    std::size_t const chunks = stand_in.chunks, device_chunks = stand_in.device_chunks;
    stand_in.refusing[1] = true;
    expect_equal(close_arena(arenas[1]), status_code_t::device_k);
    expect_true(stand_in.waits == waits + 4 && stand_in.chunks == chunks && stand_in.device_chunks == device_chunks);

    expect_equal(close_executor(&executor), status_code_t::device_k);
    expect_equal(close_executor(&executor), status_code_t::success_k);
    stand_in.refusing[1] = false;
    waits = stand_in.waits;
    expect_equal(close_arena(arenas[2]), status_code_t::device_k);
    expect_true(stand_in.waits == waits && stand_in.chunks == chunks && stand_in.device_chunks == device_chunks);
    for (usearch_arena_t const arena : arenas) free_arena(arena);
    stand_in.chunks = stand_in.device_chunks = 0;
}

/** The last of @p count devices fails the drain of a close, or one before it, and answers every
 *  later wait: no scratch is freed as the streams die, as each device may still write its own and
 *  the first one's. */
template <typename executor_type_, typename api_type_>
void check_failed_drains_keep_scratch(api_type_& api, stand_in_kernels_t& runtime, std::size_t count) noexcept {
    std::size_t scratch_limit = 0;
    std::array<int, 2> const devices {0, 1};
    for (bool const before_the_close : {false, true}) {
        usearch_executor_handle_t executor;
        executor.residency.emplace<gpu_executor_t>(
            opened(executor_type_::spawn(api, std::span {devices}.first(count), {}, runtime, scratch_limit)));
        executor_type_& gpus = *residency_executor<executor_type_>(executor);
        for (std::size_t position = 0; position != count; ++position) {
            typename executor_type_::stream_t& stream = gpus.stream(position);
            if (!expect_true(succeeded(stream.bind()) && succeeded(reserve_scratch(stream, 1u << 12, 1)))) return;
            stand_in.kept[stand_in.kept_count++] = stream.memory.contexts.data();
            stand_in.kept[stand_in.kept_count++] = stream.memory.arena.allocate(1, 1);
        }
        std::size_t const chunks = stand_in.chunks, device_chunks = stand_in.device_chunks;
        stand_in.recovering = stand_in.refusing[count - 1] = true;
        if (before_the_close) {
            usearch_outcome_t outcome {};
            usearch_executor_drain_t draining {&executor, &outcome, usearch_mood_parked_k};
            run_alone<&serve_executor_drain>(&draining);
            expect_equal(outcome.status, usearch_status_device_k);
        }
        expect_equal(close_executor(&executor), before_the_close ? status_code_t::success_k : status_code_t::device_k);
        expect_true(chunks && stand_in.chunks == chunks && device_chunks && stand_in.device_chunks == device_chunks);
        stand_in.recovering = false;
        stand_in.chunks = stand_in.device_chunks = 0;
    }
}

/** Where the last @ref serve_filling_call wrote: its arena and the run of each stream. */
static struct {
    void const* outputs = nullptr;
    std::array<void const*, 2> runs {};
} filled;

/** The body of a call writing its arena and the scratch of every GPU, which it waits for, or leaves
 *  to the first stream when deferred. */
template <typename executor_type_>
static prepared_call_t serve_filling_call(usearch_dense_get_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_arena_handle_t* const arena = rewind_arena(arguments.arena, arguments.executor,
                                                       arguments.arena->residency(), {}, &prepared.outcome);
    if (!expect_true(arena != nullptr)) return prepared;
    executor_type_& gpus = *residency_executor<executor_type_>(*arguments.executor);
    stand_in.kept[stand_in.kept_count++] = filled.outputs = carve<u32_t>(arena->device_memory, 4);
    for (std::size_t position = 0; position != gpus.size(); ++position) {
        typename executor_type_::stream_t& stream = gpus.stream(position);
        expect_true(succeeded(stream.bind()) && succeeded(reserve_scratch(stream, 1u << 12, 1)));
        stand_in.kept[stand_in.kept_count++] = filled.runs[position] = stream.memory.arena.allocate(1, 1);
        stand_in.kept[stand_in.kept_count++] = stream.memory.contexts.data();
    }
    if (arguments.completion == usearch_completion_deferred_k) prepared.lead = &gpus.stream(0);
    propagate_error(prepared.lead.index() ? status_t {} : gpus.wait(), &prepared.outcome);
    return prepared;
}

/** A call one of @p count devices failed, waited for or finished by its stream, gives up its arena,
 *  and the next call writes neither that nor the scratch while the device still refuses waits. */
template <typename executor_type_, typename api_type_>
void check_failed_calls_reuse_nothing(api_type_& api, stand_in_kernels_t& runtime, std::size_t count) noexcept {
    std::size_t scratch_limit = 0;
    std::array<int, 2> const devices {0, 1};
    for (usearch_completion_t const completion : {usearch_completion_blocking_k, usearch_completion_deferred_k}) {
        usearch_executor_handle_t executor;
        executor.residency.emplace<gpu_executor_t>(
            opened(executor_type_::spawn(api, std::span {devices}.first(count), {}, runtime, scratch_limit)));
        auto const [arena, arena_status] = stand_in_arena(executor, usearch_residency_vram_k);
        if (!expect_equal(arena_status, status_code_t::success_k)) return;
        usearch_outcome_t outcome {};
        usearch_rows_view_t vectors {};
        std::size_t written = 0;
        usearch_dense_get_t call {};
        call.executor = &executor, call.arena = arena, call.outcome = &outcome, call.completion = completion;
        call.vectors = &vectors, call.written = &written;
        route<&serve_filling_call<executor_type_>>(&call);
        expect_equal(outcome.status, usearch_status_success_k);

        // Only the first stream finishes a call, so only its device can fail a deferred one
        std::size_t const failing = completion == usearch_completion_deferred_k ? 0 : count - 1;
        auto const warm = filled;
        stand_in.refusing[failing] = true;
        route<&serve_filling_call<executor_type_>>(&call);
        expect_equal(outcome.status, usearch_status_device_k);
        expect_true(filled.outputs == warm.outputs && filled.runs == warm.runs);
        expect_true(!arena->device_memory.capacity());
        std::size_t const device_chunks = stand_in.device_chunks;
        route<&serve_filling_call<executor_type_>>(&call);
        expect_equal(outcome.status, usearch_status_device_k);
        expect_true(filled.outputs != warm.outputs && stand_in.device_chunks > device_chunks);
        for (std::size_t position = 0; position != count; ++position)
            expect_true(filled.runs[position] != warm.runs[position]);
        stand_in.refusing[failing] = false;

        route<&serve_filling_call<executor_type_>>(&call);
        expect_equal(outcome.status, usearch_status_success_k);
        expect_equal(close_arena(arena), status_code_t::device_k);
        free_arena(arena);
        expect_equal(close_executor(&executor), status_code_t::success_k);
        stand_in.chunks = stand_in.device_chunks = 0;
    }
}

/** An arena of Apple's unified memory given up after a failure says so as it closes, though Metal
 *  frees it all. */
void check_given_up_metal_arena() noexcept {
    struct {
        struct {
            metal_context_t* context() const noexcept { return nullptr; }
        } handle;
        std::size_t ordinal = 0;
    } const stream;
    usearch_arena_handle_t arena;
    arena.device_memory.arena.emplace<metal_unified_arena_t>(stream);
    abandon_arena(arena);
    expect_equal(close_arena(&arena), status_code_t::device_k);
}

void test_failed_devices_keep_their_memory() noexcept {
    cuda_api_t cuda = stand_in_driver();
    hip_api_t hip = stand_in_runtime();
    stand_in_kernels_t runtime;
    check_failed_drains_keep_arenas<cuda_executor_t>(cuda, runtime);
    check_failed_drains_keep_arenas<hip_executor_t>(hip, runtime);
    for (std::size_t const count : {1, 2}) {
        check_failed_drains_keep_scratch<cuda_executor_t>(cuda, runtime, count);
        check_failed_drains_keep_scratch<hip_executor_t>(hip, runtime, count);
        check_failed_calls_reuse_nothing<cuda_executor_t>(cuda, runtime, count);
        check_failed_calls_reuse_nothing<hip_executor_t>(hip, runtime, count);
    }
    check_given_up_metal_arena();
    stand_in.current_context = 0;
}

/** The arena @ref serve_freeing_handler frees, and where it meets the thread closing its
 *  executor. */
static struct {
    usearch_arena_t arena = nullptr;
    std::barrier<>* meeting = nullptr;
} freed_by_handler;

/** The body of a call whose handler, once a close of the executor began, which waits for this very
 *  call, finds the executor closed to a follow and frees another arena of it. */
static prepared_call_t serve_freeing_handler(usearch_dense_get_t& arguments) noexcept {
    freed_by_handler.meeting->arrive_and_wait();
    while (!host_verbs().closed(&arguments.executor->lifetime)) std::this_thread::yield();
    usearch_outcome_t followed {};
    usearch_executor_follow_t follow {};
    follow.executor = arguments.executor, follow.stream = &followed, follow.outcome = &followed;
    run_alone<&serve_executor_follow>(&follow);
    expect_equal(followed.status, usearch_status_uninitialized_k);
    free_arena(freed_by_handler.arena);
    return {{usearch_status_success_k, nullptr}};
}

/** Of two threads closing one executor, neither returns before its streams were drained and
 *  destroyed, once each. A handler freeing an arena as another thread closes its call's executor
 *  frees it, and neither waits forever. */
template <typename executor_type_, typename api_type_>
void check_racing_closes(api_type_& api, stand_in_kernels_t& runtime) noexcept {
    std::size_t scratch_limit = 0;
    std::array<int, 2> const devices {0, 1};
    std::size_t const destroyed = stand_in.destroyed;
    {
        usearch_executor_handle_t executor;
        executor.residency.emplace<gpu_executor_t>(
            opened(executor_type_::spawn(api, devices, {}, runtime, scratch_limit)));
        std::barrier<> draining {2};
        stand_in.meeting = &draining;
        std::jthread const first {
            [&]() noexcept { expect_equal(close_executor(&executor), status_code_t::success_k); }};
        draining.arrive_and_wait(); // the first close holds the release now
        expect_equal(close_executor(&executor), status_code_t::success_k);
        expect_equal(stand_in.destroyed, destroyed + 2);
    }
    usearch_executor_handle_t executor;
    executor.residency.emplace<gpu_executor_t>(opened(executor_type_::spawn(api, devices, {}, runtime, scratch_limit)));
    std::barrier<> closing {2};
    auto const [arena, arena_status] = stand_in_arena(executor, usearch_residency_ram_k);
    if (!expect_equal(arena_status, status_code_t::success_k)) return;
    freed_by_handler = {arena, &closing};
    usearch_outcome_t outcome {};
    usearch_rows_view_t vectors {};
    std::size_t written = 0;
    usearch_dense_get_t call {};
    call.executor = &executor, call.outcome = &outcome, call.vectors = &vectors, call.written = &written;
    {
        std::jthread const closer {[&]() noexcept {
            closing.arrive_and_wait();
            expect_equal(close_executor(&executor), status_code_t::success_k);
        }};
        route<&serve_freeing_handler>(&call);
        expect_equal(outcome.status, usearch_status_success_k);
    }
    expect_equal(stand_in.destroyed, destroyed + 4);
    expect_true(!stand_in.device_chunks && !stand_in.chunks);
}

void test_racing_closes() noexcept {
    cuda_api_t cuda = stand_in_driver();
    hip_api_t hip = stand_in_runtime();
    stand_in_kernels_t runtime;
    check_racing_closes<cuda_executor_t>(cuda, runtime);
    check_racing_closes<hip_executor_t>(hip, runtime);
    stand_in.current_context = 0;
}

/** A stream whose record finds no memory is destroyed once when the executor opened it, and left
 *  alone when it is the caller's. */
template <typename executor_type_, typename opened_stream_type_, typename stream_type_, typename api_type_>
void check_refused_records(api_type_& api) noexcept {
    using record_t = typename executor_type_::stream_t;
    allocation_ledger_t ledger;
    ledger.byte_budget = 0;
    std::size_t const destroyed = stand_in.destroyed;
    stand_in.current_context = 3;
    {
        auto [opening, open_status] = opened_stream_type_::open(api);
        expect_equal(open_status, status_code_t::success_k);
        expect_true(!allocate_unique<record_t>(counting_allocator_t {ledger}, std::size_t {2}, std::move(opening)));
    }
    expect_equal(stand_in.destroyed, destroyed + 1);
    stream_type_ const callers_stream {api, {}};
    expect_true(!allocate_unique<record_t>(counting_allocator_t {ledger}, std::size_t {2}, callers_stream));
    expect_true(stand_in.destroyed == destroyed + 1 && ledger.refusals == 2u);
}

void test_refused_stream_records() noexcept {
    cuda_api_t cuda = stand_in_driver();
    hip_api_t hip = stand_in_runtime();
    check_refused_records<cuda_executor_t, cuda_opened_stream_t, cuda_stream_t>(cuda);
    check_refused_records<hip_executor_t, hip_opened_stream_t, hip_stream_t>(hip);
    stand_in.current_context = 0;
}

static_assert(closer_ranked(1.0, 1u, 0x1.0000000000001p0, 0u) && closer_ranked(16777216u, 1u, 16777217u, 0u),
              "Narrowing distances to F32 would turn distinct scores into ID ties");

/** The extra head folds into group zero and each key reaches the merged ranks once. */
template <u32_t head_groups_>
void test_ram_head_groups_frontier() noexcept {
    struct queue_sizes_t {
        std::size_t results, frontier;
    };
    using nearest_t = sorted_buffer<scored_node_t, usearch::dense::closer_scored_node_t>;
    using unexpanded_t = max_heap_dary<8, scored_node_t, usearch::dense::further_scored_node_t>;
    using frontier_t = ram_head_groups_frontier<nearest_t, unexpanded_t, growing_hash_set<u32_t>, head_groups_>;

    constexpr std::size_t heads_k = head_groups_ + 1, expansion_k = 2 * head_groups_;
    constexpr std::array<scored_node_t, 4> reversed {{{3, 0}, {2, 0}, {1, 0}, {0, 0}}};
    constexpr std::size_t lanes_k = max_of(heads_k, reversed.size());
    frontier_t frontier {global_allocator, global_allocator};
    if (!expect_true(succeeded(frontier.reserve(queue_sizes_t {reversed.size(), lanes_k}, lanes_k)))) return;
    typename frontier_t::head_group_t& first = frontier.groups[0];
    std::vector<scored_node_t> emitted;
    auto const emit = [&](scored_node_t key) noexcept { return emitted.push_back(key), true; };

    std::array<scored_node_t, heads_k> scored {};
    std::array<distance_t, heads_k * lanes_k> storage {};
    nk::matrix_span<distance_t> dots {storage.data(), heads_k, lanes_k};
    for (u32_t head = 0; head != heads_k; ++head) scored[head] = {head, 0}, dots[head, head] = 1;
    dots[head_groups_, head_groups_] = 2;
    frontier.clear(heads_k, expansion_k);
    expect_equal(frontier.groups_count, std::size_t {head_groups_});
    expect_equal(frontier.group_breadth, std::size_t {2});
    if (!expect_true(succeeded(frontier.rank(scored, dots)))) return;
    expect_equal(first.nearest_keys[0].node_id, head_groups_);
    expect_equal(first.nearest_keys[1].node_id, 0u);
    for (u32_t group = 1; group != head_groups_; ++group)
        expect_equal(frontier.groups[group].nearest_keys[0].node_id, group);
    frontier.for_each_rank(emit);
    if (!expect_equal(emitted.size(), heads_k)) return;
    expect_equal(emitted.front().node_id, head_groups_);
    for (u32_t node = 0; node != head_groups_; ++node) expect_equal(emitted[node + 1].node_id, node);

    // Adjacent distances beat ID order, while opposite-sign NaNs tie and rank by ID.
    distance_t const nan = std::numeric_limits<distance_t>::quiet_NaN();
    storage.fill(nan);
    dots[head_groups_, 0] = 0, dots[0, 1] = -0x1p-23f, dots[head_groups_, 3] = -nan;
    frontier.clear(heads_k, head_groups_ * reversed.size());
    if (!expect_true(succeeded(frontier.rank(reversed, dots)))) return;
    expect_equal(frontier.group_breadth, reversed.size());
    emitted.clear();
    frontier.for_each_rank(emit);
    if (!expect_equal(emitted.size(), reversed.size())) return;
    if (!expect_equal(first.unexpanded_keys.size(), reversed.size())) return;
    for (std::size_t rank = 0; u32_t expected : {3u, 2u, 0u, 1u}) {
        expect_equal(emitted[rank++].node_id, expected);
        expect_equal(first.unexpanded_keys.top().node_id, expected);
        if (!expect_true(succeeded(frontier.expand(first)))) return;
    }
    expect_true(frontier.next_open_group() == nullptr);

    storage.fill(nan);
    nk::matrix_span<distance_t> folded {storage.data(), heads_k, 2};
    folded[head_groups_, 0] = 1;
    for (unsigned order = 0; order != 2; ++order) {
        frontier.clear(heads_k, expansion_k);
        if (!expect_true(succeeded(frontier.rank(std::span(scored).first(2), folded)))) return;
        emitted.clear();
        frontier.for_each_rank(emit);
        if (!expect_equal(emitted.size(), std::size_t {2})) return;
        expect_equal(emitted[0].node_id, 0u);
        expect_equal(emitted[0].distance, distance_t {0});
        expect_equal(emitted[1].node_id, 1u);
        expect_true(std::isnan(emitted[1].distance));
        std::swap(folded[0, 0], folded[head_groups_, 0]);
    }

    distance_t const infinity = std::numeric_limits<distance_t>::infinity();
    folded[head_groups_, 0] = -infinity;
    expect_equal(attend_group_distance<head_groups_>(folded, 0, 0), infinity);
    folded[0, 0] = infinity;
    expect_equal(attend_group_distance<head_groups_>(folded, 0, 0), -infinity);

    frontier.clear(1, 1);
    if (!expect_true(first.nearest_keys.insert(scored_node_t {0, -0.0f}, frontier.group_breadth))) return;
    if (!expect_true(succeeded(first.unexpanded_keys.insert(scored_node_t {1, nan})))) return;
    expect_true(frontier.next_open_group() == nullptr);
    if (!expect_true(succeeded(first.unexpanded_keys.insert(scored_node_t {1, 0.0f})))) return;
    expect_true(frontier.next_open_group() == nullptr);
    if (!expect_true(succeeded(first.unexpanded_keys.insert(scored_node_t {1, -0.0f})))) return;
    expect_true(frontier.next_open_group() == &first);

    frontier.clear(0, expansion_k);
    expect_true(frontier.next_open_group() == nullptr);
    expect_true(succeeded(frontier.rank({}, folded)));
    expect_true(failed(frontier.rank(std::span(scored).first(1), folded)));
    frontier.clear(heads_k, 0);
    expect_true(failed(frontier.rank(std::span(scored).first(1), folded)));
    frontier.clear(heads_k, expansion_k);
    expect_true(failed(frontier.rank(reversed, folded)));
    nk::matrix_span<distance_t> short_heads {storage.data(), head_groups_ - 1, 2};
    expect_true(failed(frontier.rank(std::span(scored).first(1), short_heads)));
}

void run_ram_buffers_cases() {
    u64_t const seed = test_run.settings.seed;
    run_test_case("test_sorted_buffer_single_element", test_sorted_buffer_single_element);
    run_test_case("test_sorted_buffer_batch_parity<4>", test_sorted_buffer_batch_parity<4>,
                  stream_key(seed, "sorted_buffer_batch_parity"));
    run_test_case("test_sorted_buffer_batch_parity<16>", test_sorted_buffer_batch_parity<16>,
                  stream_key(seed, "sorted_buffer_batch_parity", 1));
    run_test_case("test_radix_groups", test_radix_groups, stream_key(seed, "radix_groups"));
    run_test_case("test_farthest_heap", test_farthest_heap, stream_key(seed, "farthest_heap"));

    run_test_case("test_hash_set_single_element", test_hash_set_single_element);
    run_test_case("test_hash_set_growth_parity", test_hash_set_growth_parity,
                  stream_key(seed, "hash_set_growth_parity"));
    run_test_case("test_hash_set_batch_parity<4>", test_hash_set_batch_parity<4>,
                  stream_key(seed, "hash_set_batch_parity"));
    run_test_case("test_hash_set_batch_parity<16>", test_hash_set_batch_parity<16>,
                  stream_key(seed, "hash_set_batch_parity", 1));
    run_test_case("test_hash_set_arena_growth", test_hash_set_arena_growth);

    run_test_case("test_max_heap_push_pop", test_max_heap_push_pop);
    run_test_case("test_max_heap_dary_parity_with_binary", test_max_heap_dary_parity_with_binary,
                  stream_key(seed, "max_heap_dary_parity_with_binary"), 256);
    run_test_case("test_max_heap_dary_push_pop<4>", test_max_heap_dary_push_pop<4>,
                  stream_key(seed, "max_heap_dary_push_pop"), 256);
    run_test_case("test_max_heap_dary_push_pop<8>", test_max_heap_dary_push_pop<8>,
                  stream_key(seed, "max_heap_dary_push_pop", 1), 256);
    run_test_case("test_max_heap_dary_push_pop<16>", test_max_heap_dary_push_pop<16>,
                  stream_key(seed, "max_heap_dary_push_pop", 2), 256);
    run_test_case("test_max_heap_dary_erase_below<4>", test_max_heap_dary_erase_below<4>,
                  stream_key(seed, "max_heap_dary_erase_below"), 256);
    run_test_case("test_max_heap_dary_erase_below<8>", test_max_heap_dary_erase_below<8>,
                  stream_key(seed, "max_heap_dary_erase_below", 1), 256);
    // An empty heap takes Floyd's path, a populated one shifts each entry up.
    run_test_case("test_max_heap_dary_insert_many<4>(0, 32)", test_max_heap_dary_insert_many<4>,
                  stream_key(seed, "max_heap_dary_insert_many"), 0, 32);
    run_test_case("test_max_heap_dary_insert_many<4>(128, 32)", test_max_heap_dary_insert_many<4>,
                  stream_key(seed, "max_heap_dary_insert_many", 1), 128, 32);
    run_test_case("test_max_heap_dary_insert_many<8>(0, 32)", test_max_heap_dary_insert_many<8>,
                  stream_key(seed, "max_heap_dary_insert_many", 2), 0, 32);
    run_test_case("test_max_heap_dary_insert_many<8>(128, 32)", test_max_heap_dary_insert_many<8>,
                  stream_key(seed, "max_heap_dary_insert_many", 3), 128, 32);
    run_test_case("test_max_heap_dary_insert_many<16>(0, 32)", test_max_heap_dary_insert_many<16>,
                  stream_key(seed, "max_heap_dary_insert_many", 4), 0, 32);
    run_test_case("test_max_heap_dary_insert_many<16>(128, 32)", test_max_heap_dary_insert_many<16>,
                  stream_key(seed, "max_heap_dary_insert_many", 5), 128, 32);
    run_test_case("test_max_heap_insert_many<4>(0)", test_max_heap_insert_many<4>,
                  stream_key(seed, "max_heap_insert_many"), 0);
    run_test_case("test_max_heap_insert_many<16>(0)", test_max_heap_insert_many<16>,
                  stream_key(seed, "max_heap_insert_many", 1), 0);
    run_test_case("test_max_heap_insert_many<32>(0)", test_max_heap_insert_many<32>,
                  stream_key(seed, "max_heap_insert_many", 2), 0);
    run_test_case("test_max_heap_insert_many<4>(64)", test_max_heap_insert_many<4>,
                  stream_key(seed, "max_heap_insert_many", 3), 64);
    run_test_case("test_max_heap_insert_many<16>(128)", test_max_heap_insert_many<16>,
                  stream_key(seed, "max_heap_insert_many", 4), 128);
    run_test_case("test_max_heap_insert_many<32>(256)", test_max_heap_insert_many<32>,
                  stream_key(seed, "max_heap_insert_many", 5), 256);
    run_test_case("test_max_heap_pop_many<4>", test_max_heap_pop_many<4>);
    run_test_case("test_max_heap_pop_many<8>", test_max_heap_pop_many<8>);
    run_test_case("test_chunked_column", test_chunked_column);
    run_test_case("test_expand_entries_forward", test_expand_entries_forward);
    run_test_case("test_near_drives_skips_domains_without_allowed_cores",
                  test_near_drives_skips_domains_without_allowed_cores);
    run_test_case("test_keep_first_failure_pairs", test_keep_first_failure_pairs);
    run_test_case("test_wrapping_sizes_refused", test_wrapping_sizes_refused);
    run_test_case("test_arena_reservations", test_arena_reservations);
    run_test_case("test_saturating_sizes", test_saturating_sizes);
    run_test_case("test_adopted_streams_stay_the_callers", test_adopted_streams_stay_the_callers);
    run_test_case("test_page_locked_chunks_outlive_failed_waits", test_page_locked_chunks_outlive_failed_waits);
    run_test_case("test_arenas_free_beside_a_foreign_context", test_arenas_free_beside_a_foreign_context);
    run_test_case("test_scratch_outlives_failed_waits", test_scratch_outlives_failed_waits);
    run_test_case("test_batches_see_every_device_fail", test_batches_see_every_device_fail);
    run_test_case("test_dropped_contexts_wait_for_their_results", test_dropped_contexts_wait_for_their_results);
    run_test_case("test_refused_frees_reported", test_refused_frees_reported);
    run_test_case("test_arenas_outlive_their_executor", test_arenas_outlive_their_executor);
    run_test_case("test_failed_devices_keep_their_memory", test_failed_devices_keep_their_memory);
    run_test_case("test_racing_closes", test_racing_closes);
    run_test_case("test_refused_stream_records", test_refused_stream_records);
    run_test_case("test_ram_head_groups_frontier<8>", test_ram_head_groups_frontier<8>);
    run_test_case("test_ram_head_groups_frontier<16>", test_ram_head_groups_frontier<16>);
}

} // namespace unum::usearch::test::utilities
