/**
 *  @file test/dense/vram_index.cuh
 *  @author Ash Vardanian
 *  @date July 22, 2026
 *  @brief The arena cell of the VRAM-resident index: builds whose scratch and frontier outgrow the
 *      register ladder and shared memory, composed over each vendor's cell.
 *
 *  The cell compiles once per vendor, instantiating the executor of the one vendor whose
 *  @c USEARCH_ARCH_<VENDOR>_ it defines, host-only through that vendor's compiler mode. A vendor's
 *  test header, free of its SDK like the library's own, specializes @ref vram_cell with its
 *  ledgered index, its sharded collection and their factory over the stream its entry opened, so
 *  the scenarios stay templated on the index alone while the harness's live-bytes-must-balance
 *  ledger audits the GPU flat matrices.
 */
#pragma once

#include <string>      // `std::string` - a cell's vendor-prefixed name
#include <string_view> // `std::string_view` - the phase a round's barrier names

#include "dense.cuh" // `dense_expect_next_hub_heals`, `dense_expect_halves_restitch` - the shared scenarios

#if USEARCH_ARCH_CUDA_
#include "usearch/dense/vram_nvidia_index.cuh" // `vram_nvidia_index` - its members, which the NVIDIA shards compile
#endif
#if USEARCH_ARCH_ROCM_
#include "usearch/dense/vram_amd_index.hip" // `vram_amd_index` - its members, which the AMD shards compile
#endif

#include "vram_amd.hpp"    // `vram_cell` - the AMD index & its factory
#include "vram_apple.hpp"  // `vram_cell` - the Apple index & its factory
#include "vram_nvidia.hpp" // `vram_cell` - the NVIDIA index & its factory

namespace unum::usearch::test::dense {

/** Whether this shard covers @p vendor_ 's GPUs; the others compose nothing. Each vendor's shard
 *  defines it differently, so it keeps internal linkage. */
template <gpu_vendor_t vendor_>
static constexpr bool vram_compiled = (vendor_ == gpu_vendor_t::nvidia_k && USEARCH_ARCH_CUDA_) ||
                                      (vendor_ == gpu_vendor_t::amd_k && USEARCH_ARCH_ROCM_) ||
                                      (vendor_ == gpu_vendor_t::apple_k && USEARCH_ARCH_METAL_);

/** Builds and refines vectors of 2 KB whatever the dtype, too wide for shared memory to fit a
 *  builder's candidate cache, so every insert, refine and merge keeps its scratch in the warp's
 *  arena slice; the refine must reach every node, the walks must find them and one batch walked
 *  twice must rank alike, then the ledger must balance. The vectors are sign sketches, since
 *  independent values this wide leave every pair of vectors near-equidistant. */
template <typename index_type_, nk_kernel_kind_t kernel_, typename make_index_type_>
void test_dense_vram_wide_build(make_index_type_ const& make_index, u64_t seed) {
    using scalar_t = typename index_type_::scalar_t;
    using key_t = typename index_type_::key_t;
    allocation_ledger_t ledger;
    {
        std::size_t const dimensions = 8 * 2048 / scalar_t::bits_per_dimension();
        std::unique_ptr<index_type_> const index_ptr = make_index(ledger, {dimensions, connectivity_16_k});
        index_type_& index = *index_ptr;
        typename index_type_::traversal_context_t context = dense_make_context<index_type_>(make_index);
        nk::matrix<scalar_t> const vectors = make_sketched_vectors<scalar_t>(dense_growth_nodes_k, dimensions,
                                                                             stream_key(seed, "wide"));
        nk::vector<key_t> keys = make_vector<key_t>(dense_growth_nodes_k);
        for (std::size_t row = 0; row != keys.size(); ++row) keys[row] = dense_key<key_t>(1 + row);
        expect_true(index.reserve({dense_growth_nodes_k}).status == status_code_t::success_k);
        // Apple keeps every builder's scratch in the arena, so only shared-memory devices can miss,
        // even caching no more than a full neighbor list and the node's own.
        if constexpr (requires { index.build_scratch_fits(u32_t {}); })
            expect_true(!index.build_scratch_fits(index.build_scratch_bytes_per_warp(connectivity_16_k + 1)));
        expect_true(index.insert(to_span(keys), vectors.view(), {}, {}, context).status == status_code_t::success_k);
        expect_equal(index.size(), dense_growth_nodes_k);
        auto const [refined, refined_status] = index.refine({}, context);
        expect_true(refined_status == status_code_t::success_k && refined.changed_nodes > 0 &&
                    refined.changed_nodes <= refined.reselected_nodes);
        // A dot graph's hubs can stall the heal short of every node.
        if constexpr (kernel_ != nk_kernel_dot_k) {
            expect_equal(refined.reachability.reachable_nodes, dense_growth_nodes_k);
            dense_expect_self_recall(index, make_index, vectors.view(), dense_growth_nodes_k);
        }
        // The same batch walked twice ranks alike, as a walk's seed and width follow its place
        // in the batch alone.
        nk::matrix<node_id_t> first = make_matrix<node_id_t>(dense_growth_nodes_k, recall_wanted_k);
        nk::matrix<node_id_t> again = make_matrix<node_id_t>(dense_growth_nodes_k, recall_wanted_k);
        nk::matrix<distance_t> distances = make_matrix<distance_t>(dense_growth_nodes_k, recall_wanted_k);
        nk::vector<u32_t> counts = make_vector<u32_t>(dense_growth_nodes_k);
        expect_true(
            succeeded(
                index.search(vectors.view(), first.span(), distances.span(), to_writable_span(counts), {}, context)
                    .status) &&
            succeeded(
                index.search(vectors.view(), again.span(), distances.span(), to_writable_span(counts), {}, context)
                    .status));
        std::size_t differing = 0;
        for (std::size_t row = 0; row != dense_growth_nodes_k; ++row)
            for (std::size_t rank = 0; rank != recall_wanted_k; ++rank)
                differing += first[row, rank] != again[row, rank];
        expect_equal(differing, std::size_t {0});
    }
    expect_equal(ledger.live_bytes, 0);
}

/** Builds and refines the growth set at an expansion past the widest register candidates of 32
 *  lanes, so both walk the arena frontier's rung: no tail entry drops, the walks still find the
 *  entries, and the ledger must balance. Nothing reserves, so two batches grow the index on demand,
 *  the first binding the device, the second deferred and invisible to a walk on another stream
 *  until it publishes, and every key counts exactly once, its first node its own. An insert or a
 *  search at a breadth of 2²⁷, whose slice passes what 32 bits address, is refused. */
template <typename index_type_, nk_kernel_kind_t kernel_, typename make_index_type_>
void test_dense_vram_broad_build(make_index_type_ const& make_index, u64_t seed) {
    using scalar_t = typename index_type_::scalar_t;
    using key_t = typename index_type_::key_t;
    allocation_ledger_t ledger;
    {
        std::size_t const dimensions = dense_dimensions_for<scalar_t>(dense_dimensions_k);
        std::unique_ptr<index_type_> const index_ptr = make_index(ledger, {dimensions, connectivity_16_k});
        index_type_& index = *index_ptr;
        typename index_type_::traversal_context_t context = dense_make_context<index_type_>(make_index);
        nk::matrix<scalar_t> const vectors = make_vectors<scalar_t>(dense_growth_nodes_k, dimensions,
                                                                    stream_key(seed, "broad"));
        nk::vector<key_t> keys = make_vector<key_t>(dense_growth_nodes_k);
        for (std::size_t row = 0; row != keys.size(); ++row) keys[row] = dense_key<key_t>(1 + row);
        typename index_type_::insert_config_t broad_insert;
        broad_insert.expansion_factor = 1024;
        std::size_t const half = dense_growth_nodes_k / 2;
        auto const [inserted, inserted_status] = index.insert(
            {keys.data(), half}, vectors[nk::range(0, half), nk::slice], {}, broad_insert, context);
        expect_true(inserted_status == status_code_t::success_k && inserted.tail_compactions == 0 &&
                    inserted.tail_dropped == 0);
        // The second half, deferred, stays invisible to a walk on another stream until published.
        auto const [deferred, deferred_status] = index.insert({keys.data() + half, keys.size() - half},
                                                              vectors[nk::range(half, keys.size()), nk::slice], {},
                                                              broad_insert, context, completion_t::deferred_k);
        expect_true(deferred_status == status_code_t::success_k);
        typename index_type_::traversal_context_t searching = dense_make_context<index_type_>(make_index);
        std::array<node_id_t, 10> unpublished_ids;
        std::array<distance_t, 10> unpublished_distances;
        auto const [unpublished, unpublished_status] = index.search(vectors.row(half).as_vector(),
                                                                    std::span {unpublished_ids},
                                                                    std::span {unpublished_distances}, {}, searching);
        std::size_t unpublished_found = 0;
        for (std::size_t rank = 0; rank != unpublished.count; ++rank)
            unpublished_found += unpublished_ids[rank] >= half;
        expect_true(succeeded(unpublished_status) && unpublished.count != 0 && unpublished_found == 0);
        expect_equal(index.size(), half);
        expect_true(!index.contains(keys[half]));
        expect_equal(index.publish(deferred, context), status_code_t::success_k);
        expect_equal(index.size(), dense_growth_nodes_k);
        std::size_t miscounted = 0, mislabeled = 0;
        for (std::size_t row = 0; row != keys.size(); ++row) {
            miscounted += index.count(keys[row]) != 1;
            auto const [stored_key, key_status] = index.key_of(static_cast<node_id_t>(row));
            mislabeled += failed(key_status) || stored_key != keys[row];
        }
        expect_equal(miscounted, 0u);
        expect_equal(mislabeled, 0u);
        expect_true(!index.contains(dense_key<key_t>(0)));
        expect_equal(index.key_of(static_cast<node_id_t>(dense_growth_nodes_k)).status,
                     status_code_t::config_mismatch_k);
        typename index_type_::insert_config_t vast_insert;
        vast_insert.expansion_factor = 1u << 27;
        key_t const vast_key = dense_key<key_t>(0);
        expect_equal(
            index.insert({&vast_key, 1u}, vectors[nk::range(0, 1), nk::slice], {}, vast_insert, context).status,
            status_code_t::overflow_k);
        expect_equal(index.size(), dense_growth_nodes_k);
        expect_true(!index.contains(vast_key));
        expect_equal(index.traversal_memory_usage(1, vast_insert), std::size_t {0});
        typename index_type_::search_config_t vast_search;
        vast_search.expansion_factor = 1u << 27;
        std::array<node_id_t, 10> vast_ids;
        std::array<distance_t, 10> vast_distances;
        expect_equal(index
                         .search(vectors.row(0).as_vector(), std::span {vast_ids}, std::span {vast_distances},
                                 vast_search, context)
                         .status,
                     status_code_t::overflow_k);
        expect_equal(index.traversal_memory_usage(1, 10, vast_search), std::size_t {0});
        if constexpr (kernel_ != nk_kernel_dot_k)
            dense_expect_self_recall(index, make_index, vectors.view(), dense_growth_nodes_k);
        expect_true(index.refine({}, context).status == status_code_t::success_k);
        // A round over walks of the arena frontier's rung keeps every entry findable.
        if constexpr (kernel_ != nk_kernel_dot_k)
            dense_expect_self_recall(index, make_index, vectors.view(), dense_growth_nodes_k);
    }
    expect_equal(ledger.live_bytes, 0);
}

/** Plants a one-way node in a built graph: the last node keeps the in-links the build gave it but
 *  points only at itself, so the root reaches it while it reaches nothing back. The health check
 *  must not count it, the round must find it among its islands and heal it, and a second round
 *  must find nothing left to heal. */
template <typename index_type_, nk_kernel_kind_t kernel_, typename make_index_type_>
void test_dense_vram_one_way_islands(make_index_type_ const& make_index, u64_t seed) {
    using scalar_t = typename index_type_::scalar_t;
    using node_id_t = typename index_type_::node_id_t;
    allocation_ledger_t ledger;
    {
        constexpr std::size_t nodes_count = 512;
        std::size_t const dimensions = dense_dimensions_for<scalar_t>(dense_dimensions_k);
        nk::matrix<scalar_t> const vectors = make_vectors<scalar_t>(nodes_count, dimensions,
                                                                    stream_key(seed, "one-way"));
        std::vector<typename index_type_::key_t> const keys = dense_keys<index_type_>(nodes_count);
        std::unique_ptr<index_type_> const built_ptr = make_index(ledger, {dimensions, connectivity_16_k});
        index_type_& built = *built_ptr;
        typename index_type_::traversal_context_t context = dense_make_context<index_type_>(make_index);
        expect_true(built.reserve({nodes_count}).status == status_code_t::success_k);
        expect_true(built.insert(to_span(keys), vectors.view(), {}, {}, context).status == status_code_t::success_k);

        std::size_t const connectivity = static_cast<std::size_t>(built.connectivity());
        nk::matrix<scalar_t> saved_vectors = make_matrix<scalar_t>(nodes_count, dimensions);
        nk::matrix<node_id_t> saved_neighbors = make_matrix<node_id_t>(nodes_count, connectivity);
        expect_true(!saved_vectors.empty() && !saved_neighbors.empty());
        if (saved_vectors.empty() || saved_neighbors.empty()) return;
        expect_equal(
            dense_save(built, make_index, {dense_matrix_bytes(saved_vectors), dense_matrix_bytes(saved_neighbors)},
                       synchronization_t::exclusive_k),
            status_code_t::success_k);
        // No landmark: they sit at multiples of the rows over the connectivity.
        node_id_t const sink = static_cast<node_id_t>(nodes_count - 1);
        auto island_sink_neighbors = saved_neighbors.span().row(sink).as_vector();
        island_sink_neighbors[0] = sink;
        for (std::size_t slot = 1; slot != connectivity; ++slot) island_sink_neighbors[slot] = node_id_unknown_k;

        std::unique_ptr<index_type_> const planted_ptr = make_index(ledger, {dimensions, connectivity_16_k});
        index_type_& planted = *planted_ptr;
        expect_true(planted.reserve({nodes_count}).status == status_code_t::success_k);
        expect_equal(dense_load(planted, make_index,
                                {dense_matrix_bytes(saved_vectors.view()), dense_matrix_bytes(saved_neighbors.view())},
                                to_span(keys), nodes_count, {0, static_cast<node_id_t>(nodes_count)}),
                     status_code_t::success_k);

        auto const [before, before_status] = dense_audit_health(planted, context);
        expect_true(succeeded(before_status) && before.reachable_nodes < nodes_count && before.depth_to_root >= 1);
        auto const [repair, repair_status] = planted.refine({}, context);
        expect_true(succeeded(repair_status) && repair.islands_found >= 1);
        // A dot graph's hubs can stall the heal short of every node.
        if constexpr (kernel_ != nk_kernel_dot_k) {
            expect_equal(repair.reachability.reachable_nodes, nodes_count);
            auto const [settled, settled_status] = planted.refine({}, context);
            expect_true(succeeded(settled_status));
            expect_equal(settled.islands_found, 0u);
        }
    }
    expect_equal(ledger.live_bytes, 0);
}

/** One round over @p index under @p config on @p context 's stream, @p at_barrier hearing the plan
 *  past every barrier that leaves another phase to run. */
template <typename index_type_, typename at_barrier_type_>
expected<refine_report_t> dense_vram_round(index_type_& index, typename index_type_::refine_config_t config,
                                           typename index_type_::traversal_context_t& context,
                                           at_barrier_type_&& at_barrier) {
    auto [plan, status] = index.plan_refine(config, context);
    if (failed(status)) return {{}, status};
    // Apple's plan takes the context at a barrier, and none to finish.
    auto advance = [&]() noexcept {
        if constexpr (requires { plan.advance(context); }) return plan.advance(context);
        else return plan.advance();
    };
    while (succeeded(plan.queue(context, config)) && succeeded(plan.wait(context)) && advance()) at_barrier(plan);
    if constexpr (requires { plan.finish(context); }) return plan.finish(context);
    else return plan.finish();
}

/** A VRAM index whose rows hold @p links, one list of targets per entry, its vectors drawn from
 *  @p seed: a graph written by hand rather than built. */
template <typename index_type_, typename make_index_type_>
std::unique_ptr<index_type_> dense_vram_index_of_links(make_index_type_ const& make_index, allocation_ledger_t& ledger,
                                                       std::vector<std::vector<node_id_t>> const& links, u64_t seed) {
    using scalar_t = typename index_type_::scalar_t;
    std::size_t const entries = links.size(), dimensions = dense_dimensions_for<scalar_t>(dense_dimensions_k);
    std::unique_ptr<index_type_> index = make_index(ledger, {dimensions, connectivity_16_k});
    std::size_t const connectivity = static_cast<std::size_t>(index->connectivity());
    nk::matrix<scalar_t> vectors = make_vectors<scalar_t>(entries, dimensions, stream_key(seed, "round_links"));
    nk::matrix<node_id_t> neighbors = make_matrix<node_id_t>(entries, connectivity);
    for (std::size_t entry = 0; entry != entries; ++entry) {
        auto row = neighbors.span().row(entry).as_vector();
        for (std::size_t slot = 0; slot != connectivity; ++slot)
            row[slot] = slot < links[entry].size() ? links[entry][slot] : node_id_unknown_k;
        if (links[entry].empty()) row[0] = static_cast<node_id_t>(entry);
    }
    std::vector<typename index_type_::key_t> const keys = dense_keys<index_type_>(entries);
    expect_true(index->reserve({entries}).status == status_code_t::success_k);
    expect_equal(
        dense_load(*index, make_index, {dense_matrix_bytes(vectors.view()), dense_matrix_bytes(neighbors.view())},
                   to_span(keys), entries, {0, static_cast<node_id_t>(entries)}),
        status_code_t::success_k);
    return index;
}

/** The round's contract on a device, as the RAM round keeps it, one behaviour a scenario: planted
 *  islands end at zero with no distance spent healing them, a round stopped in any phase leaves
 *  searches no worse, a cache of a few rows gathers the wide neighborhoods again until each fits
 *  its capacity, identical entries over capacity are cut by ID, two halves no link joins restitch
 *  once more, and a graph refined until converged changes no link set on the next round. */
template <typename index_type_, nk_kernel_kind_t kernel_, typename make_index_type_>
void test_dense_vram_rounds(make_index_type_ const& make_index, u64_t seed) {
    using scalar_t = typename index_type_::scalar_t;
    using key_t = typename index_type_::key_t;
    using refine_config_t = typename index_type_::refine_config_t;
    using links_t = std::vector<std::vector<node_id_t>>;
    allocation_ledger_t ledger;
    {
        typename index_type_::traversal_context_t context = dense_make_context<index_type_>(make_index);
        std::size_t const dimensions = dense_dimensions_for<scalar_t>(dense_dimensions_k);
        auto ignore_barriers = [](auto&) noexcept {};

        // An entry linking into a cycle that nothing links to, and a pair the cycle links into that
        // links only to itself: the heal links both through the root's component with no distance.
        {
            constexpr std::size_t entries = 200, cycled = entries - 3;
            links_t links(entries);
            for (std::size_t entry = 0; entry != cycled; ++entry) {
                std::size_t const next = (entry + 1) % cycled, jump = (entry * 7 + 3) % cycled;
                links[entry].push_back(static_cast<node_id_t>(next));
                if (jump != entry && jump != next) links[entry].push_back(static_cast<node_id_t>(jump));
            }
            links[cycled] = {5, 50};
            links[cycled + 1] = {cycled + 2};
            links[cycled + 2] = {cycled + 1};
            links[20].push_back(cycled + 1);
            std::unique_ptr<index_type_> const index = dense_vram_index_of_links<index_type_>(make_index, ledger, links,
                                                                                              seed);
            std::size_t healed_from = 0, healing = 0;
            bool in_heal = false;
            auto const [report, status] = dense_vram_round(*index, {}, context, [&](auto const& plan) noexcept {
                std::size_t const scored = context.spent().scored;
                if (in_heal) healing += scored - healed_from;
                in_heal = plan.phase() == phase_t::heal_k;
                healed_from = scored;
            });
            expect_true(succeeded(status));
            expect_equal(report.opening.unreached_islands, 1u);
            expect_equal(report.opening.stranded_islands, 1u);
            expect_equal(report.reachability.unreached_islands, 0u);
            expect_equal(report.reachability.stranded_islands, 0u);
            expect_equal(report.reachability.reachable_nodes, entries);
            expect_equal(healing, 0u);
        }

        std::size_t const built = 600;
        nk::matrix<scalar_t> vectors = make_vectors<scalar_t>(built, dimensions, stream_key(seed, "rounds"));
        std::vector<key_t> const keys = dense_keys<index_type_>(built);
        nk::matrix<scalar_t> saved_vectors = make_matrix<scalar_t>(built, dimensions);
        nk::matrix<node_id_t> saved_neighbors = make_matrix<node_id_t>(built, std::size_t {connectivity_16_k});
        // Draws of a capacity's worth of hubs and a capacity of one row of mates and the entry, the
        // floor, so neighborhoods gather again.
        std::size_t const narrow_capacity = connectivity_16_k + 1;
        refine_config_t narrow;
        {
            std::unique_ptr<index_type_> const index = make_index(ledger, {dimensions, connectivity_16_k});
            std::size_t const staged_row = index->row_bytes() +
                                           (kernel_ == nk_kernel_dot_k ? 0 : sizeof(typename index_type_::norms_t));
            narrow.cache_bytes = 2 * narrow_capacity * staged_row;
            expect_true(succeeded(index->reserve({built}).status));
            expect_true(succeeded(index->insert(to_span(keys), vectors.view(), {}, {}, context).status));
            expect_equal(
                dense_save(*index, make_index, {dense_matrix_bytes(saved_vectors), dense_matrix_bytes(saved_neighbors)},
                           synchronization_t::exclusive_k),
                status_code_t::success_k);
        }
        auto load = [&]() {
            std::unique_ptr<index_type_> index = make_index(ledger, {dimensions, connectivity_16_k});
            expect_true(succeeded(index->reserve({built}).status));
            expect_equal(
                dense_load(*index, make_index,
                           {dense_matrix_bytes(saved_vectors.view()), dense_matrix_bytes(saved_neighbors.view())},
                           to_span(keys), built, {0, static_cast<node_id_t>(built)}),
                status_code_t::success_k);
            return index;
        };
        auto queries = vectors[nk::range(0, recall_samples_k), nk::slice];

        // Stopped at the barrier opening each phase, from the opening health check to the restitch,
        // the round keeps what ran and no search does worse for it.
        if constexpr (kernel_ != nk_kernel_dot_k)
            for (std::size_t phase = 1; phase != 6; ++phase) {
                std::unique_ptr<index_type_> const index = load();
                std::size_t const before = dense_recall_at_ten(*index, make_index, queries);
                bool stopped = false;
                auto const [report, status] = dense_vram_round(*index, narrow, context, [&](auto& plan) noexcept {
                    if (stopped || plan.ordinal() != phase) return;
                    plan.stop();
                    stopped = true;
                });
                expect_true(stopped);
                expect_equal(status, status_code_t::cancelled_k);
                expect_true(report.verdict == refine_verdict_t::stopped_k);
                std::size_t const after = dense_recall_at_ten(*index, make_index, queries);
                expect_true(after + recall_margin_k * queries.extent(0) * recall_wanted_k >= before);
            }

        // An ended round answers false at every later barrier and reports alike when finished
        // twice; the next round then runs from its opening check to a verdict of its own.
        {
            std::unique_ptr<index_type_> const index = load();
            auto [plan, plan_status] = index->plan_refine(narrow, context);
            expect_true(succeeded(plan_status));
            while (succeeded(plan.queue(context, narrow)) && succeeded(plan.wait(context)) && plan.advance()) {}
            expect_true(!plan.advance());
            auto const first = plan.finish(context), again = plan.finish(context);
            expect_true(succeeded(first.status) && succeeded(again.status));
            expect_equal(first.value.changed_nodes, again.value.changed_nodes);
            plan.next_round();
            expect_true(plan.phase() == phase_t::health_k);
            while (succeeded(plan.queue(context, narrow)) && succeeded(plan.wait(context)) && plan.advance()) {}
            auto const [next, next_status] = plan.finish(context);
            expect_true(succeeded(next_status));
            expect_true(next.verdict != refine_verdict_t::none_k);
        }

        // A cache of a few rows puts the first neighborhoods over capacity, which gather again
        // among their own entries until none is.
        {
            std::unique_ptr<index_type_> const index = load();
            std::size_t gathers = 0;
            auto const [report, status] = dense_vram_round(*index, narrow, context, [&](auto const& plan) noexcept {
                gathers += plan.phase() == phase_t::gather_k;
            });
            expect_true(succeeded(status));
            expect_true(gathers >= 2);
            expect_equal(report.reselected_nodes, built);
            expect_true(report.neighborhoods > 1 && report.widest_neighborhood <= narrow_capacity);
            // What the restitch leaves unreached heals again, without a second restitch.
            expect_equal(report.reachability.reachable_nodes, built);
        }

        // Identical entries all lie nearest to one hub, so no gather splits them; they are cut into
        // pieces by ID instead, and the round ends.
        {
            constexpr std::size_t entries = 10 * (connectivity_16_k + 1);
            nk::matrix<scalar_t> copies = make_matrix<scalar_t>(entries, dimensions);
            for (std::size_t entry = 0; entry != entries; ++entry) {
                auto const source = vectors.view().row(0).as_vector();
                auto target = copies.row(entry).as_vector();
                for (std::size_t dimension = 0; dimension != dimensions; ++dimension)
                    target[dimension] = source[dimension];
            }
            std::unique_ptr<index_type_> const index = make_index(ledger, {dimensions, connectivity_16_k});
            expect_true(succeeded(index->reserve({entries}).status));
            expect_true(
                succeeded(index->insert(std::span(keys).first(entries), copies.view(), {}, {}, context).status));
            auto const [report, status] = dense_vram_round(*index, narrow, context, ignore_barriers);
            expect_true(succeeded(status));
            expect_equal(report.reselected_nodes, entries);
            expect_true(report.widest_neighborhood <= narrow_capacity);
            expect_true(report.reachability.reachable_nodes >= report.opening.reachable_nodes);
        }

        if constexpr (kernel_ != nk_kernel_dot_k)
            dense_expect_halves_restitch(
                vectors,
                [&](auto rows, auto links) {
                    std::unique_ptr<index_type_> index = make_index(ledger, {dimensions, connectivity_16_k});
                    expect_true(succeeded(index->reserve({built}).status));
                    expect_equal(dense_load(*index, make_index, {dense_matrix_bytes(rows), dense_matrix_bytes(links)},
                                            to_span(keys), built, {0, static_cast<node_id_t>(built)}),
                                 status_code_t::success_k);
                    return index;
                },
                [&](index_type_& index, auto&& at_barrier) {
                    return dense_vram_round(index, narrow, context, at_barrier);
                });

        // Rounds until one converges, then the next changes no link set and keeps every entry.
        if constexpr (kernel_ != nk_kernel_dot_k) {
            std::unique_ptr<index_type_> const index = load();
            refine_report_t report;
            for (std::size_t round = 0; round != 16 && report.verdict != refine_verdict_t::converged_k; ++round) {
                auto const [round_report, round_status] = dense_vram_round(*index, {}, context, ignore_barriers);
                if (!expect_true(succeeded(round_status))) break;
                report = round_report;
            }
            expect_true(report.verdict == refine_verdict_t::converged_k);
            auto const [again, again_status] = dense_vram_round(*index, {}, context, ignore_barriers);
            expect_true(succeeded(again_status));
            expect_true(again.verdict == refine_verdict_t::converged_k && again.changed_nodes == 0);
            expect_equal(again.reachability.reachable_nodes, report.reachability.reachable_nodes);
        }
    }
    expect_equal(ledger.live_bytes, 0);
}

/** One round over a dot graph, whose short rows few others link to, ends with every row reachable:
 *  the restitch leaves some unreached, which only a heal after the closing health check links back.
 *  A round stopped before that heal reports the check that found them. A hub refusing an entry
 *  leaves it to the next. */
template <typename executor_type_>
void test_dense_vram_late_heals(u64_t seed, executor_type_& executor) {
    using cell_t = vram_cell<executor_type_::vendor_k, nk_bf16_k, nk_kernel_dot_k>;
    using index_t = typename cell_t::index_t;
    using scalar_t = typename index_t::scalar_t;
    constexpr std::size_t entries = 600;
    cell_t const cell {executor.stream(0)};
    allocation_ledger_t ledger;
    {
        typename index_t::traversal_context_t context = dense_make_context<index_t>(cell);
        dense_expect_next_hub_heals(
            [&](auto const& links) { return dense_vram_index_of_links<index_t>(cell, ledger, links, seed); },
            [&](index_t& index, auto&& at_barrier) { return dense_vram_round(index, {}, context, at_barrier); });
        std::size_t const dimensions = dense_dimensions_for<scalar_t>(dense_dimensions_k);
        nk::matrix<scalar_t> const vectors = make_vectors<scalar_t>(entries, dimensions,
                                                                    stream_key(seed, "late_heals"));
        std::vector<typename index_t::key_t> const keys = dense_keys<index_t>(entries);
        for (bool const stopping : {false, true}) {
            std::unique_ptr<index_t> const index = cell(ledger, {dimensions, connectivity_16_k});
            expect_true(succeeded(index->reserve({entries}).status));
            expect_true(succeeded(index->insert(to_span(keys), vectors.view(), {}, {}, context).status));
            typename index_t::refine_config_t config;
            config.cache_bytes = 2 * (connectivity_16_k + 1) * index->row_bytes();
            bool restitched = false;
            std::size_t left = 0;
            auto const [report, status] = dense_vram_round(*index, config, context, [&](auto& plan) noexcept {
                restitched |= plan.phase() == phase_t::restitch_k;
                if (left || !restitched || plan.phase() != phase_t::heal_k) return;
                left = plan.health.islands();
                if (stopping) plan.stop();
            });
            expect_true(status == (stopping && left ? status_code_t::cancelled_k : status_code_t::success_k));
            expect_equal(report.reachability.reachable_nodes, stopping ? entries - left : entries);
            expect_true(report.changed_nodes <= entries);
        }
    }
    expect_equal(ledger.live_bytes, 0);
}

/** The heads of every token a VRAM attend cell walks: twice @ref attend_head_groups_k, so every
 *  query-head group holds two. */
inline constexpr std::size_t dense_attend_heads_k = 2 * attend_head_groups_k;

/** Bytes of the records a VRAM attend cell's sink writes for one token, in 32-bit words: node n's
 *  dot against head h at n · H + h, every node's ranking distance, the position from 1 each node
 *  was scored at or 0 for none, the count of nodes the token's fold absorbed, written as the fold
 *  closes, then the folds opened and the folds closed. */
inline constexpr std::size_t dense_attend_records_bytes_k =
    (dense_attend_clustered_nodes_k * (dense_attend_heads_k + 2) + 3) * sizeof(u32_t);

/** What a VRAM sink recorded for one walk, read back from its records. */
struct dense_attend_record_t {
    nk::vector<f32_t> dots, distances;
    nk::vector<u32_t> orders;
    u32_t absorbed;
};

/** Expansion 257 keeps 33 keys per group on both 32 and 64 lanes. The first and last heads
 *  share a group, so either numeric head must win over NaNs, and all NaNs must tie by ID. */
template <typename index_type_, typename walk_type_, typename final_ranks_sink_of_type_>
void dense_expect_vram_folded_heads(index_type_& index, std::span<typename index_type_::key_t const> keys,
                                    typename index_type_::traversal_context_t& context,
                                    dense_attend_record_t const& record, walk_type_ const& walk,
                                    final_ranks_sink_of_type_ const& final_ranks_sink_of) {
    using scalar_t = typename index_type_::scalar_t;
    constexpr std::size_t heads = attend_head_groups_k + 1, nodes = 40;
    constexpr u32_t expansion = 257;
    constexpr std::size_t breadth = attend_group_breadth(expansion);
    typename index_type_::search_config_t grouped;
    grouped.expansion_factor = expansion;
    nk::matrix<scalar_t> edges = make_matrix<scalar_t>(nodes, index.dimensions());
    edges[0, 0] = scalar_t::one();
    edges[1, 0] = scalar_t::positive_infinity();
    // The distances at IDs 2 and 3 differ by one bit, reserved in walks for expansion.
    edges[2, 0] = scalar_t::from_bits(0xB400);
    edges[3, 0] = scalar_t::zero();
    edges[4, 0] = -scalar_t::zero();
    for (std::size_t row = 5; row != breadth; ++row) edges[row, 0] = scalar_t::negative_infinity();
    for (std::size_t row = breadth; row != nodes; ++row) edges[row, 0] = scalar_t::quiet_nan();
    if (!expect_true(succeeded(index.reserve({nodes}).status)) ||
        !expect_true(succeeded(index.insert(keys.first(nodes), edges.view(), {}, {}, context).status)))
        return;

    nk::matrix<scalar_t> queries = make_matrix<scalar_t>(heads, index.dimensions());
    auto const sink = final_ranks_sink_of(nodes, heads);
    for (std::size_t numeric : {std::size_t {0}, heads - 1, heads}) {
        for (std::size_t head = 0; head != heads; ++head)
            queries[head, 0] = head == numeric ? scalar_t::one() : scalar_t::quiet_nan();
        if (!expect_true(walk(index, queries.view(), sink, completion_t::blocking_k, grouped) > 0)) return;
        expect_equal(record.absorbed, breadth);
        if (numeric == heads) expect_true(std::isnan(record.distances[1]));
        else {
            expect_equal(record.dots[heads + numeric], std::numeric_limits<f32_t>::infinity(), "head {}", numeric);
            expect_equal(record.distances[1], -std::numeric_limits<f32_t>::infinity(), "head {}", numeric);
            expect_equal(record.distances[5], std::numeric_limits<f32_t>::infinity(), "head {}", numeric);
        }
        for (std::size_t row = 0; row != nodes; ++row) {
            std::size_t const rank = numeric != heads && row < 2 ? 1 - row : row;
            expect_equal(record.orders[row], rank < breadth ? rank + 1 : 0, "head {}, row {}", numeric, row);
        }
    }
}

/**
 *  @brief One token per walk over a vendor's dot index: every scored node's dots equal each head's
 *      exact dot and its distance equals 1 − maxₕ within one ulp, so a ranking by a sum fails.
 *
 *  The count the fold keeps in the sink's scratch, past the heads' dots, must match the nodes
 *  scored. Walks four random heads, then one live head at each slot, then a deferred walk, a fold
 *  sated at its first batch, then sinks folding every rank after the walk, then 0, 24 and 40, on
 *  the register ladder and the arena, an empty index and one that never grew, whose folds still
 *  open and close; then a scan, no heads, rows the heads do not divide and a non-dot index refuse.
 *  @p make_index answers the vendor's index of a kernel and geometry over a ledger, @p sink_of the
 *  vendor's sink over its @p records, a device block of @ref dense_attend_records_bytes_k, sated
 *  once its fold absorbed a count of nodes or never at zero, @p copy moves bytes between the host
 *  and those records, and @p final_ranks_sink_of the vendor's sink over the same records folding a
 *  count of final ranks.
 */
template <typename index_type_, typename make_index_type_, typename sink_of_type_, typename copy_type_,
          typename final_ranks_sink_of_type_>
void dense_expect_vram_attend(make_index_type_ const& make_index, typename index_type_::traversal_context_t& context,
                              byte_t* records, sink_of_type_ const& sink_of, copy_type_ const& copy, u64_t seed,
                              final_ranks_sink_of_type_ const& final_ranks_sink_of) {
    using scalar_t = typename index_type_::scalar_t;
    using key_t = typename index_type_::key_t;
    constexpr std::size_t nodes_count = dense_thread_nodes_k, heads_count = dense_attend_heads_k;
    std::size_t const dimensions = dense_dimensions_for<scalar_t>(dense_dimensions_k);
    typename index_type_::geometry_t const geometry {dimensions, connectivity_16_k};
    nk::matrix<scalar_t> const vectors = make_vectors<scalar_t>(nodes_count, dimensions,
                                                                stream_key(seed, "vram_attend"));
    nk::matrix<scalar_t> const random = make_vectors<scalar_t>(heads_count, dimensions,
                                                               stream_key(seed, "vram_attend", 1));
    constexpr std::size_t records_count = dense_attend_clustered_nodes_k;
    constexpr std::size_t column_bytes = records_count * sizeof(u32_t);
    // A sink of fewer heads keeps fewer dots ahead of its orders.
    auto const orders_of = [&](std::size_t heads) noexcept {
        return records + records_count * heads * sizeof(f32_t) + column_bytes;
    };
    // Every order unscored and the absorbed count unwritten, so a fold never closed shows.
    nk::vector<u32_t> unscored = make_vector<u32_t>(records_count + 3);
    unscored[records_count] = (std::numeric_limits<u32_t>::max)();
    dense_attend_record_t record {make_vector<f32_t>(records_count * heads_count), make_vector<f32_t>(records_count),
                                  make_vector<u32_t>(records_count), 0};
    typename index_type_::search_config_t exhaustive;
    exhaustive.expansion_factor = static_cast<u32_t>(nodes_count);

    // A deferred walk reads its telemetry once the context drains.
    auto walk = [&](index_type_& index, nk::matrix_view<scalar_t> heads, auto const& sink, completion_t completion,
                    typename index_type_::search_config_t config) -> std::size_t {
        byte_t* const orders = orders_of(heads.extent(0));
        byte_t* const distances = orders - column_bytes;
        std::size_t const dots_bytes = static_cast<std::size_t>(distances - records);
        if (!expect_true(copy(orders, unscored.data(), column_bytes + 3 * sizeof(u32_t)))) return 0;
        auto const [attended, status] = index.attend(heads, heads.extent(0), sink, config, context, completion);
        if (!expect_true(status == status_code_t::success_k)) return 0;
        if (completion == completion_t::deferred_k && !expect_true(succeeded(context.wait()))) return 0;
        bool const copied = copy(record.dots.data(), records, dots_bytes) &&
                            copy(record.distances.data(), distances, column_bytes) &&
                            copy(record.orders.data(), orders, column_bytes) &&
                            copy(&record.absorbed, orders + column_bytes, sizeof(u32_t));
        if (!expect_true(copied)) return 0;
        return completion == completion_t::deferred_k ? static_cast<std::size_t>(context.spent().scored)
                                                      : attended.computed_distances;
    };
    auto expect_records = [&](nk::matrix_view<scalar_t> heads) -> std::size_t {
        std::size_t scored = 0, mismatched = 0;
        for (std::size_t node = 0; node != nodes_count; ++node) {
            if (!record.orders[node]) continue;
            ++scored;
            mismatched += record.orders[node] > record.absorbed;
            f64_t best = std::numeric_limits<f64_t>::lowest();
            for (std::size_t head = 0; head != heads_count; ++head) {
                f64_t const exact = static_cast<f64_t>(
                    dense_native_dot(heads.row(head).as_vector(), vectors.row(node).as_vector()));
                mismatched += static_cast<f64_t>(record.dots[node * heads_count + head]) != exact;
                best = std::fmax(best, exact);
            }
            mismatched += error_stats_t::ulp_distance(record.distances[node], 1 - static_cast<f32_t>(best)) > 1;
        }
        expect_equal(mismatched, std::size_t {0});
        expect_equal(std::size_t {record.absorbed}, scored);
        return scored;
    };
    auto expect_walk = [&](index_type_& index, nk::matrix_view<scalar_t> heads, u32_t sated_after,
                           completion_t completion) -> std::size_t {
        std::size_t const computed = walk(index, heads, sink_of(sated_after), completion, exhaustive);
        std::size_t const scored = expect_records(heads);
        expect_equal(computed, scored);
        return scored;
    };

    allocation_ledger_t ledger;
    {
        std::unique_ptr<index_type_> const index_ptr = make_index(ledger, nk_kernel_dot_k, geometry);
        index_type_& index = *index_ptr;
        nk::vector<key_t> keys = make_vector<key_t>(nodes_count);
        for (std::size_t row = 0; row != nodes_count; ++row) keys[row] = dense_key<key_t>(1 + row);
        expect_true(index.reserve({nodes_count}).status == status_code_t::success_k);
        expect_equal(index.reserve_traversal(context, nodes_count), status_code_t::success_k);
        // A reserved context holds the insert's staging and arena, so the first insert grows none.
        std::size_t reserved_staging_bytes = 0, reserved_arena_bytes = 0;
        if constexpr (requires { context.staging_bytes_; })
            reserved_staging_bytes = context.staging_bytes_, reserved_arena_bytes = context.arena_bytes_;
        if (!expect_true(index.insert(to_span(keys), vectors.view(), {}, {}, context).status ==
                         status_code_t::success_k))
            return;
        if constexpr (requires { context.staging_bytes_; }) {
            expect_equal(context.staging_bytes_, reserved_staging_bytes);
            expect_equal(context.arena_bytes_, reserved_arena_bytes);
        }

        expect_true(expect_walk(index, random.view(), 0, completion_t::blocking_k) > 0);

        // Every multiprocessor keeps its share of walks and inserts resident; where shared memory
        // holds a walk's scratch, each resident block takes its own, so the widest heads an attend
        // takes still fit all their dots on one multiprocessor, and one more head is refused.
        typename index_type_::device_specs_t const& device = index.device_specs();
        std::size_t const concurrent_walks = index.concurrent_walks(exhaustive, heads_count, sink_of(0));
        expect_true(concurrent_walks && concurrent_walks % device.multiprocessor_count == 0);
        expect_true(index.concurrent_inserts({}) && index.concurrent_inserts({}) % device.multiprocessor_count == 0);
        if constexpr (requires { device.shared_memory_per_multiprocessor_bytes; }) {
            std::size_t widest_heads = heads_count;
            while (widest_heads != dense_thread_nodes_k &&
                   index.concurrent_walks(exhaustive, widest_heads + 1, sink_of(0)))
                ++widest_heads;
            expect_true(widest_heads != dense_thread_nodes_k);
            expect_true(concurrent_walks / device.multiprocessor_count * widest_heads * 32 * sizeof(f32_t) <=
                        device.shared_memory_per_multiprocessor_bytes);
            nk::matrix<scalar_t> const too_wide = make_vectors<scalar_t>(widest_heads + 1, dimensions,
                                                                         stream_key(seed, "vram_attend", 2));
            expect_true(index.attend(too_wide.view(), widest_heads + 1, sink_of(0), exhaustive, context).status ==
                        status_code_t::config_mismatch_k);
        }
        std::size_t const row_bytes = static_cast<std::size_t>(random.view().stride_bytes(0));
        for (std::size_t slot = 0; slot != heads_count; ++slot) {
            nk::matrix<scalar_t> live = make_matrix<scalar_t>(heads_count, dimensions);
            std::memcpy(reinterpret_cast<byte_t*>(live.data()) + slot * row_bytes, random.data(), row_bytes);
            expect_true(expect_walk(index, live.view(), 0, completion_t::blocking_k) > 0);
        }
        expect_true(expect_walk(index, random.view(), 0, completion_t::deferred_k) > 0);
        std::size_t const sated = expect_walk(index, random.view(), 1, completion_t::blocking_k);
        expect_true(sated > 0 && sated < nodes_count);

        // Every final rank folds the distinct keys of the 16 heads' groups on a register rung, and
        // the nearest the walk saw on the arena, each once and only keys the walk scored, the
        // re-scoring counted; none, 24 and 40 fold the first of them in the same order, 24 short of
        // 4 ranks a group.
        typename index_type_::search_config_t wide = exhaustive;
        wide.expansion_factor = static_cast<u32_t>(4 * nodes_count);
        for (typename index_type_::search_config_t const config : {exhaustive, wide}) {
            auto const [walked, computed, members] = dense_expect_final_ranks(
                std::span<u32_t const>(record.orders.data(), nodes_count), sink_of(0), final_ranks_sink_of,
                [&](auto const& sink) { return walk(index, random.view(), sink, completion_t::blocking_k, config); },
                [&] { return expect_records(random.view()); }, {0, 24, 40});
            expect_equal(computed, walked + members);
        }

        typename index_type_::search_config_t scan;
        scan.traversal = traversal_t::scan_k;
        expect_true(index.attend(random.view(), heads_count, sink_of(0), scan, context).status ==
                    status_code_t::unsupported_k);
        expect_true(index.attend(random.view(), 0, sink_of(0), {}, context).status == status_code_t::shape_mismatch_k);
        expect_true(index.attend(random.view(), heads_count - 1, sink_of(0), {}, context).status ==
                    status_code_t::shape_mismatch_k);

        std::unique_ptr<index_type_> const empty_ptr = make_index(ledger, nk_kernel_dot_k, geometry);
        expect_true(empty_ptr->reserve({nodes_count}).status == status_code_t::success_k);
        expect_equal(expect_walk(*empty_ptr, random.view(), 0, completion_t::blocking_k), std::size_t {0});
        // An index that never grew still opens and closes every token's fold.
        std::unique_ptr<index_type_> const fresh_ptr = make_index(ledger, nk_kernel_dot_k, geometry);
        std::array<u32_t, 2> folds {};
        expect_true(copy(orders_of(1), unscored.data(), column_bytes + 3 * sizeof(u32_t)) &&
                    fresh_ptr->attend(random[nk::range(0, 2), nk::slice], 1, sink_of(0, 1), {}, context).status ==
                        status_code_t::success_k &&
                    copy(folds.data(), orders_of(1) + column_bytes + sizeof(u32_t), sizeof(folds)));
        expect_true(folds[0] == 2 && folds[1] == 2);
        std::unique_ptr<index_type_> const angular_ptr = make_index(ledger, nk_kernel_angular_k, geometry);
        expect_true(angular_ptr->attend(random.view(), heads_count, sink_of(0), {}, context).status ==
                    status_code_t::config_mismatch_k);

        // Rows wide enough for every node prune no link, so the walk reaches them all.
        std::unique_ptr<index_type_> const linked_ptr = make_index(ledger, nk_kernel_dot_k,
                                                                   {dimensions, connectivity_128_k});
        dense_expect_vram_folded_heads(*linked_ptr, to_span(keys), context, record, walk, final_ranks_sink_of);

        // Heads over disjoint clusters, each cluster's keys 4x the next one's: at the clustered
        // breadth every group's leading head absorbs all of its own top 8 and the leaders three
        // quarters of their top 32, which one ranking by the best head's dot falls short of.
        nk::vector<key_t> clustered_keys = make_vector<key_t>(records_count);
        for (std::size_t row = 0; row != records_count; ++row) clustered_keys[row] = dense_key<key_t>(1 + row);
        typename index_type_::search_config_t broad;
        broad.expansion_factor = static_cast<u32_t>(dense_attend_clustered_breadth_k);
        for (std::size_t const clusters : dense_attend_clusters_k) {
            nk::matrix<f32_t> clustered = make_matrix<f32_t>(records_count, dimensions);
            nk::matrix<f32_t> pointing = make_matrix<f32_t>(clusters, dimensions);
            byte_t* const clustered_orders = orders_of(clusters);
            dense_expect_clustered(clustered, pointing, seed, "vram_attend", [&]() -> u32_t const* {
                std::unique_ptr<index_type_> const clustered_ptr = make_index(ledger, nk_kernel_dot_k, geometry);
                bool const walked =
                    clustered_ptr->reserve({records_count}).status == status_code_t::success_k &&
                    clustered_ptr->insert(to_span(clustered_keys), rows_view_t {clustered.view()}, {}, {}, context)
                            .status == status_code_t::success_k &&
                    copy(clustered_orders, unscored.data(), column_bytes + 3 * sizeof(u32_t)) &&
                    clustered_ptr->attend(rows_view_t {pointing.view()}, clusters, sink_of(0, clusters), broad, context)
                            .status == status_code_t::success_k &&
                    copy(record.orders.data(), clustered_orders, column_bytes);
                return walked ? record.orders.data() : nullptr;
            });
        }
    }
    expect_equal(ledger.live_bytes, 0);
}

/** A vendor this build leaves out composes nothing. */
template <nk_dtype_t dtype_, nk_kernel_kind_t kernel_, typename executor_type_>
void test_vram_arena_configuration(u64_t, executor_type_&) {}

/** Composes the arena rung over the ledgered index of @p executor 's vendor, on its first stream:
 *  rows too wide for a builder's shared-memory cache, an expansion past the register ladder, a
 *  planted one-way node, the refusals every residency answers alike, latency searches from many
 *  threads, then the round's contract. */
template <nk_dtype_t dtype_, nk_kernel_kind_t kernel_, typename executor_type_>
    requires vram_compiled<executor_type_::vendor_k>
void test_vram_arena_configuration(u64_t seed, executor_type_& executor) {
    using cell_t = vram_cell<executor_type_::vendor_k, dtype_, kernel_>;
    using index_t = typename cell_t::index_t;
    cell_t const cell {executor.stream(0)};
    test_dense_vram_wide_build<index_t, kernel_>(cell, seed);
    test_dense_vram_broad_build<index_t, kernel_>(cell, seed);
    test_dense_vram_one_way_islands<index_t, kernel_>(cell, seed);
    test_dense_refusal_parity<index_t, kernel_>(cell, seed);
    test_dense_latency_concurrency<index_t, kernel_>(cell, seed);
    // Apple's round sizes its neighborhoods by threadgroup memory, on its own tower.
    if constexpr (executor_type_::vendor_k != gpu_vendor_t::apple_k)
        test_dense_vram_rounds<index_t, kernel_>(cell, seed);
}

} // namespace unum::usearch::test::dense
