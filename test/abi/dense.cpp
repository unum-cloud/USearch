/**
 *  @file test/abi/dense.cpp
 *  @author Ash Vardanian
 *  @date October 25, 2026
 *  @brief The dense suite over the C interface, swept on the diagonal: every dtype at the best
 *      class, every admitted class at bf16, and serial at every dtype, over each compiled
 *      residency at one shard and at three.
 *
 *  Each cell builds one index the way a binding does, through a session of its residency, and
 *  checks what a caller observes. The vectors land under their keys across the shards; every key
 *  counts once and reads back; nine in ten vectors find themselves first, and a walk keeps nine in
 *  ten of the exact scan's top ten; a predicate admits only what it admits; one search's matches
 *  hint the next, counting the keys no entry holds; refinements settle, an audit reaches every
 *  entry, cursors walk every entry and a sample draws distinct ones; the index saves into memory
 *  and back, and into every residency and as a view, and an NVMe view serves the same searches,
 *  audits, walks and samples and refuses every write; a refine plan holds the index closed while
 *  calls its handler cancels hold its round to the end; a second source gathers whole into the
 *  index, a RAM index reshards into one shard in place, and the index reshards into two targets
 *  with every key in one, each through a plan its cancelled calls hold to the end; a cleared index
 *  holds nothing and ends a cursor opened before it; every metric's name reads back; bytes behind a
 *  foreign magic are refused with the engine's note, as is an index in VRAM that names no GPU; and
 *  an index split over two GPUs answers as one on a single GPU does.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cmath>   // `std::fabs` - a row's distance to itself
#include <cstring> // `std::memcmp`, `std::strcmp` - the keys' order, the outcome's note

#include <algorithm>   // `std::binary_search`, `std::sort` - the admitted keys
#include <array>       // `std::array` - the caller's streams, each call's arenas
#include <chrono>      // `std::chrono::milliseconds` - how long a caller's stream is held
#include <string>      // `std::string` - the cells' names and checkpoint stems
#include <string_view> // `std::string_view` - the foreign magic
#include <thread>      // `std::this_thread::sleep_for` - the caller's work ahead of a call
#include <vector>      // `std::vector` - the keys

#include "usearch/dense_index.h"             // `usearch_dense_index_t` - the verbs under test
#include "usearch/utilities/vram_device.hpp" // `cuda_api_t` - the driver the caller opens its streams through

#include "harness.hpp" // `run_test_case`, `expect_success` - the cases & their checks

namespace unum::usearch::test::abi {

/** Rows each cell builds, and rows a second source adds. */
static constexpr std::size_t dense_rows_k = 1024, dense_packed_rows_k = 256;

/** Columns of every row: 83 fill no kit's last step, so each chunk row keeps a padded tail, and 80
 *  do where a dtype packs several dimensions a value. */
static constexpr std::size_t dense_dimensions_of(usearch_dtype_t dtype) noexcept {
    bool const packed = dtype == usearch_dtype_u1x8_k || dtype == usearch_dtype_i4x2_k ||
                        dtype == usearch_dtype_u4x2_k || dtype == usearch_dtype_nvfp4_k;
    return packed ? 80 : 83;
}

/** Every row of @p vectors as the C interface takes them, @c f32 converted on the way in. */
static usearch_rows_view_t rows_of(nk::matrix<nk::f32_t> const& vectors) noexcept {
    return {vectors.data(), static_cast<std::size_t>(vectors.stride_bytes(0)), vectors.extent(1), usearch_dtype_f32_k};
}

/** @p count rows from @p seed: sign sketches for bits, any of the 64 codes for the fp6 floats, so
 *  their signs and subnormals reach every decode, and small integers for every other dtype. */
static nk::matrix<nk::f32_t> dense_rows(usearch_dtype_t dtype, std::size_t count, u64_t seed) {
    std::size_t const dimensions = dense_dimensions_of(dtype);
    if (dtype == usearch_dtype_u1x8_k) return make_sketched_vectors<nk::f32_t>(count, dimensions, seed);
    nk::matrix<nk::f32_t> vectors = make_vectors<nk::f32_t>(count, dimensions, seed);
    if (dtype != usearch_dtype_e3m2_k && dtype != usearch_dtype_e2m3_k) return vectors;
    split_mix_generator_t random_generator {seed};
    for (auto row : vectors.rows()) {
        auto values = row.as_vector();
        for (std::size_t dimension = 0; dimension != dimensions; ++dimension) {
            auto const code = static_cast<std::uint8_t>(random_generator() & 0x3F);
            values[dimension] = dtype == usearch_dtype_e3m2_k ? narrow_to_f32(nk::e3m2_t::from_bits(code))
                                                              : narrow_to_f32(nk::e2m3_t::from_bits(code));
        }
    }
    return vectors;
}

/** Bytes behind a foreign prefix magic read as a manifest and load as @c malformed, with no handle
 *  and the engine's note that the manifest is no JSON object in place of the status's own name. */
static void test_dense_foreign_magic() {
    std::string_view const foreign {"SAFEGRPX\0\0\0\0\0\0\0\0", 16};
    dense_verbs_t::index_t index = nullptr;
    usearch_outcome_t outcome {};
    dense_verbs_t::load_ram_buffer(&index, nullptr, bytes_view(foreign), {}, usearch_cpu_class_unknown_k, 0, {},
                                   &outcome);
    expect_status(outcome, usearch_status_malformed_k);
    expect_true(outcome.message && std::strcmp(outcome.message, "Header is not a JSON object") == 0);
    expect_true(index == nullptr);
}

/** An executor whose threads may hold a page of scratch refuses an insert that needs more as out
 *  of memory, rather than growing past it. */
static void test_scratch_limit(usearch_dtype_t dtype, u64_t seed) {
    usearch_outcome_t outcome {};
    usearch_executor_t executor = nullptr;
    usearch_executor_for_ram_t spawn {};
    spawn.executor = &executor, spawn.outcome = &outcome, spawn.threads = 1, spawn.scratch_limit = 4096;
    usearch_executor_for_ram(&spawn);
    if (!expect_success(outcome)) return;
    usearch_dense_index_t index = nullptr;
    usearch_dense_init_ram_t init {};
    init.index = &index, init.outcome = &outcome;
    init.metric = dtype == usearch_dtype_u1x8_k ? usearch_dense_metric_hamming_k : usearch_dense_metric_angular_k;
    init.quantization = dtype, init.dimensions = dense_dimensions_of(dtype);
    usearch_dense_init_ram(&init);
    nk::matrix<nk::f32_t> const vectors = dense_rows(dtype, recall_samples_k, seed);
    std::vector<usearch_key_t> keys(recall_samples_k);
    for (std::size_t offset = 0; offset != recall_samples_k; ++offset) keys[offset] = key_of_offset(seed, offset);
    usearch_dense_insert_t insert {};
    insert.index = index, insert.executor = executor, insert.outcome = &outcome;
    insert.count = recall_samples_k, insert.keys = {keys.data(), sizeof(usearch_key_t)};
    insert.vectors = rows_of(vectors);
    if (expect_success(outcome)) usearch_dense_insert(&insert);
    expect_status(outcome, usearch_status_out_of_memory_k);
    usearch_dense_free(index);
    usearch_executor_free(executor);
}

/** Every dtype a dense index may store rows in. */
static constexpr std::array dense_dtypes_k {usearch_dtype_bf16_k, usearch_dtype_u1x8_k, usearch_dtype_i8_k,
                                            usearch_dtype_e4m3_k, usearch_dtype_f16_k,  usearch_dtype_u8_k,
                                            usearch_dtype_e5m2_k, usearch_dtype_i4x2_k, usearch_dtype_u4x2_k,
                                            usearch_dtype_e3m2_k, usearch_dtype_e2m3_k, usearch_dtype_nvfp4_k};

/** Every stored dtype the build leaves out is refused as unsupported by an init on either
 *  residency, before any device is asked. */
static case_result_t test_dense_dtypes_left_out() {
    std::uint64_t const compiled = usearch_dense_dtypes_compiled();
    bool left_out = false;
    for (usearch_dtype_t const dtype : dense_dtypes_k) {
        if (kept_in(compiled, dtype)) continue;
        left_out = true;
        usearch_dense_metadata_t const geometry {usearch_dense_metric_inner_k, dtype, 64, 0};
        usearch_dense_index_t index = nullptr;
        usearch_outcome_t outcome {};
        dense_verbs_t::init_ram(&index, geometry, {}, usearch_cpu_class_unknown_k, 0, &outcome);
        expect_status(outcome, usearch_status_unsupported_k);
        expect_true(index == nullptr);
        std::int32_t const device = 0;
        dense_verbs_t::init_vram(&index, geometry, {&device, 1}, usearch_gpu_class_unknown_k, 0, &outcome);
        expect_status(outcome, usearch_status_unsupported_k);
        expect_true(index == nullptr);
    }
    return left_out ? case_result_t {} : case_result_t::skipped("built with every dense dtype");
}

/** The geometry of rows of @p dtype, whose metric puts each row at no distance from itself. */
static usearch_dense_metadata_t dense_geometry(usearch_dtype_t dtype) noexcept {
    bool const binary = dtype == usearch_dtype_u1x8_k;
    return {binary ? usearch_dense_metric_hamming_k : usearch_dense_metric_angular_k, dtype, dense_dimensions_of(dtype),
            0};
}

/** An index in VRAM names its GPUs: a missing or an empty list is refused before any device is
 *  asked, also by a load of a checkpoint in more parts than it names. */
static void test_vram_names_its_devices(usearch_dtype_t dtype, u64_t seed) {
    usearch_dense_index_t index = nullptr;
    usearch_outcome_t outcome {};
    std::int32_t const domains[] {0, 0};
    dense_verbs_t::init_ram(&index, dense_geometry(dtype), {domains, 2}, usearch_cpu_class_unknown_k, 0, &outcome);
    if (!expect_success(outcome)) return;
    nk::matrix<nk::f32_t> const vectors = dense_rows(dtype, cell_batch_k, seed);
    usearch_key_t const key = key_of_offset(seed, 0);
    dense_verbs_t::insert(index, nullptr, cell_batch_k, {&key, 0}, rows_of(vectors), 0, nullptr, &outcome);
    expect_success(outcome);
    scratch_directory_t const scratch;
    std::string const path = scratch.path("checkpoint");
    dense_verbs_t::save(index, nullptr, bytes_view(path), &outcome);
    expect_success(outcome);
    usearch_dense_free(index);

    std::int32_t const device = 0;
    for (usearch_vram_options_t const blank : {usearch_vram_options_t {}, usearch_vram_options_t {&device, 0}}) {
        dense_verbs_t::init_vram(&index, dense_geometry(dtype), blank, usearch_gpu_class_unknown_k, 0, &outcome);
        expect_status(outcome, usearch_status_invalid_argument_k);
        expect_true(index == nullptr);
        dense_verbs_t::load_vram(&index, nullptr, bytes_view(path), blank, usearch_gpu_class_unknown_k, 0, {},
                                 &outcome);
        expect_status(outcome, usearch_status_invalid_argument_k);
        expect_true(index == nullptr);
    }
}

/** Holds a stream back, as slow work its caller queued ahead of a call does. */
static void hold_stream(cuda_stream_handle_t, cuda_result_t, void*) noexcept {
    std::this_thread::sleep_for(std::chrono::milliseconds {50});
}

/** What a scan and a get of one key answered, copied out of the arenas that held it. */
struct split_answers_t {
    std::vector<usearch_key_t> keys;
    std::vector<usearch_distance_t> scores;
    std::vector<std::size_t> counts;
    std::vector<std::string> rows;
};

/** An index split over two GPUs answers a scan and a get into arenas in RAM as the same rows on one
 *  GPU do, the rows of the get coming from both, blocking or deferred behind slow work on the
 *  caller's own streams. The close waits for them, so the caller destroys both streams at once,
 *  while the arenas still hold their outputs. */
static case_result_t test_split_index_answers_as_one(usearch_dtype_t dtype, u64_t seed) {
    std::span<gpu_device_t const> const listed = gpu_devices();
    std::int32_t devices[2] {};
    std::size_t devices_count = 0;
    for (std::size_t position = 0; position != listed.size() && devices_count != 2; ++position)
        if (listed[position].vendor == gpu_vendor_t::nvidia_k)
            devices[devices_count++] = static_cast<std::int32_t>(position);
    if (devices_count != 2) return case_result_t::skipped("needs two NVIDIA GPUs");
    usearch_dense_index_t whole = nullptr, split = nullptr;
    usearch_outcome_t outcome {};
    dense_verbs_t::init_vram(&split, dense_geometry(dtype), {devices, 2}, usearch_gpu_class_unknown_k, 0, &outcome);
    if (outcome.status == usearch_status_unsupported_k) return case_result_t::skipped("no compiled class serves both");
    if (!expect_success(outcome)) return {};
    dense_verbs_t::init_vram(&whole, dense_geometry(dtype), {devices, 1}, usearch_gpu_class_unknown_k, 0, &outcome);
    if (!expect_success(outcome)) return {};

    cuda_api_t& api = gpu_drivers().cuda;
    cuda_caller_context_t const caller {api};
    std::array<cuda_stream_handle_t, 2> callers_streams {};
    auto const select = [&](std::size_t side) noexcept {
        return cuda_set_device(api, static_cast<int>(listed[devices[side]].vendor_ordinal)) == cuda_success_k;
    };
    for (std::size_t side = 0; side != 2; ++side)
        if (!expect_true(api.retain_device(static_cast<int>(listed[devices[side]].vendor_ordinal)) == cuda_success_k &&
                         select(side) &&
                         api.stream_create(&callers_streams[side], cuda_stream_non_blocking_k) == cuda_success_k))
            return {};
    void* const streams[] {callers_streams[0], callers_streams[1]};
    usearch_executor_t executor = nullptr;
    usearch_executor_for_vram_t adopt {};
    adopt.executor = &executor, adopt.outcome = &outcome, adopt.vram = {devices, 2}, adopt.streams = streams;
    usearch_executor_for_vram(&adopt);
    if (!expect_success(outcome)) return {};

    // Three keys in turn, so each has rows on both GPUs whichever way a batch splits in two
    nk::matrix<nk::f32_t> const vectors = dense_rows(dtype, dense_rows_k, seed);
    std::vector<usearch_key_t> keys(dense_rows_k);
    for (std::size_t offset = 0; offset != dense_rows_k; ++offset) keys[offset] = key_of_offset(seed, offset % 3);
    for (usearch_dense_index_t const index : {whole, split}) {
        dense_verbs_t::insert(index, executor, dense_rows_k, {keys.data(), sizeof(usearch_key_t)}, rows_of(vectors), 0,
                              nullptr, &outcome);
        expect_success(outcome);
    }

    // The index on one GPU answers first, then the split one, blocking and at last deferred
    constexpr std::size_t calls_k = 3, entries_k = cell_batch_k * cell_wanted_k;
    std::array<usearch_arena_t, calls_k> searched {}, fetched {};
    std::array<usearch_matches_view_t, calls_k> matches {};
    std::array<usearch_rows_view_t, calls_k> rows {};
    std::array<std::size_t, calls_k> written {};
    for (std::size_t call = 0; call != calls_k; ++call) {
        for (usearch_arena_t* const arena : {&searched[call], &fetched[call]}) {
            usearch_arena_init_t opening {arena, executor, usearch_residency_ram_k, &outcome};
            usearch_arena_init(&opening);
            if (!expect_success(outcome)) return {};
        }
        bool const deferred = call == 2;
        auto const hold = [&]() noexcept {
            for (std::size_t side = 0; deferred && side != 2; ++side)
                expect_true(select(side) &&
                            api.stream_add_callback(callers_streams[side], &hold_stream, nullptr, 0) == cuda_success_k);
        };
        usearch_dense_search_t search {};
        search.index = call ? split : whole, search.executor = executor, search.outcome = &outcome;
        search.completion = deferred ? usearch_completion_deferred_k : usearch_completion_blocking_k;
        search.count = cell_batch_k, search.queries = rows_of(vectors), search.wanted = cell_wanted_k;
        search.traversal = usearch_traversal_scan_k;
        search.matches = &matches[call], search.arena = searched[call];
        hold(), usearch_dense_search(&search);
        usearch_outcome_wait(&outcome);
        expect_success(outcome);
        usearch_dense_get_t get {};
        get.index = search.index, get.executor = executor, get.outcome = &outcome, get.completion = search.completion;
        get.key = keys[0], get.outputs_dtype = usearch_dtype_f32_k;
        get.vectors = &rows[call], get.written = &written[call], get.arena = fetched[call];
        hold(), usearch_dense_get(&get);
    }
    usearch_outcome_t closed {};
    usearch_executor_close_t closing {executor, &closed};
    usearch_executor_close(&closing);
    expect_success(closed);
    for (std::size_t side = 0; side != 2; ++side) {
        expect_true(select(side) && api.stream_query(callers_streams[side]) == cuda_success_k);
        expect_true(api.stream_destroy(callers_streams[side]) == cuda_success_k);
    }
    usearch_outcome_wait(&outcome);
    expect_success(outcome);

    std::array<split_answers_t, calls_k> answers;
    for (std::size_t call = 0; call != calls_k; ++call) {
        split_answers_t& answer = answers[call];
        if (expect_true(matches[call].counts != nullptr)) {
            answer.counts.assign(matches[call].counts, matches[call].counts + cell_batch_k);
            answer.scores.assign(matches[call].scores, matches[call].scores + entries_k);
            answer.keys.assign(matches[call].keys, matches[call].keys + entries_k);
        }
        if (expect_true(rows[call].data != nullptr))
            for (std::size_t row = 0; row != written[call]; ++row)
                answer.rows.emplace_back(static_cast<char const*>(rows[call].data) + row * rows[call].stride,
                                         rows[call].columns * sizeof(float));
        // Each GPU answers its own rows in its own order
        std::sort(answer.rows.begin(), answer.rows.end());
        for (usearch_arena_t const arena : {searched[call], fetched[call]}) {
            usearch_arena_close_t emptying {arena, &closed};
            usearch_arena_close(&emptying);
            expect_success(closed);
            usearch_arena_free(arena);
        }
    }
    expect_equal(answers[0].rows.size(), dense_rows_k / 3 + 1);
    for (std::size_t const call : {1, 2})
        expect_true(answers[call].counts == answers[0].counts && answers[call].scores == answers[0].scores &&
                    answers[call].rows == answers[0].rows);
    // Equal scores may rank the split rows in another order, though in the same one every time
    expect_true(
        std::ranges::equal(std::as_bytes(std::span {answers[1].keys}), std::as_bytes(std::span {answers[2].keys})));
    usearch_dense_free(split);
    usearch_dense_free(whole);
    usearch_executor_free(executor);
    return {};
}

/** The breadth every walk takes. */
static constexpr std::size_t dense_expansion_k = 128;

/** Every row searches for itself: nine in ten must land first, each at no distance, as no import
 *  touches a row's padded tail, every written key was minted, and every query's matches ascend. */
static void expect_self_recall(handle<dense_verbs_t>& index, usearch_rows_view_t rows, std::size_t count) {
    copied_matches_t found;
    usearch_traversal_stats_t stats {};
    if (!expect_success(search_queries(index, rows, count, cell_batch_k, cell_wanted_k, dense_expansion_k,
                                       usearch_traversal_walk_k, stats, found)))
        return;
    st::vector<std::size_t> const offsets = match_offsets(found);
    std::size_t found_first = 0, apart = 0, unminted = 0, descending = 0;
    for (std::size_t query = 0; query != count; ++query) {
        std::size_t const first = offsets[query], last = offsets[query + 1];
        for (std::size_t match = first; match != last; ++match) {
            std::optional<u64_t> const minted = offset_of_key(index.session->seed,
                                                              std::bit_cast<usearch_key_t>(found.keys[match]));
            unminted += !minted;
            bool const found_itself = match == first && minted == query;
            found_first += found_itself, apart += found_itself && !(std::fabs(found.scores[match]) < 1e-5);
            if (match != first) descending += found.scores[match] < found.scores[match - 1];
        }
    }
    expect_true(found_first * 10 >= count * 9);
    expect_true(apart == 0, "{} of {} rows lie apart from themselves", apart, found_first);
    expect_true(unminted == 0);
    expect_true(descending == 0);
}

/** Every key of the first @p count entries reads one vector back. */
static void expect_gets(handle<dense_verbs_t>& index, std::size_t count) {
    std::size_t misread = 0;
    for (std::size_t offset = 0; offset != count; ++offset) {
        usearch_outcome_t outcome {};
        usearch_rows_view_t vectors {};
        std::size_t written = 0;
        usearch_dense_get_t get {};
        get.index = index.get(), get.executor = index.executor(), get.outcome = &outcome;
        get.key = key_of_offset(index.session->seed, offset);
        get.vectors = &vectors, get.written = &written, get.arena = index.arena();
        get.outputs_dtype = usearch_dtype_f32_k;
        usearch_dense_get(&get);
        misread += outcome.status != usearch_status_success_k || written != 1;
    }
    expect_true(misread == 0);
}

/** Whether @p first sorts before @p second, byte by byte. */
static bool key_precedes(usearch_key_t const& first, usearch_key_t const& second) noexcept {
    return std::memcmp(first.bytes, second.bytes, sizeof(first.bytes)) < 0;
}

/** Admits the keys the sorted run of keys at @p admitted holds. */
static void admit_listed(usearch_key_t const* keys, usearch_admission_t* admissions, std::size_t count,
                         void* admitted) noexcept {
    std::vector<usearch_key_t> const& listed = *static_cast<std::vector<usearch_key_t> const*>(admitted);
    for (std::size_t position = 0; position != count; ++position)
        admissions[position] = std::binary_search(listed.begin(), listed.end(), keys[position], key_precedes)
                                   ? usearch_admit_k
                                   : usearch_reject_k;
}

/** A host walk writes only the keys of the even entries among the first @p count , chosen up front
 *  for the predicate to look up; a device walk refuses a host predicate as unsupported. */
static void expect_predicate(handle<dense_verbs_t>& index, usearch_rows_view_t rows, std::size_t count) {
    std::vector<usearch_key_t> admitted;
    for (std::size_t offset = 0; offset < count; offset += 2)
        admitted.push_back(key_of_offset(index.session->seed, offset));
    std::sort(admitted.begin(), admitted.end(), key_precedes);
    usearch_outcome_t outcome {};
    usearch_matches_view_t matches {};
    usearch_dense_search_t search {};
    search.index = index.get(), search.executor = index.executor(), search.outcome = &outcome;
    search.count = recall_samples_k, search.queries = rows, search.matches = &matches;
    search.arena = index.arena(), search.wanted = cell_wanted_k, search.expansion_factor = dense_expansion_k;
    search.predicate = {admit_listed, &admitted, usearch_predicate_cost_cheap_k};
    usearch_dense_search(&search);
    if (index.residency == usearch_residency_vram_k) return void(expect_status(outcome, usearch_status_unsupported_k));
    if (!expect_success(outcome)) return;
    copied_matches_t const found = copy_matches(matches, recall_samples_k);
    std::size_t outside = 0;
    for (uuid128_t const& key : found.keys)
        outside += !std::binary_search(admitted.begin(), admitted.end(), std::bit_cast<usearch_key_t>(key),
                                       key_precedes);
    expect_true(outside == 0 && !found.keys.empty());
}

/** A RAM index reshards in place, as its own only source and target, under a capacity of every
 *  entry through a plan every call of which is cancelled, and keeps every entry, which the plan's
 *  finish audits; the description then counts each shard it emptied among the live ones, as an
 *  idle slot of its own. */
static void expect_reshard_in_place(handle<dense_verbs_t>& index, std::size_t count) {
    usearch_outcome_t outcome {};
    usearch_ram_options_t ram {};
    usearch_refine_report_t report {};
    usearch_dense_reshard_plan_t plan = nullptr;
    usearch_dense_index_t const self = index.get();
    drive_cancelled_plan(plan, outcome, count, [&](usearch_progress_t progress, usearch_phase_progress_t* phase) {
        usearch_dense_reshard_t reshard {};
        reshard.sources_count = 1, reshard.sources = &self, reshard.targets_count = 1, reshard.targets = &self;
        reshard.executor = index.executor(), reshard.outcome = &outcome;
        reshard.ram = &ram, reshard.shard_capacity = count, reshard.report = &report, reshard.progress = progress;
        reshard.plan = &plan, reshard.phase = phase;
        usearch_dense_reshard(&reshard);
    });
    expect_success(outcome);
    expect_true(plan != nullptr);
    usearch_dense_reshard_plan_finish_t finish {};
    finish.executor = index.executor(), finish.outcome = &outcome;
    finish.plan = plan, finish.report = &report;
    usearch_dense_reshard_plan_finish(&finish);
    usearch_dense_reshard_plan_free(plan);
    expect_success(outcome);
    expect_true(report.reachability.audited == count);
    expect_true(describe(index).size == count);
}

/** Walks as narrow as their rankings answer the first @p count queries alike on the session's
 *  executor and on the calling thread alone, since a walk's landmarks follow its row. */
static void expect_repeatable_walks(handle<dense_verbs_t>& index, usearch_rows_view_t rows, std::size_t count) {
    copied_matches_t pooled, alone;
    usearch_traversal_stats_t stats {};
    expect_success(search_queries(index, rows, count, count, cell_wanted_k, cell_wanted_k, usearch_traversal_walk_k,
                                  stats, pooled));
    usearch_outcome_t outcome {};
    usearch_matches_view_t matches {};
    dense_verbs_t::search(index.get(), nullptr, index.arena(), count, rows, cell_wanted_k, cell_wanted_k,
                          usearch_traversal_walk_k, &matches, &stats, &outcome);
    if (!expect_success(outcome) || !expect_true(append_matches(matches, count, alone))) return;
    expect_true(std::ranges::equal(pooled.keys, alone.keys));
}

/** One cell of the dense diagonal, as the file's docblock describes. */
static void test_dense_behaviors(sweep_cell_t const& cell, u64_t seed) {
    // A view holds a key table, so its key verbs and hints probe it rather than scan.
    settings_t cell_settings = settings_of(session_settings(), cell);
    if (cell.residency == usearch_residency_nvme_k)
        cell_settings.nvme_ram.value = (std::numeric_limits<std::size_t>::max)();
    session_t session = open_session(cell_settings, cell.cpu_class);
    if (!expect_true(bool(session))) return;
    handle<dense_verbs_t> index = open_index<dense_verbs_t>(session, dense_geometry(cell.dtype), cell.shards);
    if (!expect_true(bool(index))) return;
    nk::matrix<nk::f32_t> const vectors = dense_rows(cell.dtype, dense_rows_k, seed);
    usearch_rows_view_t const rows = rows_of(vectors);

    if (!check_built(cell, index, rows, dense_rows_k)) return;
    expect_gets(index, dense_rows_k);
    expect_self_recall(index, rows, dense_rows_k);
    expect_walk_recall(index, rows, recall_samples_k, dense_expansion_k, 0.9);
    expect_wide_breadth_refused(index, rows, rows);
    if (cell.residency == usearch_residency_ram_k) expect_repeatable_walks(index, rows, recall_samples_k);
    expect_predicate(index, rows, dense_rows_k);
    expect_hints(index, rows, recall_samples_k, dense_expansion_k,
                 cell.residency == usearch_residency_vram_k ? usearch_status_unsupported_k : usearch_status_success_k);
    expect_refined(index, rows, recall_samples_k, dense_expansion_k, usearch_status_success_k);
    expect_health(index, dense_rows_k);
    expect_cursor(index, dense_rows_k);
    expect_closing_executor(index);
    expect_sample(index, dense_rows_k);
    expect_buffer_round_trip(index, rows, recall_samples_k, dense_expansion_k, 0.9, usearch_status_success_k);
    scratch_directory_t const scratch;
    std::string const stem = scratch.path("checkpoint");
    if (cell.residency == usearch_residency_vram_k)
        expect_device_scan(index, rows, recall_samples_k, stem + "-scan", 0);
    expect_widened(index, stem + "-widened");
    expect_persistence(cell, index, rows, rows, recall_samples_k, dense_expansion_k, 0.9, stem,
                       saved_bytes_t::identical_k, 0.0);
    if (cell.residency == usearch_residency_nvme_k) return;
    expect_refine_plan(index, rows, dense_rows_k, usearch_status_success_k);
    nk::matrix<nk::f32_t> const second_source = dense_rows(cell.dtype, dense_packed_rows_k, ~seed);
    expect_reshard_gather(index, rows_of(second_source), dense_packed_rows_k, dense_rows_k, usearch_status_success_k);
    if (cell.residency == usearch_residency_ram_k) expect_reshard_in_place(index, dense_rows_k + dense_packed_rows_k);
    expect_reshard_cut(index, usearch_status_success_k);
    expect_cleared(index, rows);
}

void run_dense_abi_cases() {
    run_test_case("test_metric_names<dense_verbs_t>", test_metric_names<dense_verbs_t>);
    run_test_case("test_dense_foreign_magic", test_dense_foreign_magic);
    run_test_case("test_dense_dtypes_left_out", test_dense_dtypes_left_out);
    usearch_dtype_t const first = probe_dtype();
    if (first == usearch_dtype_unknown_k) {
        run_test_case("usearch_executor_for_ram_t::scratch_limit", skip_left_out,
                      "built with an empty USEARCH_DENSE_DTYPES");
        return;
    }
    run_test_case("usearch_executor_for_ram_t::scratch_limit", test_scratch_limit, first,
                  stream_key(test_run.settings.seed, "usearch_executor_for_ram_t::scratch_limit"));
    run_test_case("test_vram_names_its_devices", test_vram_names_its_devices, first,
                  stream_key(test_run.settings.seed, "test_vram_names_its_devices"));
    for (usearch_dtype_t const dtype : dense_dtypes_k)
        if (kept_in(usearch_dense_dtypes_compiled(), dtype)) {
            std::string const name = fmt::format("test_split_index_answers_as_one({})", constant_of(dtype));
            run_test_case(name.c_str(), test_split_index_answers_as_one, dtype,
                          stream_key(test_run.settings.seed, name));
        }
    for (sweep_cell_t const& cell : diagonal_sweep(first)) {
        std::string const name = fmt::format("dense {}", name_of(cell));
        // The stream keeps the name the cell had before its label spelled the constants.
        run_test_case(fmt::format("test_dense_behaviors({}, {}, {}, {})", constant_of(cell.residency),
                                  constant_of(cell.dtype), constant_of(cell.cpu_class), cell.shards)
                          .c_str(),
                      test_dense_behaviors, cell, stream_key(test_run.settings.seed, name));
    }
}

} // namespace unum::usearch::test::abi
