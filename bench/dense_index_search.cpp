/**
 *  @file bench/dense_index_search.cpp
 *  @author Ash Vardanian
 *  @date October 25, 2026
 *  @brief The dense search benchmark over the C interface: a RetriEval dataset built into one index
 *      of any residency, capped at any CPU or GPU class, searched at every breadth and judged
 *      against ground truth, against itself, or against an exact scan.
 *
 *  The index runs as users run it, through a session of the residency `--residency` names. An NVMe
 *  run builds in RAM, saves to `--checkpoint` or the temporary directory, and searches a view of
 *  the checkpoint on storage threads submitting through the NVMe class. A checkpoint already
 *  holding a live graph is reopened as it is, with nothing built or saved. Every row is keyed by
 *  its global dataset row, so slices built apart keep distinct keys: @c --base-vectors takes a
 *  glob of parts numbering their rows on across each other, and @c --first-vector with
 *  @c --max-base-vectors picks a slice that must lie inside one part, viewed in place. Ground
 *  truth names global rows, and is ignored once a slice reshapes the graph it was computed for.
 *
 *  @verbatim
 *  Flag                Default                      Meaning
 *  --base-vectors      required                     Base vectors, a RetriEval file or a glob of its parts
 *  --query-vectors     the first 1000 base vectors  Query vectors of the same dimensions
 *  --query-neighbors   none                         Ground truth, an .ibin of global base rows per query
 *  --stored-dtype      the file's, else bf16        Stored dtype, cast on ingest
 *  --metric            angular                      Distance kind: inner, angular, euclidean, hamming or jaccard
 *  --connectivity      derived                      Graph degree
 *  --expansion-add     derived                      Insertion breadth
 *  --expansion-search  96                           Search breadths, like 32,64,128
 *  --max-refines       0                            Refinement passes, stopping once one changes nothing
 *  --reshard-capacity  none                         Entries per shard after resharding in place
 *  --top-k             10                           Matches per query to judge
 *  --first-vector      0                            First dataset row viewed, keyed by its global row
 *  --max-base-vectors  the whole file               Cap on ingested rows
 *  --self-search       off                          Query every stored row for itself
 *  --oracle-queries    256                          Queries the exact scan judges without ground truth
 *  --scan-passes       0                            Timed exact scans of every query after one warm-up
 *  --batch             65536                        Rows per insert or search call
 *  @endverbatim
 */
#include <cstdio> // `std::remove` - the checkpoint an NVMe run saved

#include <chrono>     // `std::chrono::steady_clock` - the phase clocks
#include <filesystem> // `std::filesystem::temp_directory_path` - where an NVMe run saves
#include <string>     // `std::string` - the checkpoint path, the capability lists
#include <utility>    // `std::exchange` - the builder released before a view serves

#include <fmt/format.h>

#include "abi.hpp"
#include "harness.hpp" // `humanized`, `progress_bar_t`

namespace unum::usearch::bench {
using namespace unum::usearch::tools;

/** Every flag this binary reads beyond the shared settings, its default as the initializer. */
struct search_settings_t {
    std::string_view base_vectors, query_vectors, query_neighbors, stored_dtype_name, metric_name = "angular";
    count_t connectivity {.minimum = 0};
    count_t expansion_add {.minimum = 0};
    counts_t expansion_search {.values = {96}, .size = 1};
    count_t max_refines {.minimum = 0};
    count_t reshard_capacity {.minimum = 0};
    count_t top_k {.value = 10};
    count_t first_vector {.minimum = 0};
    count_t max_base_vectors {.minimum = 0};
    switch_t self_search = switch_t::absent_k;
    count_t oracle_queries {.value = 256};
    count_t scan_passes {.minimum = 0};
    count_t batch {.value = 65536};
};

/** The flags @ref search_settings_t holds. */
inline std::array<flag_t, 17> search_flags(search_settings_t& search) noexcept {
    return {{
        {"--base-vectors", "path", "base vectors, a RetriEval file or a glob of its parts", &search.base_vectors},
        {"--query-vectors", "path", "query vectors; the first 1000 base vectors by default", &search.query_vectors},
        {"--query-neighbors", "path", "ground truth, an .ibin of global base rows per query", &search.query_neighbors},
        {"--stored-dtype", "name", "stored dtype, cast on ingest; the file's, else bf16, by default",
         &search.stored_dtype_name},
        {"--metric", "name", "inner, angular, euclidean, hamming or jaccard; angular by default", &search.metric_name},
        {"--connectivity", "degree", "graph degree; derived by default", &search.connectivity},
        {"--expansion-add", "breadth", "insertion breadth; derived by default", &search.expansion_add},
        {"--expansion-search", "breadths", "search breadths, like 32,64,128; 96 by default", &search.expansion_search},
        {"--max-refines", "passes", "refinement passes, stopping once one changes nothing; 0 by default",
         &search.max_refines},
        {"--reshard-capacity", "entries", "entries per shard after resharding in place; no reshard by default",
         &search.reshard_capacity},
        {"--top-k", "count", "matches per query to judge; 10 by default", &search.top_k},
        {"--first-vector", "row", "first dataset row viewed, keyed by its global row; 0 by default",
         &search.first_vector},
        {"--max-base-vectors", "count", "cap on ingested rows; the whole file by default", &search.max_base_vectors},
        {"--self-search", "", "query every stored row for itself", &search.self_search},
        {"--oracle-queries", "count", "queries the exact scan judges without ground truth; 256 by default",
         &search.oracle_queries},
        {"--scan-passes", "count", "timed exact scans of every query after one warm-up; none by default",
         &search.scan_passes},
        {"--batch", "rows", "rows per insert or search call; 65536 by default", &search.batch},
    }};
}

/** Seconds since @p started. */
inline double seconds_since(std::chrono::steady_clock::time_point started) noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

/** Refines @p index up to @p passes times, stopping once a pass changes nothing; false after
 *  printing a failure. */
inline bool refine_passes(handle<dense_verbs_t>& index, std::size_t passes) {
    for (std::size_t pass = 0; pass != passes; ++pass) {
        std::chrono::steady_clock::time_point const started = std::chrono::steady_clock::now();
        usearch_refine_report_t report {};
        usearch_outcome_t outcome {};
        dense_verbs_t::refine(index.get(), index.executor(), &report, &outcome);
        if (report_failure(outcome, "Refining")) return false;
        fmt::println("- Refine pass {}: {} of {} re-selected changed, {} islands in {:.2f} s", pass + 1,
                     humanized(report.changed), humanized(report.reselected), report.islands_found,
                     seconds_since(started));
        if (!report.changed) break;
    }
    return true;
}

/** Reshards @p index in place under @p capacity entries per shard; false after printing a
 *  failure. */
inline bool reshard_in_place(handle<dense_verbs_t>& index, std::size_t capacity) {
    std::chrono::steady_clock::time_point const started = std::chrono::steady_clock::now();
    usearch_outcome_t outcome {};
    usearch_traversal_stats_t stats {};
    usearch_ram_options_t ram {};
    usearch_dense_index_t const self[1] = {index.get()};
    usearch_dense_reshard_t reshard {};
    reshard.sources_count = reshard.targets_count = 1, reshard.sources = reshard.targets = self;
    reshard.executor = index.executor(), reshard.outcome = &outcome, reshard.ram = &ram, reshard.stats = &stats;
    reshard.shard_capacity = capacity;
    usearch_dense_reshard(&reshard);
    if (report_failure(outcome, "Resharding")) return false;
    fmt::println("- Reshard: {} distances in {:.2f} s", humanized(stats.computed_distances), seconds_since(started));
    return true;
}

/** The capability list @p read writes, in text grown until it fits. */
inline std::string read_names(std::size_t (*read)(char*, std::size_t)) {
    std::string names(64, '\0');
    std::size_t length = 0;
    while ((length = read(names.data(), names.size())) + 1 >= names.size()) names.resize(names.size() * 2);
    names.resize(length);
    return names;
}

/** Runs the dense search benchmark over the flags in @p argv. */
int bench_dense_index_search(int argc, char const* const* argv) {
    search_settings_t search;
    std::array<flag_t, 17> const flags = search_flags(search);
    settings_t const settings = read_settings(argc, argv,
                                              "usearch_bench_dense_index_search --base-vectors <path> [flags]", flags);
    print(settings);
    fmt::println("- Version: {} · compiled for {} · this machine {}", usearch_version_name(),
                 read_names(usearch_capabilities_compiled), read_names(usearch_capabilities_available));

    auto [base, base_status] = mapped_rows_t::open(search.base_vectors);
    if (failed(base_status) || base.dtype() == usearch_dtype_unknown_k)
        return fmt::println(stderr, "--base-vectors=\"{}\" maps no RetriEval vectors", search.base_vectors), 1;
    std::size_t const first_row = search.first_vector.value;
    if (first_row >= base.rows())
        return fmt::println(stderr, "--first-vector {} is past the {} rows", first_row, base.rows()), 1;
    std::size_t const rows = search.max_base_vectors.value
                                 ? min_of(search.max_base_vectors.value, base.rows() - first_row)
                                 : base.rows() - first_row;
    usearch_rows_view_t const vectors = base.view(first_row, rows);
    if (!vectors.data)
        return fmt::println(stderr, "--first-vector {} and --max-base-vectors {} span two parts", first_row, rows), 1;

    usearch_dtype_t stored = base.dtype() == usearch_dtype_f32_k || base.dtype() == usearch_dtype_f64_k
                                 ? usearch_dtype_bf16_k
                                 : base.dtype();
    bool const stored_named = search.stored_dtype_name.empty() ||
                              usearch_dtype_from_name(bytes_view(search.stored_dtype_name), &stored) ==
                                  usearch_status_success_k;
    usearch_dense_metric_t metric = usearch_dense_metric_unknown_k;
    if (!stored_named ||
        usearch_dense_metric_from_name(bytes_view(search.metric_name), &metric) != usearch_status_success_k)
        return fmt::println(stderr, "--stored-dtype=\"{}\" or --metric=\"{}\" names nothing", search.stored_dtype_name,
                            search.metric_name),
               1;
    fmt::println("- Dataset: {} rows from {} · {} columns of {} · stored as {} · {}", humanized(rows), first_row,
                 base.columns(), usearch_dtype_name(base.dtype()), usearch_dtype_name(stored),
                 usearch_dense_metric_name(metric));

    session_t session = open_session(settings, cpu_class_ceilings_k[settings.cpu_class_ceiling.selected]);
    if (!session) return 1;
    // A checkpoint holding a graph reopens as it is, so class and thread sweeps share one build.
    usearch_dense_metadata_t saved {};
    usearch_outcome_t saved_outcome {};
    if (!settings.checkpoint.empty()) {
        usearch_dense_metadata_read_t read {.executor = session.executor,
                                            .outcome = &saved_outcome,
                                            .path = bytes_view(settings.checkpoint),
                                            .metadata = &saved};
        usearch_dense_metadata_read(&read);
    }
    bool const reused = !settings.checkpoint.empty() && saved_outcome.status == usearch_status_success_k;
    if (reused && saved.dimensions != base.columns())
        return fmt::println(stderr, "--checkpoint=\"{}\" holds {} columns, and the vectors {}", settings.checkpoint,
                            saved.dimensions, base.columns()),
               1;
    usearch_dense_metadata_t const geometry =
        reused ? saved : usearch_dense_metadata_t {metric, stored, base.columns(), search.connectivity.value};

    // An NVMe run serves a view of what it built, from the checkpoint it saves.
    std::string const checkpoint =
        !settings.checkpoint.empty() ? std::string(settings.checkpoint)
        : residencies_k[settings.residency.selected] == usearch_residency_nvme_k
            ? (std::filesystem::temp_directory_path() / "usearch-bench-dense.safegraphs").string()
            : std::string();
    handle<dense_verbs_t> index;
    if (reused) {
        fmt::println("- Reusing {}: a live {} graph of {} columns of {}, so nothing is built or saved", checkpoint,
                     usearch_dense_metric_name(saved.metric), saved.dimensions, usearch_dtype_name(saved.quantization));
        std::chrono::steady_clock::time_point const reopen_start = std::chrono::steady_clock::now();
        index = reopen<dense_verbs_t>(session, checkpoint, geometry, residencies_k[settings.residency.selected],
                                      settings.shards.value);
        if (!index) return 1;
        fmt::println("- Reopened {} as {} in {:.2f} s", checkpoint, residency_names_k[settings.residency.selected],
                     seconds_since(reopen_start));
        print_fill(index);
    }
    else {
        index = open_index<dense_verbs_t>(session, geometry, settings.shards.value);
        if (!index) return 1;

        usearch_traversal_stats_t built {};
        progress_bar_t building {"build", rows,
                                 settings.terminal ? progress_style_t::bar_k : progress_style_t::deciles_k};
        std::chrono::steady_clock::time_point const build_start = std::chrono::steady_clock::now();
        usearch_outcome_t const inserted = insert_entries(index, vectors, rows, first_row, search.batch.value,
                                                          search.expansion_add.value, built,
                                                          [&](std::size_t inserted) { building.tick(inserted); });
        building.finish();
        if (report_failure(inserted, "Inserting")) return 1;
        double const build_seconds = seconds_since(build_start);
        fmt::println("- Build: {} rows in {:.2f} s · {}/s · {:.0f} distances per row", humanized(rows), build_seconds,
                     humanized(rows / build_seconds),
                     static_cast<double>(built.computed_distances) / static_cast<double>(rows));
        if (!refine_passes(index, search.max_refines.value)) return 1;
        if (search.reshard_capacity.value && !reshard_in_place(index, search.reshard_capacity.value)) return 1;
        print_fill(index);
        if (!checkpoint.empty()) {
            std::chrono::steady_clock::time_point const reopen_start = std::chrono::steady_clock::now();
            index = save_and_reopen(std::move(index), checkpoint, residencies_k[settings.residency.selected]);
            if (!index) return 1;
            fmt::println("- Reopened {} as {} in {:.2f} s", checkpoint, residency_names_k[settings.residency.selected],
                         seconds_since(reopen_start));
            print_fill(index);
        }
    }
    // A view serves on its NVMe executor alone, where the builder's idle workers would only spin.
    if (index.residency == usearch_residency_nvme_k) usearch_executor_free(std::exchange(session.executor, nullptr));

    mapped_rows_t query_file;
    usearch_rows_view_t queries = vectors;
    std::size_t queries_count = min_of<std::size_t>(rows, 1000);
    if (search.self_search == switch_t::present_k) queries_count = rows;
    else if (!search.query_vectors.empty()) {
        auto [opened, query_status] = mapped_rows_t::open(search.query_vectors);
        if (failed(query_status) || opened.columns() != base.columns())
            return fmt::println(stderr, "--query-vectors=\"{}\" maps no queries of {} columns", search.query_vectors,
                                base.columns()),
                   1;
        query_file = std::move(opened);
        queries = query_file.view(0, query_file.rows()), queries_count = query_file.rows();
    }

    copied_matches_t oracle;
    std::size_t const top_k = search.top_k.value;
    if (search.self_search == switch_t::present_k) {
        // Every stored row is its own nearest neighbor, at distance zero.
        if (st::failed(oracle.counts.resize(rows, 1)) || st::failed(oracle.scores.resize(rows, 0)))
            exit_out_of_memory("the oracle");
        for (std::size_t row = 0; row != rows; ++row)
            if (st::failed(
                    oracle.keys.push_back(std::bit_cast<uuid128_t>(key_of_offset(settings.seed, first_row + row)))))
                exit_out_of_memory("the oracle");
    }
    else if (!search.query_neighbors.empty() && !first_row && !search.max_base_vectors.value) {
        auto [truth, truth_status] = mapped_rows_t::open(search.query_neighbors);
        if (failed(truth_status) || truth.rows() < queries_count)
            return fmt::println(stderr, "--query-neighbors=\"{}\" holds no row per query", search.query_neighbors), 1;
        truth_distances_t const distances = geometry.metric == usearch_dense_metric_euclidean_k
                                                ? truth_distances_t::squared_k
                                                : truth_distances_t::reported_k;
        if (!truth_reference(settings.seed, truth, queries_count, distances, oracle))
            return fmt::println(stderr, "--query-neighbors=\"{}\" stores no distances past its neighbors",
                                search.query_neighbors),
                   1;
    }
    else {
        if (!search.query_neighbors.empty())
            fmt::println("- Ground truth ignored: --first-vector or --max-base-vectors reshapes its graph");
        std::chrono::steady_clock::time_point const scan_start = std::chrono::steady_clock::now();
        std::size_t const judged = min_of(search.oracle_queries.value, queries_count);
        if (report_failure(scan_reference(index, queries, judged, top_k, search.batch.value, oracle), "Scanning"))
            return 1;
        fmt::println("- Exact scan: {} queries in {:.2f} s", judged, seconds_since(scan_start));
    }
    if (search.scan_passes.value) {
        copied_matches_t warmed;
        if (report_failure(scan_reference(index, queries, queries_count, top_k, search.batch.value, warmed),
                           "Scanning"))
            return 1;
        double seconds = 0;
        for (std::size_t pass = 0; pass != search.scan_passes.value; ++pass) {
            copied_matches_t scanned;
            std::chrono::steady_clock::time_point const pass_start = std::chrono::steady_clock::now();
            usearch_outcome_t const outcome = scan_reference(index, queries, queries_count, top_k, search.batch.value,
                                                             scanned);
            seconds += seconds_since(pass_start);
            if (report_failure(outcome, "Scanning")) return 1;
            if (!same_matches(scanned, warmed))
                return fmt::println(stderr, "Exact scan pass {} ranked differently from its warm-up", pass + 1), 1;
        }
        std::size_t const scanned_queries = queries_count * search.scan_passes.value;
        fmt::println("- Exact scan: {} passes of {} queries in {:.2f} s · {:.0f} QPS", search.scan_passes.value,
                     queries_count, seconds, static_cast<double>(scanned_queries) / seconds);
    }
    usearch_outcome_t const swept = sweep_recall(index, queries, queries_count, oracle, search.expansion_search.view(),
                                                 top_k, search.batch.value);
    if (report_failure(swept, "Searching")) return 1;
    if (residencies_k[settings.residency.selected] == usearch_residency_nvme_k && settings.checkpoint.empty())
        for (sz::string_t const& file : files_starting_with(checkpoint.substr(0, checkpoint.rfind(".safegraphs"))))
            std::remove(file.c_str());
    return 0;
}

} // namespace unum::usearch::bench

int main(int argc, char** argv) { return us::bench::bench_dense_index_search(argc, argv); }
