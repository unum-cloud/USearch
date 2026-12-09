/**
 *  @file bench/dense_index_algebra.cpp
 *  @author Ash Vardanian
 *  @date October 25, 2026
 *  @brief The dense algebra benchmark over the C interface: a RetriEval dataset built into one
 *      inner-product index of any residency and class, then graph products of its queries.
 *
 *  A product is defined over the inner product, so the index scores by it. Every row is keyed by
 *  its global dataset row, as in the search benchmark, so `--base-vectors` takes a glob of parts
 *  and `--first-vector` a slice inside one part. A multiply reports every pair its walks scored,
 *  and `--pairs` keeps those of the judged queries: per query a @c u32 count, then that many @c u64
 *  global rows beside their @c f64 dots.
 *
 *  @verbatim
 *  Flag                Default                      Meaning
 *  --base-vectors      required                     Base vectors, a RetriEval file or a glob of its parts
 *  --query-vectors     the first 1000 base vectors  Query vectors of the same dimensions
 *  --stored-dtype      the file's, else bf16        Stored scalar, cast on ingest
 *  --connectivity      derived                      Graph degree
 *  --expansion-add     derived                      Insertion breadth
 *  --expansion-search  derived                      Breadth of the multiply walks
 *  --first-vector      0                            First dataset row viewed, keyed by its global row
 *  --max-base-vectors  the whole file               Cap on ingested rows
 *  --oracle-queries    16                           Queries whose pairs the pairs file keeps
 *  --batch             65536                        Rows per insert or multiply call
 *  --pairs             none                         File receiving every pair a judged query's multiply scored
 *  @endverbatim
 */
#include <cstdio> // `std::fopen`, `std::fwrite` - the pairs file

#include <chrono>     // `std::chrono::steady_clock` - the phase clocks
#include <filesystem> // `std::filesystem::temp_directory_path` - where an NVMe run saves
#include <string>     // `std::string` - the pairs path
#include <vector>     // `std::vector` - the pairs

#include <fmt/format.h>

#include "abi.hpp"
#include "harness.hpp" // `humanized`

namespace unum::usearch::bench {
using namespace unum::usearch::tools;

/** Every flag this binary reads beyond the shared settings, its default as the initializer. */
struct algebra_settings_t {
    std::string_view base_vectors, query_vectors, stored_dtype_name, pairs;
    count_t connectivity {.minimum = 0};
    count_t expansion_add {.minimum = 0};
    count_t expansion_search {.minimum = 0};
    count_t first_vector {.minimum = 0};
    count_t max_base_vectors {.minimum = 0};
    count_t oracle_queries {.value = 16};
    count_t batch {.value = 65536};
};

/** The flags @ref algebra_settings_t holds. */
inline std::array<flag_t, 11> algebra_flags(algebra_settings_t& algebra) noexcept {
    return {{
        {"--base-vectors", "path", "base vectors, a RetriEval file or a glob of its parts", &algebra.base_vectors},
        {"--query-vectors", "path", "query vectors; the first 1000 base vectors by default", &algebra.query_vectors},
        {"--stored-dtype", "name", "stored scalar, cast on ingest; the file's, else bf16, by default",
         &algebra.stored_dtype_name},
        {"--connectivity", "degree", "graph degree; derived by default", &algebra.connectivity},
        {"--expansion-add", "breadth", "insertion breadth; derived by default", &algebra.expansion_add},
        {"--expansion-search", "breadth", "breadth of the multiply walks; derived by default",
         &algebra.expansion_search},
        {"--first-vector", "row", "first dataset row viewed, keyed by its global row; 0 by default",
         &algebra.first_vector},
        {"--max-base-vectors", "count", "cap on ingested rows; the whole file by default", &algebra.max_base_vectors},
        {"--oracle-queries", "count", "queries whose pairs --pairs keeps; 16 by default", &algebra.oracle_queries},
        {"--batch", "rows", "rows per insert or multiply call; 65536 by default", &algebra.batch},
        {"--pairs", "path", "file receiving every pair a judged query's multiply scored", &algebra.pairs},
    }};
}

/** One pair a judged multiply scored: the key's global row and its dot, packed without padding. */
struct scored_pair_t {
    util::u64_t row;
    util::f64_t dot;
};

/** Multiplies every query against @p index, timing the phase and collecting the pairs of the first
 *  @p judged queries into @p pairs. */
inline bool run_multiply(handle<dense_verbs_t>& index, usearch_rows_view_t queries, std::size_t queries_count,
                         algebra_settings_t const& algebra, std::size_t judged,
                         std::vector<std::vector<scored_pair_t>>& pairs) {
    std::size_t const batch = util::max_of<std::size_t>(1, util::min_of(algebra.batch.value, queries_count));
    std::size_t scored = 0;
    std::chrono::steady_clock::time_point const started = std::chrono::steady_clock::now();
    for (std::size_t first = 0; first < queries_count; first += batch) {
        std::size_t const count = util::min_of(batch, queries_count - first);
        usearch_outcome_t outcome {};
        usearch_matches_tape_view_t products {};
        std::size_t written = 0;
        usearch_dense_multiply_t multiply {};
        multiply.index = index.get(), multiply.executor = index.executor(), multiply.outcome = &outcome;
        multiply.count = count, multiply.left = dense_verbs_t::slice(queries, first), multiply.products = &products;
        multiply.written = &written, multiply.arena = index.session->arena;
        multiply.expansion_factor = algebra.expansion_search.value;
        usearch_dense_multiply(&multiply);
        if (report_failure(outcome, "Multiplying")) return false;
        scored += written;
        if (first >= judged) continue;
        // The judged rows' pairs come back off the arena, wherever it lives.
        std::size_t const kept = util::min_of(count, judged - first);
        std::vector<std::size_t> offsets(kept + 1);
        if (!download(offsets.data(), products.offsets, offsets.size() * sizeof(std::size_t))) return false;
        std::vector<usearch_key_t> keys(offsets[kept]);
        std::vector<usearch_distance_t> dots(offsets[kept]);
        if (!download(keys.data(), products.keys, keys.size() * sizeof(usearch_key_t)) ||
            !download(dots.data(), products.scores, dots.size() * sizeof(usearch_distance_t)))
            return false;
        for (std::size_t row = 0; row != kept; ++row)
            for (std::size_t pair = offsets[row]; pair != offsets[row + 1]; ++pair) {
                std::optional<util::u64_t> const paired = offset_of_key(index.session->seed, keys[pair]);
                if (!paired) return fmt::println(stderr, "A multiplied pair names a key no row was minted"), false;
                pairs[first + row].push_back({*paired, dots[pair]});
            }
    }
    double const seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::size_t const nodes = describe(index).size;
    fmt::println("- Multiply: {} rows over {} nodes in {:.2f} s · {}/s · {} pairs per row, {:.3f}% of the nodes",
                 humanized(queries_count), humanized(nodes), seconds, humanized(double(queries_count) / seconds),
                 humanized(double(scored) / double(queries_count)),
                 100.0 * double(scored) / double(queries_count) / double(nodes));
    return true;
}

/** Writes `--pairs`: per judged query a @c u32 count, then that many pairs. */
inline bool save_scored_pairs(std::string_view path, std::span<std::vector<scored_pair_t> const> pairs) {
    std::FILE* file = std::fopen(std::string(path).c_str(), "wb");
    if (!file) return false;
    bool written = true;
    for (std::vector<scored_pair_t> const& query : pairs) {
        util::u32_t const count = static_cast<util::u32_t>(query.size());
        written = written && std::fwrite(&count, sizeof(count), 1, file) == 1;
        written = written && std::fwrite(query.data(), sizeof(scored_pair_t), query.size(), file) == query.size();
    }
    return std::fclose(file) == 0 && written;
}

/** Runs the dense algebra benchmark over the flags in @p argv. */
int bench_dense_index_algebra(int argc, char const* const* argv) {
    algebra_settings_t algebra;
    std::array<flag_t, 11> const flags = algebra_flags(algebra);
    settings_t const settings = read_settings(argc, argv,
                                              "usearch_bench_dense_index_algebra --base-vectors <path> [flags]", flags);
    print(settings);

    auto [base, base_status] = mapped_rows_t::open(algebra.base_vectors);
    if (failed(base_status) || base.scalar() == usearch_scalar_unknown_k)
        return fmt::println(stderr, "--base-vectors=\"{}\" maps no RetriEval vectors", algebra.base_vectors), 1;
    std::size_t const first_row = algebra.first_vector.value;
    if (first_row >= base.rows())
        return fmt::println(stderr, "--first-vector {} is past the {} rows", first_row, base.rows()), 1;
    std::size_t const rows = algebra.max_base_vectors.value
                                 ? util::min_of(algebra.max_base_vectors.value, base.rows() - first_row)
                                 : base.rows() - first_row;
    usearch_rows_view_t const vectors = base.view(first_row, rows);
    if (!vectors.data)
        return fmt::println(stderr, "--first-vector {} and --max-base-vectors {} span two parts", first_row, rows), 1;
    usearch_scalar_t stored = base.scalar() == usearch_scalar_f32_k || base.scalar() == usearch_scalar_f64_k
                                  ? usearch_scalar_bf16_k
                                  : base.scalar();
    if (!algebra.stored_dtype_name.empty() &&
        usearch_scalar_from_name(bytes_view(algebra.stored_dtype_name), &stored) != usearch_status_success_k)
        return fmt::println(stderr, "--stored-dtype=\"{}\" names nothing", algebra.stored_dtype_name), 1;

    session_t session = open_session(settings, cpu_class_ceilings_k[settings.cpu_class_ceiling.selected]);
    if (!session) return 1;
    usearch_dense_metadata_t const geometry {usearch_dense_metric_inner_k, stored, base.columns(),
                                             algebra.connectivity.value};
    handle<dense_verbs_t> index = open_index<dense_verbs_t>(session, geometry, settings.shards.value);
    if (!index) return 1;
    usearch_traversal_stats_t built {};
    std::chrono::steady_clock::time_point const build_start = std::chrono::steady_clock::now();
    if (report_failure(
            insert_entries(index, vectors, rows, first_row, algebra.batch.value, algebra.expansion_add.value, built),
            "Inserting"))
        return 1;
    fmt::println("- Build: {} rows in {:.2f} s", humanized(rows),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - build_start).count());
    if (residencies_k[settings.residency.selected] == usearch_residency_nvme_k || !settings.checkpoint.empty()) {
        std::string const checkpoint =
            settings.checkpoint.empty()
                ? (std::filesystem::temp_directory_path() / "usearch-bench-algebra.safegraphs").string()
                : std::string(settings.checkpoint);
        index = save_and_reopen(std::move(index), checkpoint, residencies_k[settings.residency.selected]);
        if (!index) return 1;
    }
    print_fill(index);

    mapped_rows_t query_file;
    usearch_rows_view_t queries = vectors;
    std::size_t queries_count = util::min_of<std::size_t>(rows, 1000);
    if (!algebra.query_vectors.empty()) {
        auto [opened, query_status] = mapped_rows_t::open(algebra.query_vectors);
        if (failed(query_status) || opened.columns() != base.columns())
            return fmt::println(stderr, "--query-vectors=\"{}\" maps no queries of {} columns", algebra.query_vectors,
                                base.columns()),
                   1;
        query_file = std::move(opened);
        queries = query_file.view(0, query_file.rows()), queries_count = query_file.rows();
    }
    std::size_t const judged = algebra.pairs.empty() ? 0 : util::min_of(algebra.oracle_queries.value, queries_count);

    std::vector<std::vector<scored_pair_t>> pairs(judged);
    if (!run_multiply(index, queries, queries_count, algebra, judged, pairs)) return 1;
    if (!algebra.pairs.empty() && !save_scored_pairs(algebra.pairs, pairs))
        return fmt::println(stderr, "--pairs=\"{}\" could not be written", algebra.pairs), 1;
    return 0;
}

} // namespace unum::usearch::bench

int main(int argc, char** argv) { return us::bench::bench_dense_index_algebra(argc, argv); }
