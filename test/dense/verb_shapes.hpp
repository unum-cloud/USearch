/**
 *  @file test/dense/verb_shapes.hpp
 *  @author Ash Vardanian
 *  @date December 9, 2026
 *  @brief The shapes every single-shard dense index's verbs take, which each residency's test unit
 *      asserts its index meets.
 *
 *  Every verb keeps two forms: the latency form walks one query of the stored dtype on the
 *  caller's own context, so many threads call it at once, one context each; the batch form takes
 *  rows of any castable dtype for throughput. A residency's latency and batch runners are its
 *  @c context_type_ and @c runner_type_, one type everywhere but NVMe, which batches on its
 *  executor and walks one query on a calling thread's own context.
 */
#pragma once

#include <concepts> // `std::same_as` - the verbs' configs and results
#include <span>     // `std::span` - the latency forms' outputs and the batch forms' counts

#include <numkong/tensor.hpp> // `nk::matrix_span` - the batch forms' outputs

#include "usearch/dense/types.hpp"

namespace unum::usearch::test::dense {
using namespace unum::usearch::dense;

/** A single shard that searches in both forms: plain, filtered and, for real scalars, ranked by
 *  indexer heads, writing the caller's outputs; its parameters run inputs, outputs, config,
 *  predicate, runner and completion. */
template <typename index_type_, typename context_type_ = typename index_type_::traversal_context_t,
          typename runner_type_ = context_type_>
concept a_dense_shard_searcher =
    std::same_as<typename index_type_::search_config_t, search_config_t> &&
    requires(index_type_& index, typename index_type_::vector_view_t query, std::span<node_id_t> nearest_ids,
             std::span<distance_t> nearest_distances, rows_view_t queries, nk::matrix_span<node_id_t> node_ids,
             nk::matrix_span<distance_t> distances, std::span<u32_t> counts, search_config_t config,
             context_type_& context, runner_type_& runner, completion_t completion) {
        {
            index.search(query, nearest_ids, nearest_distances, config, context)
        } noexcept -> std::same_as<expected<typename index_type_::search_result_t>>;
        {
            index.search_if(query, nearest_ids, nearest_distances, config, dummy_predicate_t {}, context)
        } noexcept -> std::same_as<expected<typename index_type_::search_result_t>>;
        {
            index.search(queries, node_ids, distances, counts, config, runner, completion)
        } noexcept -> std::same_as<expected<typename index_type_::search_result_t>>;
        {
            index.search(queries, node_ids, distances, counts, config, runner)
        } noexcept -> std::same_as<expected<typename index_type_::search_result_t>>;
        {
            index.search_if(queries, node_ids, distances, counts, config, dummy_predicate_t {}, runner, completion)
        } noexcept -> std::same_as<expected<typename index_type_::search_result_t>>;
        requires !a_floating_scalar<typename index_type_::scalar_t> ||
                     requires(indexer_heads<typename index_type_::scalar_t> const& heads) {
                         {
                             index.search(query, heads, nearest_ids, nearest_distances, config, context)
                         } noexcept -> std::same_as<expected<typename index_type_::search_result_t>>;
                         {
                             index.search(queries, heads, node_ids, distances, counts, config, runner, completion)
                         } noexcept -> std::same_as<expected<typename index_type_::search_result_t>>;
                     };
    };

/** A single shard that multiplies in both forms, keeping every scored pair's ID and native dot. */
template <typename index_type_, typename context_type_ = typename index_type_::traversal_context_t,
          typename runner_type_ = context_type_>
concept a_dense_shard_multiplier =
    std::same_as<typename index_type_::search_config_t, search_config_t> &&
    requires(index_type_& index, typename index_type_::vector_view_t left_row, std::span<node_id_t> row_ids,
             std::span<typename index_type_::dot_result_t> row_products, rows_view_t left,
             nk::matrix_span<node_id_t> node_ids, nk::matrix_span<typename index_type_::dot_result_t> products,
             std::span<u32_t> counts, search_config_t config, context_type_& context, runner_type_& runner,
             completion_t completion) {
        {
            index.multiply(left_row, row_ids, row_products, config, context)
        } noexcept -> std::same_as<expected<typename index_type_::search_result_t>>;
        {
            index.multiply(left, node_ids, products, counts, config, runner, completion)
        } noexcept -> std::same_as<expected<typename index_type_::search_result_t>>;
        {
            index.multiply(left, node_ids, products, counts, config, runner)
        } noexcept -> std::same_as<expected<typename index_type_::search_result_t>>;
    };

/** A single shard that attends in both forms into the caller's @p sink_type_: one token's heads,
 *  or a batch of tokens @c heads_count rows each. */
template <typename index_type_, typename sink_type_, typename context_type_ = typename index_type_::traversal_context_t,
          typename runner_type_ = context_type_>
concept a_dense_shard_attender = std::same_as<typename index_type_::search_config_t, search_config_t> &&
                                 requires(index_type_& index, typename index_type_::vectors_view_t heads,
                                          rows_view_t queries, std::size_t heads_count, sink_type_ const& sink,
                                          search_config_t config, context_type_& context, runner_type_& runner,
                                          completion_t completion) {
                                     {
                                         index.attend(heads, sink, config, context)
                                     } noexcept -> std::same_as<expected<typename index_type_::search_result_t>>;
                                     {
                                         index.attend(queries, heads_count, sink, config, runner, completion)
                                     } noexcept -> std::same_as<expected<typename index_type_::search_result_t>>;
                                     {
                                         index.attend(queries, heads_count, sink, config, runner)
                                     } noexcept -> std::same_as<expected<typename index_type_::search_result_t>>;
                                 };

/** A single shard that inserts one row, its node reported in @c first_id, or a batch, config
 *  before the context, and reserves. */
template <typename index_type_, typename context_type_ = typename index_type_::traversal_context_t>
concept a_dense_shard_writer = std::same_as<typename index_type_::insert_config_t, insert_config_t> &&
                               std::same_as<typename index_type_::insert_result_t, insert_result_t> &&
                               std::same_as<typename index_type_::reserve_capacity_t, reserve_capacity_t> &&
                               requires(index_type_& index, typename index_type_::key_t const& key,
                                        typename index_type_::vector_view_t row, typename index_type_::keys_view_t keys,
                                        rows_view_t rows, typename index_type_::node_ids_span_t node_ids,
                                        insert_config_t config, reserve_capacity_t capacity, context_type_& context) {
                                   {
                                       index.insert(key, row, config, context)
                                   } noexcept -> std::same_as<expected<insert_result_t>>;
                                   {
                                       index.insert(keys, rows, node_ids, config, context)
                                   } noexcept -> std::same_as<expected<insert_result_t>>;
                                   { index.reserve(capacity) } noexcept -> std::same_as<expected<std::size_t>>;
                               };

} // namespace unum::usearch::test::dense
