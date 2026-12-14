/**
 *  @file src/sequence_folding.cpp
 *  @author Ash Vardanian
 *  @date November 26, 2026
 *  @brief The host fold a sequence GPU variant calls, kept apart from the sequence exports so a
 *      core defining those itself still links it.
 */
#include "basic_index.cuh"

static fold_texts_t pick_host_fold_texts() noexcept {
    auto const [ceiling, pick_status] = pick_cpu_ceiling(usearch_cpu_class_unknown_k);
    if (failed(pick_status)) return nullptr;
    sequence_geometry_t geometry;
    geometry.metric = usearch_sequence_metric_utf8_containment_k;
    basic_verbs<sequence_traits_t, vendored_residency_t::ram_k> const* const verbs =
        pick_basic_cpu_variant<sequence_traits_t, vendored_residency_t::ram_k>(cpu_ladder_t {}, geometry, ceiling);
    return verbs ? verbs->fold_texts : nullptr;
}

fold_texts_t host_fold_texts() noexcept {
    static fold_texts_t const picked = pick_host_fold_texts();
    return picked;
}
