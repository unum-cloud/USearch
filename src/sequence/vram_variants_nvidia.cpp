/**
 *  @file src/sequence/vram_variants_nvidia.cpp
 *  @author Ash Vardanian
 *  @date October 15, 2026
 *  @brief The NVIDIA unit of the sequence kits, whose three kernel families need nothing past the
 *      Ampere floor, so one unit serves every NVIDIA class, compiled as that floor or as a
 *      monoversioned build's one class.
 *
 *  Clang compiles it host-only, where its tables instantiate the faces of the kept metrics and name
 *  each family's fatbin, linked in beside it; NVCC compiles the @c vram_kernels_nvidia_<family>.cu
 *  of every kept metric device-only into those fatbins.
 */
#include <bit> // `std::popcount` - a family's rank among the kept ones

#include "sequence_specializations.cuh"

/** The bounds of each family's fatbin, linked in as raw bytes, from the table CMake writes for the
 *  class this unit compiles as; the other classes' tables stay unreferenced. */
extern "C" util::byte_t const* const sequence_nvidia_ampere_bundles[];
extern "C" util::byte_t const* const sequence_nvidia_ada_bundles[];
extern "C" util::byte_t const* const sequence_nvidia_hopper_bundles[];
extern "C" util::byte_t const* const sequence_nvidia_blackwell_bundles[];
extern "C" util::byte_t const* const sequence_nvidia_blackwellrtx_bundles[];
template <gpu_class_t gpu_class_>
util::byte_t const* const* sequence_bundles() noexcept {
    if constexpr (gpu_class_ == gpu_class_t::nvidia_ada_k) return sequence_nvidia_ada_bundles;
    else if constexpr (gpu_class_ == gpu_class_t::nvidia_hopper_k) return sequence_nvidia_hopper_bundles;
    else if constexpr (gpu_class_ == gpu_class_t::nvidia_blackwell_k) return sequence_nvidia_blackwell_bundles;
    else if constexpr (gpu_class_ == gpu_class_t::nvidia_blackwellrtx_k) return sequence_nvidia_blackwellrtx_bundles;
    else return sequence_nvidia_ampere_bundles;
}

/** A family's fatbin: its pair of bounds in the table, which holds the kept families alone in the
 *  order of their metrics, so it sits at the rank of its metric among the kept ones; none for a
 *  metric the build leaves out. */
template <usearch_sequence_metric_t metric_>
util::bytes_view_t sequence_nvidia_fatbin<metric_>::bytes() noexcept {
    if constexpr (!sequence_metric_compiled(metric_)) return {};
    else {
        util::byte_t const* const* const bounds = sequence_bundles<cuda_class_k>();
        std::size_t const family = std::popcount(sequence_metrics_compiled_k & ((std::uint64_t {1} << metric_) - 1));
        return {bounds[2 * family], bounds[2 * family + 1]};
    }
}

/*  The suite's sequence shards link every metric's accessor from another translation unit. */
template struct sequence_nvidia_fatbin<usearch_sequence_metric_protein_alignment_k>;
template struct sequence_nvidia_fatbin<usearch_sequence_metric_dna_overlap_k>;
template struct sequence_nvidia_fatbin<usearch_sequence_metric_utf8_containment_k>;
template struct basic_class_tables<sequence_traits_t, vendored_residency_t::vram_nvidia_k, cuda_class_k>;
