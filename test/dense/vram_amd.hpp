/**
 *  @file test/dense/vram_amd.hpp
 *  @author Ash Vardanian
 *  @date October 11, 2026
 *  @brief The AMD index the residency-level VRAM scenarios run over: its ledgered flat-matrix
 *      backend and the cell the shared composers build it through.
 *
 *  The shared composers include it for the AMD suite, so the scenarios stay vendor-neutral while
 *  the harness's live-bytes-must-balance ledger audits the AMD flat matrices. Plain C++ over the
 *  AMD faces, so the shared shards compile with the host compiler; the rung cells run the
 *  library's code objects of the CDNA3 class, and the attend cell's kernels instantiate in
 *  @c vram_kernels_amd.hip.
 */
#pragma once

#include "usearch/dense/vram_amd_indexes.hpp"

#include "dense.cuh"
#include "classes.hpp"    // `gpu_class_t` - the class the rung cells run
#include "dense_kits.hpp" // `dense_amd_code_object` - the library's code object of that class

namespace unum::usearch::test::dense {

/** The CUDA and HIP attend cells' sink, defined in @c vram_attend_sink.cuh, which only the vendor's
 *  own units include. */
struct dense_vram_attend_sink_t;

/** The ledgered virtual-memory flat-matrix backend every AMD fixture places its index through. */
using counting_hip_allocator_t = counting_device_allocator<hip_virtual_memory_allocator<byte_t>>;

static_assert(a_hip_reservable_allocator<counting_hip_allocator_t>,
              "The counting wrapper must stay reservable, or the fixtures would test a different allocator");

/** The ceiling of the suite's own code object: the CDNA3 class's, which CDNA3 and CDNA4 run. */
inline constexpr nk_capability_t dense_amd_capabilities_k = nk_cap_rocm_k | nk_cap_cdna3_k;

/** The AMD index of one (dtype, kernel) cell over the ledgered flat matrices and its sharded
 *  collection, built over the stream of the executor the ROCm entry opened. */
template <nk_dtype_t dtype_, nk_kernel_kind_t kernel_>
struct vram_cell<gpu_vendor_t::amd_k, dtype_, kernel_> {
    using index_t =
        vram_amd_index<dtype_, dense_amd_code_object<gpu_class_t::amd_cdna3_k, dtype_>, fu::standard_yield_t,
                       dummy_cache_hints_t, counting_hip_allocator_t, counting_hip_allocator_t, hip_device_allocator_t>;
    using indexes_t = vram_amd_indexes<uuid128_t, dtype_, dense_amd_code_object<gpu_class_t::amd_cdna3_k, dtype_>>;
    inline static constexpr char const* vendor_prefix_k = "rocm";

    /** The stream the cell's contexts and checkpoints ride, on the device its indexes sit on. */
    hip_executor_t::stream_t const& stream;

    /** Builds the cell's index of @p geometry over @p ledger, on the stream's device. */
    std::unique_ptr<index_t> operator()(allocation_ledger_t& ledger,
                                        typename index_t::geometry_t geometry) const noexcept {
        counting_hip_allocator_t const allocator {ledger, stream.handle.api(), test::gpu_drivers().extensions.hip,
                                                  static_cast<int>(stream.ordinal)};
        return std::unique_ptr<index_t>(new (std::nothrow) index_t(kernel_, geometry, allocator, allocator));
    }

    /** A fresh traversal context on the stream. */
    typename index_t::traversal_context_t context() const noexcept { return {hip_device_allocator_t {stream}}; }

    /** The attend sink the refusal cases name, over no records: each such call refuses or finds
     *  an empty batch before a kernel would open it. */
    template <typename sink_type_ = dense_vram_attend_sink_t>
    sink_type_ attend_sink() const noexcept {
        return {};
    }
};

} // namespace unum::usearch::test::dense
