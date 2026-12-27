/**
 *  @file test/dense/vram_apple.hpp
 *  @author Ash Vardanian
 *  @date October 11, 2026
 *  @brief The Apple index the residency-level VRAM scenarios run over: its ledgered flat-matrix
 *      backend and the cell the shared composers build it through.
 */
#pragma once

#include "usearch/dense/vram_apple_indexes.hpp" // `vram_apple_indexes` - the index under test

#include "dense.cuh" // `vram_cell` - the factory the shared scenarios take

namespace unum::usearch::test::dense {

/** Ledgered Metal flat-matrix backend: shared buffers on the device under test, each one tallied
 *  into the harness's @c allocation_ledger_t while it lives, so the ledger provably balances the
 *  Apple flat matrices. */
struct counting_metal_allocator_t {
    counting_metal_allocator_t() noexcept = default;
    counting_metal_allocator_t(allocation_ledger_t& ledger, metal_unified_allocator_t const& unified) noexcept
        : unified_(unified), ledger_(&ledger) {}

    metal_buffer_t allocate(std::size_t bytes) noexcept {
        metal_buffer_t buffer = unified_.allocate(bytes);
        if (ledger_ && buffer) {
            fu::standard_atomic_ref<std::ptrdiff_t>(ledger_->live_bytes)
                .store_add(static_cast<std::ptrdiff_t>(buffer.bytes));
            fu::standard_atomic_ref<std::size_t>(ledger_->allocations).store_add(1);
        }
        return buffer;
    }
    void deallocate(metal_buffer_t& buffer) noexcept {
        if (ledger_ && buffer)
            fu::standard_atomic_ref<std::ptrdiff_t>(ledger_->live_bytes)
                .store_sub(static_cast<std::ptrdiff_t>(buffer.bytes));
        unified_.deallocate(buffer);
    }
    int device() const noexcept { return unified_.device(); }
    metal_context_t* context() const noexcept { return unified_.context(); }
    kernel_tables<metal_module_t>* kernels() const noexcept { return unified_.kernels(); }

  private:
    [[no_unique_address]] metal_unified_allocator_t unified_;
    allocation_ledger_t* ledger_ = nullptr;
};

/** Writes one token's records into the one shared buffer it names, as @ref dense_vram_attend_sink_t
 *  does on CUDA and HIP, laid out as @ref dense_attend_records_bytes_k counts them, its fold
 *  counting the nodes it absorbed in the sink's scratch and sated once that count reaches
 *  @c sated_after, unless zero; past the absorbed word, every token's open and close each count
 *  into a word of their own. */
struct dense_metal_attend_sink_t {
    metal_buffer_t const* records; // device-boundary
    u32_t heads_count, nodes_count, sated_after;

    std::size_t scratch_bytes(std::size_t) const noexcept { return sizeof(u32_t); }
    metal_buffer_t const& memory() const noexcept { return *records; }

    inline static constexpr char metal_source_k[] = R"(
using namespace unum::usearch::utilities;

struct metal_attend_sink_t {
    ulong records;
    uint heads_count, nodes_count, sated_after;

    struct fold_t {
        device float* dots;
        device float* distances;
        device uint* orders;
        device uint* absorbed;
        uint heads_count, sated_after;

        walk_demand_t absorb(device ulong const* scored, uint count, device float const* head_dots, uint lane) {
            uint const walked = *absorbed;
            metal_warp_t::sync();
            if (lane < count) {
                uint const node = metal_id_of(scored[lane]);
                for (uint head = 0; head != heads_count; ++head)
                    dots[node * heads_count + head] = head_dots[head * metal_simdgroup_width_k + lane];
                distances[node] = metal_distance_of(scored[lane]);
                orders[node] = walked + lane + 1;
            }
            if (lane == 0) *absorbed = walked + count;
            metal_warp_t::sync();
            return sated_after && walked + count >= sated_after ? walk_demand_t::sated_k : walk_demand_t::continue_k;
        }
    };

    fold_t open(uint, device uchar* memory, device uchar* scratch, uint lane) const {
        device float* const dots = (device float*)memory;
        device float* const distances = dots + nodes_count * heads_count;
        device uint* const absorbed = (device uint*)scratch;
        device uint* const orders = (device uint*)(distances + nodes_count);
        if (lane == 0) *absorbed = 0;
        if (lane == 0) atomic_fetch_add_explicit((device atomic_uint*)(orders + nodes_count + 1), 1u, memory_order_relaxed);
        metal_warp_t::sync();
        return {dots, distances, orders, absorbed, heads_count, sated_after};
    }

    void close(thread fold_t const& fold, uint, uint lane) const {
        if (lane != 0) return;
        fold.orders[nodes_count] = *fold.absorbed;
        atomic_fetch_add_explicit((device atomic_uint*)(fold.orders + nodes_count + 2), 1u, memory_order_relaxed);
    }
};
)";
};

/** The same records, folded from only each walk's nearest @c final_ranks keys after the walk ends:
 *  the kernel reads the count from its arguments, so the MSL is the recorder's own. */
struct dense_metal_final_ranks_sink_t {
    dense_metal_attend_sink_t recorder;
    u32_t final_ranks;

    inline static constexpr auto const& metal_source_k = dense_metal_attend_sink_t::metal_source_k;

    std::size_t scratch_bytes(std::size_t heads_count) const noexcept { return recorder.scratch_bytes(heads_count); }
    metal_buffer_t const& memory() const noexcept { return recorder.memory(); }
    u32_t wanted() const noexcept { return final_ranks; }
};

/** The Apple index of one (dtype, kernel) cell over the ledgered flat matrices and its one-shard
 *  collection, built over the stream of the executor the Metal entry opened. */
template <nk_dtype_t dtype_, nk_kernel_kind_t kernel_>
struct vram_cell<gpu_vendor_t::apple_k, dtype_, kernel_> {
    using index_t = vram_apple_index<dtype_, nk_cap_metal_k, fu::standard_yield_t, counting_metal_allocator_t,
                                     counting_metal_allocator_t>;
    using indexes_t = vram_apple_indexes<uuid128_t, dtype_, nk_cap_metal_k>;
    inline static constexpr char const* vendor_prefix_k = "metal";

    /** The stream the cell's contexts ride, on the device its indexes sit on. */
    metal_executor_t::stream_t const& stream;

    /** Builds the cell's index of @p geometry over @p ledger, on the stream's device. */
    std::unique_ptr<index_t> operator()(allocation_ledger_t& ledger,
                                        typename index_t::geometry_t geometry) const noexcept {
        counting_metal_allocator_t const allocator {
            ledger,
            metal_unified_allocator_t {*stream.handle.context(), static_cast<int>(stream.ordinal), *stream.kernels}};
        return std::unique_ptr<index_t>(new (std::nothrow) index_t(kernel_, geometry, allocator, allocator));
    }

    /** A fresh traversal context submitting to the stream. */
    typename index_t::traversal_context_t context() const noexcept {
        return {typename index_t::traversal_context_t::allocator_t {stream}};
    }

    /** A sink naming no records, for calls refused or empty before any walk writes. */
    dense_metal_attend_sink_t attend_sink() const noexcept { return {nullptr, 0, 0, 0}; }
};

} // namespace unum::usearch::test::dense
