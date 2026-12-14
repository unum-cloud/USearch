/**
 *  @file test/dense/vram_attend_sink.cuh
 *  @author Ash Vardanian
 *  @date December 8, 2026
 *  @brief The sink the CUDA and HIP attend cells fold a walk into: it records each scored node's
 *      dots, one per head, its ranking distance, the position the walk scored it at and the nodes
 *      the token's fold absorbed, for the host to check.
 *
 *  The suites' attend code objects instantiate the walk over it and the host-only cells pass it,
 *  so it compiles in both passes and nowhere without CUDA or HIP.
 */
#pragma once

#include "usearch/utilities/vram_device.hpp" // `vram_kernel_symbol_t`, `itanium_type`

namespace util = unum::usearch::utilities;

namespace unum::usearch::test::dense {

/** Writes one token's records into @c records: the dot of node @c n against head @c h at word
 *  @c n · heads + h, every node's distance, the position from 1 the walk scored each node at, 0
 *  for none, then the nodes the fold absorbed, which it counts in the sink's scratch and is sated
 *  at once that count reaches @c sated_after, unless zero, then the folds opened and closed. */
struct dense_vram_attend_sink_t {
    util::byte_t* records; // device-boundary
    util::u32_t heads_count, nodes_count, sated_after;

    std::size_t scratch_bytes(std::size_t) const noexcept { return sizeof(util::u32_t); }

    struct fold_t {
        util::f32_t* dots;      // device-boundary
        util::f32_t* distances; // device-boundary
        util::u32_t* orders;    // device-boundary
        util::u32_t* absorbed;  // device-boundary
        util::u32_t heads_count, sated_after;

        template <typename warp_type_, typename scored_type_>
        __device__ __forceinline__ util::walk_demand_t absorb(scored_type_ const* scored, util::u32_t count,
                                                              util::f32_t const* head_dots, util::u32_t lane) noexcept {
            util::u32_t const walked = *absorbed;
            warp_type_::sync();
            if (lane < count) {
                util::u32_t const node = static_cast<util::u32_t>(scored[lane].id());
                for (util::u32_t head = 0; head != heads_count; ++head)
                    dots[node * heads_count + head] = head_dots[head * warp_type_::width_k + lane];
                distances[node] = scored[lane].distance();
                orders[node] = walked + lane + 1;
            }
            if (lane == 0) *absorbed = walked + count;
            warp_type_::sync();
            return sated_after && walked + count >= sated_after ? util::walk_demand_t::sated_k
                                                                : util::walk_demand_t::continue_k;
        }
    };

    template <typename kit_type_, typename warp_type_, typename storage_type_>
    __device__ __forceinline__ fold_t open(util::u32_t, storage_type_ const&, util::byte_t* scratch,
                                           util::u32_t lane) const noexcept {
        util::f32_t* const dots = reinterpret_cast<util::f32_t*>(records);
        util::f32_t* const distances = dots + nodes_count * heads_count;
        util::u32_t* const orders = reinterpret_cast<util::u32_t*>(distances + nodes_count);
        util::u32_t* const absorbed = reinterpret_cast<util::u32_t*>(scratch);
        if (lane == 0) *absorbed = 0, warp_type_::fetch_add_relaxed(orders[nodes_count + 1], 1u);
        warp_type_::sync();
        return {dots, distances, orders, absorbed, heads_count, sated_after};
    }

    template <typename warp_type_>
    __device__ __forceinline__ void close(fold_t const& fold, util::u32_t, util::u32_t lane) const noexcept {
        if (lane == 0)
            fold.orders[nodes_count] = *fold.absorbed, warp_type_::fetch_add_relaxed(fold.orders[nodes_count + 2], 1u);
    }
};

/** Spells the sink into the attend kernels' names, @c S0_ being @c unum::usearch. */
inline void append_itanium_argument(util::vram_kernel_symbol_t& symbol,
                                    util::itanium_type<dense_vram_attend_sink_t>) noexcept {
    symbol.append("NS0_4test5dense");
    symbol.append_name("dense_vram_attend_sink_t");
    symbol.append("E");
}

/** The same records, folded from each walk's nearest @c final_ranks keys only, once it ends. */
struct dense_vram_final_ranks_sink_t {
    dense_vram_attend_sink_t recorder;
    util::u32_t final_ranks;

    using fold_t = dense_vram_attend_sink_t::fold_t;

    std::size_t scratch_bytes(std::size_t heads_count) const noexcept { return recorder.scratch_bytes(heads_count); }
    __host__ __device__ util::u32_t wanted() const noexcept { return final_ranks; }

    template <typename kit_type_, typename warp_type_, typename storage_type_>
    __device__ __forceinline__ fold_t open(util::u32_t token, storage_type_ const& storage, util::byte_t* scratch,
                                           util::u32_t lane) const noexcept {
        return recorder.template open<kit_type_, warp_type_>(token, storage, scratch, lane);
    }

    template <typename warp_type_>
    __device__ __forceinline__ void close(fold_t const& fold, util::u32_t token, util::u32_t lane) const noexcept {
        recorder.template close<warp_type_>(fold, token, lane);
    }
};

/** Spells the final-ranks sink into the attend kernels' names. */
inline void append_itanium_argument(util::vram_kernel_symbol_t& symbol,
                                    util::itanium_type<dense_vram_final_ranks_sink_t>) noexcept {
    symbol.append("NS0_4test5dense");
    symbol.append_name("dense_vram_final_ranks_sink_t");
    symbol.append("E");
}

} // namespace unum::usearch::test::dense
