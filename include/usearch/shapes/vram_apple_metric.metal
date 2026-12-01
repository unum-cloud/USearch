/**
 *  @file include/usearch/shapes/vram_apple_metric.metal
 *  @author Ash Vardanian
 *  @date November 16, 2026
 *  @brief The Metal kits for the shapes Apple index, the MSL twin of @c vram_nvidia_metric.cuh:
 *      Chamfer, Hausdorff and both transports between f16 packs in f32 math, a simdgroup a shape.
 *
 *  A stored shape is its pack byte for byte, and the simdgroup bodies score two packs where they
 *  lie, so a query is the address of its own pack and prepares into no span: packs are whole
 *  64-byte lines, so every pack of a tape starts on one. The whole simdgroup scores one candidate,
 *  its lanes splitting the outer cloud's points, and a threadgroup walks each query while its
 *  simdgroups score a candidate each. Chamfer and Hausdorff stop once a candidate lies past the
 *  walk's radius, and one kit covers both, picked at run time by the kernel kind the launch names.
 *
 *  Wasserstein-Procrustes and Gromov-Wasserstein walk in a kit of their own each, so each compiles
 *  into a library of its own. They score exactly at any radius through NumKong's simdgroup bodies,
 *  which solve a pair's eight sign flips in a simdgroup's own canonical scratch, and out of line,
 *  so a kernel holds each once. When a round holds too few candidates to keep a threadgroup's
 *  simdgroups busy, they split each candidate's flips and meet through records the threadgroup
 *  shares. The face refuses f32 packs, which no Metal body here scores to CUDA's f32 guarantee.
 *
 *  The host splices NumKong's @c types.metal and @c shapes/metal.metal ahead of this file.
 */
#include <metal_stdlib>
using namespace metal;

namespace unum::usearch::shapes {

using namespace unum::usearch::utilities;

/** The kernel kinds the kits walk by and score under, as the host stores them: NumKong's
 *  @c nk_kernel_chamfers_packed_k and kin. */
enum metal_shapes_kernel_t : uint {
    metal_chamfer_kernel_k = '8',
    metal_hausdorff_kernel_k = '9',
    metal_wasserstein_procrustes_kernel_k = 't',
    metal_gromov_wasserstein_kernel_k = 'c',
};

/** The pack a walk scores against, where its entry lies. */
struct metal_pack_query_t {
    device uchar const* pack;
};

/** Chamfer and Hausdorff, or the transport @p family_ names, between f16 packs in f32 math, a
 *  simdgroup to a shape, on the one rung walking by @p family_ . */
template <uint family_>
struct metal_f16_shapes_kit {
    using canonical_query_t = metal_pack_query_t;

    /** One rung, serving every cloud. */
    static constexpr constant uint canonical_rungs_k[1] = {family_};

    static constexpr uint canonical_lanes_per_entry(uint) { return metal_simdgroup_width_k; }

    /** Simdgroups that score one pair together on the rung walking by @p rung : one per sign flip
     *  of a transport, one for Chamfer and Hausdorff. */
    static constexpr uint canonical_team_simdgroups(uint rung) { return rung == metal_chamfer_kernel_k ? 1 : 8; }

    /** Floats of the records the simdgroups meet through while they score one pair together on the
     *  rung walking by @p rung : a cost and rotation per flip, and for Gromov-Wasserstein a loss
     *  and fit per start, as NumKong's simdgroup bodies lay them out. */
    static constexpr uint canonical_records_floats(uint rung) {
        return rung == metal_wasserstein_procrustes_kernel_k ? 8 * nk_shapes_record_metal_k
               : rung == metal_gromov_wasserstein_kernel_k   ? (8 + 3) * nk_shapes_record_metal_k
                                                             : 0;
    }

    static canonical_query_t canonical_prepare(device uchar const*, device uchar const* data, uint, device uchar*,
                                               uint) {
        canonical_query_t query;
        query.pack = data;
        return query;
    }

    /** The gap between the two clouds' largest radii, from their headers alone, bounds Hausdorff;
     *  nothing bounds Chamfer or a transport. */
    static float canonical_lower_bound(uint metric, thread canonical_query_t const& query, device uchar const* data,
                                       uint) {
        return metric == metal_hausdorff_kernel_k ? nk_hausdorff_bound_packed_f16_metal_(query.pack, data) : 0.0f;
    }

    template <uint rung_>
    static float canonical_distance(uint metric, thread canonical_query_t const& query, device uchar const* data, uint,
                                    float radius, device uchar* canonical_scratch, threadgroup float* records,
                                    uint rank, uint simdgroups, uint lane) {
        if constexpr (rung_ == metal_wasserstein_procrustes_kernel_k)
            return wasserstein_procrustes_(query.pack, data, canonical_scratch, records, rank, simdgroups, lane);
        else if constexpr (rung_ == metal_gromov_wasserstein_kernel_k)
            return gromov_wasserstein_(query.pack, data, canonical_scratch, records, rank, simdgroups, lane);
        else
            return metric == metal_hausdorff_kernel_k
                       ? nk_hausdorff_simdgroup_packed_f16_metal_(query.pack, data, radius, lane)
                       : nk_chamfer_simdgroup_packed_f16_metal_(query.pack, data, radius, lane);
    }

    /** The Wasserstein-Procrustes distance between the packs @p query and @p shape on simdgroup
     *  @p rank of the @p simdgroups scoring it, each in its own @p scratch , meeting through
     *  @p records ; out of line, so a kernel holds the body once. */
    __attribute__((noinline)) static float wasserstein_procrustes_(device uchar const* query, device uchar const* shape,
                                                                   device uchar* scratch, threadgroup float* records,
                                                                   uint rank, uint simdgroups, uint lane) {
        return nk_wassersteinprocrustes_simdgroup_packed_f16_metal_(query, shape, scratch, records, rank, simdgroups,
                                                                    lane);
    }

    /** The Gromov-Wasserstein distance between two packs, as @ref wasserstein_procrustes_ scores
     *  its own. */
    __attribute__((noinline)) static float gromov_wasserstein_(device uchar const* query, device uchar const* shape,
                                                               device uchar* scratch, threadgroup float* records,
                                                               uint rank, uint simdgroups, uint lane) {
        return nk_gromovwassersteins_simdgroup_packed_f16_metal_(query, shape, scratch, records, rank, simdgroups,
                                                                 lane);
    }
};

using metal_f16_chamfer_kit_t = metal_f16_shapes_kit<metal_chamfer_kernel_k>;
using metal_f16_wasserstein_procrustes_kit_t = metal_f16_shapes_kit<metal_wasserstein_procrustes_kernel_k>;
using metal_f16_gromov_wasserstein_kit_t = metal_f16_shapes_kit<metal_gromov_wasserstein_kernel_k>;

} // namespace unum::usearch::shapes
