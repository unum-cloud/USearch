/**
 *  @file include/usearch/shapes/vram_apple_metric.metal
 *  @author Ash Vardanian
 *  @date November 16, 2026
 *  @brief The Metal kits for the shapes Apple index, the MSL twin of @c vram_nvidia_metric.cuh:
 *      Chamfer, Hausdorff, both transports, Warping-Procrustes and the protein and RNA
 *      superposition of @c vram_superposition.cuh between f16 packs in f32 math, a simdgroup a
 *      shape.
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
 *  shares. Warping-Procrustes walks in a kit of its own too, exact at any radius and out of line,
 *  each simdgroup scoring a pair alone in its own canonical scratch. The face refuses f32 packs,
 *  which no Metal body here scores to CUDA's f32 guarantee.
 *
 *  The superposition kits, one per distance scale, run the CUDA and HIP body step for step in f32
 *  math, fitting through NumKong's f32 SVD. Each simdgroup scores a pair alone in its own canonical
 *  scratch, which the host carves for the longest chain a launch meets, and the face refuses chains
 *  past the widest. The bounds of a chain and the slices of a scratch lead, in the C++ that MSL
 *  shares with every host compiler, so the face includes this file for them alone, as Metal
 *  defines @c __METAL_VERSION__ only on the device side.
 *
 *  The host splices NumKong's @c types.metal, @c alignments/metal.metal and @c shapes/metal.metal
 *  ahead of this file.
 */
#pragma once

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#endif

namespace unum::usearch::shapes {

using namespace unum::usearch::utilities;

/** The bounds of a chain the superposition kits serve, and the extents of their scratch. */
enum metal_superposition_extent_t : unsigned int {

    /** Points the coarsest level's shorter chain holds at most. */
    metal_superposition_coarse_points_k = 64,

    /** The band's half-width. */
    metal_superposition_band_k = 32,

    /** Step bytes per point: the coarsest level's shorter side holds 64 points, and a finer row
     *  spans its band. */
    metal_superposition_cells_per_point_k = 2 * metal_superposition_band_k + 1,

    /** Points of the longest chain a superposition kit scores, which every simdgroup's scratch is
     *  carved for; longer chains are refused. */
    metal_superposition_widest_points_k = 4096,
};

/** The slices of one pair's scratch for chains of up to @p count points, in bytes, each a
 *  multiple of 16, as @c vram_superposition_slices carves them for f32 math: both pyramids, the
 *  moved points, both chains' features, the path's similarities and their median's copy, two rows
 *  of alignment values, the bands, the path, the kept path, two rows of matched flags, the step
 *  bytes and the seeds' fits. */
struct metal_superposition_slices_t {
    unsigned long levels, moved, features, path_values, row_values, indices, row_flags, steps, seeds;

    static constexpr unsigned long aligned(unsigned long bytes) { return (bytes + 15) / 16 * 16; }

    explicit constexpr metal_superposition_slices_t(unsigned long count)
        : levels(aligned(3 * (2 * count + metal_superposition_coarse_points_k) * sizeof(float))),
          moved(aligned(3 * count * sizeof(float))), features(aligned(5 * count * sizeof(float))),
          path_values(aligned(count * sizeof(float))), row_values(aligned(2 * (count + 1) * sizeof(float))),
          indices(aligned(count * sizeof(unsigned int))), row_flags(aligned(2 * (count + 1))),
          steps(aligned(count * metal_superposition_cells_per_point_k)), seeds(aligned(5 * 13 * sizeof(float))) {}

    constexpr unsigned long total() const {
        return 2 * levels + moved + 2 * features + 2 * path_values + row_values + 6 * indices + row_flags + steps +
               seeds;
    }
};

/** Bytes one pair's scratch takes for chains of up to @p points points. */
constexpr unsigned long metal_superposition_scratch_bytes(unsigned long points) {
    return metal_superposition_slices_t(points ? points : 1).total();
}

} // namespace unum::usearch::shapes

#if defined(__METAL_VERSION__)

using namespace metal;

namespace unum::usearch::shapes {

/** The walk families of the kits, by the kernel kinds the host stores and a launch scores under:
 *  NumKong's @c nk_kernel_chamfers_packed_k and kin, and a letter of its own for a family whose
 *  kind spells no character, as Warping-Procrustes', or whose kind kits of two scales share. */
enum metal_shapes_kernel_t : uint {
    metal_chamfer_kernel_k = '8',
    metal_hausdorff_kernel_k = '9',
    metal_wasserstein_procrustes_kernel_k = 't',
    metal_gromov_wasserstein_kernel_k = 'c',
    metal_warping_procrustes_kernel_k = 'w',
    metal_protein_superposition_kernel_k = 'p',
    metal_rna_superposition_kernel_k = 'r',
};

#pragma region Superposition

/** TM-score's distance scale for Cα backbones at mean chain length @p length, floored at 0.5. */
struct metal_protein_superposition_scale_t {
    static float of(float length) {
        // MSL has no cbrt; the base is positive on this branch, so powr is defined there.
        float const scale = length > 15 ? 1.24f * metal::powr(length - 15, 1.0f / 3.0f) - 1.8f : 0.0f;
        return scale > 0.5f ? scale : 0.5f;
    }
};

/** US-align's distance scale for RNA C3′ traces at mean chain length @p length. */
struct metal_rna_superposition_scale_t {
    static float of(float length) {
        return length <= 11   ? 0.3f
               : length <= 15 ? 0.4f
               : length <= 19 ? 0.5f
               : length <= 23 ? 0.6f
               : length < 30  ? 0.7f
                              : 0.6f * metal::sqrt(length - 0.5f) - 2.5f;
    }
};

/** The point count of an f16 pack, from its header. */
inline uint metal_superposition_points(device uchar const* pack) {
    return nk_shapes_packed_header_f16_metal_(pack)->points;
}

/** Whether every coordinate of an f16 pack is finite, as the largest radius NumKong folds them
 *  into tells. */
inline bool metal_superposition_finite(device uchar const* pack) {
    float const radius = nk_shapes_packed_header_f16_metal_(pack)->max_radius;
    return (as_type<uint>(radius) & 0x7F800000u) != 0x7F800000u;
}

/** Writes an f16 pack's chain in its principal axes at the pack's unit into @p points, the lanes
 *  sharing the points, and returns its count. */
inline uint metal_superposition_widen(device uchar const* pack, device float* points, uint lane) {
    uint const count = metal_superposition_points(pack);
    uint stride = 0;
    device half const* const axes = nk_shapes_packed_axes_f16_metal_(pack, stride);
    float const unit = nk_shapes_unit_f16_metal_(pack);
    for (uint point = lane; point < count; point += metal_warp_t::width_k)
        for (uint axis = 0; axis != 3; ++axis) points[3 * point + axis] = float(axes[axis * stride + point]) * unit;
    return count;
}

/**
 *  @brief A lower bound on the superposition distance of @p first and @p second , from their
 *      headers alone: no pair aligns more points than its shorter chain, so the score is at most
 *      that count, and the bound is the distance that score would give, in the scorer's arithmetic.
 *
 *  A non-finite pack bounds nothing, so the pair reaches the scorer and scores NaN.
 */
inline float metal_superposition_bound(device uchar const* first, device uchar const* second) {
    if (!metal_superposition_finite(first) || !metal_superposition_finite(second)) return 0;
    uint const first_points = metal_superposition_points(first), second_points = metal_superposition_points(second);
    if (!first_points || !second_points) return 0;
    uint const shorter = first_points < second_points ? first_points : second_points;
    float const length = (float(first_points) + float(second_points)) / 2;
    return 1 - float(shorter) / length;
}

/** One pair of chains on one simdgroup at the distance scale of @p scale_type_ : every member is
 *  called by every lane alike, the column chain is moved onto the row chain level by level, and
 *  the best saturating score is kept. */
template <typename scale_type_>
class metal_superposition_pair {
  public:
    /** Carves the buffers for chains of up to @p count points from @p share . */
    metal_superposition_pair(device uchar* share, uint count, uint lane)
        : lane_(lane), features_stride_(count ? count : 1), row_values_stride_(count + 1) {
        metal_superposition_slices_t const slices(count ? count : 1);
        device uchar* at = share;
        auto take = [&](ulong bytes) {
            device uchar* const taken = at;
            at += bytes;
            return taken;
        };
        row_levels_ = (device float*)take(slices.levels);
        column_levels_ = (device float*)take(slices.levels);
        moved_ = (device float*)take(slices.moved);
        row_features_ = (device float*)take(slices.features);
        column_features_ = (device float*)take(slices.features);
        path_similarities_ = (device float*)take(slices.path_values);
        median_values_ = (device float*)take(slices.path_values);
        row_values_ = (device float*)take(slices.row_values);
        band_begins_ = (device uint*)take(slices.indices);
        band_ends_ = (device uint*)take(slices.indices);
        path_rows_ = (device uint*)take(slices.indices);
        path_columns_ = (device uint*)take(slices.indices);
        kept_rows_ = (device uint*)take(slices.indices);
        kept_columns_ = (device uint*)take(slices.indices);
        row_flags_ = take(slices.row_flags);
        steps_ = take(slices.steps);
        seeds_ = (device float*)take(slices.seeds);
    }

    /** The distance between the canonical packs @p first and @p second . */
    float distance(device uchar const* first, device uchar const* second) {
        if (!metal_superposition_finite(first) || !metal_superposition_finite(second))
            return metal::numeric_limits<float>::quiet_NaN();
        uint const rows = metal_superposition_widen(first, row_levels_, lane_);
        uint const columns = metal_superposition_widen(second, column_levels_, lane_);
        metal_warp_t::sync();
        if (!rows || !columns) return rows == columns ? 0 : 1;
        float const length = (float(rows) + float(columns)) / 2;
        scale_ = scale_type_::of(length), inverse_scale_squared_ = 1 / (scale_ * scale_);
        best_ = 0, path_count_ = kept_count_ = 0;
        flip_(0);
        for (uint cell = 0; cell != 9; ++cell) kept_rotation_[cell] = rotation_[cell];
        kept_shift_[0] = kept_shift_[1] = kept_shift_[2] = 0;

        // Halve both chains together until the shorter fits 64 points, each level after its parent
        uint level_rows[32] = {rows}, level_columns[32] = {columns}, row_offsets[32] = {0}, column_offsets[32] = {0};
        uint levels = 0;
        while ((level_rows[levels] < level_columns[levels] ? level_rows[levels] : level_columns[levels]) >
               metal_superposition_coarse_points_k) {
            row_offsets[levels + 1] = row_offsets[levels] + level_rows[levels];
            column_offsets[levels + 1] = column_offsets[levels] + level_columns[levels];
            level_rows[levels + 1] = halve_(row_levels_ + 3 * row_offsets[levels], level_rows[levels],
                                            row_levels_ + 3 * row_offsets[levels + 1]);
            level_columns[levels + 1] = halve_(column_levels_ + 3 * column_offsets[levels], level_columns[levels],
                                               column_levels_ + 3 * column_offsets[levels + 1]);
            ++levels;
        }
        auto enter = [&](uint level) {
            row_points_ = row_levels_ + 3 * row_offsets[level];
            column_points_ = column_levels_ + 3 * column_offsets[level];
            rows_ = level_rows[level], columns_ = level_columns[level];
        };
        enter(levels);
        seed_();
        while (levels--) {
            enter(levels);
            upsampled_bands_();
            for (uint cell = 0; cell != 9; ++cell) rotation_[cell] = kept_rotation_[cell];
            for (uint axis = 0; axis != 3; ++axis) shift_[axis] = kept_shift_[axis];
            best_ = 0, kept_count_ = 0;
            refine_(1);
        }
        polish_();
        return 1 - best_ / length;
    }

  private:
    static constexpr constant uint lanes_k = metal_warp_t::width_k;
    static constexpr constant float gap_k = 0.6f;
    static constexpr constant uint unset_k = ~0u;

    /** Which similarity an alignment reads: the local features' or the moved points'. */
    enum class similarity_t { features_k, moved_k };

    /** Which pairs a fit takes: every pair given, or those whose similarity passes the
     *  threshold. */
    enum class fitted_pairs_t { every_k, passing_k };

    uint lane_, features_stride_, row_values_stride_;
    device float *row_levels_, *column_levels_, *moved_, *row_features_, *column_features_;
    device float *path_similarities_, *median_values_, *row_values_, *seeds_;
    device uint *band_begins_, *band_ends_, *path_rows_, *path_columns_, *kept_rows_, *kept_columns_;
    device uchar *row_flags_, *steps_;

    device float const *row_points_ = nullptr, *column_points_ = nullptr;
    uint rows_ = 0, columns_ = 0, cells_per_row_ = 0, path_count_ = 0, kept_count_ = 0;
    float rotation_[9], shift_[3], kept_rotation_[9], kept_shift_[3], feature_weights_[5];
    float scale_ = 1, inverse_scale_squared_ = 1, best_ = 0;

    /** The sum of every lane's @p value. */
    template <typename value_type_>
    static value_type_ sum_(value_type_ value) {
        for (uint mask = lanes_k / 2; mask; mask >>= 1) value += metal_warp_t::shuffle_xor(value, mask);
        return value;
    }

    /** Moves every column point by the current fit. */
    void move_columns_() {
        for (uint column = lane_; column < columns_; column += lanes_k) {
            device float const* point = column_points_ + 3 * column;
            for (uint axis = 0; axis != 3; ++axis)
                moved_[3 * column + axis] = rotation_[axis * 3] * point[0] + rotation_[axis * 3 + 1] * point[1] +
                                            rotation_[axis * 3 + 2] * point[2] + shift_[axis];
        }
        metal_warp_t::sync();
    }

    /** The feature similarity of @p row and @p column , by the inverse pooled variances. */
    float feature_similarity_(uint row, uint column) const {
        float exponent = 0;
        for (uint feature = 0; feature != 5; ++feature) {
            float const delta = row_features_[feature * features_stride_ + row] -
                                column_features_[feature * features_stride_ + column];
            exponent += feature_weights_[feature] * delta * delta;
        }
        return metal::exp(-exponent);
    }

    /** The saturating similarity of @p row and the moved @p column . */
    float moved_similarity_(uint row, uint column) const {
        device float const *point = row_points_ + 3 * row, *moved = moved_ + 3 * column;
        float const delta_x = point[0] - moved[0], delta_y = point[1] - moved[1], delta_z = point[2] - moved[2];
        return 1 / (1 + (delta_x * delta_x + delta_y * delta_y + delta_z * delta_z) * inverse_scale_squared_);
    }

    /**
     *  @brief TM-align's greedy semiglobal alignment of a level under its bands, writing the path.
     *
     *  Strips of @c lanes_k rows sweep as a wavefront, lane ℓ on row strip + ℓ and one column
     *  behind lane ℓ − 1, so the cell above is the shuffle of the step before and the diagonal the
     *  one before that; a strip's first row reads the last row of the strip above from the row
     *  buffer, which alternates between strips. Cells outside a band read as fresh starts. The
     *  best cell is the first in row-major order reaching the highest value, as the CPU's strict
     *  comparison keeps it, and lane 0 traces the path back.
     */
    template <similarity_t similarity_>
    void align_() {
        float best_value = 0;
        uint best_row = 0, best_column = 0;
        for (uint strip = 0, parity = 0; strip < rows_; strip += lanes_k, parity ^= 1) {
            uint const row = strip + lane_;
            bool const live = row < rows_;
            uint const begin = live ? band_begins_[row] : 0, end = live ? band_ends_[row] : 0;
            uint const last_row = (rows_ - strip < lanes_k ? rows_ : strip + lanes_k) - 1;
            // Lane ℓ reaches column c at step c − first + ℓ, so sweeps start at the least begin + ℓ
            uint first = live ? begin + lane_ : ~0u, past = live && end > begin ? end + lane_ : 0;
            for (uint mask = lanes_k / 2; mask; mask >>= 1) {
                uint const other_first = metal_warp_t::shuffle_xor(first, mask);
                uint const other_past = metal_warp_t::shuffle_xor(past, mask);
                first = other_first < first ? other_first : first, past = other_past > past ? other_past : past;
            }
            device float const* above_values = row_values_ + (parity ^ 1) * row_values_stride_;
            device uchar const* above_flags = row_flags_ + (parity ^ 1) * row_values_stride_;
            device float* below_values = row_values_ + parity * row_values_stride_;
            device uchar* below_flags = row_flags_ + parity * row_values_stride_;
            uint const above_begin = strip ? band_begins_[strip - 1] : 0, above_end = strip ? band_ends_[strip - 1] : 0;
            float published = 0, left = 0, last_up = 0;
            bool published_matched = false, left_matched = false;
            for (uint step = 0; past > first && step < past - first; ++step) {
                uint const column = first + step - lane_;
                float up = simd_shuffle_up(published, ushort(1));
                bool up_matched = simd_shuffle_up(uint(published_matched), ushort(1)) != 0;
                float diagonal = last_up;
                if (lane_ == 0) {
                    bool const above = strip && column >= above_begin && column < above_end;
                    bool const above_left = strip && column > above_begin && column - 1 < above_end;
                    up = above ? above_values[column] : 0, up_matched = above && above_flags[column];
                    diagonal = above_left ? above_values[column - 1] : 0;
                }
                last_up = up;
                float value = 0;
                bool matched = false;
                bool const inside = live && step >= lane_ && column >= begin && column < end;
                if (inside) {
                    float const similarity = similarity_ == similarity_t::features_k ? feature_similarity_(row, column)
                                                                                     : moved_similarity_(row, column);
                    float const match = diagonal + similarity;
                    float const gap_up = up - (up_matched ? gap_k : 0.0f);
                    float const gap_left = left - (left_matched ? gap_k : 0.0f);
                    uchar const kind = match >= gap_up && match >= gap_left ? 1 : gap_left >= gap_up ? 3 : 2;
                    value = kind == 1 ? match : kind == 3 ? gap_left : gap_up, matched = kind == 1;
                    steps_[row * cells_per_row_ + column - begin] = kind;
                }
                if (inside && value > best_value) best_value = value, best_row = row + 1, best_column = column + 1;
                if (inside && row == last_row) below_values[column] = value, below_flags[column] = matched;
                left = value, left_matched = matched, published = value, published_matched = matched;
            }
            metal_warp_t::sync();
        }
        for (uint mask = lanes_k / 2; mask; mask >>= 1) {
            float const other_value = metal_warp_t::shuffle_xor(best_value, mask);
            uint const other_row = metal_warp_t::shuffle_xor(best_row, mask);
            uint const other_column = metal_warp_t::shuffle_xor(best_column, mask);
            if (other_value > best_value || (other_value == best_value && other_row < best_row))
                best_value = other_value, best_row = other_row, best_column = other_column;
        }
        uint count = 0;
        if (lane_ == 0) {
            for (uint row = best_row, column = best_column;
                 row && column && column - 1 >= band_begins_[row - 1] && column - 1 < band_ends_[row - 1];) {
                uchar const kind = steps_[(row - 1) * cells_per_row_ + column - 1 - band_begins_[row - 1]];
                if (kind == 1) path_rows_[count] = --row, path_columns_[count++] = --column;
                else if (kind == 2) --row;
                else --column;
            }
            for (uint low = 0, high = count; low + 1 < high; ++low, --high) {
                uint const row = path_rows_[low], column = path_columns_[low];
                path_rows_[low] = path_rows_[high - 1], path_columns_[low] = path_columns_[high - 1];
                path_rows_[high - 1] = row, path_columns_[high - 1] = column;
            }
        }
        path_count_ = metal_warp_t::shuffle(count, 0);
        metal_warp_t::sync();
    }

    /** Scores the path under the fit as Σ 1 / (1 + d² / d0²), keeping each pair's term. */
    float path_score_() {
        float sum = 0;
        for (uint index = lane_; index < path_count_; index += lanes_k) {
            device float const *row = row_points_ + 3 * path_rows_[index],
                               *column = column_points_ + 3 * path_columns_[index];
            float distance_squared = 0;
            for (uint axis = 0; axis != 3; ++axis) {
                float const delta = row[axis] - (rotation_[axis * 3] * column[0] + rotation_[axis * 3 + 1] * column[1] +
                                                 rotation_[axis * 3 + 2] * column[2] + shift_[axis]);
                distance_squared += delta * delta;
            }
            float const similarity = 1 / (1 + distance_squared * inverse_scale_squared_);
            path_similarities_[index] = similarity, sum += similarity;
        }
        metal_warp_t::sync();
        return sum_(sum);
    }

    /** The proper rotation of NumKong's SVD of the cross-covariance @p covariance . */
    static void rotation_of_(thread float const* covariance, thread float* rotation) {
        float svd_left[9], svd_diagonal[9], svd_right[9];
        nk_svd3x3_f32_metal_(covariance, svd_left, svd_diagonal, svd_right);
        nk_rotation_from_svd_f32_metal_(svd_left, svd_right, rotation);
        if (nk_det3x3_f32_metal_(rotation) < 0) {
            svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
            nk_rotation_from_svd_f32_metal_(svd_left, svd_right, rotation);
        }
    }

    /** Fits the column chain onto the row chain, row ≈ R × column + t, over the @p count pairs of
     *  @p pair_rows and @p pair_columns that @p fitted names, as NumKong's superposition does: a
     *  proper rotation, the identity under 3 pairs, and a shift moving the centroids together,
     *  none for no pairs at all. */
    void fit_pairs_(device uint const* pair_rows, device uint const* pair_columns, uint count, fitted_pairs_t fitted,
                    float threshold) {
        auto taken = [&](uint index) {
            return fitted == fitted_pairs_t::every_k || path_similarities_[index] > threshold;
        };
        float sums[6] = {0, 0, 0, 0, 0, 0};
        uint kept = 0;
        for (uint index = lane_; index < count; index += lanes_k) {
            if (!taken(index)) continue;
            device float const *row = row_points_ + 3 * pair_rows[index],
                               *column = column_points_ + 3 * pair_columns[index];
            for (uint axis = 0; axis != 3; ++axis) sums[axis] += column[axis], sums[3 + axis] += row[axis];
            ++kept;
        }
        kept = sum_(kept);
        for (uint entry = 0; entry != 6; ++entry) sums[entry] = sum_(sums[entry]);
        for (uint cell = 0; cell != 9; ++cell) rotation_[cell] = cell % 4 ? 0 : 1;
        if (!kept) {
            shift_[0] = shift_[1] = shift_[2] = 0;
            return;
        }
        float column_centroid[3], row_centroid[3];
        for (uint axis = 0; axis != 3; ++axis)
            column_centroid[axis] = sums[axis] / float(kept), row_centroid[axis] = sums[3 + axis] / float(kept);
        if (kept >= 3) {
            float covariance[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            for (uint index = lane_; index < count; index += lanes_k) {
                if (!taken(index)) continue;
                device float const *row = row_points_ + 3 * pair_rows[index],
                                   *column = column_points_ + 3 * pair_columns[index];
                float const centred_column[3] = {column[0] - column_centroid[0], column[1] - column_centroid[1],
                                                 column[2] - column_centroid[2]};
                float const centred_row[3] = {row[0] - row_centroid[0], row[1] - row_centroid[1],
                                              row[2] - row_centroid[2]};
                for (uint cell = 0; cell != 9; ++cell)
                    covariance[cell] += centred_column[cell / 3] * centred_row[cell % 3];
            }
            for (uint cell = 0; cell != 9; ++cell) covariance[cell] = sum_(covariance[cell]);
            rotation_of_(covariance, rotation_);
        }
        for (uint axis = 0; axis != 3; ++axis)
            shift_[axis] = row_centroid[axis] -
                           (rotation_[axis * 3] * column_centroid[0] + rotation_[axis * 3 + 1] * column_centroid[1] +
                            rotation_[axis * 3 + 2] * column_centroid[2]);
    }

    /** Fits over the path pairs above @p threshold , or over all of them when fewer than 3 are. */
    void fit_(float threshold) {
        if (!path_count_) return;
        uint passing = 0;
        for (uint index = lane_; index < path_count_; index += lanes_k)
            passing += path_similarities_[index] > threshold;
        fitted_pairs_t const fitted = sum_(passing) < 3 ? fitted_pairs_t::every_k : fitted_pairs_t::passing_k;
        fit_pairs_(path_rows_, path_columns_, path_count_, fitted, threshold);
    }

    void keep_(float score) {
        if (!(score > best_)) return;
        best_ = score, kept_count_ = path_count_;
        for (uint cell = 0; cell != 9; ++cell) kept_rotation_[cell] = rotation_[cell];
        for (uint axis = 0; axis != 3; ++axis) kept_shift_[axis] = shift_[axis];
        for (uint index = lane_; index < path_count_; index += lanes_k)
            kept_rows_[index] = path_rows_[index], kept_columns_[index] = path_columns_[index];
        metal_warp_t::sync();
    }

    /** Runs @p rounds from the fit: align, score, refit on pairs closer than d0, score again,
     *  keeping the best; returns the best score of these rounds. */
    float refine_(uint rounds) {
        float best = 0;
        for (uint round = 0; round != rounds; ++round) {
            move_columns_();
            align_<similarity_t::moved_k>();
            float const aligned = path_score_();
            keep_(aligned);
            fit_(0.5f);
            float const refit = path_score_();
            keep_(refit);
            float const higher = aligned > refit ? aligned : refit;
            best = higher > best ? higher : best;
        }
        return best;
    }

    void flip_(uint flip) {
        for (uint cell = 0; cell != 9; ++cell) rotation_[cell] = 0;
        rotation_[0] = (flip & 1) ? -1 : 1, rotation_[4] = (flip & 2) ? -1 : 1, rotation_[8] = (flip & 4) ? -1 : 1;
        shift_[0] = shift_[1] = shift_[2] = 0;
    }

    /** The signed volume of the tetrahedron of the 4 consecutive points from @p first . */
    static float signed_volume_(device float const* first) {
        float edges[9];
        for (uint edge = 0; edge != 3; ++edge)
            for (uint axis = 0; axis != 3; ++axis) edges[edge * 3 + axis] = first[3 * (edge + 1) + axis] - first[axis];
        return (edges[0] * (edges[4] * edges[8] - edges[5] * edges[7]) -
                edges[1] * (edges[3] * edges[8] - edges[5] * edges[6]) +
                edges[2] * (edges[3] * edges[7] - edges[4] * edges[6])) /
               6;
    }

    /** Five rotation-free features of every point: the distances 2, 3 and 4 further along the
     *  chain, or back from its end, the signed volume of 4 consecutive points, and how many
     *  neighbours lie within 10. */
    void features_(device float const* points, uint count, device float* features) {
        // The longest step between consecutive points bounds how fast the chain returns within 10
        float longest_step = 0;
        for (uint index = lane_; index + 1 < count; index += lanes_k) {
            device float const* point = points + 3 * index;
            float const delta_x = point[3] - point[0], delta_y = point[4] - point[1], delta_z = point[5] - point[2];
            float const step = metal::sqrt(delta_x * delta_x + delta_y * delta_y + delta_z * delta_z);
            longest_step = step > longest_step ? step : longest_step;
        }
        for (uint mask = lanes_k / 2; mask; mask >>= 1) {
            float const other = metal_warp_t::shuffle_xor(longest_step, mask);
            longest_step = other > longest_step ? other : longest_step;
        }
        longest_step *= 1.00001f;
        for (uint index = lane_; index < count; index += lanes_k) {
            device float const* point = points + 3 * index;
            for (uint offset = 2; offset != 5; ++offset) {
                uint const partner = index + offset < count ? index + offset : index >= offset ? index - offset : index;
                device float const* other = points + 3 * partner;
                float const delta_x = other[0] - point[0], delta_y = other[1] - point[1], delta_z = other[2] - point[2];
                features[(offset - 2) * features_stride_ + index] = metal::sqrt(delta_x * delta_x + delta_y * delta_y +
                                                                                delta_z * delta_z);
            }
            features[3 * features_stride_ + index] =
                count >= 4 ? signed_volume_(points + 3 * (index + 3 < count ? index : count - 4)) : 0;
            uint neighbours = 0;
            for (uint other = 0; other < count;) {
                float const delta_x = points[3 * other] - point[0], delta_y = points[3 * other + 1] - point[1];
                float const delta_z = points[3 * other + 2] - point[2];
                float const squared = delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
                if (squared < 100) {
                    neighbours += other != index, ++other;
                    continue;
                }
                // The next points stay farther than 10 while the distance left exceeds their
                // steps, with a margin for rounding, so skipping them counts what a full scan does
                float const distance = metal::sqrt(squared), slack = distance - 10 - 1e-3f - distance * 1e-5f;
                float const skippable = longest_step > 0 && slack > 0 ? slack / longest_step : 0;
                other += 1 + (skippable < float(count) ? uint(skippable) : count);
            }
            features[4 * features_stride_ + index] = float(neighbours);
        }
        metal_warp_t::sync();
    }

    /** Weighs each feature by the inverse of its variance pooled over both chains, or by 1 where
     *  that variance vanishes or its inverse overflows. */
    void feature_weights_from_variances_() {
        for (uint feature = 0; feature != 5; ++feature) {
            float pooled = 0;
            for (uint side = 0; side != 2; ++side) {
                device float const* values = (side ? column_features_ : row_features_) + feature * features_stride_;
                uint const count = side ? columns_ : rows_;
                float sum = 0;
                for (uint index = lane_; index < count; index += lanes_k) sum += values[index];
                float const mean = sum_(sum) / float(count);
                float deviations = 0;
                for (uint index = lane_; index < count; index += lanes_k)
                    deviations += (values[index] - mean) * (values[index] - mean);
                pooled += sum_(deviations) / float(count) / 2;
            }
            float const inverse = pooled > 0 ? 1 / pooled : 1;
            feature_weights_[feature] = metal::isinf(inverse) ? 1.0f : inverse;
        }
    }

    /** Partitions @p values from @p low to @p high around their middle one, as Lomuto's scheme
     *  does, and returns where that pivot lands. */
    static uint partition_(device float* values, uint low, uint high) {
        uint const middle = (low + high) / 2;
        float const pivot = values[middle];
        values[middle] = values[high], values[high] = pivot;
        uint store = low;
        for (uint index = low; index != high; ++index) {
            if (!(values[index] < pivot)) continue;
            float const swapped = values[index];
            values[index] = values[store], values[store++] = swapped;
        }
        values[high] = values[store], values[store] = pivot;
        return store;
    }

    /** The lower median of the path's feature similarities, kept as its pairs' similarities. */
    float path_feature_median_() {
        for (uint index = lane_; index < path_count_; index += lanes_k)
            path_similarities_[index] = median_values_[index] = feature_similarity_(path_rows_[index],
                                                                                    path_columns_[index]);
        metal_warp_t::sync();
        if (!path_count_) return 0;
        float median = 0;
        if (lane_ == 0) {
            device float* values = median_values_;
            uint low = 0, high = path_count_ - 1, wanted = (path_count_ - 1) / 2;
            while (low < high) {
                uint const store = partition_(values, low, high);
                if (wanted == store) break;
                if (wanted < store) high = store - 1;
                else low = store + 1;
            }
            median = values[wanted];
        }
        return metal_warp_t::shuffle(median, 0);
    }

    /** At the coarsest level: the local-feature path's fit and the 4 proper flips each take one
     *  round, and the best two take two more. */
    void seed_() {
        features_(row_points_, rows_, row_features_);
        features_(column_points_, columns_, column_features_);
        feature_weights_from_variances_();
        for (uint row = lane_; row < rows_; row += lanes_k) band_begins_[row] = 0, band_ends_[row] = columns_;
        cells_per_row_ = columns_;
        metal_warp_t::sync();
        align_<similarity_t::features_k>();
        float const median = path_feature_median_();
        flip_(0);
        fit_(median);
        // Each seed's 9 rotation cells, 3 shifts and score
        uint const proper_flips_k[4] = {0, 3, 5, 6};
        for (uint seed = 0; seed != 5; ++seed) {
            if (seed) flip_(proper_flips_k[seed - 1]);
            float const score = refine_(1);
            if (lane_ == 0) {
                for (uint cell = 0; cell != 9; ++cell) seeds_[seed * 13 + cell] = rotation_[cell];
                for (uint axis = 0; axis != 3; ++axis) seeds_[seed * 13 + 9 + axis] = shift_[axis];
                seeds_[seed * 13 + 12] = score;
            }
        }
        metal_warp_t::sync();
        auto score_of = [&](uint seed) { return seeds_[seed * 13 + 12]; };
        uint first = 0, second = 1;
        if (score_of(second) > score_of(first)) first = 1, second = 0;
        for (uint seed = 2; seed != 5; ++seed)
            if (score_of(seed) > score_of(first)) second = first, first = seed;
            else if (score_of(seed) > score_of(second)) second = seed;
        for (uint rank = 0; rank != 2; ++rank) {
            uint const survivor = rank ? second : first;
            for (uint cell = 0; cell != 9; ++cell) rotation_[cell] = seeds_[survivor * 13 + cell];
            for (uint axis = 0; axis != 3; ++axis) shift_[axis] = seeds_[survivor * 13 + 9 + axis];
            refine_(2);
        }
    }

    /** Fills the @p centers no kept pair set: rows before the first set one step back from it,
     *  rows between two set ones lie on the line joining them, rows past the last step on from
     *  it, and with none set every row lies on the diagonal. */
    void fill_centers_(device uint* centers) const {
        uint anchor = rows_;
        for (uint row = 0; row != rows_ && anchor == rows_; ++row)
            if (centers[row] != unset_k) anchor = row;
        if (anchor == rows_) {
            for (uint row = 0; row != rows_; ++row) centers[row] = uint(ulong(row) * columns_ / rows_);
            return;
        }
        for (uint row = 0; row != anchor; ++row)
            centers[row] = centers[anchor] > anchor - row ? centers[anchor] - (anchor - row) : 0;
        uint last = anchor;
        for (uint row = anchor + 1; row != rows_; ++row) {
            if (centers[row] == unset_k) continue;
            ulong const run = row - last;
            for (uint between = last + 1; between != row; ++between) {
                ulong const offset = between - last;
                centers[between] = uint((ulong(centers[last]) * (run - offset) + ulong(centers[row]) * offset) / run);
            }
            last = row;
        }
        for (uint row = last + 1; row != rows_; ++row) {
            uint const center = centers[last] + (row - last);
            centers[row] = center < columns_ ? center : columns_ - 1;
        }
    }

    /** Bands each row ±32 around the kept path of the level above, rows between kept pairs on the
     *  line joining them. */
    void upsampled_bands_() {
        device uint* const centers = band_begins_;
        uint const band_k = metal_superposition_band_k;
        for (uint row = lane_; row < rows_; row += lanes_k) centers[row] = unset_k;
        metal_warp_t::sync();
        for (uint index = lane_; index < kept_count_; index += lanes_k) {
            uint const row = 2 * kept_rows_[index], column = 2 * kept_columns_[index];
            for (uint odd = 0; odd != 2; ++odd)
                if (row + odd < rows_) centers[row + odd] = column + odd < columns_ ? column + odd : columns_ - 1;
        }
        metal_warp_t::sync();
        if (lane_ == 0) fill_centers_(centers);
        metal_warp_t::sync();
        for (uint row = lane_; row < rows_; row += lanes_k) {
            uint const center = centers[row];
            band_begins_[row] = center > band_k ? center - band_k : 0;
            band_ends_[row] = center + band_k + 1 < columns_ ? center + band_k + 1 : columns_;
        }
        cells_per_row_ = 2 * band_k + 1 < columns_ ? 2 * band_k + 1 : columns_;
        metal_warp_t::sync();
    }

    /** Fits the @p count path pairs from @p first , then refits on the path's pairs above
     *  @p threshold up to 20 times while the score rises, keeping the best. */
    void refit_fragment_(uint first, uint count, float threshold) {
        fit_pairs_(path_rows_ + first, path_columns_ + first, count, fitted_pairs_t::every_k, 0);
        float previous = 0;
        for (uint iteration = 0; iteration != 20; ++iteration) {
            float const score = path_score_();
            if (!(score > previous)) return;
            previous = score, best_ = score > best_ ? score : best_;
            fit_(threshold);
        }
    }

    /** Polishes the kept path's superposition as the TM-score program does: fits fragments of it,
     *  halving from the whole path to an eighth of it or 8 pairs, each moved by half its length,
     *  then refits each on the pairs within d0 clamped to [4.5, 8] until the score stops rising. */
    void polish_() {
        uint const count = kept_count_;
        if (count < 3) return;
        for (uint index = lane_; index < count; index += lanes_k)
            path_rows_[index] = kept_rows_[index], path_columns_[index] = kept_columns_[index];
        path_count_ = count;
        metal_warp_t::sync();
        float const cutoff = scale_ < 4.5f ? 4.5f : scale_ > 8.0f ? 8.0f : scale_;
        float const threshold = 1 / (1 + cutoff * cutoff * inverse_scale_squared_);
        uint const shortest = count / 8 > 8 ? count / 8 : 8;
        for (uint pairs = count; pairs >= shortest || pairs == count; pairs /= 2) {
            uint const step = pairs / 2 ? pairs / 2 : 1;
            for (uint start = 0; start + pairs <= count; start += step)
                refit_fragment_(count - start - pairs, pairs, threshold);
        }
    }

    /** Halves @p count points into the centroids of consecutive pairs, a lone last point kept. */
    uint halve_(device float const* points, uint count, device float* halved) {
        uint const halves = (count + 1) / 2;
        for (uint index = lane_; index < halves; index += lanes_k) {
            uint const first = 2 * index, second = first + 1 < count ? first + 1 : first;
            for (uint axis = 0; axis != 3; ++axis)
                halved[3 * index + axis] = (points[3 * first + axis] + points[3 * second + axis]) / 2;
        }
        metal_warp_t::sync();
        return halves;
    }
};

/**
 *  @brief The superposition distance between the f16 packs @p query and @p entry at the scale
 *      of @p scale_type_ , in f32, by every lane of one simdgroup.
 *
 *  The lanes score in the @p share_bytes of scratch at @p share , which
 *  @ref metal_superposition_scratch_bytes sizes for the longer chain. The pair is put in canonical
 *  order first, the chain with fewer points first and then the smaller pack bytes, so a swapped
 *  pair scores bit for bit the same, as on the CPU. A share too small for the longer chain scores
 *  NaN rather than writing past it.
 */
template <typename scale_type_>
inline float metal_superposition_distance(device uchar const* query, device uchar const* entry, device uchar* share,
                                          ulong share_bytes, uint lane) {
    uint const query_points = metal_superposition_points(query), entry_points = metal_superposition_points(entry);
    uint const longer = query_points > entry_points ? query_points : entry_points;
    if (metal_superposition_scratch_bytes(longer) > share_bytes) return metal::numeric_limits<float>::quiet_NaN();
    bool swapped = entry_points < query_points;
    if (query_points == entry_points) {
        // Equal counts make equal pack sizes, so the first differing byte orders the packs
        uint stride = 0;
        device half const* const axes = nk_shapes_packed_axes_f16_metal_(query, stride);
        uint const bytes = uint((device uchar const*)axes - query) + 3 * stride * sizeof(half);
        int order = 0;
        for (uint base = 0; base < bytes && !order; base += metal_warp_t::width_k) {
            uint const at = base + lane;
            int const difference = at < bytes ? int(entry[at]) - int(query[at]) : 0;
            metal_warp_t::mask_t const differing = metal_warp_t::ballot(difference != 0);
            if (differing) order = metal_warp_t::shuffle(difference, ctz(differing));
        }
        swapped = order < 0;
    }
    metal_superposition_pair<scale_type_> pair(share, longer, lane);
    return swapped ? pair.distance(entry, query) : pair.distance(query, entry);
}

#pragma endregion Superposition

/** The pack a walk scores against, where its entry lies. */
struct metal_pack_query_t {
    device uchar const* pack;
};

/** Chamfer and Hausdorff, or the transport, the Warping-Procrustes or the superposition @p family_
 *  names, between f16 packs in f32 math, a simdgroup to a shape, on the one rung walking by
 *  @p family_ . */
template <uint family_>
struct metal_f16_shapes_kit {
    using canonical_query_t = metal_pack_query_t;

    /** One rung, serving every cloud. */
    static constexpr constant uint canonical_rungs_k[1] = {family_};

    static constexpr uint canonical_lanes_per_entry(uint) { return metal_simdgroup_width_k; }

    /** Simdgroups that score one pair together on the rung walking by @p rung : one per sign flip
     *  of a transport, one for every other family. */
    static constexpr uint canonical_team_simdgroups(uint rung) {
        return rung == metal_wasserstein_procrustes_kernel_k || rung == metal_gromov_wasserstein_kernel_k ? 8 : 1;
    }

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

    /** The gap between the two clouds' largest radii, from their headers alone, bounds Hausdorff,
     *  and the shorter chain's count bounds superposition; nothing bounds Chamfer, a transport or
     *  Warping-Procrustes. */
    static float canonical_lower_bound(uint metric, thread canonical_query_t const& query, device uchar const* data,
                                       uint) {
        if constexpr (family_ == metal_protein_superposition_kernel_k || family_ == metal_rna_superposition_kernel_k)
            return metal_superposition_bound(query.pack, data);
        else return metric == metal_hausdorff_kernel_k ? nk_hausdorff_bound_packed_f16_metal_(query.pack, data) : 0.0f;
    }

    template <uint rung_>
    static float canonical_distance(uint metric, thread canonical_query_t const& query, device uchar const* data, uint,
                                    float radius, device uchar* canonical_scratch, threadgroup float* records,
                                    uint rank, uint simdgroups, uint lane) {
        if constexpr (rung_ == metal_wasserstein_procrustes_kernel_k)
            return wasserstein_procrustes_(query.pack, data, canonical_scratch, records, rank, simdgroups, lane);
        else if constexpr (rung_ == metal_gromov_wasserstein_kernel_k)
            return gromov_wasserstein_(query.pack, data, canonical_scratch, records, rank, simdgroups, lane);
        else if constexpr (rung_ == metal_warping_procrustes_kernel_k)
            return warping_procrustes_(query.pack, data, canonical_scratch, lane);
        else if constexpr (rung_ == metal_protein_superposition_kernel_k)
            return superposition_<metal_protein_superposition_scale_t>(query.pack, data, canonical_scratch, lane);
        else if constexpr (rung_ == metal_rna_superposition_kernel_k)
            return superposition_<metal_rna_superposition_scale_t>(query.pack, data, canonical_scratch, lane);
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

    /** The Warping-Procrustes distance between two packs on one simdgroup, in its own @p scratch
     *  carved for the longer chain; out of line, as @ref wasserstein_procrustes_ . */
    __attribute__((noinline)) static float warping_procrustes_(device uchar const* query, device uchar const* shape,
                                                               device uchar* scratch, uint lane) {
        return nk_warpingprocrustes_simdgroup_packed_f16_metal_(query, shape, scratch, lane);
    }

    /** The superposition distance between two packs at the scale of @p scale_type_ on one
     *  simdgroup, in its own @p scratch carved for the longer chain, NaN past the widest; out of
     *  line, as @ref wasserstein_procrustes_ . */
    template <typename scale_type_>
    __attribute__((noinline)) static float superposition_(device uchar const* query, device uchar const* shape,
                                                          device uchar* scratch, uint lane) {
        ulong const widest_bytes = metal_superposition_scratch_bytes(metal_superposition_widest_points_k);
        return metal_superposition_distance<scale_type_>(query, shape, scratch, widest_bytes, lane);
    }
};

using metal_f16_chamfer_kit_t = metal_f16_shapes_kit<metal_chamfer_kernel_k>;
using metal_f16_wasserstein_procrustes_kit_t = metal_f16_shapes_kit<metal_wasserstein_procrustes_kernel_k>;
using metal_f16_gromov_wasserstein_kit_t = metal_f16_shapes_kit<metal_gromov_wasserstein_kernel_k>;
using metal_f16_warping_procrustes_kit_t = metal_f16_shapes_kit<metal_warping_procrustes_kernel_k>;
using metal_f16_protein_superposition_kit_t = metal_f16_shapes_kit<metal_protein_superposition_kernel_k>;
using metal_f16_rna_superposition_kit_t = metal_f16_shapes_kit<metal_rna_superposition_kernel_k>;

} // namespace unum::usearch::shapes

#endif // defined(__METAL_VERSION__)
