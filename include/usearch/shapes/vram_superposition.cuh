/**
 *  @file include/usearch/shapes/vram_superposition.cuh
 *  @author Ash Vardanian
 *  @date December 1, 2026
 *  @brief Scores protein and RNA superposition on one CUDA warp or HIP wavefront, the device twin
 *      of @c superposition_pair in @c ram_metric.hpp.
 *
 *  Every step is the CPU schedule's: the centroid pyramid, the local-feature seed and the 4 proper
 *  flips, the ±32 bands, TM-align's greedy alignment, the fragment polish and the canonical order.
 *  The lanes share each step: they widen, halve and move points, score paths and sum fits. The
 *  greedy alignment sweeps strips of rows as a wavefront, a lane to a row, each lane one column
 *  behind the one above, so the cell above arrives by a shuffle. Every buffer a pair touches is a
 *  slice of the warp's own scratch, carved for the longer chain.
 *
 *  Chains are read in their packs' principal axes at each pack's unit. f16 packs compute in f32
 *  and f32 packs in f64, NumKong's math for each, and fit through NumKong's SVD in that math.
 *  Canonical pack order makes the distance symmetric bit for bit.
 *
 *  The vendor's metric includes this file after NumKong's device shapes header, and passes its
 *  warp type, which names the lanes and their shuffles.
 */
#pragma once

#include <cmath>   // `std::sqrt`, `std::cbrt`, `std::exp`, `std::isinf` - scales, features, similarities
#include <cstddef> // `std::size_t`

#include <limits>      // `std::numeric_limits` - a non-finite pair's distance
#include <type_traits> // `std::is_same_v` - a pack's scalar

#include <numkong/types.hpp> // `nk::f16_t`, `nk::f32_t` - the packs' scalars

#include "usearch/utilities/types.hpp"
#include "usearch/utilities/vram_queue.cuh" // `vram_bytes_span_u32_t` - a warp's scratch

namespace unum::usearch::shapes {
using namespace unum::usearch::utilities;

#pragma region Superposition

/** TM-score's distance scale for Cα backbones at mean chain length @p length, floored at 0.5. */
struct protein_superposition_scale_t {
    template <typename math_type_>
    static __device__ __forceinline__ math_type_ of(math_type_ length) noexcept {
        math_type_ const scale = length > 15 ? math_type_(1.24) * std::cbrt(length - 15) - math_type_(1.8)
                                             : math_type_(0);
        return scale > math_type_(0.5) ? scale : math_type_(0.5);
    }
};

/** US-align's distance scale for RNA C3′ traces at mean chain length @p length. */
struct rna_superposition_scale_t {
    template <typename math_type_>
    static __device__ __forceinline__ math_type_ of(math_type_ length) noexcept {
        return length <= 11   ? math_type_(0.3)
               : length <= 15 ? math_type_(0.4)
               : length <= 19 ? math_type_(0.5)
               : length <= 23 ? math_type_(0.6)
               : length < 30  ? math_type_(0.7)
                              : math_type_(0.6) * std::sqrt(length - math_type_(0.5)) - math_type_(2.5);
    }
};

/** The slices of one pair's scratch for chains of up to @p count points, in bytes, each a multiple
 *  of 16: both pyramids, the moved points, both chains' features, the path's similarities and
 *  their median's copy, two rows of alignment values, the bands, the path, the kept path, two rows
 *  of matched flags, the step bytes and the seeds' fits. */
template <typename math_type_>
struct vram_superposition_slices {
    static constexpr std::size_t coarse_points_k = 64, band_k = 32, cells_per_point_k = 2 * band_k + 1;
    std::size_t levels, moved, features, path_values, row_values, indices, row_flags, steps, seeds;

    explicit constexpr vram_superposition_slices(std::size_t count) noexcept
        : levels(round_up_to_multiple<std::size_t>(3 * (2 * count + coarse_points_k) * sizeof(math_type_), 16)),
          moved(round_up_to_multiple<std::size_t>(3 * count * sizeof(math_type_), 16)),
          features(round_up_to_multiple<std::size_t>(5 * count * sizeof(math_type_), 16)),
          path_values(round_up_to_multiple<std::size_t>(count * sizeof(math_type_), 16)),
          row_values(round_up_to_multiple<std::size_t>(2 * (count + 1) * sizeof(math_type_), 16)),
          indices(round_up_to_multiple<std::size_t>(count * sizeof(u32_t), 16)),
          row_flags(round_up_to_multiple<std::size_t>(2 * (count + 1), 16)),
          steps(round_up_to_multiple<std::size_t>(count * cells_per_point_k, 16)),
          seeds(round_up_to_multiple<std::size_t>(5 * 13 * sizeof(math_type_), 16)) {}

    constexpr std::size_t total() const noexcept {
        return 2 * levels + moved + 2 * features + 2 * path_values + row_values + 6 * indices + row_flags + steps +
               seeds;
    }
};

/** Bytes one pair's scratch takes for chains of up to @p points points. */
template <typename math_type_>
constexpr std::size_t vram_superposition_scratch_bytes(std::size_t points) noexcept {
    return vram_superposition_slices<math_type_>(points ? points : 1).total();
}

/** How a pack of @p scalar_type_ points opens: its header, its finiteness and its chain. */
template <typename scalar_type_>
struct vram_superposition_pack;

template <>
struct vram_superposition_pack<nk::f16_t> {
    using header_t = nk_shapes_packed_header_f32_t;

    /** Whether every coordinate is finite, as the largest radius NumKong folds them into tells. */
    static __device__ __forceinline__ bool finite(void const* pack) noexcept {
        f32_t const radius = static_cast<header_t const*>(pack)->max_radius;
        return (__float_as_uint(radius) & 0x7F800000u) != 0x7F800000u;
    }

    /** Writes the chain in its principal axes at the pack's unit into @p points, the lanes sharing
     *  the points, and returns its count. */
    template <typename math_type_>
    static __device__ __forceinline__ u32_t widen(void const* pack, math_type_* points, u32_t lane,
                                                  u32_t lanes) noexcept {
        u32_t const count = static_cast<header_t const*>(pack)->points;
        nk_size_t stride = 0;
        nk_f16_t const* const axes = nk_shapes_packed_axes_f16_simt_(pack, &stride);
        math_type_ const unit = nk_shapes_unit_f16_simt_(pack);
        for (u32_t point = lane; point < count; point += lanes)
            for (u32_t axis = 0; axis != 3; ++axis)
                points[3 * point + axis] = math_type_(nk_shapes_coordinate_f16_simt_(axes + axis * stride + point)) *
                                           unit;
        return count;
    }
};

template <>
struct vram_superposition_pack<nk::f32_t> {
    using header_t = nk_shapes_packed_header_f64_t;

    /** Whether every coordinate is finite, as the largest radius NumKong folds them into tells. */
    static __device__ __forceinline__ bool finite(void const* pack) noexcept {
        u64_t const bits = static_cast<u64_t>(__double_as_longlong(static_cast<header_t const*>(pack)->max_radius));
        return (bits & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
    }

    template <typename math_type_>
    static __device__ __forceinline__ u32_t widen(void const* pack, math_type_* points, u32_t lane,
                                                  u32_t lanes) noexcept {
        u32_t const count = static_cast<u32_t>(static_cast<header_t const*>(pack)->points);
        nk_size_t stride = 0;
        nk_f32_t const* const axes = nk_shapes_packed_axes_f32_simt_(pack, &stride);
        math_type_ const unit = nk_shapes_unit_f32_simt_(pack);
        for (u32_t point = lane; point < count; point += lanes)
            for (u32_t axis = 0; axis != 3; ++axis)
                points[3 * point + axis] = math_type_(axes[axis * stride + point]) * unit;
        return count;
    }
};

/** The point count of a pack of @p scalar_type_ points, from its header. */
template <typename scalar_type_>
__device__ __forceinline__ u32_t vram_superposition_points(void const* pack) noexcept {
    using header_t = typename vram_superposition_pack<scalar_type_>::header_t;
    return static_cast<u32_t>(static_cast<header_t const*>(pack)->points);
}

/**
 *  @brief A lower bound on the superposition distance of @p first and @p second , from their
 *      headers alone: no pair aligns more points than its shorter chain, so the score is at most
 *      that count, and the bound is the distance that score would give, in the scorer's arithmetic.
 *
 *  A non-finite pack bounds nothing, so the pair reaches the scorer and scores NaN.
 */
template <typename scalar_type_>
__device__ __forceinline__ distance_t vram_superposition_bound(void const* first, void const* second) noexcept {
    using math_t = std::conditional_t<std::is_same_v<scalar_type_, nk::f32_t>, nk_f64_t, nk_f32_t>;
    using pack_t = vram_superposition_pack<scalar_type_>;
    if (!pack_t::finite(first) || !pack_t::finite(second)) return 0;
    u32_t const first_points = vram_superposition_points<scalar_type_>(first);
    u32_t const second_points = vram_superposition_points<scalar_type_>(second);
    if (!first_points || !second_points) return 0;
    u32_t const shorter = first_points < second_points ? first_points : second_points;
    math_t const length = (math_t(first_points) + math_t(second_points)) / 2;
    return static_cast<distance_t>(1 - math_t(shorter) / length);
}

/**
 *  @brief One pair of chains on one warp: every member is called by every lane alike, the column
 *      chain is moved onto the row chain level by level, and the best saturating score is kept.
 *
 *  @p warp_type_ names the lanes, @p scalar_type_ the packs' scalar, @p math_type_ the arithmetic
 *  and @p scale_type_ the distance scale.
 */
template <typename warp_type_, typename scalar_type_, typename math_type_, typename scale_type_>
class vram_superposition_pair {
  public:
    using warp_t = warp_type_;
    using math_t = math_type_;
    using slices_t = vram_superposition_slices<math_t>;

    /** Carves the buffers for chains of up to @p count points from @p scratch . */
    __device__ vram_superposition_pair(byte_t* scratch, u32_t count, u32_t lane) noexcept
        : lane_(lane), features_stride_(count ? count : 1), row_values_stride_(count + 1) {
        slices_t const slices(count ? count : 1);
        byte_t* at = scratch;
        auto take = [&](std::size_t bytes) noexcept {
            byte_t* const taken = at;
            at += bytes;
            return taken;
        };
        row_levels_ = reinterpret_cast<math_t*>(take(slices.levels));
        column_levels_ = reinterpret_cast<math_t*>(take(slices.levels));
        moved_ = reinterpret_cast<math_t*>(take(slices.moved));
        row_features_ = reinterpret_cast<math_t*>(take(slices.features));
        column_features_ = reinterpret_cast<math_t*>(take(slices.features));
        path_similarities_ = reinterpret_cast<math_t*>(take(slices.path_values));
        median_values_ = reinterpret_cast<math_t*>(take(slices.path_values));
        row_values_ = reinterpret_cast<math_t*>(take(slices.row_values));
        band_begins_ = reinterpret_cast<u32_t*>(take(slices.indices));
        band_ends_ = reinterpret_cast<u32_t*>(take(slices.indices));
        path_rows_ = reinterpret_cast<u32_t*>(take(slices.indices));
        path_columns_ = reinterpret_cast<u32_t*>(take(slices.indices));
        kept_rows_ = reinterpret_cast<u32_t*>(take(slices.indices));
        kept_columns_ = reinterpret_cast<u32_t*>(take(slices.indices));
        row_flags_ = reinterpret_cast<u8_t*>(take(slices.row_flags));
        steps_ = reinterpret_cast<u8_t*>(take(slices.steps));
        seeds_ = reinterpret_cast<math_t*>(take(slices.seeds));
    }

    /** The distance between the canonical packs @p first and @p second . */
    __device__ math_t distance(void const* first, void const* second) noexcept {
        using pack_t = vram_superposition_pack<scalar_type_>;
        if (!pack_t::finite(first) || !pack_t::finite(second)) return std::numeric_limits<math_t>::quiet_NaN();
        u32_t const rows = pack_t::widen(first, row_levels_, lane_, lanes_k);
        u32_t const columns = pack_t::widen(second, column_levels_, lane_, lanes_k);
        warp_t::sync();
        if (!rows || !columns) return rows == columns ? 0 : 1;
        math_t const length = (math_t(rows) + math_t(columns)) / 2;
        scale_ = scale_type_::of(length), inverse_scale_squared_ = 1 / (scale_ * scale_);
        best_ = 0, path_count_ = kept_count_ = 0;
        flip_(0);
        for (u32_t cell = 0; cell != 9; ++cell) kept_rotation_[cell] = rotation_[cell];
        kept_shift_[0] = kept_shift_[1] = kept_shift_[2] = 0;

        // Halve both chains together until the shorter fits 64 points, each level after its parent
        u32_t level_rows[32] = {rows}, level_columns[32] = {columns}, row_offsets[32] = {0}, column_offsets[32] = {0};
        u32_t levels = 0;
        while ((level_rows[levels] < level_columns[levels] ? level_rows[levels] : level_columns[levels]) >
               slices_t::coarse_points_k) {
            row_offsets[levels + 1] = row_offsets[levels] + level_rows[levels];
            column_offsets[levels + 1] = column_offsets[levels] + level_columns[levels];
            level_rows[levels + 1] = halve_(row_levels_ + 3 * row_offsets[levels], level_rows[levels],
                                            row_levels_ + 3 * row_offsets[levels + 1]);
            level_columns[levels + 1] = halve_(column_levels_ + 3 * column_offsets[levels], level_columns[levels],
                                               column_levels_ + 3 * column_offsets[levels + 1]);
            ++levels;
        }
        auto enter = [&](u32_t level) noexcept {
            row_points_ = row_levels_ + 3 * row_offsets[level],
            column_points_ = column_levels_ + 3 * column_offsets[level];
            rows_ = level_rows[level], columns_ = level_columns[level];
        };
        enter(levels);
        seed_();
        while (levels--) {
            enter(levels);
            upsampled_bands_();
            for (u32_t cell = 0; cell != 9; ++cell) rotation_[cell] = kept_rotation_[cell];
            for (u32_t axis = 0; axis != 3; ++axis) shift_[axis] = kept_shift_[axis];
            best_ = 0, kept_count_ = 0;
            refine_(1);
        }
        polish_();
        return 1 - best_ / length;
    }

  private:
    static constexpr u32_t lanes_k = warp_t::width_k;
    static constexpr math_t gap_k = math_t(0.6);

    /** Which similarity an alignment reads: the local features' or the moved points'. */
    enum class similarity_t { features_k, moved_k };

    /** Which pairs a fit takes: every pair given, or those whose similarity passes a threshold. */
    enum class fitted_pairs_t { every_k, passing_k };

    u32_t lane_, features_stride_, row_values_stride_;
    math_t *row_levels_, *column_levels_, *moved_, *row_features_, *column_features_;
    math_t *path_similarities_, *median_values_, *row_values_, *seeds_;
    u32_t *band_begins_, *band_ends_, *path_rows_, *path_columns_, *kept_rows_, *kept_columns_;
    u8_t *row_flags_, *steps_;

    math_t const *row_points_ = nullptr, *column_points_ = nullptr;
    u32_t rows_ = 0, columns_ = 0, cells_per_row_ = 0, path_count_ = 0, kept_count_ = 0;
    math_t rotation_[9], shift_[3], kept_rotation_[9], kept_shift_[3], feature_weights_[5];
    math_t scale_ = 1, inverse_scale_squared_ = 1, best_ = 0;

    /** The sum of every lane's @p value. */
    template <typename value_type_>
    static __device__ __forceinline__ value_type_ sum_(value_type_ value) noexcept {
        for (u32_t mask = lanes_k / 2; mask; mask >>= 1) value += warp_t::shuffle_xor(value, mask);
        return value;
    }

    /** Moves every column point by the current fit. */
    __device__ void move_columns_() noexcept {
        for (u32_t column = lane_; column < columns_; column += lanes_k) {
            math_t const* point = column_points_ + 3 * column;
            for (u32_t axis = 0; axis != 3; ++axis)
                moved_[3 * column + axis] = rotation_[axis * 3] * point[0] + rotation_[axis * 3 + 1] * point[1] +
                                            rotation_[axis * 3 + 2] * point[2] + shift_[axis];
        }
        warp_t::sync();
    }

    /** The feature similarity of @p row and @p column , by the inverse pooled variances. */
    __device__ __forceinline__ math_t feature_similarity_(u32_t row, u32_t column) const noexcept {
        math_t exponent = 0;
        for (u32_t feature = 0; feature != 5; ++feature) {
            math_t const delta = row_features_[feature * features_stride_ + row] -
                                 column_features_[feature * features_stride_ + column];
            exponent += feature_weights_[feature] * delta * delta;
        }
        return std::exp(-exponent);
    }

    /** The saturating similarity of @p row and the moved @p column . */
    __device__ __forceinline__ math_t moved_similarity_(u32_t row, u32_t column) const noexcept {
        math_t const *point = row_points_ + 3 * row, *moved = moved_ + 3 * column;
        math_t const delta_x = point[0] - moved[0], delta_y = point[1] - moved[1], delta_z = point[2] - moved[2];
        return 1 / (1 + (delta_x * delta_x + delta_y * delta_y + delta_z * delta_z) * inverse_scale_squared_);
    }

    /**
     *  @brief TM-align's greedy semiglobal alignment of the level under its bands, into the path.
     *
     *  Strips of @c lanes_k rows sweep as a wavefront, lane ℓ on row strip + ℓ, a column behind
     *  lane ℓ − 1, so the cell above is the shuffle of the step before and the diagonal the one
     *  before that; a strip's first row reads the last row of the strip above from the row buffer,
     *  which alternates between strips. Cells outside a band read as fresh starts. The best cell is
     *  the first in row-major order reaching the highest value, as the CPU's strict comparison
     *  keeps it, and lane 0 traces the path back.
     */
    template <similarity_t similarity_>
    __device__ void align_() noexcept {
        math_t best_value = 0;
        u32_t best_row = 0, best_column = 0;
        for (u32_t strip = 0, parity = 0; strip < rows_; strip += lanes_k, parity ^= 1) {
            u32_t const row = strip + lane_;
            bool const live = row < rows_;
            u32_t const begin = live ? band_begins_[row] : 0, end = live ? band_ends_[row] : 0;
            u32_t const last_row = (rows_ - strip < lanes_k ? rows_ : strip + lanes_k) - 1;
            // Lane ℓ reaches column c at step c − first + ℓ, from the least begin + ℓ
            u32_t first = live ? begin + lane_ : ~u32_t(0), past = live && end > begin ? end + lane_ : 0;
            for (u32_t mask = lanes_k / 2; mask; mask >>= 1) {
                u32_t const other_first = warp_t::shuffle_xor(first, mask),
                            other_past = warp_t::shuffle_xor(past, mask);
                first = other_first < first ? other_first : first, past = other_past > past ? other_past : past;
            }
            math_t const* above_values = row_values_ + (parity ^ 1) * row_values_stride_;
            u8_t const* above_flags = row_flags_ + (parity ^ 1) * row_values_stride_;
            math_t* below_values = row_values_ + parity * row_values_stride_;
            u8_t* below_flags = row_flags_ + parity * row_values_stride_;
            u32_t const above_begin = strip ? band_begins_[strip - 1] : 0,
                        above_end = strip ? band_ends_[strip - 1] : 0;
            math_t published = 0, left = 0, last_up = 0;
            bool published_matched = false, left_matched = false;
            for (u32_t step = 0; past > first && step < past - first; ++step) {
                u32_t const column = first + step - lane_;
                math_t up = warp_t::shuffle_up(published, 1);
                bool up_matched = warp_t::shuffle_up(published_matched, 1);
                math_t diagonal = last_up;
                if (lane_ == 0) {
                    bool const above = strip && column >= above_begin && column < above_end;
                    bool const above_left = strip && column > above_begin && column - 1 < above_end;
                    up = above ? above_values[column] : 0, up_matched = above && above_flags[column];
                    diagonal = above_left ? above_values[column - 1] : 0;
                }
                last_up = up;
                // A cell outside the band scores kind 0, a fresh start, and reads no similarity
                bool const inside = live && step >= lane_ && column >= begin && column < end;
                math_t const similarity = !inside                                   ? 0
                                          : similarity_ == similarity_t::features_k ? feature_similarity_(row, column)
                                                                                    : moved_similarity_(row, column);
                math_t const match = diagonal + similarity;
                math_t const gap_up = up - (up_matched ? gap_k : 0), gap_left = left - (left_matched ? gap_k : 0);
                u8_t const kind = !inside ? 0 : match >= gap_up && match >= gap_left ? 1 : gap_left >= gap_up ? 3 : 2;
                math_t const value = kind == 1 ? match : kind == 3 ? gap_left : kind == 2 ? gap_up : 0;
                bool const matched = kind == 1;
                if (inside) steps_[std::size_t {row} * cells_per_row_ + column - begin] = kind;
                if (inside && value > best_value) best_value = value, best_row = row + 1, best_column = column + 1;
                if (inside && row == last_row) below_values[column] = value, below_flags[column] = matched;
                left = value, left_matched = matched, published = value, published_matched = matched;
            }
            warp_t::sync();
        }
        for (u32_t mask = lanes_k / 2; mask; mask >>= 1) {
            math_t const other_value = warp_t::shuffle_xor(best_value, mask);
            u32_t const other_row = warp_t::shuffle_xor(best_row, mask);
            u32_t const other_column = warp_t::shuffle_xor(best_column, mask);
            if (other_value > best_value || (other_value == best_value && other_row < best_row))
                best_value = other_value, best_row = other_row, best_column = other_column;
        }
        u32_t count = 0;
        if (lane_ == 0) {
            for (u32_t row = best_row, column = best_column;
                 row && column && column - 1 >= band_begins_[row - 1] && column - 1 < band_ends_[row - 1];) {
                u8_t const kind = steps_[std::size_t {row - 1} * cells_per_row_ + column - 1 - band_begins_[row - 1]];
                if (kind == 1) path_rows_[count] = --row, path_columns_[count++] = --column;
                else if (kind == 2) --row;
                else --column;
            }
            for (u32_t low = 0, high = count; low + 1 < high; ++low, --high) {
                u32_t const row = path_rows_[low], column = path_columns_[low];
                path_rows_[low] = path_rows_[high - 1], path_columns_[low] = path_columns_[high - 1];
                path_rows_[high - 1] = row, path_columns_[high - 1] = column;
            }
        }
        path_count_ = warp_t::shuffle(count, 0);
        warp_t::sync();
    }

    /** Scores the path under the fit as Σ 1 / (1 + d² / d0²), keeping each pair's term. */
    __device__ math_t path_score_() noexcept {
        math_t sum = 0;
        for (u32_t index = lane_; index < path_count_; index += lanes_k) {
            math_t const *row = row_points_ + 3 * path_rows_[index],
                         *column = column_points_ + 3 * path_columns_[index];
            math_t distance_squared = 0;
            for (u32_t axis = 0; axis != 3; ++axis) {
                math_t const delta = row[axis] -
                                     (rotation_[axis * 3] * column[0] + rotation_[axis * 3 + 1] * column[1] +
                                      rotation_[axis * 3 + 2] * column[2] + shift_[axis]);
                distance_squared += delta * delta;
            }
            math_t const similarity = 1 / (1 + distance_squared * inverse_scale_squared_);
            path_similarities_[index] = similarity, sum += similarity;
        }
        warp_t::sync();
        return sum_(sum);
    }

    /** The proper rotation of NumKong's SVD of the cross-covariance @p covariance . */
    static __device__ __forceinline__ void rotation_of_(math_t const* covariance, math_t* rotation) noexcept {
        if constexpr (std::is_same_v<math_t, nk_f64_t>) nk_rmsds_rotation_f64_simt_(covariance, rotation);
        else {
            nk_f32_t svd_left[9], svd_diagonal[9], svd_right[9];
            nk_svd3x3_f32_simt_(covariance, svd_left, svd_diagonal, svd_right);
            nk_rotation_from_svd_f32_simt_(svd_left, svd_right, rotation);
            if (nk_det3x3_f32_simt_(rotation) < 0) {
                svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
                nk_rotation_from_svd_f32_simt_(svd_left, svd_right, rotation);
            }
        }
    }

    /** Fits the column chain onto the row chain, row ≈ R × column + t, over the @p count pairs of
     *  @p pair_rows and @p pair_columns that @p fitted names, as NumKong's superposition does: a
     *  proper rotation, the identity under 3 pairs, and a shift moving the centroids together. */
    __device__ void fit_pairs_(u32_t const* pair_rows, u32_t const* pair_columns, u32_t count, fitted_pairs_t fitted,
                               math_t threshold) noexcept {
        auto taken = [&](u32_t index) noexcept {
            return fitted == fitted_pairs_t::every_k || path_similarities_[index] > threshold;
        };
        math_t sums[6] = {0, 0, 0, 0, 0, 0};
        u32_t kept = 0;
        for (u32_t index = lane_; index < count; index += lanes_k) {
            if (!taken(index)) continue;
            math_t const *row = row_points_ + 3 * pair_rows[index], *column = column_points_ + 3 * pair_columns[index];
            for (u32_t axis = 0; axis != 3; ++axis) sums[axis] += column[axis], sums[3 + axis] += row[axis];
            ++kept;
        }
        kept = sum_(kept);
        for (u32_t entry = 0; entry != 6; ++entry) sums[entry] = sum_(sums[entry]);
        for (u32_t cell = 0; cell != 9; ++cell) rotation_[cell] = cell % 4 ? 0 : 1;
        if (!kept) {
            shift_[0] = shift_[1] = shift_[2] = 0;
            return;
        }
        math_t column_centroid[3], row_centroid[3];
        for (u32_t axis = 0; axis != 3; ++axis)
            column_centroid[axis] = sums[axis] / math_t(kept), row_centroid[axis] = sums[3 + axis] / math_t(kept);
        if (kept >= 3) {
            math_t covariance[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            for (u32_t index = lane_; index < count; index += lanes_k) {
                if (!taken(index)) continue;
                math_t const *row = row_points_ + 3 * pair_rows[index],
                             *column = column_points_ + 3 * pair_columns[index];
                math_t const centred_column[3] = {column[0] - column_centroid[0], column[1] - column_centroid[1],
                                                  column[2] - column_centroid[2]};
                math_t const centred_row[3] = {row[0] - row_centroid[0], row[1] - row_centroid[1],
                                               row[2] - row_centroid[2]};
                for (u32_t cell = 0; cell != 9; ++cell)
                    covariance[cell] += centred_column[cell / 3] * centred_row[cell % 3];
            }
            for (u32_t cell = 0; cell != 9; ++cell) covariance[cell] = sum_(covariance[cell]);
            rotation_of_(covariance, rotation_);
        }
        for (u32_t axis = 0; axis != 3; ++axis)
            shift_[axis] = row_centroid[axis] -
                           (rotation_[axis * 3] * column_centroid[0] + rotation_[axis * 3 + 1] * column_centroid[1] +
                            rotation_[axis * 3 + 2] * column_centroid[2]);
    }

    /** Fits over the path pairs above @p threshold , or over all of them when fewer than 3 are. */
    __device__ void fit_(math_t threshold) noexcept {
        if (!path_count_) return;
        u32_t passing = 0;
        for (u32_t index = lane_; index < path_count_; index += lanes_k)
            passing += path_similarities_[index] > threshold;
        fitted_pairs_t const fitted = sum_(passing) < 3 ? fitted_pairs_t::every_k : fitted_pairs_t::passing_k;
        fit_pairs_(path_rows_, path_columns_, path_count_, fitted, threshold);
    }

    __device__ void keep_(math_t score) noexcept {
        if (!(score > best_)) return;
        best_ = score, kept_count_ = path_count_;
        for (u32_t cell = 0; cell != 9; ++cell) kept_rotation_[cell] = rotation_[cell];
        for (u32_t axis = 0; axis != 3; ++axis) kept_shift_[axis] = shift_[axis];
        for (u32_t index = lane_; index < path_count_; index += lanes_k)
            kept_rows_[index] = path_rows_[index], kept_columns_[index] = path_columns_[index];
        warp_t::sync();
    }

    /** Runs @p rounds from the fit: align, score, refit on pairs closer than d0, score again,
     *  keeping the best; returns the best score of these rounds. */
    __device__ math_t refine_(u32_t rounds) noexcept {
        math_t best = 0;
        for (u32_t round = 0; round != rounds; ++round) {
            move_columns_();
            align_<similarity_t::moved_k>();
            math_t const aligned = path_score_();
            keep_(aligned);
            fit_(math_t(0.5));
            math_t const refit = path_score_();
            keep_(refit);
            math_t const higher = aligned > refit ? aligned : refit;
            best = higher > best ? higher : best;
        }
        return best;
    }

    __device__ __forceinline__ void flip_(u32_t flip) noexcept {
        for (u32_t cell = 0; cell != 9; ++cell) rotation_[cell] = 0;
        rotation_[0] = (flip & 1) ? -1 : 1, rotation_[4] = (flip & 2) ? -1 : 1, rotation_[8] = (flip & 4) ? -1 : 1;
        shift_[0] = shift_[1] = shift_[2] = 0;
    }

    /** The signed volume of the tetrahedron of the 4 consecutive points from @p first . */
    static __device__ __forceinline__ math_t signed_volume_(math_t const* first) noexcept {
        math_t edges[9];
        for (u32_t edge = 0; edge != 3; ++edge)
            for (u32_t axis = 0; axis != 3; ++axis) edges[edge * 3 + axis] = first[3 * (edge + 1) + axis] - first[axis];
        return (edges[0] * (edges[4] * edges[8] - edges[5] * edges[7]) -
                edges[1] * (edges[3] * edges[8] - edges[5] * edges[6]) +
                edges[2] * (edges[3] * edges[7] - edges[4] * edges[6])) /
               6;
    }

    /** Five rotation-free features of every point: the distances 2, 3 and 4 further along the
     *  chain, or back from its end, the signed volume of 4 consecutive points, and how many
     *  neighbours lie within 10. */
    __device__ void features_(math_t const* points, u32_t count, math_t* features) noexcept {
        // The longest step between neighbours bounds how fast the chain can come back within 10
        math_t longest_step = 0;
        for (u32_t index = lane_; index + 1 < count; index += lanes_k) {
            math_t const *point = points + 3 * index, delta_x = point[3] - point[0], delta_y = point[4] - point[1];
            math_t const delta_z = point[5] - point[2];
            math_t const step = std::sqrt(delta_x * delta_x + delta_y * delta_y + delta_z * delta_z);
            longest_step = step > longest_step ? step : longest_step;
        }
        for (u32_t mask = lanes_k / 2; mask; mask >>= 1) {
            math_t const other = warp_t::shuffle_xor(longest_step, mask);
            longest_step = other > longest_step ? other : longest_step;
        }
        longest_step *= math_t(1.00001);
        for (u32_t index = lane_; index < count; index += lanes_k) {
            math_t const* point = points + 3 * index;
            for (u32_t offset = 2; offset != 5; ++offset) {
                u32_t const partner = index + offset < count ? index + offset
                                      : index >= offset      ? index - offset
                                                             : index;
                math_t const *other = points + 3 * partner, delta_x = other[0] - point[0],
                             delta_y = other[1] - point[1], delta_z = other[2] - point[2];
                features[(offset - 2) * features_stride_ + index] = std::sqrt(delta_x * delta_x + delta_y * delta_y +
                                                                              delta_z * delta_z);
            }
            features[3 * features_stride_ + index] =
                count >= 4 ? signed_volume_(points + 3 * (index + 3 < count ? index : count - 4)) : 0;
            u32_t neighbours = 0;
            for (u32_t other = 0; other < count;) {
                math_t const delta_x = points[3 * other] - point[0], delta_y = points[3 * other + 1] - point[1];
                math_t const delta_z = points[3 * other + 2] - point[2];
                math_t const squared = delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
                if (squared < 100) {
                    neighbours += other != index, ++other;
                    continue;
                }
                // Later points stay past 10 while the distance left exceeds their steps, and a
                // rounding margin keeps the count exactly the full scan's
                math_t const distance = std::sqrt(squared),
                             slack = distance - 10 - math_t(1e-3) - distance * math_t(1e-5);
                math_t const skippable = longest_step > 0 && slack > 0 ? slack / longest_step : 0;
                other += 1 + (skippable < math_t(count) ? u32_t(skippable) : count);
            }
            features[4 * features_stride_ + index] = math_t(neighbours);
        }
        warp_t::sync();
    }

    /** Weighs each feature by the inverse of its variance pooled over both chains, or by 1 where
     *  that variance vanishes or its inverse overflows. */
    __device__ void feature_weights_from_variances_() noexcept {
        for (u32_t feature = 0; feature != 5; ++feature) {
            math_t pooled = 0;
            for (u32_t side = 0; side != 2; ++side) {
                math_t const* values = (side ? column_features_ : row_features_) + feature * features_stride_;
                u32_t const count = side ? columns_ : rows_;
                math_t sum = 0;
                for (u32_t index = lane_; index < count; index += lanes_k) sum += values[index];
                math_t const mean = sum_(sum) / math_t(count);
                math_t deviations = 0;
                for (u32_t index = lane_; index < count; index += lanes_k)
                    deviations += (values[index] - mean) * (values[index] - mean);
                pooled += sum_(deviations) / math_t(count) / 2;
            }
            math_t const inverse = pooled > 0 ? 1 / pooled : 1;
            feature_weights_[feature] = std::isinf(inverse) ? math_t(1) : inverse;
        }
    }

    /** The lower median of the @p count @p values , reordering them, by one lane's quickselect. */
    static __device__ math_t lower_median_(math_t* values, u32_t count) noexcept {
        u32_t low = 0, high = count - 1, wanted = (count - 1) / 2;
        while (low < high) {
            u32_t const middle = (low + high) / 2;
            math_t const pivot = values[middle];
            values[middle] = values[high], values[high] = pivot;
            u32_t store = low;
            for (u32_t index = low; index != high; ++index) {
                if (!(values[index] < pivot)) continue;
                math_t const swapped = values[index];
                values[index] = values[store], values[store++] = swapped;
            }
            values[high] = values[store], values[store] = pivot;
            if (wanted == store) break;
            if (wanted < store) high = store - 1;
            else low = store + 1;
        }
        return values[wanted];
    }

    /** The lower median of the path's feature similarities, kept as its pairs' similarities. */
    __device__ math_t path_feature_median_() noexcept {
        for (u32_t index = lane_; index < path_count_; index += lanes_k)
            path_similarities_[index] = median_values_[index] = feature_similarity_(path_rows_[index],
                                                                                    path_columns_[index]);
        warp_t::sync();
        if (!path_count_) return 0;
        math_t const median = lane_ == 0 ? lower_median_(median_values_, path_count_) : 0;
        return warp_t::shuffle(median, 0);
    }

    /** At the coarsest level: the local-feature path's fit and the 4 proper flips each take one
     *  round, and the best two take two more. */
    __device__ void seed_() noexcept {
        features_(row_points_, rows_, row_features_);
        features_(column_points_, columns_, column_features_);
        feature_weights_from_variances_();
        for (u32_t row = lane_; row < rows_; row += lanes_k) band_begins_[row] = 0, band_ends_[row] = columns_;
        cells_per_row_ = columns_;
        warp_t::sync();
        align_<similarity_t::features_k>();
        math_t const median = path_feature_median_();
        flip_(0);
        fit_(median);
        // Each seed's 9 rotation cells, 3 shifts and score
        constexpr u32_t proper_flips_k[4] = {0, 3, 5, 6};
        for (u32_t seed = 0; seed != 5; ++seed) {
            if (seed) flip_(proper_flips_k[seed - 1]);
            math_t const score = refine_(1);
            if (lane_ == 0) {
                for (u32_t cell = 0; cell != 9; ++cell) seeds_[seed * 13 + cell] = rotation_[cell];
                for (u32_t axis = 0; axis != 3; ++axis) seeds_[seed * 13 + 9 + axis] = shift_[axis];
                seeds_[seed * 13 + 12] = score;
            }
        }
        warp_t::sync();
        auto score_of = [&](u32_t seed) noexcept { return seeds_[seed * 13 + 12]; };
        u32_t first = 0, second = 1;
        if (score_of(second) > score_of(first)) first = 1, second = 0;
        for (u32_t seed = 2; seed != 5; ++seed)
            if (score_of(seed) > score_of(first)) second = first, first = seed;
            else if (score_of(seed) > score_of(second)) second = seed;
        for (u32_t survivor : {first, second}) {
            for (u32_t cell = 0; cell != 9; ++cell) rotation_[cell] = seeds_[survivor * 13 + cell];
            for (u32_t axis = 0; axis != 3; ++axis) shift_[axis] = seeds_[survivor * 13 + 9 + axis];
            refine_(2);
        }
    }

    /** Fills the rows the kept path left unset in @p centers , by one lane: rows before the first
     *  kept row step back from it, rows between kept rows lie on the line joining them, and rows
     *  past the last step forward. */
    __device__ void fill_centers_(u32_t* centers) const noexcept {
        constexpr u32_t unset_k = ~u32_t(0);
        u32_t anchor = rows_;
        for (u32_t row = 0; row != rows_ && anchor == rows_; ++row)
            if (centers[row] != unset_k) anchor = row;
        if (anchor == rows_)
            for (u32_t row = 0; row != rows_; ++row) centers[row] = static_cast<u32_t>(u64_t {row} * columns_ / rows_);
        else {
            for (u32_t row = 0; row != anchor; ++row)
                centers[row] = centers[anchor] > anchor - row ? centers[anchor] - (anchor - row) : 0;
            u32_t last = anchor;
            for (u32_t row = anchor + 1; row != rows_; ++row) {
                if (centers[row] == unset_k) continue;
                u64_t const run = row - last;
                for (u32_t between = last + 1; between != row; ++between) {
                    u64_t const offset = between - last;
                    centers[between] = static_cast<u32_t>(
                        (u64_t {centers[last]} * (run - offset) + u64_t {centers[row]} * offset) / run);
                }
                last = row;
            }
            for (u32_t row = last + 1; row != rows_; ++row) {
                u32_t const center = centers[last] + (row - last);
                centers[row] = center < columns_ ? center : columns_ - 1;
            }
        }
    }

    /** Bands each row ±32 around the kept path of the level above, rows between kept pairs on the
     *  line joining them. */
    __device__ void upsampled_bands_() noexcept {
        u32_t* const centers = band_begins_;
        constexpr u32_t unset_k = ~u32_t(0), band_k = slices_t::band_k;
        for (u32_t row = lane_; row < rows_; row += lanes_k) centers[row] = unset_k;
        warp_t::sync();
        for (u32_t index = lane_; index < kept_count_; index += lanes_k) {
            u32_t const row = 2 * kept_rows_[index], column = 2 * kept_columns_[index];
            for (u32_t half = 0; half != 2; ++half)
                if (row + half < rows_) centers[row + half] = column + half < columns_ ? column + half : columns_ - 1;
        }
        warp_t::sync();
        if (lane_ == 0) fill_centers_(centers);
        warp_t::sync();
        for (u32_t row = lane_; row < rows_; row += lanes_k) {
            u32_t const center = centers[row];
            band_begins_[row] = center > band_k ? center - band_k : 0;
            band_ends_[row] = center + band_k + 1 < columns_ ? center + band_k + 1 : columns_;
        }
        cells_per_row_ = 2 * band_k + 1 < columns_ ? 2 * band_k + 1 : columns_;
        warp_t::sync();
    }

    /** Fits the @p count path pairs from @p first , then refits on the path's pairs above
     *  @p threshold up to 20 times while the score rises, keeping the best. */
    __device__ void refit_fragment_(u32_t first, u32_t count, math_t threshold) noexcept {
        fit_pairs_(path_rows_ + first, path_columns_ + first, count, fitted_pairs_t::every_k, 0);
        math_t previous = 0;
        for (u32_t iteration = 0; iteration != 20; ++iteration) {
            math_t const score = path_score_();
            if (!(score > previous)) return;
            previous = score, best_ = score > best_ ? score : best_;
            fit_(threshold);
        }
    }

    /** Polishes the kept path's superposition as the TM-score program does: fits fragments of it,
     *  halving from the whole path to an eighth of it or 8 pairs, each moved by half its length,
     *  then refits each on the pairs within d0 clamped to [4.5, 8] until the score stops rising. */
    __device__ void polish_() noexcept {
        u32_t const count = kept_count_;
        if (count < 3) return;
        for (u32_t index = lane_; index < count; index += lanes_k)
            path_rows_[index] = kept_rows_[index], path_columns_[index] = kept_columns_[index];
        path_count_ = count;
        warp_t::sync();
        math_t const cutoff = scale_ < math_t(4.5) ? math_t(4.5) : scale_ > math_t(8) ? math_t(8) : scale_;
        math_t const threshold = 1 / (1 + cutoff * cutoff * inverse_scale_squared_);
        u32_t const shortest = count / 8 > 8 ? count / 8 : 8;
        for (u32_t fragment = count; fragment >= shortest || fragment == count; fragment /= 2) {
            u32_t const step = fragment / 2 ? fragment / 2 : 1;
            for (u32_t start = 0; start + fragment <= count; start += step)
                refit_fragment_(count - start - fragment, fragment, threshold);
        }
    }

    /** Halves @p count points into the centroids of consecutive pairs, a lone last point kept. */
    __device__ u32_t halve_(math_t const* points, u32_t count, math_t* halved) noexcept {
        u32_t const halves = (count + 1) / 2;
        for (u32_t index = lane_; index < halves; index += lanes_k) {
            u32_t const first = 2 * index, second = first + 1 < count ? first + 1 : first;
            for (u32_t axis = 0; axis != 3; ++axis)
                halved[3 * index + axis] = (points[3 * first + axis] + points[3 * second + axis]) / 2;
        }
        warp_t::sync();
        return halves;
    }
};

/**
 *  @brief The superposition distance between the packs @p query and @p entry of @p scalar_type_
 *      points at the scale of @p scale_type_ , in @p math_type_ , by every lane of one warp over
 *      its @p scratch , which @ref vram_superposition_scratch_bytes sizes for the longer chain.
 *
 *  The pair is put in canonical order first, the chain with fewer points first and then the
 *  smaller pack bytes, so a swapped pair scores bit for bit the same, as on the CPU. A scratch too
 *  small for the longer chain scores NaN rather than writing past it.
 */
template <typename warp_type_, typename scalar_type_, typename math_type_, typename scale_type_>
__device__ __noinline__ math_type_ vram_superposition_distance(byte_t const* query, byte_t const* entry,
                                                               vram_bytes_span_u32_t scratch, u32_t lane) noexcept {
    u32_t const query_points = vram_superposition_points<scalar_type_>(query);
    u32_t const entry_points = vram_superposition_points<scalar_type_>(entry);
    u32_t const longer = query_points > entry_points ? query_points : entry_points;
    if (vram_superposition_scratch_bytes<math_type_>(longer) > scratch.bytes)
        return std::numeric_limits<math_type_>::quiet_NaN();
    bool swapped = entry_points < query_points;
    if (query_points == entry_points) {
        // Equal counts make equal pack sizes, so the first differing byte orders the packs
        nk_size_t stride = 0;
        void const* axes = nullptr;
        if constexpr (std::is_same_v<scalar_type_, nk::f16_t>) axes = nk_shapes_packed_axes_f16_simt_(query, &stride);
        else axes = nk_shapes_packed_axes_f32_simt_(query, &stride);
        std::size_t const bytes = static_cast<std::size_t>(static_cast<byte_t const*>(axes) - query) +
                                  3 * stride * sizeof(typename scalar_type_::raw_t);
        int order = 0;
        for (std::size_t base = 0; base < bytes && !order; base += warp_type_::width_k) {
            std::size_t const at = base + lane;
            int const difference = at < bytes ? int(entry[at]) - int(query[at]) : 0;
            typename warp_type_::mask_t const differing = warp_type_::ballot(difference != 0);
            if (differing) order = warp_type_::shuffle(difference, warp_type_::first(differing));
        }
        swapped = order < 0;
    }
    vram_superposition_pair<warp_type_, scalar_type_, math_type_, scale_type_> pair(scratch.start, longer, lane);
    return swapped ? pair.distance(entry, query) : pair.distance(query, entry);
}

#pragma endregion Superposition

} // namespace unum::usearch::shapes
