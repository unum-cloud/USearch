/**
 *  @file include/usearch/shapes/types.hpp
 *  @author Ash Vardanian
 *  @date December 20, 2026
 *  @brief The owner of packed point clouds, which the shapes kits' own pack functions fill.
 *
 *  One block holds the table of pack pointers, then the packs back to back, each on an
 *  @c nk_default_alignment_k boundary, so @c data() passes straight to every shape kernel. Each
 *  pack keeps its own point count, which a kit's @c packed_shape reads.
 */
#pragma once

#include <cstddef> // `std::size_t`, `std::nullptr_t`

#include <concepts> // `std::invocable` - the pack functions a kit binds
#include <memory>   // `std::allocator_traits`, `std::construct_at` - the block's allocator, a moved pack
#include <span>     // `std::span` - the clouds a pack takes
#include <utility>  // `std::exchange`, `std::move`

#include <numkong/types.hpp> // `nk::expected`, `nk::status_t`, `nk::a_shapes_dtype`

#include "usearch/utilities/types.hpp"
#include "usearch/utilities/ram_device.hpp" // `forkunion_allocator` - the default placement

namespace unum::usearch::shapes {
using namespace unum::usearch::utilities;

/**
 *  @brief Move-only set of packed point clouds: a table of pack pointers, then one pack per cloud.
 *  @tparam value_type_ The point type, @c f64_t, @c f32_t or @c f16_t.
 *  @tparam allocator_type_ Allocator rebound to @c byte_t for the one block, which must start it
 *      on an @c nk_default_alignment_k boundary.
 */
template <nk::a_shapes_dtype value_type_, typename allocator_type_ = forkunion_allocator<char>>
class shapes_packed_matrix {
    using byte_allocator_t = typename std::allocator_traits<allocator_type_>::template rebind_alloc<byte_t>;
    using byte_traits_t = std::allocator_traits<byte_allocator_t>;

    /** The block of the pointer table and the packs, null until a pack succeeds. */
    byte_t* packs_ = nullptr;

    /** The bytes @c packs_ was allocated with, which its deallocation takes back. */
    std::size_t packs_bytes_ = 0;

    /** The clouds the table points at. */
    std::size_t size_ = 0;

    /** Largest point count among the packed clouds. */
    std::size_t max_points_ = 0;
    [[no_unique_address]] byte_allocator_t allocator_;

    void free_() noexcept {
        if (packs_) byte_traits_t::deallocate(allocator_, packs_, packs_bytes_);
    }

  public:
    using value_type = value_type_;

    /** Allocator of the pointer table and cloud packs, for uses-allocator construction. */
    using allocator_type = allocator_type_;

    shapes_packed_matrix() noexcept = default;
    explicit shapes_packed_matrix(allocator_type_ const& allocator) noexcept : allocator_(allocator) {}
    ~shapes_packed_matrix() noexcept { free_(); }

    shapes_packed_matrix(shapes_packed_matrix&& other) noexcept
        : packs_(std::exchange(other.packs_, nullptr)), packs_bytes_(std::exchange(other.packs_bytes_, 0)),
          size_(std::exchange(other.size_, 0)), max_points_(std::exchange(other.max_points_, 0)),
          allocator_(std::move(other.allocator_)) {}

    /** Takes the packs of @p other along with the allocator that made them, the only one that may
     *  free them, whether or not that allocator can be assigned. */
    shapes_packed_matrix& operator=(shapes_packed_matrix&& other) noexcept {
        if (this == &other) return *this;
        std::destroy_at(this);
        return *std::construct_at(this, std::move(other));
    }

    shapes_packed_matrix(shapes_packed_matrix const&) = delete;
    shapes_packed_matrix& operator=(shapes_packed_matrix const&) = delete;

    /**
     *  @brief Packs every cloud of @p clouds, each @b [points,3] interleaved, through one kit's
     *      @p pack_size and @p pack, as <tt>pack_size(points, &workspace)</tt> and
     *      <tt>pack(raw_points, points, packed, stream)</tt> with a null stream.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k A cloud's length is not a multiple of 3.
     *  - @c bad_alloc_k The block could not be allocated.
     *  - The failure @p pack_size or @p pack reports.
     */
    template <typename pack_size_type_, typename pack_type_>
        requires std::invocable<pack_size_type_&, nk_size_t, nk_workspace_t*> &&
                 std::invocable<pack_type_&, typename value_type_::raw_t const*, nk_size_t, byte_t*, std::nullptr_t>
    static nk::expected<shapes_packed_matrix> make(std::span<std::span<value_type_ const> const> clouds,
                                                   allocator_type_ const& allocator, pack_size_type_ pack_size,
                                                   pack_type_ pack) noexcept {
        shapes_packed_matrix packed(allocator);
        std::size_t const table_bytes = round_up_to_multiple<std::size_t>(clouds.size() * sizeof(void const*),
                                                                          nk_default_alignment_k);
        std::size_t total = table_bytes;
        for (std::span<value_type_ const> cloud : clouds) {
            if (cloud.size() % 3) return {shapes_packed_matrix(allocator), nk::status_t::unexpected_dimensions_k};
            nk_workspace_t workspace {};
            if (nk::status_t const sized = static_cast<nk::status_t>(pack_size(cloud.size() / 3, &workspace));
                nk::failed(sized))
                return {shapes_packed_matrix(allocator), sized};
            total += round_up_to_multiple<std::size_t>(workspace.device.fastest_bytes, nk_default_alignment_k);
            packed.max_points_ = max_of(packed.max_points_, cloud.size() / 3);
        }
        if (clouds.empty()) return {std::move(packed), nk::status_t::success_k};
        packed.packs_ = byte_traits_t::allocate(packed.allocator_, total);
        if (!packed.packs_) return {shapes_packed_matrix(allocator), nk::status_t::bad_alloc_k};
        packed.packs_bytes_ = total, packed.size_ = clouds.size();

        void const** table = reinterpret_cast<void const**>(packed.packs_);
        std::size_t offset = table_bytes;
        for (std::size_t index = 0; index != clouds.size(); ++index) {
            std::size_t const points = clouds[index].size() / 3;
            auto const* cloud = reinterpret_cast<typename value_type_::raw_t const*>(clouds[index].data());
            table[index] = packed.packs_ + offset;
            if (nk::status_t const status = static_cast<nk::status_t>(
                    pack(cloud, points, packed.packs_ + offset, nullptr));
                nk::failed(status))
                return {shapes_packed_matrix(allocator), status};
            nk_workspace_t workspace {};
            static_cast<void>(pack_size(points, &workspace));
            offset += round_up_to_multiple<std::size_t>(workspace.device.fastest_bytes, nk_default_alignment_k);
        }
        return {std::move(packed), nk::status_t::success_k};
    }

    /** True before the first pack, after a failed one and after moving the storage out. */
    bool empty() const noexcept { return packs_ == nullptr; }

    /** Borrows the pack pointer table for a raw kernel call. */
    void const* const* data() const noexcept { return reinterpret_cast<void const* const*>(packs_); }

    /** Number of clouds in the table. */
    std::size_t size() const noexcept { return size_; }

    /** Largest point count among the packed clouds. */
    std::size_t max_points() const noexcept { return max_points_; }

    /** Borrows the pack at @p index, which must be less than @c size(). */
    void const* operator[](std::size_t index) const noexcept { return *(data() + index); }

    /** The allocator for packing a replacement in the same memory. */
    allocator_type get_allocator() const noexcept { return allocator_type(allocator_); }
};

} // namespace unum::usearch::shapes
